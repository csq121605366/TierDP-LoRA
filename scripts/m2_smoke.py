"""M2 冒烟：逐用户 DP-LoRA 流水线。

跑 200 步，检查：
  * 逐用户采样 / 裁剪 / 加权 / 加噪能跑通；
  * 显存 < 15GB；
  * 逐档核算 eps_hat <= eps；
  * 与无噪声对照相比损失能下降。

用法：
  .venv/Scripts/python.exe scripts/m2_smoke.py --steps 200 --lam 0.0
  .venv/Scripts/python.exe scripts/m2_smoke.py --steps 200 --no-dp
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tierdp.accounting import AccountantConfig, eps_psgm  # noqa: E402
from tierdp.allocation import TierSpec, InfluenceTable  # noqa: E402
from tierdp.data import batches_for_user, load_user_data  # noqa: E402
from tierdp.mechanism import FlatParams, dp_step, evaluate  # noqa: E402

OUT = ROOT / "results" / "m2"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lam", type=float, default=0.0)
    ap.add_argument("--eps-a", type=float, default=1.0)
    ap.add_argument("--eps-b", type=float, default=8.0)
    ap.add_argument("--q", type=float, default=0.1)
    ap.add_argument("--C", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--micro", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-dp", action="store_true", help="s=0、不裁剪，作为学习能力对照")
    ap.add_argument("--s-scale", type=float, default=1.0, help="噪声缩放，用于分离机制效应")
    ap.add_argument("--no-clip", action="store_true", help="关闭裁剪（仅用于诊断）")
    ap.add_argument("--tag", type=str, default="")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained("gpt2")
    tok.pad_token = tok.eos_token
    data = load_user_data(ROOT, tok, seq_len=args.seq_len)
    n = len(data.users)
    print(f"users={n}; t={time.time() - t0:.1f}s")

    from peft import LoraConfig as LC
    model = AutoModelForCausalLM.from_pretrained("gpt2", dtype=torch.float32).to(device)
    lcfg = LC(r=args.r, lora_alpha=2 * args.r, lora_dropout=0.0,
              target_modules=["c_attn"], task_type="CAUSAL_LM")
    model = get_peft_model(model, lcfg)
    trainable = [p for p in model.parameters() if p.requires_grad]
    flat = FlatParams(trainable)
    print(f"trainable={flat.total}")

    # ---- 会计与分配 ----
    cfg = AccountantConfig(delta=1e-5, steps=args.steps)
    half = n // 2
    table = InfluenceTable(
        [TierSpec(args.eps_a, args.q, args.C, half),
         TierSpec(args.eps_b, args.q, args.C, n - half)],
        cfg,
    )
    info = table.at(args.lam)
    if args.no_dp:
        rho = np.full(n, 1.0 / n)
        noise, C = 0.0, 1e9
    else:
        rho = info["rho"]
        noise, C = info["noise"] * args.s_scale, args.C
    if args.no_clip:
        C = 1e9
    w = rho / args.q
    print(f"K={table.K[0]:.4f}/{table.K[-1]:.4f}  rho_g={info['group_shares']}  "
          f"s={noise:.3f}  Phi={info['price']:.2f}")

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed)
    model.train()

    hist = []
    t_train = time.time()
    for step in range(args.steps):
        sel = [i for i in range(n) if rng.random() < args.q]
        if not sel:
            continue
        batches = []
        for i in sel:
            u = data.users[i]
            b = batches_for_user(data.train[u], data.train_mask[u], args.micro, rng)
            batches.append({k: v.to(device) for k, v in b.items()})
        # 权重按 Σrho=1 归一化；逆概率权重 w_i = rho_i / q
        weights = [float(w[i]) for i in sel]
        diag = dp_step(model, flat, batches, weights, C, noise, gen)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % 20 == 0 or step == args.steps - 1:
            hist.append(dict(step=step, loss=float(np.mean(diag.losses)),
                             n_sel=diag.n_selected,
                             clip_frac=float(np.mean(diag.clipped)),
                             grad_norm=float(np.median(diag.grad_norms))))
            print(f"step {step:4d} loss {hist[-1]['loss']:.4f} "
                  f"sel {diag.n_selected} clip {hist[-1]['clip_frac']:.2f} "
                  f"|g| {hist[-1]['grad_norm']:.3f}")
    train_time = time.time() - t_train

    val = evaluate(model, data.val, data.val_mask, data.users)
    by_group = {}
    for g, sl in ((0, slice(0, half)), (1, slice(half, n))):
        vals = [val[data.users[i]] for i in range(*sl.indices(n))]
        by_group[g] = float(np.mean(vals))
    print(f"val loss: strict {by_group[0]:.4f}  loose {by_group[1]:.4f}")

    # ---- 会计复核 ----
    eps_hat = {}
    for g, eps in ((0, args.eps_a), (1, args.eps_b)):
        idx = range(0, half) if g == 0 else range(half, n)
        worst = 0.0
        for i in idx:
            sig = noise / (w[i] * C) if (noise > 0 and w[i] > 0) else 0.0
            if sig <= 0:
                worst = float("inf")
                break
            worst = max(worst, eps_psgm(args.q, sig, args.steps, cfg.delta, cfg.alphas))
        eps_hat[g] = worst
    print(f"eps_hat: {eps_hat}  (target {args.eps_a}/{args.eps_b})")

    manifest = dict(
        tag=args.tag or ("nodp" if args.no_dp else f"lam{args.lam}"),
        args=vars(args), n_users=n, trainable=flat.total,
        kappa=[float(table.K[0]), float(table.K[-1])],
        rho_group={str(k): float(v) for k, v in info["group_shares"].items()},
        noise=noise, price=float(info["price"]),
        val_loss_by_group=by_group, eps_hat={str(k): v for k, v in eps_hat.items()},
        history=hist, train_seconds=train_time,
        peak_mem_gb=float(torch.cuda.max_memory_allocated() / 1e9) if device == "cuda" else 0.0,
    )
    path = OUT / f"{manifest['tag']}.json"
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"manifest -> {path}; train {train_time:.1f}s; peak {manifest['peak_mem_gb']:.2f} GB")


if __name__ == "__main__":
    main()
