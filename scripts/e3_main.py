"""E3 主实验：预算分档下的用户级 DP-LoRA。

设计要点（相对 M2 冒烟的修正）：
  * 预算档随机分配（固定种子），同一用户在全部臂中处于同一档；
  * 2000 步，让加权目标有时间表达；
  * 逐用户保存验证损失，分析时做配对比较；
  * λ=1 即统一最严预算（推论 1），不再单列该臂。

用法：
  .venv/Scripts/python.exe scripts/e3_main.py --lam 0 --seed 0
  .venv/Scripts/python.exe scripts/e3_main.py --grid
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tierdp.accounting import AccountantConfig, eps_psgm, kappa_for_eps  # noqa: E402
from tierdp.allocation import noise_std, price, rho_lambda  # noqa: E402
from tierdp.data import batches_for_user, load_user_data  # noqa: E402
from tierdp.mechanism import FlatParams, dp_step, evaluate  # noqa: E402

OUT = ROOT / "results" / "e3"
OUT.mkdir(parents=True, exist_ok=True)

TIER_SEED = 12345


@dataclass
class E3Config:
    lam: float = 0.0
    seed: int = 0
    steps: int = 2000
    eps_a: float = 8.0
    eps_b: float = 64.0
    q: float = 0.1
    C: float = 1.0
    lr: float = 1e-3
    micro: int = 2
    seq_len: int = 256
    r: int = 8
    delta: float = 1e-5
    no_dp: bool = False
    dataset: str = "default"
    s_scale: float = 1.0
    no_clip: bool = False
    model_name: str = "gpt2"
    target_modules: tuple = ("c_attn",)

    @property
    def tag(self) -> str:
        base = "nodp" if self.no_dp else f"lam{self.lam:g}"
        ds = "" if self.dataset == "default" else f"_{self.dataset}"
        if self.s_scale != 1.0:
            ds += f"_s{self.s_scale:g}"
        if self.r != 8:
            ds += f"_r{self.r}"
        if self.C != 1.0:
            ds += f"_C{self.C:g}"
        if self.model_name != "gpt2":
            ds += f"_{self.model_name.split('/')[-1]}"
        return f"{base}{ds}_eps{self.eps_a:g}-{self.eps_b:g}_s{self.seed}"


def assign_tiers(n: int) -> np.ndarray:
    rng = np.random.default_rng(TIER_SEED)
    perm = rng.permutation(n)
    tiers = np.zeros(n, dtype=int)
    tiers[perm[n // 2:]] = 1
    return tiers


def build_model(cfg: E3Config, device: str):
    torch.manual_seed(cfg.seed)
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name, dtype=torch.float32).to(device)
    lcfg = LoraConfig(r=cfg.r, lora_alpha=2 * cfg.r, lora_dropout=0.0,
                      target_modules=list(cfg.target_modules), task_type="CAUSAL_LM")
    return get_peft_model(model, lcfg)


def run(cfg: E3Config, data, device: str = "cuda", verbose: bool = True) -> dict:
    t0 = time.time()
    n = len(data.users)
    tiers = (np.array([data.group[u] for u in data.users])
             if (cfg.dataset != "default" and data.group) else assign_tiers(n))
    model = build_model(cfg, device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    flat = FlatParams(trainable)

    cfg_acc = AccountantConfig(delta=cfg.delta, steps=cfg.steps)
    # 关键：K 必须按用户的实际档位映射，而不是按位置分块
    K_a = kappa_for_eps(cfg.q, cfg.eps_a, cfg.delta, cfg.steps, cfg_acc.alphas)
    K_b = kappa_for_eps(cfg.q, cfg.eps_b, cfg.delta, cfg.steps, cfg_acc.alphas)
    K_user = np.where(tiers == 0, K_a, K_b)
    C_user = np.full(n, cfg.C)
    if cfg.no_dp:
        rho = np.full(n, 1.0 / n)
        noise, C = 0.0, 1e9
        price_val = 1.0
    else:
        rho = rho_lambda(K_user, C_user, cfg.lam)
        noise = noise_std(rho, K_user, C_user) * cfg.s_scale
        C = 1e9 if cfg.no_clip else cfg.C
        price_val = price(rho, K_user, C_user)
    w = rho / cfg.q

    rng = np.random.default_rng(cfg.seed)
    opt = torch.optim.AdamW(trainable, lr=cfg.lr, weight_decay=0.0)
    gen = torch.Generator(device=device)
    gen.manual_seed(cfg.seed)
    model.train()

    hist = []
    t_train = time.time()
    for step in range(cfg.steps):
        sel = [i for i in range(n) if rng.random() < cfg.q]
        if not sel:
            continue
        batches = []
        for i in sel:
            u = data.users[i]
            b = batches_for_user(data.train[u], data.train_mask[u], cfg.micro, rng)
            batches.append({k: v.to(device) for k, v in b.items()})
        diag = dp_step(model, flat, batches, [float(w[i]) for i in sel], C, noise, gen)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % 100 == 0 or step == cfg.steps - 1:
            hist.append(dict(step=step, loss=float(np.mean(diag.losses)),
                             clip_frac=float(np.mean(diag.clipped)),
                             grad_norm=float(np.median(diag.grad_norms))))
            if verbose:
                print(f"  step {step:4d} loss {hist[-1]['loss']:.4f} "
                      f"clip {hist[-1]['clip_frac']:.2f} |g| {hist[-1]['grad_norm']:.3f}",
                      flush=True)
    train_time = time.time() - t_train

    val = evaluate(model, data.val, data.val_mask, data.users)
    per_user = {u: float(val[u]) for u in data.users}

    eps_hat = {}
    for g, eps in ((0, cfg.eps_a), (1, cfg.eps_b)):
        worst = 0.0
        for i in range(n):
            if tiers[i] != g:
                continue
            sig = noise / (w[i] * C) if (noise > 0 and w[i] > 0) else 0.0
            if sig <= 0:
                worst = float("inf")
                break
            worst = max(worst, eps_psgm(cfg.q, sig, cfg.steps, cfg.delta, cfg_acc.alphas))
        eps_hat[g] = worst

    manifest = dict(
        tag=cfg.tag, config=asdict(cfg), n_users=n, tiers=tiers.tolist(),
        user_tier={data.users[i]: int(tiers[i]) for i in range(n)},
        trainable=flat.total,
        kappa=[float(K_a), float(K_b)],
        rho_group={str(g): float(rho[tiers == g].sum()) for g in (0, 1)},
        noise=noise, price=price_val,
        per_user_val=per_user,
        eps_hat={str(k): v for k, v in eps_hat.items()},
        history=hist, train_seconds=train_time, total_seconds=time.time() - t0,
        peak_mem_gb=float(torch.cuda.max_memory_allocated() / 1e9),
    )
    path = OUT / f"{cfg.tag}.json"
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    torch.cuda.empty_cache()
    return manifest


def run_grid(lams: list[float], seeds: list[int], steps: int, lr: float,
             eps_a: float, eps_b: float, no_dp: bool = False,
             dataset: str = "default", model_name: str = "gpt2",
             target_modules: tuple = ("c_attn",)) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.pad_token = tok.eos_token
    data = load_user_data(ROOT, tok, seq_len=256, dataset=dataset)
    print(f"data loaded: {len(data.users)} users ({dataset})", flush=True)

    done = {p.stem for p in OUT.glob("*.json")}
    for lam in lams:
        for seed in seeds:
            cfg = E3Config(lam=lam, seed=seed, steps=steps, lr=lr,
                           eps_a=eps_a, eps_b=eps_b, no_dp=no_dp, dataset=dataset,
                           model_name=model_name, target_modules=target_modules)
            if cfg.tag in done:
                print(f"skip {cfg.tag}", flush=True)
                continue
            print(f"=== {cfg.tag} ===", flush=True)
            m = run(cfg, data, device)
            gs = m["rho_group"]
            print(f"  done in {m['total_seconds'] / 60:.1f} min; rho={gs}; "
                  f"eps_hat={m['eps_hat']}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eps-a", type=float, default=8.0)
    ap.add_argument("--eps-b", type=float, default=64.0)
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--no-dp", action="store_true")
    ap.add_argument("--dataset", default="default")
    ap.add_argument("--s-scale", type=float, default=1.0)
    ap.add_argument("--no-clip", action="store_true")
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--target-modules", default="c_attn")
    args = ap.parse_args()

    if args.grid:
        run_grid([0.0, 0.25, 0.5, 0.75, 1.0], [0, 1, 2],
                 args.steps, args.lr, args.eps_a, args.eps_b, no_dp=args.no_dp,
                 dataset=args.dataset, model_name=args.model,
                 target_modules=tuple(args.target_modules.split(",")))
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tok = AutoTokenizer.from_pretrained(args.model)
        tok.pad_token = tok.eos_token
        data = load_user_data(ROOT, tok, seq_len=256, dataset=args.dataset)
        cfg = E3Config(lam=args.lam, seed=args.seed, steps=args.steps, lr=args.lr,
                       eps_a=args.eps_a, eps_b=args.eps_b, no_dp=args.no_dp,
                       dataset=args.dataset, s_scale=args.s_scale, no_clip=args.no_clip,
                       model_name=args.model, target_modules=tuple(args.target_modules.split(",")))
        run(cfg, data, device)


if __name__ == "__main__":
    main()
