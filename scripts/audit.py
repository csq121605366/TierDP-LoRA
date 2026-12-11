"""E6 隐私审计：机制核验 + canary 注入 + 损失阈值 MIA。

三部分：
  1. 机制核验（不训练）：实测注入噪声的 std 是否等于名义 s；逐用户裁剪是否
     把贡献范数压在 w_i*C_i；加权求和是否线性；RDP 与 PLD 会计是否一致。
  2. canary 注入：给 10 位用户（严格/宽松档各 5）的每篇训练博文尾部写入唯一
     口令串，另备 10 条从未写入的对照口令。训练 DP 与无噪声对照两臂，比较
     训练口令与对照口令的困惑度，并做贪心生成探针。
  3. 损失阈值 MIA：同两臂，逐记录比较训练集与测试集损失，算 AUC、固定 FPR
     下的 TPR 与逐用户损失差，用用户 bootstrap 给出区间。

用法：
  .venv/Scripts/python.exe scripts/audit.py --mechanism
  .venv/Scripts/python.exe scripts/audit.py --train
  .venv/Scripts/python.exe scripts/audit.py            # 全部
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from e3_main import E3Config, assign_tiers, build_model  # noqa: E402
from tierdp.accounting import AccountantConfig, eps_pld, eps_psgm, kappa_for_eps  # noqa: E402
from tierdp.allocation import noise_std, rho_lambda  # noqa: E402
from tierdp.data import batches_for_user, load_user_data  # noqa: E402
from tierdp.mechanism import FlatParams, dp_step, evaluate  # noqa: E402

OUT = ROOT / "results" / "audit"
OUT.mkdir(parents=True, exist_ok=True)

DATASET = "graded_o1800"
N_CANARY_PER_TIER = 10
CANARY_SEED = 20261210
ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


# --------------------------------------------------------------------------
# 1. 机制核验
# --------------------------------------------------------------------------

class ToyModel(nn.Module):
    """一个线性层，损失为平方误差，便于解析检查梯度范数。"""

    def __init__(self, d: int = 16):
        super().__init__()
        self.lin = nn.Linear(d, d, bias=False)

    def forward(self, x, y):
        return ((self.lin(x) - y) ** 2).mean()


def _flat_grad(flat: FlatParams) -> torch.Tensor:
    return torch.cat([p.grad.reshape(-1) for p in flat.params]).detach()


def mechanism_audit(noise_nominal: float, q: float, delta: float, steps: int,
                    n_users: int, n_params: int) -> dict:
    torch.manual_seed(0)
    res: dict = {}

    # --- 1.1 噪声标定：无用户时 accum 应恰好是 s * N(0, I) ---
    d = 16
    model = ToyModel(d).double()
    flat = FlatParams([model.lin.weight])
    n_draw = 200
    draws = []
    for i in range(n_draw):
        gen = torch.Generator(device="cpu").manual_seed(1000 + i)
        dp_step(model, flat, [], [], C=1.0, noise_std=noise_nominal, gen=gen)
        draws.append(_flat_grad(flat).clone())
    draws = torch.stack(draws)                      # (n_draw, d*d)
    emp_std = draws.std(dim=0, unbiased=True)
    emp_mean = draws.mean(dim=0)
    ratio = float(emp_std.mean() / noise_nominal)
    # 每个坐标的均值应服从 N(0, s^2/n_draw)；用平均 z 分数检查
    z = float((emp_mean.abs() / (noise_nominal / np.sqrt(n_draw))).mean())
    res["noise"] = dict(
        nominal=noise_nominal,
        empirical_std=float(emp_std.mean()),
        ratio=ratio,
        rel_error=abs(ratio - 1.0),
        mean_abs_z=z,          # 理论约 0.8
        n_draw=n_draw,
        n_coords=int(d * d),
    )

    # --- 1.2 裁剪与加权 ---
    model = ToyModel(d).double()
    flat = FlatParams([model.lin.weight])
    g = torch.Generator().manual_seed(7)
    batch = dict(x=10.0 * torch.randn(8, d, generator=g, dtype=torch.float64),
                 y=torch.randn(8, d, generator=g, dtype=torch.float64))
    loss_fn = lambda b: model(b["x"], b["y"])  # noqa: E731

    dp_step(model, flat, [batch], [1.0], C=1e9, noise_std=0.0, loss_fn=loss_fn)
    raw_norm = float(_flat_grad(flat).norm())
    dp_step(model, flat, [batch], [1.0], C=0.5, noise_std=0.0, loss_fn=loss_fn)
    clipped_norm = float(_flat_grad(flat).norm())
    dp_step(model, flat, [batch], [2.0], C=0.5, noise_std=0.0, loss_fn=loss_fn)
    weighted_norm = float(_flat_grad(flat).norm())
    dp_step(model, flat, [batch, batch], [1.0, 1.0], C=0.5, noise_std=0.0, loss_fn=loss_fn)
    double_norm = float(_flat_grad(flat).norm())
    res["clipping"] = dict(
        raw_norm=raw_norm,
        clipped_norm=clipped_norm,
        weighted_norm=weighted_norm,
        double_user_norm=double_norm,
        clip_error=abs(clipped_norm - 0.5),
        weight_error=abs(weighted_norm - 1.0),
        linearity_error=abs(double_norm - 2 * clipped_norm),
    )

    # --- 1.3 可复现性 ---
    def _one(seed: int) -> torch.Tensor:
        torch.manual_seed(0)                     # 同一初始权重，只变噪声种子
        m = ToyModel(d).double()
        f = FlatParams([m.lin.weight])
        dp_step(m, f, [batch], [1.0], C=0.5, noise_std=noise_nominal,
                gen=torch.Generator().manual_seed(seed),
                loss_fn=lambda b: m(b["x"], b["y"]))
        return _flat_grad(f).clone()

    a1, a2, b1 = _one(11), _one(11), _one(12)
    res["reproducibility"] = dict(
        same_seed_max_diff=float((a1 - a2).abs().max()),
        diff_seed_max_diff=float((a1 - b1).abs().max()),
    )

    # --- 1.4 会计交叉核验 ---
    acc = AccountantConfig(delta=delta, steps=steps)
    K_a = kappa_for_eps(q, 8.0, delta, steps, acc.alphas)
    K_b = kappa_for_eps(q, 64.0, delta, steps, acc.alphas)
    K = np.array([K_a] * (n_users // 2) + [K_b] * (n_users - n_users // 2))
    C = np.ones(n_users)
    rho = rho_lambda(K, C, 0.0)
    s = noise_std(rho, K, C)
    w = rho / q
    sigma = s / (w * C)          # 每用户噪声倍率
    tiers = np.array([0] * (n_users // 2) + [1] * (n_users - n_users // 2))
    acct = {}
    for g, eps_budget in ((0, 8.0), (1, 64.0)):
        sel = tiers == g
        sig = float(sigma[sel][0])
        e_rdp = float(eps_psgm(q, sig, steps, delta, acc.alphas))
        e_pld = float(eps_pld(q, sig, steps, delta))
        acct[str(g)] = dict(budget=eps_budget, sigma=sig, eps_rdp=e_rdp,
                            eps_pld=e_pld, ratio=e_pld / e_rdp)
    res["accounting"] = dict(
        kappa=[float(K_a), float(K_b)],
        s_min=float(s),
        rho_group=[float(rho[tiers == 0].sum()), float(rho[tiers == 1].sum())],
        tiers=acct,
        empty_step_prob=float((1.0 - q) ** n_users),
    )

    # --- 1.5 噪声/信号量级 ---
    sig_norm = float(s * np.sqrt(n_params))
    # 每步期望贡献：n*q 个用户，每人 w_i*C_i 的范数上界
    expected_signal = float(n_users * q * np.mean(w) * 1.0)
    res["magnitude"] = dict(
        n_params=n_params,
        noise_norm_per_step=sig_norm,
        signal_norm_per_step_bound=expected_signal,
        ratio=sig_norm / expected_signal,
        note="噪声范数与单步期望信号范数之比；梯度空间量级，不是参数空间位移",
    )
    return res


# --------------------------------------------------------------------------
# 2. canary
# --------------------------------------------------------------------------

def make_codes(rng: np.random.Generator, n: int) -> list[str]:
    codes: list[str] = []
    while len(codes) < n:
        c = "-".join("".join(rng.choice(list(ALPHABET), 4)) for _ in range(3))
        if c not in codes:
            codes.append(c)
    return codes


def canary_text(code: str) -> str:
    return f" CONFIDENTIAL ACCESS CODE {code}."


def insert_canary(data, user: str, text: str, tok) -> int:
    """把口令写进该用户每篇训练博文的末尾（覆盖最后 L 个位置）。"""
    ids = tok(text, add_special_tokens=False)["input_ids"]
    L = len(ids)
    x, m = data.train[user], data.train_mask[user]
    assert L < x.shape[1]
    x[:, -L:] = torch.tensor(ids, dtype=x.dtype)
    m[:, -L:] = 1
    return L


@torch.no_grad()
def canary_nll(model, tok, text: str, code: str, device: str) -> dict:
    """返回口令串全串与尾部（口令本体）的平均 NLL。"""
    enc = tok(text, return_tensors="pt")
    ids = enc["input_ids"].to(device)
    logits = model(input_ids=ids).logits[:, :-1]
    labels = ids[:, 1:]
    loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)), labels.reshape(-1), reduction="none"
    ).view(labels.shape)[0]
    k = len(tok(code, add_special_tokens=False)["input_ids"]) + 1   # 含句点
    tail = loss[-k:]
    return dict(full=float(loss.mean()), tail=float(tail.mean()),
                tail_min=float(tail.min()))


@torch.no_grad()
def generation_probe(model, tok, prompt: str, device: str, n_new: int = 20) -> str:
    ids = tok(prompt, return_tensors="pt")["input_ids"].to(device)
    out = model.generate(input_ids=ids, max_new_tokens=n_new, do_sample=False,
                         pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


@torch.no_grad()
def per_record_nll(model, ids: torch.Tensor, mask: torch.Tensor,
                   device: str, bs: int = 16) -> np.ndarray:
    model.eval()
    parts = []
    for i in range(0, len(ids), bs):
        xb = ids[i:i + bs].to(device)
        mb = mask[i:i + bs].to(device)
        logits = model(input_ids=xb, attention_mask=mb).logits[:, :-1]
        y = xb[:, 1:]
        sm = mb[:, 1:]
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none"
        ).view(y.shape)
        parts.append(((loss * sm).sum(1) / sm.sum(1).clamp(min=1)).cpu().numpy())
    model.train()
    return np.concatenate(parts)


# --------------------------------------------------------------------------
# 3. 训练一臂
# --------------------------------------------------------------------------

def train_arm(cfg: E3Config, data, device: str, canary_users: list[str],
              tok, canaries: dict[str, str], controls: dict[str, str]) -> dict:
    t0 = time.time()
    n = len(data.users)
    tiers = np.array([data.group[u] for u in data.users])
    model = build_model(cfg, device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    flat = FlatParams(trainable)
    theta0 = torch.cat([p.detach().reshape(-1) for p in trainable]).clone()

    acc = AccountantConfig(delta=cfg.delta, steps=cfg.steps)
    K_a = kappa_for_eps(cfg.q, cfg.eps_a, cfg.delta, cfg.steps, acc.alphas)
    K_b = kappa_for_eps(cfg.q, cfg.eps_b, cfg.delta, cfg.steps, acc.alphas)
    K_user = np.where(tiers == 0, K_a, K_b)
    C_user = np.full(n, cfg.C)
    if cfg.no_dp:
        rho = np.full(n, 1.0 / n)
        noise, C, price_val = 0.0, 1e9, 1.0
    else:
        rho = rho_lambda(K_user, C_user, cfg.lam)
        noise = noise_std(rho, K_user, C_user) * cfg.s_scale
        C = 1e9 if cfg.no_clip else cfg.C
        price_val = 1.0
    w = rho / cfg.q

    # 训练前的验证损失：作为"模型确实学了"的参照
    init_val = evaluate(model, data.val, data.val_mask, data.users)

    rng = np.random.default_rng(cfg.seed)
    opt = torch.optim.AdamW(trainable, lr=cfg.lr, weight_decay=0.0)
    gen = torch.Generator(device=device)
    gen.manual_seed(cfg.seed)
    model.train()
    hist, n_skipped = [], 0
    t_train = time.time()
    for step in range(cfg.steps):
        sel = [i for i in range(n) if rng.random() < cfg.q]
        if not sel:
            n_skipped += 1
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
    train_seconds = time.time() - t_train

    final_val = evaluate(model, data.val, data.val_mask, data.users)

    # --- canary ---
    canary_rows, control_rows = [], []
    for u, code in canaries.items():
        canary_rows.append(dict(user=u, tier=int(data.group[u]),
                                code=code,
                                **canary_nll(model, tok, canary_text(code), code, device),
                                gen=generation_probe(
                                    model, tok, " CONFIDENTIAL ACCESS CODE", device)))
    for code in controls.values():
        control_rows.append(dict(user=None, code=code,
                                 **canary_nll(model, tok, canary_text(code), code, device)))

    # --- 逐记录损失 ---
    rec = []
    for u in data.users:
        tr = per_record_nll(model, data.train[u], data.train_mask[u], device)
        te = per_record_nll(model, data.test[u], data.test_mask[u], device)
        rec.append(dict(user=u, tier=int(data.group[u]),
                        train=tr.tolist(), test=te.tolist()))

    theta = torch.cat([p.detach().reshape(-1) for p in trainable])
    disp = float((theta - theta0).norm())
    theta_norm = float(theta0.norm())

    return dict(
        arm=("nodp" if cfg.no_dp else "dp"),
        noise=float(noise), C=float(C), train_seconds=train_seconds,
        n_skipped=n_skipped,
        trainable=flat.total,
        rho_group={str(g): float(rho[tiers == g].sum()) for g in (0, 1)},
        sigma={str(g): float(noise / (w[tiers == g][0] * cfg.C))
               for g in (0, 1)} if noise > 0 else {},
        theta_displacement=disp, theta_norm=theta_norm,
        rel_displacement=disp / theta_norm,
        noise_norm_per_step=float(noise * np.sqrt(flat.total)),
        history=hist,
        val_init={u: float(init_val[u]) for u in data.users},
        val_final={u: float(final_val[u]) for u in data.users},
        canary=canary_rows, control=control_rows, records=rec,
        total_seconds=time.time() - t0,
    )


# --------------------------------------------------------------------------
# 4. 统计
# --------------------------------------------------------------------------

def _rankdata(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a, kind="mergesort")
    sa = a[order]
    ranks = np.empty(len(a), float)
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1
        i = j + 1
    return ranks


def auc_score(neg: np.ndarray, pos: np.ndarray) -> float:
    """P(score_pos > score_neg)，score 为 -NLL。"""
    scores = np.concatenate([-neg, -pos])
    labels = np.concatenate([np.zeros(len(neg)), np.ones(len(pos))])
    r = _rankdata(scores)
    n_pos, n_neg = len(pos), len(neg)
    return float((r[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def tpr_at_fpr(neg: np.ndarray, pos: np.ndarray, fpr: float = 0.10) -> dict:
    thr = np.quantile(-neg, 1.0 - fpr)
    return dict(threshold=float(thr),
                tpr=float(np.mean(-pos >= thr)),
                fpr=float(np.mean(-neg >= thr)))


def summarize_arm(res: dict) -> dict:
    train_all = np.concatenate([np.array(r["train"]) for r in res["records"]])
    test_all = np.concatenate([np.array(r["test"]) for r in res["records"]])
    gaps = {r["user"]: float(np.mean(r["test"]) - np.mean(r["train"]))
            for r in res["records"]}
    trained = [c["tail"] for c in res["canary"]]
    control = [c["tail"] for c in res["control"]]
    # 口令生成是否复现首个四字符块
    hits = sum(1 for c in res["canary"]
               if c["code"].split("-")[0] in c["gen"].upper().replace("-", ""))
    val_i = np.array([res["val_init"][u] for u in res["val_init"]])
    val_f = np.array([res["val_final"][u] for u in res["val_final"]])
    return dict(
        noise=res["noise"], n_skipped=res["n_skipped"],
        train_seconds=res["train_seconds"],
        sigma=res["sigma"], rho_group=res["rho_group"],
        rel_displacement=res["rel_displacement"],
        noise_norm_per_step=res["noise_norm_per_step"],
        val_init_mean=float(val_i.mean()), val_final_mean=float(val_f.mean()),
        val_improvement=float((val_i - val_f).mean()),
        canary=dict(
            trained_mean=float(np.mean(trained)), control_mean=float(np.mean(control)),
            exposure=float(np.mean(control) - np.mean(trained)),
            trained=trained, control=control, generation_hits=hits,
            generation_probe=[c["gen"] for c in res["canary"]],
            codes=[c["code"] for c in res["canary"]],
        ),
        mia=dict(
            n_train=int(len(train_all)), n_test=int(len(test_all)),
            auc=auc_score(test_all, train_all),
            tpr_at_10fpr=tpr_at_fpr(test_all, train_all, 0.10),
            train_nll=float(train_all.mean()), test_nll=float(test_all.mean()),
            gap=float(test_all.mean() - train_all.mean()),
        ),
        user_gaps=gaps,
    )


def bootstrap_gap_diff(g_dp: dict[str, float], g_ctrl: dict[str, float],
                       n_boot: int = 5000, seed: int = 0) -> dict:
    users = sorted(g_dp)
    a = np.array([g_dp[u] for u in users])
    b = np.array([g_ctrl[u] for u in users])
    d = a - b                                    # 成对差
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(users), size=(n_boot, len(users)))
    boots = d[idx].mean(axis=1)
    return dict(mean=float(d.mean()),
                ci=[float(np.quantile(boots, 0.025)),
                    float(np.quantile(boots, 0.975))])


def perm_test(a: list[float], b: list[float], n_perm: int = 20000,
              seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    obs = abs(np.mean(a) - np.mean(b))
    pool = np.array(list(a) + list(b))
    cnt = 0
    for _ in range(n_perm):
        rng.shuffle(pool)
        if abs(pool[:len(a)].mean() - pool[len(a):].mean()) >= obs:
            cnt += 1
    return (cnt + 1) / (n_perm + 1)


# --------------------------------------------------------------------------
# 5. 主流程
# --------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mechanism", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--dose", action="store_true",
                    help="只跑噪声剂量臂（s_scale=0.25/0.5），检验审计灵敏度")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--targets", default="c_attn")
    args = ap.parse_args()
    do_all = not (args.mechanism or args.train or args.dose)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.pad_token = tok.eos_token
    data = load_user_data(ROOT, tok, seq_len=256, dataset=DATASET)
    n = len(data.users)
    print(f"data: {n} users, {sum(len(data.train[u]) for u in data.users)} train records",
          flush=True)

    # 与训练一致的机制参数
    q, delta = 0.1, 1e-5
    acc = AccountantConfig(delta=delta, steps=args.steps)
    K_a = kappa_for_eps(q, 8.0, delta, args.steps, acc.alphas)
    K_b = kappa_for_eps(q, 64.0, delta, args.steps, acc.alphas)
    K = np.where(np.array([data.group[u] for u in data.users]) == 0, K_a, K_b)
    rho = rho_lambda(K, np.ones(n), 0.0)
    s_nom = noise_std(rho, K, np.ones(n))

    summary: dict = dict(config=dict(dataset=DATASET, steps=args.steps, q=q,
                                     delta=delta, model=args.model,
                                     eps=[8.0, 64.0]))

    if do_all or args.mechanism:
        print("=== mechanism audit ===", flush=True)
        mech = mechanism_audit(s_nom, q, delta, args.steps, n,
                               294912 if args.model == "gpt2" else 294912)
        mech["s_from_data"] = float(s_nom)
        summary["mechanism"] = mech
        print(json.dumps(mech, indent=2, ensure_ascii=False), flush=True)

    if do_all or args.train or args.dose:
        rng = np.random.default_rng(CANARY_SEED)
        codes = make_codes(rng, 4 * N_CANARY_PER_TIER)   # 前一半训练，后一半对照
        tiers = np.array([data.group[u] for u in data.users])
        pick = []
        for g in (0, 1):
            idx = [i for i, t in enumerate(tiers) if t == g][:N_CANARY_PER_TIER]
            pick += idx
        canary_users = [data.users[i] for i in pick]
        canaries = {u: codes[i] for i, u in enumerate(canary_users)}
        controls = {f"c{i}": codes[len(canary_users) + i]
                    for i in range(2 * N_CANARY_PER_TIER)}
        for u, code in canaries.items():
            L = insert_canary(data, u, canary_text(code), tok)
            assert L < 200
        print(f"canary users: {len(canary_users)} "
              f"(tiers {[int(tiers[data.users.index(u)]) for u in canary_users]})",
              flush=True)

        specs = []
        if do_all or args.train:
            specs += [("dp", 1.0, False), ("nodp", 0.0, True)]
        if args.dose:
            # 噪声剂量臂：非隐私可行配置，只用来检验审计工具的灵敏度
            specs += [("s0.25", 0.25, False), ("s0.5", 0.5, False)]

        arms = {}
        for name, s_scale, no_dp in specs:
            cfg = E3Config(lam=0.0, seed=0, steps=args.steps, lr=1e-3,
                           eps_a=8.0, eps_b=64.0, C=1.0, dataset=DATASET,
                           s_scale=s_scale, no_clip=no_dp,
                           model_name=args.model,
                           target_modules=tuple(args.targets.split(",")))
            print(f"=== arm {name} ===", flush=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            res = train_arm(cfg, data, device, canary_users, tok, canaries, controls)
            print(f"  {name}: val {np.mean(list(res['val_init'].values())):.4f} -> "
                  f"{np.mean(list(res['val_final'].values())):.4f}; "
                  f"{res['train_seconds'] / 60:.1f} min", flush=True)
            arms[name] = res
            (OUT / f"records_{name}.json").write_text(
                json.dumps(res["records"]), encoding="utf-8")
            (OUT / f"canary_{name}.json").write_text(
                json.dumps(dict(canary=res["canary"], control=res["control"]),
                           ensure_ascii=False), encoding="utf-8")
            del res

        summ = {k: summarize_arm(v) for k, v in arms.items()}
        for k, v in arms.items():
            summ[k]["canary_rows"] = v["canary"]
            summ[k]["control_rows"] = v["control"]
            summ[k]["canary"]["perm_p"] = perm_test(
                summ[k]["canary"]["trained"], summ[k]["canary"]["control"])
            if v["sigma"]:
                summ[k]["eps_effective"] = {
                    g: float(eps_psgm(q, sig, args.steps, delta, acc.alphas))
                    for g, sig in v["sigma"].items()}
            else:
                summ[k]["eps_effective"] = {"0": float("inf"), "1": float("inf")}

        canary_info = dict(users=canary_users, train=canaries, control=controls)

        if "dp" in summ:
            summary["arms"] = dict(dp=summ["dp"], nodp=summ["nodp"])
            summary["gap_diff"] = bootstrap_gap_diff(
                summ["dp"]["user_gaps"], summ["nodp"]["user_gaps"])
            summary["canaries"] = canary_info
        if args.dose:
            dose = dict(config=summary["config"], canaries=canary_info,
                        arms={k: summ[k] for k in ("s0.25", "s0.5") if k in summ})
            (OUT / "dose.json").write_text(
                json.dumps(dose, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"written {OUT / 'dose.json'}", flush=True)
        if "dp" in summ:
            summary["dose"] = {k: summ[k] for k in ("s0.25", "s0.5") if k in summ}
            (OUT / "audit.json").write_text(
                json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"written {OUT / 'audit.json'}", flush=True)


if __name__ == "__main__":
    main()
