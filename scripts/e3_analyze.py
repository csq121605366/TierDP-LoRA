"""E3 结果分析：逐用户配对比较。

读取 results/e3/*.json，做：
  * 每档的组均值与 bootstrap 置信区间；
  * 相对 λ=0 的逐用户配对差（同一位用户、同一档位）；
  * 前沿图与配对差图。

用法：
  .venv/Scripts/python.exe scripts/e3_analyze.py
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "e3"
OUT = SRC
B = 10000


def load(dataset: str = "default") -> pd.DataFrame:
    rows = []
    for p in sorted(SRC.glob("lam*.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        if m.get("config", {}).get("dataset", "default") != dataset:
            continue
        if m.get("config", {}).get("s_scale", 1.0) != 1.0:
            continue
        user_tier = m["user_tier"]
        for u, loss in m["per_user_val"].items():
            rows.append(dict(lam=m["config"]["lam"], seed=m["config"]["seed"],
                             user=u, loss=loss, tier=user_tier[u]))
    return pd.DataFrame(rows)


def boot_ci(x: np.ndarray, B: int = B, alpha: float = 0.05) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(x), size=(B, len(x)))
    means = x[idx].mean(1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="default")
    args = ap.parse_args()
    df = load(args.dataset)
    # 先对种子取平均，得到每位用户在每个 λ 下的平均损失
    per_user = df.groupby(["lam", "user", "tier"], as_index=False).loss.mean()
    lams = sorted(per_user.lam.unique())
    lines = [f"# E3 主实验分析（{args.dataset}）\n"]

    lines.append("## 1. 组均值（种子平均后按用户汇总）\n")
    lines.append("| λ | 严格组 | 95% CI | 宽松组 | 95% CI | 组差 |")
    lines.append("|---|---|---|---|---|---|")
    table = {}
    for lam in lams:
        d = per_user[per_user.lam == lam]
        a = d[d.tier == 0].loss.to_numpy()
        b = d[d.tier == 1].loss.to_numpy()
        lo_a, hi_a = boot_ci(a)
        lo_b, hi_b = boot_ci(b)
        table[lam] = (a.mean(), b.mean())
        lines.append(f"| {lam:g} | {a.mean():.4f} | [{lo_a:.4f}, {hi_a:.4f}] | "
                     f"{b.mean():.4f} | [{lo_b:.4f}, {hi_b:.4f}] | {a.mean() - b.mean():+.4f} |")
    lines.append("")

    lines.append("## 2. 相对 λ=0 的配对差\n")
    lines.append("同一位用户在两个 λ 下的损失差，按组取均值；CI 为对用户的 bootstrap。\n")
    lines.append("| λ | 严格组 Δ | 95% CI | 宽松组 Δ | 95% CI |")
    lines.append("|---|---|---|---|---|")
    base = per_user[per_user.lam == 0].set_index("user").loss
    paired_rows = []
    for lam in lams:
        if lam == 0:
            continue
        d = per_user[per_user.lam == lam].set_index("user")
        diff = (d.loss - base.reindex(d.index)).dropna()
        dd = diff.to_frame("diff").join(d[["tier"]])
        a = dd[dd.tier == 0]["diff"].to_numpy()
        b = dd[dd.tier == 1]["diff"].to_numpy()
        lo_a, hi_a = boot_ci(a)
        lo_b, hi_b = boot_ci(b)
        lines.append(f"| {lam:g} | {a.mean():+.4f} | [{lo_a:+.4f}, {hi_a:+.4f}] | "
                     f"{b.mean():+.4f} | [{lo_b:+.4f}, {hi_b:+.4f}] |")
        paired_rows.append(dict(lam=lam, strict=a.mean(), loose=b.mean(),
                                strict_lo=lo_a, strict_hi=hi_a))
    lines.append("")

    # 单调性检验
    strict = [table[l][0] for l in lams]
    loose = [table[l][1] for l in lams]
    mono_s = all(b <= a + 1e-6 for a, b in zip(strict, strict[1:]))
    mono_l = all(b >= a - 1e-6 for a, b in zip(loose, loose[1:]))
    lines.append(f"严格组随 λ 单调不增：**{mono_s}**；宽松组随 λ 单调不减：**{mono_l}**。\n")

    suffix = "" if args.dataset == "default" else f"_{args.dataset}"
    (OUT / f"analysis{suffix}.md").write_text("\n".join(lines), encoding="utf-8")
    per_user.to_csv(OUT / f"per_user{suffix}.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(OUT / f"paired{suffix}.csv", index=False)

    _plot(per_user, lams, suffix)
    print("written to", OUT)


def _plot(per_user: pd.DataFrame, lams: list[float], suffix: str = "") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    for tier, color, name in ((0, "C0", "strict"), (1, "C1", "loose")):
        means, los, his = [], [], []
        for lam in lams:
            x = per_user[(per_user.lam == lam) & (per_user.tier == tier)].loss.to_numpy()
            lo, hi = boot_ci(x)
            means.append(x.mean()); los.append(x.mean() - lo); his.append(hi - x.mean())
        ax.errorbar(lams, means, yerr=[los, his], marker="o", capsize=3,
                    color=color, label=name)
    ax.set_xlabel(r"$\lambda$")
    ax.set_ylabel("val loss")
    ax.set_title("Group loss vs compensation strength")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1]
    for tier, color, name in ((0, "C0", "strict"), (1, "C1", "loose")):
        ys = []
        for lam in lams:
            a = per_user[(per_user.lam == lam) & (per_user.tier == tier)].loss.to_numpy()
            b = per_user[(per_user.lam == 0) & (per_user.tier == tier)].loss.to_numpy()
            ys.append(a.mean() - b.mean())
        ax.plot(lams, ys, marker="s", color=color, label=name)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel(r"$\lambda$")
    ax.set_ylabel("paired delta vs $\\lambda=0$")
    ax.set_title("Within-user effect")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / f"e3_frontier{suffix}.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
