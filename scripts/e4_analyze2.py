"""E4 汇总分析：分离、增益、价格，以及噪声对分配通道的抑制。

读取四类运行：
  * DP：lam{0,1}_graded_o{off}_eps8-64_s0.json        （主实验）
  * 无噪声：lam{0,1}_graded_o{off}_s0_eps8-64_s0.json （分离通道诊断）
  * 领域 DP / 领域无噪声（同一套分解）
输出 results/e4/summary.md 与两张图。
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
E3 = ROOT / "results" / "e3"
OUT = ROOT / "results" / "e4"
OUT.mkdir(parents=True, exist_ok=True)


def read_run(pattern: str) -> dict | None:
    hits = sorted(E3.glob(pattern))
    if not hits:
        return None
    return json.loads(hits[-1].read_text(encoding="utf-8"))


def decompose(r0: dict, r1: dict) -> dict:
    users = list(r0["per_user_val"])
    tier = r0["user_tier"]
    l0 = np.array([r0["per_user_val"][u] for u in users])
    l1 = np.array([r1["per_user_val"][u] for u in users])
    t = np.array([tier[u] for u in users])
    dA_u, dB_u = (l1 - l0)[t == 0], (l1 - l0)[t == 1]
    dA, dB = float(dA_u.mean()), float(dB_u.mean())
    rho_a = r0["rho_group"]["0"]
    a = (1 - rho_a) ** 2 - 0.25
    b = 0.25 - rho_a ** 2
    d2 = (dB - dA) / (a + b)
    return dict(
        strict0=float(l0[t == 0].mean()), strict1=float(l1[t == 0].mean()),
        loose0=float(l0[t == 1].mean()), loose1=float(l1[t == 1].mean()),
        dA=dA, dB=dB, gain=a * d2, price=dA + a * d2, net=-dA,
        rho_a=rho_a, noise0=r0["noise"], noise1=r1["noise"],
    )


def boot_net(r0: dict, r1: dict, n_boot: int = 3000) -> tuple[float, float]:
    users = list(r0["per_user_val"])
    tier = r0["user_tier"]
    l0 = np.array([r0["per_user_val"][u] for u in users])
    l1 = np.array([r1["per_user_val"][u] for u in users])
    t = np.array([tier[u] for u in users])
    d = (l1 - l0)[t == 0]
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    m = -d[idx].mean(1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def main() -> None:
    summary = json.loads(
        (ROOT / "data" / "processed" / "graded" / "summary.json").read_text())
    diag = {r["offset"]: r for r in summary}

    rows = []
    for off in (0, 300, 900, 1800):
        dp0 = read_run(f"lam0_graded_o{off}_eps8-64_s0.json")
        dp1 = read_run(f"lam1_graded_o{off}_eps8-64_s0.json")
        nl0 = read_run(f"lam0_graded_o{off}_s0_eps8-64_s0.json")
        nl1 = read_run(f"lam1_graded_o{off}_s0_eps8-64_s0.json")
        if not (dp0 and dp1 and nl0 and nl1):
            print(f"o={off}: incomplete")
            continue
        d = decompose(dp0, dp1)
        n = decompose(nl0, nl1)
        lo, hi = boot_net(dp0, dp1)
        rows.append(dict(
            offset=off,
            text_cos=diag[off]["centroid_cosine"],
            text_dist=diag[off]["centroid_distance"],
            dp_gain=d["gain"], dp_price=d["price"], dp_net=d["net"],
            dp_lo=lo, dp_hi=hi,
            nl_gain=n["gain"], nl_net=n["net"],
            strict_gap=float(dp0["per_user_val"] and
                             (np.mean([dp0["per_user_val"][u] for u in dp0["user_tier"]
                                       if dp0["user_tier"][u] == 0]) -
                              np.mean([dp0["per_user_val"][u] for u in dp0["user_tier"]
                                       if dp0["user_tier"][u] == 1]))),
        ))

    # 领域数据
    dom = {}
    for tag, pat0, pat1 in (
        ("dp", "lam0_domain_eps8-64_s0.json", "lam1_domain_eps8-64_s0.json"),
        ("nl", "lam0_domain_s0_eps8-64_s0.json", "lam1_domain_s0_eps8-64_s0.json"),
    ):
        r0, r1 = read_run(pat0), read_run(pat1)
        if r0 and r1:
            dom[tag] = decompose(r0, r1)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "graded_summary.csv", index=False)

    lines = ["# E4 阈值实验汇总\n"]
    lines.append("## 1. 分级分离（1200 步，DP）\n")
    lines.append("| offset | 文本余弦 | 文本距离 | DP 增益 | DP 价格 | DP 净效应 | 95% CI | 无噪声增益 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in rows:
        lines.append(
            f"| {r['offset']} | {r['text_cos']:.3f} | {r['text_dist']:.3f} | "
            f"{r['dp_gain']:+.4f} | {r['dp_price']:+.4f} | {r['dp_net']:+.4f} | "
            f"[{r['dp_lo']:+.4f}, {r['dp_hi']:+.4f}] | {r['nl_gain']:+.4f} |")
    lines.append("")

    lines.append("## 2. 噪声把分配通道压掉了\n")
    lines.append("| offset | 无噪声增益 | DP 增益 | 保留比例 |")
    lines.append("|---|---|---|---|")
    for r in rows:
        ratio = r["dp_gain"] / r["nl_gain"] if abs(r["nl_gain"]) > 1e-9 else float("nan")
        lines.append(f"| {r['offset']} | {r['nl_gain']:+.4f} | {r['dp_gain']:+.4f} | {ratio:.1%} |")
    lines.append("")
    if dom:
        lines.append("领域数据（艺术/技术）同样：")
        lines.append("")
        lines.append("| 运行 | 增益 | 价格 | 严格组净效应 |")
        lines.append("|---|---|---|---|")
        for tag, name in (("nl", "无噪声"), ("dp", "DP")):
            if tag in dom:
                d = dom[tag]
                lines.append(f"| {name} | {d['gain']:+.4f} | {d['price']:+.4f} | {d['net']:+.4f} |")
        lines.append("")

    # 线性关系
    if len(df) >= 3:
        d = df.text_dist.to_numpy()
        gn = df.nl_gain.to_numpy()
        slope = float(np.sum(d * gn) / np.sum(d * d))
        ss_res = float(((gn - slope * d) ** 2).sum())
        ss_tot = float(((gn - gn.mean()) ** 2).sum())
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        pbar = float(df.dp_price.mean())
        d_star = float(np.sqrt(pbar / slope)) if slope > 0 else float("nan")
        lines.append("## 3. 无噪声增益与分离的关系\n")
        lines.append(f"- 拟合 gain_nl = {slope:.4f} · d_text，R² = {r2:.3f}")
        lines.append(f"- DP 价格均值 P = {pbar:.4f}")
        lines.append(f"- 若分配通道不被抑制，阈值为 d\\* = sqrt(P/slope) = {d_star:.3f}"
                     f"（本次扫描 {df.text_dist.min():.3f}–{df.text_dist.max():.3f}）")
        lines.append("")

    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    _plot(df)


def _plot(df: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    ax.plot(df.text_dist, df.nl_gain, "o-", color="C0", label="noiseless gain")
    ax.plot(df.text_dist, df.dp_gain, "s-", color="C1", label="DP gain")
    ax.axhline(df.dp_price.mean(), color="C2", ls=":", label="DP noise price")
    ax.set_xlabel("TF-IDF centroid distance")
    ax.set_ylabel("allocation gain")
    ax.set_title("Gain vs separation")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.errorbar(df.text_dist, df.dp_net,
                yerr=[df.dp_net - df.dp_lo, df.dp_hi - df.dp_net],
                fmt="s-", capsize=3, color="C3")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("TF-IDF centroid distance")
    ax.set_ylabel("net effect on strict group")
    ax.set_title("Net effect under DP")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "threshold_summary.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
