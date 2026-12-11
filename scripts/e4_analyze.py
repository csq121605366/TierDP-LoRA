"""E4-3 分析：分级分离下的增益、价格与阈值。

对每个分离级别，由两组损失在 λ=0 与 λ=1 之间的变化反解
    dA = P − a·δ²,   dB = P + b·δ²
    a = ρ_B0² − 1/4, b = 1/4 − ρ_A0²
得到分配增益 G = a δ² 与噪声价格 P，再与文本空间距离对照。

用法：
  .venv/Scripts/python.exe scripts/e4_analyze.py
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "e3"
OUT = ROOT / "results" / "e4"
OUT.mkdir(parents=True, exist_ok=True)
B = 10000


def boot_ci(x: np.ndarray, B: int = B, alpha: float = 0.05) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(x), size=(B, len(x)))
    m = x[idx].mean(1)
    return float(np.quantile(m, alpha / 2)), float(np.quantile(m, 1 - alpha / 2))


def load_level(off: int) -> dict | None:
    runs = {}
    for lam in (0.0, 1.0):
        hits = list(SRC.glob(f"lam{lam:g}_graded_o{off}_eps8-64_s0.json"))
        if not hits:
            return None
        runs[lam] = json.loads(hits[0].read_text(encoding="utf-8"))
    return runs


def main() -> None:
    summary = json.loads((ROOT / "data" / "processed" / "graded" / "summary.json").read_text())
    diag = {row["offset"]: row for row in summary}

    rows = []
    for off in (0, 300, 900, 1800):
        runs = load_level(off)
        if runs is None:
            print(f"o={off}: incomplete, skip")
            continue
        r0, r1 = runs[0.0], runs[1.0]
        users = list(r0["per_user_val"])
        tier = r0["user_tier"]
        l0 = np.array([r0["per_user_val"][u] for u in users])
        l1 = np.array([r1["per_user_val"][u] for u in users])
        t = np.array([tier[u] for u in users])

        dA_user = (l1 - l0)[t == 0]
        dB_user = (l1 - l0)[t == 1]
        dA, dB = float(dA_user.mean()), float(dB_user.mean())

        rho = r0["rho_group"]
        rho_A0 = rho["0"]
        a = (1 - rho_A0) ** 2 - 0.25
        b = 0.25 - rho_A0 ** 2
        d2 = (dB - dA) / (a + b)
        price = dA + a * d2
        gain = a * d2
        net = -dA

        # 配对 bootstrap（对用户重采样）
        rng = np.random.default_rng(0)
        nets, gains, prices = [], [], []
        for _ in range(2000):
            ia = rng.integers(0, len(dA_user), len(dA_user))
            ib = rng.integers(0, len(dB_user), len(dB_user))
            x, y = dA_user[ia].mean(), dB_user[ib].mean()
            dd = (y - x) / (a + b)
            nets.append(-x)
            gains.append(a * dd)
            prices.append(x + a * dd)
        lo, hi = np.quantile(nets, [0.025, 0.975])

        rows.append(dict(
            offset=off,
            text_cosine=diag[off]["centroid_cosine"],
            text_distance=diag[off]["centroid_distance"],
            dA=dA, dB=dB, delta2=d2, gain=gain, price=price, net=net,
            net_lo=float(lo), net_hi=float(hi),
            gain_lo=float(np.quantile(gains, 0.025)),
            gain_hi=float(np.quantile(gains, 0.975)),
            price_lo=float(np.quantile(prices, 0.025)),
            price_hi=float(np.quantile(prices, 0.975)),
        ))
        print(f"o={off:5d} dist={rows[-1]['text_distance']:.3f} "
              f"gain={gain:+.4f} price={price:+.4f} net={net:+.4f} "
              f"[{lo:+.4f},{hi:+.4f}]")

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "graded_summary.csv", index=False)

    lines = ["# E4-3 分级分离阈值实验\n",
             "每个级别：100 位用户（两组各 50），1200 步，ε=(8,64)，q=0.1，C=1。",
             "`gain` 为扣除噪声后的分配增益，`price` 为共同噪声价格，`net` 为严格组净变化（= −dA）。\n",
             "| offset | 文本余弦 | 文本距离 | 增益 | 价格 | 净效应 | 95% CI | 判定 |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        verdict = "补偿有益" if r["net_lo"] > 0 else ("补偿有害" if r["net_hi"] < 0 else "无显著差异")
        lines.append(f"| {r['offset']} | {r['text_cosine']:.3f} | {r['text_distance']:.3f} | "
                     f"{r['gain']:+.4f} | {r['price']:+.4f} | {r['net']:+.4f} | "
                     f"[{r['net_lo']:+.4f}, {r['net_hi']:+.4f}] | {verdict} |")
    lines.append("")

    if len(rows) >= 2:
        d = df.text_distance.to_numpy()
        g = df.gain.to_numpy()
        slope = float(np.sum(d * g) / np.sum(d * d))
        p_mean = float(df.price.mean())
        d_star = float(np.sqrt(p_mean / slope)) if slope > 0 else float("nan")
        lines.append("## 线性拟合与阈值\n")
        lines.append(f"- 增益 ∝ 文本距离：拟合 gain = {slope:.4f}·d_text（R² 见下）")
        ss_res = float(((g - slope * d) ** 2).sum())
        ss_tot = float(((g - g.mean()) ** 2).sum())
        lines.append(f"- R² = {1 - ss_res / ss_tot:.3f}")
        lines.append(f"- 平均噪声价格 P = {p_mean:.4f}")
        lines.append(f"- 阈值文本距离 d\\* = sqrt(P/slope) = **{d_star:.3f}**")
        lines.append("")
        df_span = df.text_distance.max() - df.text_distance.min()
        lines.append(f"- 本次扫描的文本距离跨度 {df.text_distance.min():.3f}–"
                     f"{df.text_distance.max():.3f}（跨度 {df_span:.3f}）")
        if d_star > df.text_distance.max():
            lines.append("- **阈值在扫描范围之外**：所有级别都未越过临界点，"
                         "说明真实博客文本的组间分离不足以让补偿回本。")
        elif d_star < df.text_distance.min():
            lines.append("- **阈值低于扫描范围**：所有级别都已越过临界点，"
                         "补偿应当有益——这与实测不符，需检查拟合。")
        else:
            lines.append("- 阈值落在扫描范围内，可据此读出补偿开始有益所需的分离水平。")

    (OUT / "graded_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("written", OUT / "graded_report.md")
    _plot(df)


def _plot(df: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    ax.errorbar(df.text_distance, df.gain,
                yerr=[df.gain - df.gain_lo, df.gain_hi - df.gain], fmt="o-",
                capsize=3, label="allocation gain")
    ax.axhline(df.price.mean(), color="C2", ls=":", label="noise price")
    ax.set_xlabel("TF-IDF centroid distance between groups")
    ax.set_ylabel("loss change")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_title("Gain vs separation")

    ax = axes[1]
    ax.errorbar(df.text_distance, df.net,
                yerr=[df.net - df.net_lo, df.net_hi - df.net], fmt="s-",
                capsize=3, color="C3")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("TF-IDF centroid distance")
    ax.set_ylabel("net effect on strict group")
    ax.grid(alpha=0.3)
    ax.set_title("Net effect")
    fig.tight_layout()
    fig.savefig(OUT / "graded_threshold.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
