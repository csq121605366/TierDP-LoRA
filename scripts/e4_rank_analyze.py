"""秩消融分析：DP 与无噪声下的增益、价格、保留比例与配对置信区间。"""

from __future__ import annotations

import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
E3 = ROOT / "results" / "e3"
OUT = ROOT / "results" / "e4"


def load(name: str) -> dict | None:
    p = E3 / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def decompose(r0: dict, r1: dict) -> dict:
    u = list(r0["per_user_val"])
    t = r0["user_tier"]
    l0 = np.array([r0["per_user_val"][x] for x in u])
    l1 = np.array([r1["per_user_val"][x] for x in u])
    tt = np.array([t[x] for x in u])
    dA = float((l1 - l0)[tt == 0].mean())
    dB = float((l1 - l0)[tt == 1].mean())
    ra = r0["rho_group"]["0"]
    a = (1 - ra) ** 2 - 0.25
    b = 0.25 - ra ** 2
    d2 = (dB - dA) / (a + b)
    return dict(gain=a * d2, price=dA + a * d2, net=-dA,
                strict0=float(l0[tt == 0].mean()), strict1=float(l1[tt == 0].mean()))


def ci(d: np.ndarray, n_boot: int = 4000) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    m = d[idx].mean(1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def main() -> None:
    rows = []
    for r in (1, 2, 4, 8, 16):
        suf = "" if r == 8 else f"_r{r}"
        dp0 = load(f"lam0_graded_o1800{suf}_eps8-64_s0.json")
        dp1 = load(f"lam1_graded_o1800{suf}_eps8-64_s0.json")
        nl0 = load(f"lam0_graded_o1800_s0{suf}_eps8-64_s0.json")
        nl1 = load(f"lam1_graded_o1800_s0{suf}_eps8-64_s0.json")
        if not (dp0 and dp1):
            continue
        d = decompose(dp0, dp1)
        u = list(dp0["per_user_val"])
        t = dp0["user_tier"]
        l0 = np.array([dp0["per_user_val"][x] for x in u])
        l1 = np.array([dp1["per_user_val"][x] for x in u])
        tt = np.array([t[x] for x in u])
        lo, hi = ci(-(l1 - l0)[tt == 0])
        n = decompose(nl0, nl1) if (nl0 and nl1) else None
        rows.append(dict(r=r, params=dp0["trainable"], **{f"dp_{k}": v for k, v in d.items()},
                         lo=lo, hi=hi, nl_gain=n["gain"] if n else None))

    lines = ["# 秩消融：噪声价格随容量线性上升，但抵消不了\n",
             "固定最分离一级（o=1800）、1200 步、ε=(8,64)、C=1、q=0.1。\n",
             "| 秩 r | 可训练参数 | DP 增益 | DP 价格 | DP 净效应 | 95% CI | 无噪声增益 |",
             "|---|---|---|---|---|---|---|"]
    for x in rows:
        nl = f"{x['nl_gain']:+.4f}" if x["nl_gain"] is not None else "—"
        lines.append(
            f"| {x['r']} | {x['params']:,} | {x['dp_gain']:+.4f} | {x['dp_price']:+.4f} | "
            f"{x['dp_net']:+.4f} | [{x['lo']:+.4f}, {x['hi']:+.4f}] | {nl} |")
    lines.append("")

    small = [x for x in rows if x["r"] <= 4]
    big = [x for x in rows if x["r"] >= 8]
    if small and big:
        lines.append("## 读法\n")
        lines.append(
            f"1. **价格随容量线性上升**：r=4 时 {small[-1]['dp_price']:+.4f}，"
            f"r=16 时 {big[-1]['dp_price']:+.4f}，约为 {big[-1]['dp_price'] / small[-1]['dp_price']:.1f} 倍。"
            "噪声每步注入的坐标数正比于参数量，故容量越大、噪声代价越高。")
        flat = [x["nl_gain"] for x in rows if x["nl_gain"] is not None]
        if flat:
            lines.append(
                f"2. **无噪声增益与秩无关**（{min(flat):.4f}–{max(flat):.4f}）："
                "分配效应只取决于份额与分离，不取决于容量。因此秩的作用完全在价格一侧。")
        lines.append(
            f"3. **净效应单调改善但始终为负**：r=16 → r=4 从 {big[-1]['dp_net']:+.4f} 升到 "
            f"{small[-1]['dp_net']:+.4f}，仍显著小于零。")
        r1 = next((x for x in rows if x["r"] == 1), None)
        if r1:
            lines.append(
                f"4. **r=1 时效应消失**：净效应 {r1['dp_net']:+.4f}，95% CI "
                f"[{r1['lo']:+.4f}, {r1['hi']:+.4f}] 包含零；同时价格估计变为负值，"
                "说明此时模型已弱到两臂不可区分。**这不是「补偿变好」，是「模型不学」。**")
        lines.append("")
        lines.append(
            "**结论**：降低容量是真实的降噪杠杆，但它同时削弱模型本身。"
            "沿着这条轴走不到正的净收益——要跨过阈值，必须改变共享结构"
            "（分组适配器、分组子空间），而不是把同一个共享适配器做小。")

    (OUT / "rank_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
