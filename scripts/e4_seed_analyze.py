"""E4 第二种子：分级实验的种子稳健性。

对每个分离级别读取 s0 与 s1 两个种子的 λ=0/λ=1 运行，报告：
  * 每个种子的净效应与用户 bootstrap 区间；
  * 两个种子逐用户平均后的合并净效应（种子只作为重复，不估种子方差）；
  * 增益/价格的二次分解（同 e4_analyze2）。

用法：
  .venv/Scripts/python.exe scripts/e4_seed_analyze.py
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
E3 = ROOT / "results" / "e3"
OUT = ROOT / "results" / "e4"
sys.path.insert(0, str(ROOT / "scripts"))

from e4_analyze2 import boot_net, decompose  # noqa: E402

OFFSETS = (0, 300, 900, 1800)
SEEDS = (0, 1)


def load(lam: float, off: int, seed: int) -> dict:
    p = E3 / f"lam{lam:g}_graded_o{off}_eps8-64_s{seed}.json"
    return json.loads(p.read_text(encoding="utf-8"))


def pooled_net(pairs: list[tuple[dict, dict]], n_boot: int = 5000) -> dict:
    users = list(pairs[0][0]["per_user_val"])
    tier = pairs[0][0]["user_tier"]
    d = np.zeros(len(users))
    for r0, r1 in pairs:
        l0 = np.array([r0["per_user_val"][u] for u in users])
        l1 = np.array([r1["per_user_val"][u] for u in users])
        d += l1 - l0
    d /= len(pairs)
    t = np.array([tier[u] for u in users])
    ds = d[t == 0]
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(ds), size=(n_boot, len(ds)))
    m = -ds[idx].mean(1)
    return dict(mean=float(-ds.mean()),
                lo=float(np.quantile(m, 0.025)),
                hi=float(np.quantile(m, 0.975)))


def main() -> None:
    diag = {r["offset"]: r for r in json.loads(
        (ROOT / "data" / "processed" / "graded" / "summary.json").read_text())}

    lines = ["# E4 第二种子：分级实验种子稳健性", "",
             "同一数据、同一分档、1200 步；种子只改变 LoRA 初始化与噪声实现。", "",
             "| offset | 文本距离 | 种子 | 增益 | 价格 | 净效应 | 95% CI |",
             "|---|---|---|---|---|---|---|"]
    rows = []
    for off in OFFSETS:
        pairs = []
        for seed in SEEDS:
            r0, r1 = load(0.0, off, seed), load(1.0, off, seed)
            pairs.append((r0, r1))
            d = decompose(r0, r1)
            lo, hi = boot_net(r0, r1)
            lines.append(
                f"| {off} | {diag[off]['centroid_distance']:.3f} | {seed} | "
                f"{d['gain']:+.4f} | {d['price']:+.4f} | {d['net']:+.4f} | "
                f"[{lo:+.4f}, {hi:+.4f}] |")
            rows.append(dict(offset=off, seed=seed, net=d["net"], gain=d["gain"],
                             price=d["price"], lo=lo, hi=hi))
        p = pooled_net(pairs)
        lines.append(f"| {off} | {diag[off]['centroid_distance']:.3f} | 合并 | — | — | "
                     f"{p['mean']:+.4f} | [{p['lo']:+.4f}, {p['hi']:+.4f}] |")
    lines.append("")

    # 种子一致性
    lines.append("## 种子一致性")
    lines.append("")
    by = {}
    for r in rows:
        by.setdefault(r["offset"], {})[r["seed"]] = r["net"]
    both_neg = sum(1 for o in by if all(v < 0 for v in by[o].values()))
    lines.append(f"- 四个级别中，两个种子都为负的有 **{both_neg}/4**。")
    for o in sorted(by):
        v = by[o]
        lines.append(f"- o={o}: s0 {v[0]:+.4f}，s1 {v[1]:+.4f}，"
                     f"差 {v[1] - v[0]:+.4f}")
    lines.append("")
    lines.append("种子间差只作描述：n=2 无法估计种子方差，合并区间只反映用户抽样。")
    lines.append("")

    text = "\n".join(lines) + "\n"
    (OUT / "seed2.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
