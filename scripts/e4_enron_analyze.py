"""Enron 副数据汇总：四个分离级别的增益/价格/净效应。

读取 results/e3/lam{0,1}_enron_o{off}_eps8-64_s0.json 与对应的 _s0_ 无噪声臂。
输出 results/e4/enron_summary.md 与 enron_summary.csv。

用法：
  .venv/Scripts/python.exe scripts/e4_enron_analyze.py
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
E3 = ROOT / "results" / "e3"
OUT = ROOT / "results" / "e4"
sys.path.insert(0, str(ROOT / "scripts"))

from e4_analyze2 import boot_net, decompose  # noqa: E402

OFFSETS = (0, 120, 280, 339)


def read(tag: str) -> dict | None:
    p = E3 / f"{tag}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def main() -> None:
    diag = {r["offset"]: r for r in json.loads(
        (ROOT / "data" / "processed" / "graded_enron" / "summary.json").read_text())}

    rows = []
    for off in OFFSETS:
        dp0 = read(f"lam0_enron_o{off}_eps8-64_s0")
        dp1 = read(f"lam1_enron_o{off}_eps8-64_s0")
        if not (dp0 and dp1):
            print(f"o={off}: DP arms incomplete")
            continue
        d = decompose(dp0, dp1)
        lo, hi = boot_net(dp0, dp1)
        nl = None
        nl0 = read(f"lam0_enron_o{off}_s0_eps8-64_s0")
        nl1 = read(f"lam1_enron_o{off}_s0_eps8-64_s0")
        if nl0 and nl1:
            nl = decompose(nl0, nl1)
        rows.append(dict(
            offset=off,
            text_cos=diag[off]["centroid_cosine"],
            text_dist=diag[off]["centroid_distance"],
            dp_gain=d["gain"], dp_price=d["price"], dp_net=d["net"],
            dp_lo=lo, dp_hi=hi,
            nl_gain=None if nl is None else nl["gain"],
            retention=None if (nl is None or abs(nl["gain"]) < 1e-9)
            else d["gain"] / nl["gain"],
        ))

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "enron_summary.csv", index=False)

    lines = ["# Enron 副数据：分级分离结果", "",
             "| offset | 文本距离 | DP 增益 | DP 价格 | DP 净效应 | 95% CI | 无噪声增益 | 保留比例 |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        nl = "--" if r["nl_gain"] is None else f"{r['nl_gain']:+.4f}"
        rt = "--" if r["retention"] is None else f"{r['retention']:.1%}"
        lines.append(
            f"| {r['offset']} | {r['text_dist']:.3f} | {r['dp_gain']:+.4f} | "
            f"{r['dp_price']:+.4f} | {r['dp_net']:+.4f} | "
            f"[{r['dp_lo']:+.4f}, {r['dp_hi']:+.4f}] | {nl} | {rt} |")
    lines.append("")
    if len(df):
        lines.append(f"- DP 价格范围：{df.dp_price.min():.4f}–{df.dp_price.max():.4f}")
        neg = int((df.dp_hi < 0).sum())
        lines.append(f"- 净效应区间全为负的级别：{neg}/{len(df)}")
    (OUT / "enron_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
