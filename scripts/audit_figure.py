"""E6 审计图：canary 暴露与逐用户 MIA。

输出 results/audit/audit.png（论文用，英文标签）。
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "audit"
sys.path.insert(0, str(ROOT / "scripts"))

from audit import auc_score  # noqa: E402

ARMS = [("nodp", "No DP", "#d62728"),
        ("s0.5", "$0.5\\,s$", "#ff7f0e"),
        ("s0.25", "$0.25\\,s$", "#bcbd22"),
        ("dp", "DP $\\varepsilon{=}(8,64)$", "#1f77b4")]
NULL_COLOR = "#7f7f7f"


def per_user_auc(rec):
    vals = []
    for r in rec:
        tr, te = np.array(r["train"]), np.array(r["test"])
        if len(tr) and len(te):
            vals.append(auc_score(te, tr))
    return np.array(vals)


def boot_ci(v, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n, len(v)))
    b = v[idx].mean(axis=1)
    return np.quantile(b, 0.025), np.quantile(b, 0.975)


def main() -> None:
    audit = json.loads((OUT / "audit.json").read_text(encoding="utf-8"))
    audit["arms"].update(audit.get("dose", {}))
    null = json.loads((OUT / "null.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5))

    # (a) canary NLL：对照（空心）与注入（实心）
    ax = axes[0]
    ax.scatter([-0.18, 0.18], [null["canary_control"], null["canary_trained"]],
               s=50, facecolors="none", edgecolors=NULL_COLOR, linewidths=1.4,
               zorder=3)
    for i, (name, label, color) in enumerate(ARMS, start=1):
        c = audit["arms"][name]["canary"]
        tr = np.array(c["trained"])
        ct = np.array(c["control"])
        expo = ct.mean() - tr.mean()
        ax.scatter(np.full(len(ct), i - 0.18), ct, s=26, facecolors="none",
                   edgecolors=NULL_COLOR, linewidths=1.0, zorder=3)
        ax.scatter(np.full(len(tr), i + 0.18), tr, s=26, color=color,
                   alpha=0.85, zorder=3)
        ax.text(i, 7.15, f"{expo:+.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(np.arange(len(ARMS) + 1))
    ax.set_xticklabels(["Null"] + [a[1] for a in ARMS], fontsize=9)
    ax.set_ylabel("Canary NLL (nats/token)")
    ax.set_title("(a) Canary memorization", fontsize=10)
    ax.set_ylim(0.5, 7.9)

    # (b) per-user MIA AUC
    ax = axes[1]
    means, lo, hi, colors = [], [], [], []
    labels = ["Null"]
    for name, label, color in ARMS:
        rec = json.loads((OUT / f"records_{name}.json").read_text(encoding="utf-8"))
        v = per_user_auc(rec)
        l, h = boot_ci(v)
        means.append(v.mean()); lo.append(v.mean() - l); hi.append(h - v.mean())
        colors.append(color)
        labels.append(label)
    means = [null["auc_mean"]] + means
    lo = [0] + lo
    hi = [0] + hi
    colors = [NULL_COLOR] + colors
    x = np.arange(len(means))
    ax.errorbar(x, means, yerr=[lo, hi], fmt="o", ms=7, capsize=4,
                color="k", ecolor="k", lw=1.2, zorder=3)
    for xi, (m, c) in enumerate(zip(means, colors)):
        ax.plot(xi, m, "o", ms=7, color=c, zorder=4)
    ax.axhline(0.5, color="k", lw=0.8, ls=":")
    ax.axhline(null["auc_mean"], color=NULL_COLOR, lw=1.0, ls="--", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Per-user MIA AUC")
    ax.set_title("(b) Membership inference", fontsize=10)
    ax.set_ylim(0.47, 0.65)

    fig.tight_layout()
    fig.savefig(OUT / "audit.png", dpi=200)
    print(f"written {OUT / 'audit.png'}")


if __name__ == "__main__":
    main()
