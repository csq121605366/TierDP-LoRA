"""E6 审计结果分析：逐用户 MIA、按档 canary、剂量曲线。

读取 results/audit/records_{arm}.json 与 audit.json，输出：
  * 记录级与逐用户 AUC（逐用户口径消除“用户难度”混杂）；
  * 逐用户 AUC 差的配对 bootstrap；
  * canary 暴露按档分解；
  * 噪声剂量臂的 AUC / 暴露曲线。

用法：
  .venv/Scripts/python.exe scripts/audit_analyze.py
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "audit"
sys.path.insert(0, str(ROOT / "scripts"))

from audit import auc_score, tpr_at_fpr  # noqa: E402


def record_arrays(path: pathlib.Path):
    rec = json.loads(path.read_text(encoding="utf-8"))
    return rec


def per_user_auc(rec: list[dict]) -> list[dict]:
    out = []
    for r in rec:
        tr = np.array(r["train"], float)
        te = np.array(r["test"], float)
        if len(tr) == 0 or len(te) == 0:
            continue
        out.append(dict(user=r["user"], tier=r["tier"], n_train=len(tr),
                        n_test=len(te), auc=auc_score(te, tr),
                        gap=float(te.mean() - tr.mean())))
    return out


def boot_mean_ci(vals: np.ndarray, n_boot: int = 5000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    b = vals[idx].mean(axis=1)
    return dict(mean=float(vals.mean()),
                ci=[float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))])


def main() -> None:
    arms = {}
    for name in ("dp", "nodp", "s0.25", "s0.5"):
        p = OUT / f"records_{name}.json"
        if p.exists():
            arms[name] = record_arrays(p)
    audit = json.loads((OUT / "audit.json").read_text(encoding="utf-8"))
    summ = dict(audit["arms"])
    if (OUT / "dose.json").exists():
        summ.update(json.loads((OUT / "dose.json").read_text(encoding="utf-8"))["arms"])

    lines = ["# E6 审计数值结果", ""]
    lines.append("## 逐用户 MIA（同用户训练/测试记录配对）")
    lines.append("")
    lines.append("| 臂 | 噪声 s | 逐用户 AUC | 95% CI | 记录级 AUC | 平均损失差 |")
    lines.append("|---|---:|---:|---|---:|---:|")
    per_user = {}
    for name, rec in arms.items():
        pu = per_user_auc(rec)
        per_user[name] = pu
        aucs = np.array([x["auc"] for x in pu])
        ci = boot_mean_ci(aucs)
        s = summ[name]
        lines.append(
            f"| {name} | {s['noise']:.4f} | {ci['mean']:.3f} | "
            f"[{ci['ci'][0]:.3f}, {ci['ci'][1]:.3f}] | {s['mia']['auc']:.3f} | "
            f"{s['mia']['gap']:.4f} |")
    null_path = OUT / "null.json"
    if null_path.exists():
        null = json.loads(null_path.read_text(encoding="utf-8"))
        lines.append(f"| 未训练基线 | 0 | {null['auc_mean']:.3f} | — | — | "
                     f"{null['gap_mean']:.4f} |")
    lines.append("")

    # 记录级 TPR@FPR
    lines.append("记录级攻击的 TPR@FPR（成员 = 训练记录）：")
    lines.append("")
    lines.append("| 臂 | TPR@1% | TPR@5% | TPR@10% |")
    lines.append("|---|---:|---:|---:|")
    for name, rec in arms.items():
        tr = np.concatenate([np.array(r["train"], float) for r in rec])
        te = np.concatenate([np.array(r["test"], float) for r in rec])
        cells = [tpr_at_fpr(te, tr, f)["tpr"] for f in (0.01, 0.05, 0.10)]
        lines.append(f"| {name} | {cells[0]:.3f} | {cells[1]:.3f} | {cells[2]:.3f} |")
    lines.append("")

    if "dp" in per_user and "nodp" in per_user:
        d = {x["user"]: x["auc"] for x in per_user["dp"]}
        n = {x["user"]: x["auc"] for x in per_user["nodp"]}
        users = sorted(set(d) & set(n))
        diff = np.array([d[u] - n[u] for u in users])
        ci = boot_mean_ci(diff)
        lines.append(f"逐用户 AUC 差（dp − nodp）：{ci['mean']:+.3f}，"
                     f"95% CI [{ci['ci'][0]:+.3f}, {ci['ci'][1]:+.3f}]，"
                     f"n={len(users)}。负值表示 DP 臂的可区分性更低。")
        lines.append("")

    lines.append("## canary 暴露（对照口令 NLL − 训练口令 NLL）")
    lines.append("")
    lines.append("| 臂 | 训练口令 NLL | 对照 NLL | 暴露 | 置换 p | 生成命中 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for name, s in summ.items():
        c = s["canary"]
        lines.append(f"| {name} | {c['trained_mean']:.3f} | {c['control_mean']:.3f} | "
                     f"{c['exposure']:+.3f} | {c['perm_p']:.4f} | "
                     f"{c['generation_hits']}/{len(c['trained'])} |")
    if null_path.exists():
        null = json.loads(null_path.read_text(encoding="utf-8"))
        lines.append(f"| 未训练基线 | {null['canary_trained']:.3f} | "
                     f"{null['canary_control']:.3f} | {null['canary_exposure']:+.3f} | — | — |")
    lines.append("")

    lines.append("### 逐用户 MIA 按档")
    lines.append("")
    lines.append("| 臂 | 档 | 逐用户 AUC | 95% CI | n |")
    lines.append("|---|---|---:|---|---:|")
    for name, pu in per_user.items():
        for g in (0, 1):
            vals = np.array([x["auc"] for x in pu if x["tier"] == g])
            ci = boot_mean_ci(vals)
            lines.append(f"| {name} | {g} | {ci['mean']:.3f} | "
                         f"[{ci['ci'][0]:.3f}, {ci['ci'][1]:.3f}] | {len(vals)} |")
    lines.append("")

    # 按档分解（利用 audit.json 里保存的原始 canary 行）
    detail = json.loads((OUT / "audit.json").read_text(encoding="utf-8"))
    lines.append("### 按档分解（尾部 NLL）")
    lines.append("")
    lines.append("| 臂 | 档 | 训练 NLL | 对照 NLL | 暴露 |")
    lines.append("|---|---|---:|---:|---:|")
    for name in ("dp", "nodp"):
        rows = detail["arms"][name].get("canary_rows", [])
        if not rows:
            continue
        control_mean = detail["arms"][name]["canary"]["control_mean"]
        for g in (0, 1):
            vals = [r["tail"] for r in rows if r["tier"] == g]
            lines.append(f"| {name} | {g} | {np.mean(vals):.3f} | "
                         f"{control_mean:.3f} | "
                         f"{control_mean - np.mean(vals):+.3f} |")
    lines.append("")

    text = "\n".join(lines) + "\n"
    (OUT / "analysis.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
