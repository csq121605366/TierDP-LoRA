"""构造"预算与领域相关"的第二份用户级数据集。

随机分配档位的诊断会因两组均值差接近零而看不到机制效应（理论预测如此）。
本脚本按职业字段选两个内容差异更大的用户组，供 E3b 使用：

  group 0（严格档）= 艺术人文类：Arts / Fashion / Religion / Communications-Media / Publishing
  group 1（宽松档）= 技术类：Technology / Engineering / Internet / Science

职业来自公开元数据，与训练文本的隐私无关。

输出：
  data/processed/posts_domain.parquet
  data/processed/users_domain.json   （含每位用户的 group）

用法：
  .venv/Scripts/python.exe scripts/prepare_domain.py --n-per-group 50
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import zipfile

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_data import POST_RE, TAG_RE, WS_RE, clean, split_user  # noqa: E402

ZIP = ROOT / "data" / "raw" / "blogs.zip"
OUT_DIR = ROOT / "data" / "processed"

ARTS = {"Arts", "Fashion", "Religion", "Communications-Media", "Publishing"}
TECH = {"Technology", "Engineering", "Internet", "Science"}


def parse_zip() -> pd.DataFrame:
    rows = []
    with zipfile.ZipFile(ZIP) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".xml")]
        for name in names:
            parts = pathlib.PurePosixPath(name).stem.split(".")
            job = parts[3] if len(parts) > 3 else ""
            if job not in ARTS and job not in TECH:
                continue
            raw = z.read(name).decode("utf-8", "ignore")
            for i, m in enumerate(POST_RE.finditer(raw)):
                text = clean(m.group(1))
                if len(text) < 50:
                    continue
                rows.append(dict(user_id=parts[0], post_idx=i, text=text,
                                 n_chars=len(text), job=job,
                                 gender=parts[1], age=parts[2]))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-group", type=int, default=50)
    ap.add_argument("--min-posts", type=int, default=30)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    print("parsing zip ...")
    df = parse_zip()
    st = df.groupby("user_id").agg(n=("text", "size"), mean_len=("n_chars", "mean"),
                                   job=("job", "first"))
    elig = st[(st.n >= args.min_posts) & (st.mean_len >= 200)]
    print("eligible:", len(elig), " arts:", elig.job.isin(ARTS).sum(),
          " tech:", elig.job.isin(TECH).sum())

    rng = np.random.default_rng(args.seed)
    def pick(mask):
        users = np.array(sorted(elig[mask].index))
        rng.shuffle(users)
        return list(users[:args.n_per_group])

    arts_users = pick(elig.job.isin(ARTS))
    tech_users = pick(elig.job.isin(TECH))
    if len(arts_users) < args.n_per_group or len(tech_users) < args.n_per_group:
        raise SystemExit("not enough users in one group; lower --min-posts")

    group = {u: 0 for u in arts_users}
    group.update({u: 1 for u in tech_users})
    sel = arts_users + tech_users
    sub = df[df.user_id.isin(sel)]
    parts = [split_user(g, seed=args.seed) for _, g in sub.groupby("user_id")]
    sub = pd.concat(parts, ignore_index=True)
    sub["group"] = sub.user_id.map(group)

    sub.to_parquet(OUT_DIR / "posts_domain.parquet", index=False)
    meta = {
        "n_users": len(sel),
        "users": sel,
        "group": group,
        "group_names": {"0": "arts-strict", "1": "tech-loose"},
        "splits": sub.split.value_counts().to_dict(),
    }
    (OUT_DIR / "users_domain.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("selected", len(sel), "users;", meta["splits"])


if __name__ == "__main__":
    main()
