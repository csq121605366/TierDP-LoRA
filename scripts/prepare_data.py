"""把 Blog Authorship Corpus 的原始 XML 解析成用户级记录。

原始文件：data/raw/blogs.zip，每个 XML 是一位博主的全部博文，
文件名形如 `1000331.female.37.indUnk.Leo.xml`，首段数字即稳定的用户 ID。

输出：
  data/processed/posts.parquet   每行一条博文（user_id, post_idx, text, n_chars）
  data/processed/users.json      选中用户的统计与划分

用法：
  .venv/Scripts/python.exe scripts/prepare_data.py --n-users 100 --min-posts 30
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import zipfile

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
ZIP = ROOT / "data" / "raw" / "blogs.zip"
OUT_DIR = ROOT / "data" / "processed"

POST_RE = re.compile(r"<post>(.*?)</post>", re.S | re.I)
TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"\s+")


def clean(text: str) -> str:
    text = TAG_RE.sub(" ", text)
    text = text.replace("urlLink", " ").replace("&amp;", "&").replace("&quot;", '"')
    text = WS_RE.sub(" ", text).strip()
    return text


def parse_zip() -> pd.DataFrame:
    rows: list[dict] = []
    with zipfile.ZipFile(ZIP) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".xml")]
        for k, name in enumerate(names):
            stem = pathlib.PurePosixPath(name).stem  # 1000331.female.37.indUnk.Leo
            parts = stem.split(".")
            user_id = parts[0]
            meta = {
                "gender": parts[1] if len(parts) > 1 else "",
                "age": parts[2] if len(parts) > 2 else "",
                "job": parts[3] if len(parts) > 3 else "",
            }
            raw = z.read(name).decode("utf-8", "ignore")
            for i, m in enumerate(POST_RE.finditer(raw)):
                text = clean(m.group(1))
                if len(text) < 50:
                    continue
                rows.append(dict(user_id=user_id, post_idx=i, text=text, n_chars=len(text), **meta))
            if (k + 1) % 2000 == 0:
                print(f"  parsed {k + 1}/{len(names)} blogs, {len(rows)} posts")
    return pd.DataFrame(rows)


def select_users(df: pd.DataFrame, n_users: int, min_posts: int, seed: int) -> list[str]:
    stats = df.groupby("user_id").agg(n_posts=("text", "size"), mean_chars=("n_chars", "mean"))
    elig = stats[(stats.n_posts >= min_posts) & (stats.mean_chars >= 200)]
    rng = np.random.default_rng(seed)
    users = np.array(sorted(elig.index))
    rng.shuffle(users)
    return list(users[:n_users])


def split_user(df_u: pd.DataFrame, val_frac: float = 0.1, test_frac: float = 0.1, seed: int = 0) -> pd.DataFrame:
    n = len(df_u)
    idx = np.arange(n)
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)
    n_test = max(1, int(round(n * test_frac)))
    n_val = max(1, int(round(n * val_frac)))
    split = np.array(["train"] * n, dtype=object)
    split[idx[:n_val]] = "val"
    split[idx[n_val:n_val + n_test]] = "test"
    out = df_u.copy()
    out["split"] = split
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-users", type=int, default=100)
    ap.add_argument("--min-posts", type=int, default=30)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("parsing zip ...")
    df = parse_zip()
    print(f"posts={len(df)}, users={df.user_id.nunique()}")

    stats = df.groupby("user_id").agg(n_posts=("text", "size"), mean_chars=("n_chars", "mean"))
    print("posts/user: median=%.1f mean=%.1f p90=%.1f max=%d"
          % (stats.n_posts.median(), stats.n_posts.mean(),
             stats.n_posts.quantile(0.9), stats.n_posts.max()))
    print("users with >=%d posts: %d" % (args.min_posts, (stats.n_posts >= args.min_posts).sum()))

    users = select_users(df, args.n_users, args.min_posts, args.seed)
    sub = df[df.user_id.isin(users)]
    parts = [split_user(g, seed=args.seed) for _, g in sub.groupby("user_id")]
    sub = pd.concat(parts, ignore_index=True)

    sub.to_parquet(OUT_DIR / "posts.parquet", index=False)
    meta = {
        "n_users": len(users),
        "users": users,
        "min_posts": args.min_posts,
        "seed": args.seed,
        "splits": sub.split.value_counts().to_dict(),
        "posts_per_user": sub.groupby("user_id").size().describe().to_dict(),
    }
    (OUT_DIR / "users.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"selected {len(users)} users; splits={meta['splits']}")
    print(f"written to {OUT_DIR}")


if __name__ == "__main__":
    main()
