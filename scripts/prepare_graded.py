"""构造"分级分离"的用户组，作为阈值实验的分离旋钮。

做法：
  1. 解析全部 19,320 位博主，按用户拼接训练文本；
  2. TF-IDF + 第一主成分得到一条"内容轴"，按投影值排序用户；
  3. 以中位数为中心取两个等宽对称带，带宽控制组间分离：
        A = 排名 [M-o-K, M-o)，B = 排名 [M+o, M+o+K)
     o 越大，两组在内容轴上越远；
  4. 每个级别输出一份用户级数据与分离诊断（质心余弦、欧氏距离、平均组内距离）。

输出：
  data/processed/graded/posts_o{offset}.parquet
  data/processed/graded/users_o{offset}.json

用法：
  .venv/Scripts/python.exe scripts/prepare_graded.py
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import zipfile

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_data import POST_RE, clean, split_user  # noqa: E402

ZIP = ROOT / "data" / "raw" / "blogs.zip"
OUT_DIR = ROOT / "data" / "processed" / "graded"


def parse_all(min_posts: int = 30) -> pd.DataFrame:
    rows = []
    with zipfile.ZipFile(ZIP) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".xml")]
        for k, name in enumerate(names):
            parts = pathlib.PurePosixPath(name).stem.split(".")
            raw = z.read(name).decode("utf-8", "ignore")
            posts = []
            for m in POST_RE.finditer(raw):
                t = clean(m.group(1))
                if len(t) >= 50:
                    posts.append(t)
            if len(posts) < min_posts:
                continue
            for i, t in enumerate(posts):
                rows.append(dict(user_id=parts[0], post_idx=i, text=t, n_chars=len(t)))
            if (k + 1) % 4000 == 0:
                print(f"  {k + 1}/{len(names)} blogs", flush=True)
    return pd.DataFrame(rows)


def content_axis(df: pd.DataFrame, max_posts: int = 40) -> tuple[list[str], np.ndarray]:
    grouped = df.groupby("user_id").text.apply(
        lambda s: " ".join(s[:max_posts])
    )
    vec = TfidfVectorizer(max_features=20000, stop_words="english",
                          sublinear_tf=True, min_df=5)
    X = normalize(vec.fit_transform(grouped.values))
    svd = TruncatedSVD(n_components=8, random_state=0)
    Z = svd.fit_transform(X)
    axis = Z[:, 0]
    order = np.argsort(axis)
    return list(grouped.index[order]), axis[order]


def build_level(df: pd.DataFrame, users_sorted: list[str], offset: int,
                k: int, seed: int) -> tuple[pd.DataFrame, dict]:
    n = len(users_sorted)
    m = n // 2
    a_lo = m - offset - k
    b_lo = m + offset
    if a_lo < 0 or b_lo + k > n:
        raise ValueError(f"offset {offset} out of range for {n} users")
    A = users_sorted[a_lo:a_lo + k]
    B = users_sorted[b_lo:b_lo + k]
    group = {u: 0 for u in A}
    group.update({u: 1 for u in B})
    sel = A + B
    sub = df[df.user_id.isin(sel)].copy()
    parts = [split_user(g, seed=seed) for _, g in sub.groupby("user_id")]
    sub = pd.concat(parts, ignore_index=True)
    sub["group"] = sub.user_id.map(group)
    return sub, {"group": group, "users": sel, "offset": offset, "band": k}


def diagnose(df: pd.DataFrame, group: dict[str, int]) -> dict:
    """在 TF-IDF 空间量化组间分离。"""
    users = list(group)
    grouped = df[df.user_id.isin(users)].groupby("user_id").text.apply(
        lambda s: " ".join(s[:40])
    )
    vec = TfidfVectorizer(max_features=20000, stop_words="english",
                          sublinear_tf=True, min_df=2)
    X = normalize(vec.fit_transform(grouped.values))
    g = np.array([group[u] for u in grouped.index])
    c0 = np.asarray(X[g == 0].mean(0)).ravel()
    c1 = np.asarray(X[g == 1].mean(0)).ravel()
    c0 /= np.linalg.norm(c0) + 1e-12
    c1 /= np.linalg.norm(c1) + 1e-12
    cos = float(c0 @ c1)
    return dict(centroid_cosine=cos, centroid_distance=float(np.sqrt(max(0.0, 2 - 2 * cos))))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--offsets", type=int, nargs="+", default=[0, 300, 900, 1800])
    ap.add_argument("--min-posts", type=int, default=30)
    ap.add_argument("--seed", type=int, default=21)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache = OUT_DIR / "all_posts.parquet"
    if cache.exists():
        df = pd.read_parquet(cache)
        print(f"cached: {len(df)} posts, {df.user_id.nunique()} users")
    else:
        print("parsing zip ...")
        df = parse_all(args.min_posts)
        df.to_parquet(cache, index=False)
        print(f"cached: {len(df)} posts, {df.user_id.nunique()} users")

    users_sorted, axis = content_axis(df)
    print(f"content axis: {len(users_sorted)} users, "
          f"range [{axis.min():.3f}, {axis.max():.3f}]")

    summary = []
    for off in args.offsets:
        sub, meta = build_level(df, users_sorted, off, args.k, args.seed)
        diag = diagnose(df, meta["group"])
        sub.to_parquet(OUT_DIR / f"posts_o{off}.parquet", index=False)
        payload = dict(
            n_users=len(meta["users"]), users=meta["users"], group=meta["group"],
            split=sub.split.value_counts().to_dict(), offset=off, band=args.k,
            axis_min=float(axis[max(0, len(axis) // 2 - off - args.k)]),
            axis_max=float(axis[min(len(axis) - 1, len(axis) // 2 + off + args.k - 1)]),
            **diag,
        )
        (OUT_DIR / f"users_o{off}.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8")
        summary.append(dict(offset=off, **diag))
        print(f"o={off:5d}: cosine={diag['centroid_cosine']:.3f} "
              f"distance={diag['centroid_distance']:.3f} split={payload['split']}")

    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
