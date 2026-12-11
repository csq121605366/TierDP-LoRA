"""构造 Enron 用户级分级数据（副数据）。

发件人 = 用户。清洗正文（去引用、去签名、压空白），按发件人保留足量邮件，
再按发件人 TF-IDF 质心的第一主成分排序，取中位数两侧的对称带作为两组。
输出与博客数据同构：posts_o{off}.parquet + users_o{off}.json。

用法：
  .venv/Scripts/python.exe scripts/prepare_enron.py --write
"""

from __future__ import annotations

import argparse
import glob
import json
import pathlib
import re

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "enron"
OUT = ROOT / "data" / "processed" / "graded_enron"

MIN_EMAILS = 40
MIN_CHARS = 200
BAND = 50
CAP = 300
SEED = 42
AXIS_SAMPLE = 200

BAD_LOCAL = re.compile(r"announce|mailer|no-?reply|support|list|team|info|admin|news", re.I)
CUT = re.compile(r"^(-{2,}|_{2,}|forwarded by|-----original message|original message)", re.I)


def clean_body(body: str) -> str:
    keep = []
    for line in body.splitlines():
        t = line.strip()
        if not t or t.startswith(">"):
            continue
        if CUT.match(t):
            break
        keep.append(t)
    return re.sub(r"\s+", " ", " ".join(keep)).strip()


def load() -> pd.DataFrame:
    df = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(str(RAW / "*.parquet")))],
                   ignore_index=True)
    df = df.dropna(subset=["from", "body"]).copy()
    df["user_id"] = df["from"].str.lower().str.strip()
    local = df["user_id"].str.split("@").str[0]
    good = (~local.str.contains(BAD_LOCAL)) & local.str.contains(r"\.")
    df = df[good.to_numpy()]
    df = df.drop_duplicates(subset=["user_id", "message_id"])
    df["text"] = (df["subject"].fillna("").astype(str).str.strip() + ". "
                  + df["body"].astype(str).map(clean_body)).str.strip()
    df["n_chars"] = df["text"].str.len()
    df = df[df["n_chars"] >= MIN_CHARS]
    return df


def fit_axis(df: pd.DataFrame, users: list[str]):
    """在每位用户至多 200 封的样本上拟合 TF-IDF，返回按第一主成分排序的用户。"""
    sub = df[df.user_id.isin(users)]
    samp = pd.concat([g.sample(min(AXIS_SAMPLE, len(g)), random_state=SEED)
                      for _, g in sub.groupby("user_id")], ignore_index=True)
    vec = TfidfVectorizer(max_features=20000, min_df=3, sublinear_tf=True,
                          stop_words="english")
    X = vec.fit_transform(samp["text"])
    idx = {u: i for i, u in enumerate(users)}
    rows = samp["user_id"].map(idx).to_numpy()
    onehot = csr_matrix((np.ones(len(samp)), (rows, np.arange(len(samp)))),
                        shape=(len(users), len(samp)))
    centroids = onehot @ X
    svd = TruncatedSVD(n_components=1, random_state=SEED)
    scores = svd.fit_transform(centroids)[:, 0]
    order = np.argsort(scores)
    return np.array(users)[order], scores[order], vec


def centroid_distance(vec, df: pd.DataFrame, a: list[str], b: list[str]):
    sub = df[df.user_id.isin(a + b)]
    sub = pd.concat([g.sample(min(CAP, len(g)), random_state=SEED)
                     for _, g in sub.groupby("user_id")], ignore_index=True)
    X = vec.transform(sub["text"])
    ma = sub.user_id.isin(a).to_numpy()
    ca = np.asarray(X[ma].mean(axis=0)).ravel()
    cb = np.asarray(X[~ma].mean(axis=0)).ravel()
    cos = float(ca @ cb / (np.linalg.norm(ca) * np.linalg.norm(cb) + 1e-12))
    return cos, float(np.sqrt(max(0.0, 2 - 2 * cos)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--band", type=int, default=BAND)
    args = ap.parse_args()

    df = load()
    counts = df["user_id"].value_counts()
    users = [u for u in counts.index if counts[u] >= MIN_EMAILS]
    print(f"emails {len(df)}, senders>= {MIN_EMAILS}: {len(users)}")

    order, scores, vec = fit_axis(df, users)
    n = len(order)
    print(f"axis range {scores[0]:.3f}..{scores[-1]:.3f}")
    m = n // 2
    offsets = sorted({o for o in (0, 120, 280, m - args.band)
                      if m - args.band - o >= 0 and m + args.band + o <= n})
    print("feasible offsets:", offsets)

    levels = []
    for off in offsets:
        a = list(order[m - args.band - off:m - off])
        b = list(order[m + off:m + args.band + off])
        cos, dist = centroid_distance(vec, df, a, b)
        rows = []
        for uid, g in df[df.user_id.isin(a + b)].groupby("user_id"):
            g = g.sample(n=min(CAP, len(g)), random_state=SEED)
            g = g.sample(frac=1.0, random_state=SEED)
            k = len(g)
            n_tr = max(1, int(round(0.8 * k)))
            n_va = max(1, int(round(0.1 * k)))
            if k - n_tr - n_va < 1:
                n_tr, n_va = k - 2, 1
            split = np.array(["train"] * n_tr + ["val"] * n_va
                             + ["test"] * (k - n_tr - n_va))
            g = g.iloc[:len(split)].assign(split=split,
                                           group=0 if uid in a else 1,
                                           post_idx=np.arange(len(split)))
            rows.append(g[["user_id", "post_idx", "text", "n_chars", "split", "group"]])
        out = pd.concat(rows, ignore_index=True)
        levels.append(dict(offset=off, cos=cos, dist=dist, out=out, a=set(a), b=set(b)))
        print(f"o={off}: users {out.user_id.nunique()}, posts {len(out)}, "
              f"cos {cos:.3f}, dist {dist:.3f}, "
              f"train {int((out.split=='train').sum())}")

    if args.write:
        OUT.mkdir(parents=True, exist_ok=True)
        summary = []
        for lv in levels:
            out = lv["out"]
            out.to_parquet(OUT / f"posts_o{lv['offset']}.parquet", index=False)
            meta = dict(users=sorted(out.user_id.unique()), offset=lv["offset"],
                        centroid_cosine=lv["cos"], centroid_distance=lv["dist"],
                        group={u: (0 if u in lv["a"] else 1)
                               for u in out.user_id.unique()})
            (OUT / f"users_o{lv['offset']}.json").write_text(
                json.dumps(meta, ensure_ascii=False), encoding="utf-8")
            summary.append(dict(offset=lv["offset"], centroid_cosine=lv["cos"],
                                centroid_distance=lv["dist"]))
        (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("written", OUT)


if __name__ == "__main__":
    main()
