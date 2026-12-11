"""用户级文本数据的加载与 tokenization。"""

from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

__all__ = ["UserData", "load_user_data"]


@dataclass
class UserData:
    users: list[str]
    train: dict[str, torch.Tensor]   # user -> (n, L) input_ids
    train_mask: dict[str, torch.Tensor]
    val: dict[str, torch.Tensor]
    val_mask: dict[str, torch.Tensor]
    test: dict[str, torch.Tensor]
    test_mask: dict[str, torch.Tensor]
    group: dict[str, int] | None = None


def _tokenize_split(df: pd.DataFrame, tok, seq_len: int) -> tuple[dict, dict]:
    ids, masks = {}, {}
    for uid, g in df.groupby("user_id"):
        enc = tok(
            list(g.text),
            truncation=True,
            max_length=seq_len,
            padding="max_length",
            return_tensors="pt",
        )
        ids[uid] = enc["input_ids"]
        masks[uid] = enc["attention_mask"]
    return ids, masks


def load_user_data(root: pathlib.Path, tok, seq_len: int = 256,
                   dataset: str = "default") -> UserData:
    if dataset == "domain":
        df = pd.read_parquet(root / "data" / "processed" / "posts_domain.parquet")
        meta = json.loads((root / "data" / "processed" / "users_domain.json").read_text(encoding="utf-8"))
    elif dataset.startswith("graded_o"):
        off = dataset.split("_o", 1)[1]
        base = root / "data" / "processed" / "graded"
        df = pd.read_parquet(base / f"posts_o{off}.parquet")
        meta = json.loads((base / f"users_o{off}.json").read_text(encoding="utf-8"))
    elif dataset.startswith("enron_o"):
        off = dataset.split("_o", 1)[1]
        base = root / "data" / "processed" / "graded_enron"
        df = pd.read_parquet(base / f"posts_o{off}.parquet")
        meta = json.loads((base / f"users_o{off}.json").read_text(encoding="utf-8"))
    else:
        df = pd.read_parquet(root / "data" / "processed" / "posts.parquet")
        meta = json.loads((root / "data" / "processed" / "users.json").read_text(encoding="utf-8"))
    users = [str(u) for u in meta["users"]]
    df = df[df.user_id.astype(str).isin(users)].copy()
    df["user_id"] = df.user_id.astype(str)
    tr_ids, tr_mask = _tokenize_split(df[df.split == "train"], tok, seq_len)
    va_ids, va_mask = _tokenize_split(df[df.split == "val"], tok, seq_len)
    te_ids, te_mask = _tokenize_split(df[df.split == "test"], tok, seq_len)
    group = {str(k): int(v) for k, v in meta.get("group", {}).items()} or None
    return UserData(users, tr_ids, tr_mask, va_ids, va_mask, te_ids, te_mask, group)


def batches_for_user(ids: torch.Tensor, mask: torch.Tensor, n: int, rng: np.random.Generator) -> dict:
    idx = rng.choice(len(ids), size=min(n, len(ids)), replace=len(ids) < n)
    return dict(input_ids=ids[idx], attention_mask=mask[idx])
