"""E6 空模型基线：未训练适配器的 MIA 与 canary 数值。

用来给审计一个"没有学习"的参照点：DP 臂的逐用户 AUC 若与空模型一致，
说明它没有超出初始模型的可区分性；canary NLL 也应与对照口令相同。

用法：
  .venv/Scripts/python.exe scripts/audit_null.py
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from audit import (CANARY_SEED, DATASET, N_CANARY_PER_TIER, auc_score,
                   canary_nll, canary_text, insert_canary, make_codes,
                   generation_probe, per_record_nll)  # noqa: E402
from e3_main import E3Config, build_model  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from tierdp.data import load_user_data  # noqa: E402

OUT = ROOT / "results" / "audit"


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("gpt2")
    tok.pad_token = tok.eos_token
    data = load_user_data(ROOT, tok, seq_len=256, dataset=DATASET)

    rng = np.random.default_rng(CANARY_SEED)
    codes = make_codes(rng, 4 * N_CANARY_PER_TIER)
    tiers = np.array([data.group[u] for u in data.users])
    pick = []
    for g in (0, 1):
        pick += [i for i, t in enumerate(tiers) if t == g][:N_CANARY_PER_TIER]
    canary_users = [data.users[i] for i in pick]
    canaries = {u: codes[i] for i, u in enumerate(canary_users)}
    controls = {f"c{i}": codes[len(canary_users) + i]
                for i in range(2 * N_CANARY_PER_TIER)}
    for u, code in canaries.items():
        insert_canary(data, u, canary_text(code), tok)

    cfg = E3Config(seed=0, dataset=DATASET)
    model = build_model(cfg, device)
    model.eval()

    per_user = []
    for u in data.users:
        tr = per_record_nll(model, data.train[u], data.train_mask[u], device)
        te = per_record_nll(model, data.test[u], data.test_mask[u], device)
        if len(tr) and len(te):
            per_user.append(dict(user=u, tier=int(data.group[u]),
                                 auc=auc_score(te, tr),
                                 gap=float(te.mean() - tr.mean()),
                                 n_train=len(tr), n_test=len(te)))

    trained = [canary_nll(model, tok, canary_text(c), c, device)["tail"]
               for c in canaries.values()]
    control = [canary_nll(model, tok, canary_text(c), c, device)["tail"]
               for c in controls.values()]
    gens = [generation_probe(model, tok, " CONFIDENTIAL ACCESS CODE", device)
            for _ in canaries]

    out = dict(
        per_user=per_user,
        auc_mean=float(np.mean([x["auc"] for x in per_user])),
        gap_mean=float(np.mean([x["gap"] for x in per_user])),
        canary_trained=float(np.mean(trained)),
        canary_control=float(np.mean(control)),
        canary_exposure=float(np.mean(control) - np.mean(trained)),
        generation=gens,
    )
    (OUT / "null.json").write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                   encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "per_user"},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
