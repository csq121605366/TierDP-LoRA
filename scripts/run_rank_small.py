"""补跑极小秩的 DP 臂：r ∈ {1, 2}。无噪声增益在各秩上基本持平，故不再重复。"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from e3_main import E3Config, run  # noqa: E402
from tierdp.data import load_user_data  # noqa: E402

if __name__ == "__main__":
    ranks = [int(x) for x in sys.argv[1:]] or [1, 2]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("gpt2")
    tok.pad_token = tok.eos_token
    data = load_user_data(ROOT, tok, seq_len=256, dataset="graded_o1800")
    for r in ranks:
        for lam in (0.0, 1.0):
            cfg = E3Config(lam=lam, seed=0, steps=1200, lr=1e-3, eps_a=8.0,
                           eps_b=64.0, C=1.0, dataset="graded_o1800", r=r)
            print(f"=== {cfg.tag} ===", flush=True)
            m = run(cfg, data, device)
            print(f"  trainable={m['trainable']} done {m['total_seconds'] / 60:.1f}min",
                  flush=True)
