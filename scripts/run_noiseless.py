"""补跑分级数据的无噪声对照：o ∈ {0,300,900} × λ ∈ {0,1}，800 步。"""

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
    offsets = [int(x) for x in sys.argv[1:]]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("gpt2")
    tok.pad_token = tok.eos_token
    for off in offsets:
        data = load_user_data(ROOT, tok, seq_len=256, dataset=f"graded_o{off}")
        for lam in (0.0, 1.0):
            cfg = E3Config(lam=lam, seed=0, steps=800, lr=1e-3, eps_a=8.0, eps_b=64.0,
                           C=1.0, dataset=f"graded_o{off}", s_scale=0.0, no_clip=True)
            print(f"=== {cfg.tag} ===", flush=True)
            m = run(cfg, data, device)
            print(f"  done {m['total_seconds'] / 60:.1f}min", flush=True)
