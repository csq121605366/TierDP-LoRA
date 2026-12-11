"""E4-3：分级分离的阈值实验。

对指定分离级别，跑 λ=0 与 λ=1（λ=1 即统一最严预算）。

用法：
  .venv/Scripts/python.exe scripts/run_graded.py --offset 900
  .venv/Scripts/python.exe scripts/run_graded.py --all
"""

from __future__ import annotations

import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from e3_main import E3Config, run  # noqa: E402

import torch  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from tierdp.data import load_user_data  # noqa: E402

OFFSETS = [0, 300, 900, 1800]
LAMS = [0.0, 1.0]
STEPS = 1200
SEED = 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offset", type=int, default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    offsets = OFFSETS if args.all else [args.offset]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("gpt2")
    tok.pad_token = tok.eos_token

    for off in offsets:
        data = load_user_data(ROOT, tok, seq_len=256, dataset=f"graded_o{off}")
        for lam in LAMS:
            cfg = E3Config(lam=lam, seed=args.seed, steps=STEPS, lr=1e-3,
                           eps_a=8.0, eps_b=64.0, C=1.0, dataset=f"graded_o{off}")
            print(f"=== {cfg.tag} ({len(data.users)} users) ===", flush=True)
            m = run(cfg, data, device)
            print(f"  noise={m['noise']:.4f} rho={m['rho_group']} "
                  f"eps={m['eps_hat']} time={m['total_seconds'] / 60:.1f}min", flush=True)


if __name__ == "__main__":
    main()
