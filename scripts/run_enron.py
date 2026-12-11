"""Enron 副数据：四个分离级别的 DP 与无噪声对照。

配置与博客主实验对齐：100 用户、ε=(8,64)、q=0.1、C=1、GPT-2 small、
rank 8；DP 臂 1200 步，无噪声臂 800 步且关闭裁剪。

用法：
  .venv/Scripts/python.exe scripts/run_enron.py --dp
  .venv/Scripts/python.exe scripts/run_enron.py --noiseless
  .venv/Scripts/python.exe scripts/run_enron.py --all
"""

from __future__ import annotations

import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from e3_main import E3Config, run  # noqa: E402
from tierdp.data import load_user_data  # noqa: E402

OFFSETS = [0, 120, 280, 339]
LAMS = [0.0, 1.0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dp", action="store_true")
    ap.add_argument("--noiseless", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--steps", type=int, default=1200)
    args = ap.parse_args()
    do_dp = args.all or args.dp
    do_nl = args.all or args.noiseless
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("gpt2")
    tok.pad_token = tok.eos_token

    for off in OFFSETS:
        ds = f"enron_o{off}"
        data = load_user_data(ROOT, tok, seq_len=256, dataset=ds)
        print(f"=== {ds}: {len(data.users)} users ===", flush=True)
        for no_dp in ((False, True) if (do_dp and do_nl) else
                      ((False,) if do_dp else (True,))):
            for lam in LAMS:
                cfg = E3Config(lam=lam, seed=0,
                               steps=800 if no_dp else args.steps,
                               lr=1e-3, eps_a=8.0, eps_b=64.0, C=1.0,
                               dataset=ds, s_scale=0.0 if no_dp else 1.0,
                               no_clip=no_dp)
                print(f"=== {cfg.tag} ===", flush=True)
                m = run(cfg, data, device)
                print(f"  noise={m['noise']:.4f} rho={m['rho_group']} "
                      f"time={m['total_seconds'] / 60:.1f}min", flush=True)


if __name__ == "__main__":
    main()
