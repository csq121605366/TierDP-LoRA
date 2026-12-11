"""秩消融：检验"降低噪声成本"这条出路。

在最分离的一级（o=1800）上，遍历秩 r ∈ {4, 16}，各跑
  * DP（λ=0,1）
  * 无噪声（λ=0,1）
与已有的 r=8 结果对照，看 DP 增益的保留比例是否随秩下降而上升。

用法：
  .venv/Scripts/python.exe scripts/run_rank.py 4
  .venv/Scripts/python.exe scripts/run_rank.py 4 16
"""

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
    ranks = [int(x) for x in sys.argv[1:]] or [4, 16]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("gpt2")
    tok.pad_token = tok.eos_token
    data = load_user_data(ROOT, tok, seq_len=256, dataset="graded_o1800")
    for r in ranks:
        for no_clip in (False, True):
            for lam in (0.0, 1.0):
                cfg = E3Config(lam=lam, seed=0, steps=1200, lr=1e-3, eps_a=8.0,
                               eps_b=64.0, C=1.0, dataset="graded_o1800", r=r,
                               s_scale=0.0 if no_clip else 1.0, no_clip=no_clip)
                print(f"=== {cfg.tag} ===", flush=True)
                m = run(cfg, data, device)
                print(f"  noise={m['noise']:.4f} trainable={m['trainable']} "
                      f"done {m['total_seconds'] / 60:.1f}min", flush=True)
