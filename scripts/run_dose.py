"""噪声剂量—反应：固定 o=1800 与分离，缩放噪声 s，观察分配增益是否恢复。

s_scale ∈ {0.25, 0.5}（0 与 1 已有）。两步一批，顺序执行。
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
    scales = [float(x) for x in sys.argv[1:]] or [0.25, 0.5]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("gpt2")
    tok.pad_token = tok.eos_token
    data = load_user_data(ROOT, tok, seq_len=256, dataset="graded_o1800")
    for sc in scales:
        for lam in (0.0, 1.0):
            cfg = E3Config(lam=lam, seed=0, steps=1200, lr=1e-3, eps_a=8.0, eps_b=64.0,
                           C=1.0, dataset="graded_o1800", s_scale=sc)
            print(f"=== {cfg.tag} ===", flush=True)
            m = run(cfg, data, device)
            print(f"  noise={m['noise']:.4f} done {m['total_seconds'] / 60:.1f}min",
                  flush=True)
