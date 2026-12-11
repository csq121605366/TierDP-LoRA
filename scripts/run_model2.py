"""第二模型复现：Pythia-160M（GPT-NeoX 架构）在 o=1800 上的四个臂。

与 GPT-2 的对应实验完全对齐：r=8、294,912 个可训练参数、1200 步、
ε=(8,64)、q=0.1、C=1。每档跑 DP（λ=0,1）与无噪声（λ=0,1）。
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

MODEL = "EleutherAI/pythia-160m"
TARGETS = ("query_key_value",)

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.pad_token = tok.eos_token
    data = load_user_data(ROOT, tok, seq_len=256, dataset="graded_o1800")
    for no_clip in (False, True):
        for lam in (0.0, 1.0):
            # Pythia 的梯度尺度约为 GPT-2 的 8 倍：C 与 lr 同步放大/缩小，
            # 保持 lr*C 不变，从而与 GPT-2 的更新幅度可比。
            cfg = E3Config(lam=lam, seed=0, steps=1200, lr=1.25e-4, eps_a=8.0,
                           eps_b=64.0, C=8.0, dataset="graded_o1800",
                           s_scale=0.0 if no_clip else 1.0, no_clip=no_clip,
                           model_name=MODEL, target_modules=TARGETS)
            print(f"=== {cfg.tag} ===", flush=True)
            m = run(cfg, data, device)
            print(f"  trainable={m['trainable']} noise={m['noise']:.4f} "
                  f"done {m['total_seconds'] / 60:.1f}min", flush=True)
