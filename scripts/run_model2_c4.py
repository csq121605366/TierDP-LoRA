"""Pythia 的裁剪阈值稳健性：C=4（约 50% 裁剪），lr 同步为 2.5e-4。"""
from __future__ import annotations
import pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "src"))
import torch
from transformers import AutoTokenizer
from e3_main import E3Config, run
from tierdp.data import load_user_data
MODEL = "EleutherAI/pythia-160m"
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL); tok.pad_token = tok.eos_token
    data = load_user_data(ROOT, tok, seq_len=256, dataset="graded_o1800")
    for lam in (0.0, 1.0):
        cfg = E3Config(lam=lam, seed=0, steps=1200, lr=2.5e-4, eps_a=8.0, eps_b=64.0,
                       C=4.0, dataset="graded_o1800", model_name=MODEL,
                       target_modules=("query_key_value",))
        print(f"=== {cfg.tag} ===", flush=True)
        m = run(cfg, data, device)
        print(f"  noise={m['noise']:.4f} clip={m['history'][-1]['clip_frac']:.2f} "
              f"done {m['total_seconds']/60:.1f}min", flush=True)
