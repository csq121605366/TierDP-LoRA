"""启动"预算与领域相关"的 E3b 小网格：λ ∈ {0,1} × 2 种子。"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from e3_main import run_grid  # noqa: E402

if __name__ == "__main__":
    run_grid([0.0, 1.0], [0, 1], 2000, 1e-3, 8.0, 64.0, dataset="domain")
