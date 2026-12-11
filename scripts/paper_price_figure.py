"""论文图 1：把严格组份额从最优拉到均分所需的噪声放大倍数 Phi(λ)。

两组等规模，预算 (8, 64)，T=1200，q=0.1，C=1。
"""

from __future__ import annotations

import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tierdp.accounting import AccountantConfig, kappa_for_eps  # noqa: E402

OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

Q, DELTA, T = 0.1, 1e-5, 1200


def main() -> None:
    acc = AccountantConfig(delta=DELTA, steps=T)
    K_A = kappa_for_eps(Q, 8.0, DELTA, T, acc.alphas)
    K_B = kappa_for_eps(Q, 64.0, DELTA, T, acc.alphas)
    K = np.array([K_A, K_B])
    C = np.ones(2)

    lams = np.linspace(0.0, 1.0, 201)
    rho_opt = K / K.sum()
    phi = []
    for lam in lams:
        rho = (1 - lam) * rho_opt + lam / 2
        phi.append(float(K.sum() * np.max(rho * C / K)))
    phi = np.array(phi)

    measured = 0.2357 / 0.1152          # E4 实测 s(λ=1)/s(λ=0)
    fig, ax = plt.subplots(figsize=(4.6, 3.1))
    ax.plot(lams, phi, color="#1f77b4", lw=2)
    ax.scatter([0, 1], [phi[0], phi[-1]], color="#1f77b4", zorder=3, s=28)
    ax.scatter([1], [measured], marker="x", color="#d62728", zorder=4, s=60)
    ax.annotate(f"$\\Phi(1)={phi[-1]:.2f}$", (1, phi[-1]), xytext=(-95, 10),
                textcoords="offset points", fontsize=9)
    ax.annotate(f"measured {measured:.2f}", (1, measured), xytext=(-88, -16),
                textcoords="offset points", fontsize=8, color="#d62728")
    ax.axhline(1.0, color="k", lw=0.7, ls=":")
    ax.set_xlabel("$\\lambda$  (0 = cheapest allocation, 1 = equal shares)")
    ax.set_ylabel("noise multiplier $\\Phi(\\rho_\\lambda)$")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0.95, max(phi) * 1.12)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "price_curve.png", dpi=220)
    print(f"K=({K_A:.5f},{K_B:.5f})  Phi(1)={phi[-1]:.3f}  measured={measured:.3f}")


if __name__ == "__main__":
    main()
