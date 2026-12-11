"""影响份额的分配与前沿计算。

记号（与 theory-m1.md 一致）
--------------------------
* μ_i = q_i w_i            期望贡献权重
* ρ_i = μ_i / Σ_j μ_j      影响份额
* C_i                      逐用户裁剪阈值
* K_i = K(ε_i, q_i, T, δ)  逐档会计给出的每步支出率上限
* s                        归一化后输出的噪声标准差（Σμ 归一化为 1 时即 μ 尺度）

核心事实（定理 1）：约束是 ρ_i C_i ≤ s K_i。因此对任意可行分配，

    ρ_i ≤ K_i / (C_i · Σ_j K_j/C_j),

最优分配 ρ_i ∝ K_i/C_i 让所有约束同时取等。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .accounting import AccountantConfig, kappa_for_eps

__all__ = [
    "TierSpec",
    "kappa_profile",
    "rho_optimal",
    "rho_cap",
    "snr_max",
    "snr",
    "price",
    "rho_lambda",
    "lambda_for_group_share",
    "noise_std",
    "group_share",
    "InfluenceTable",
]


@dataclass(frozen=True)
class TierSpec:
    """一个预算档。"""

    eps: float
    q: float
    C: float = 1.0
    n_users: int = 1


def kappa_profile(
    specs: Sequence[TierSpec], cfg: AccountantConfig
) -> np.ndarray:
    """逐档反解 K_i，并按档位用户数展开到每个用户。"""
    ks = []
    for sp in specs:
        k = kappa_for_eps(sp.q, sp.eps, cfg.delta, cfg.steps, cfg.alphas)
        ks.extend([k] * sp.n_users)
    return np.asarray(ks, dtype=np.float64)


def _expand(specs: Sequence[TierSpec], attr: str) -> np.ndarray:
    return np.concatenate(
        [np.full(sp.n_users, getattr(sp, attr), dtype=np.float64) for sp in specs]
    )


def rho_optimal(K: np.ndarray, C: np.ndarray) -> np.ndarray:
    """信噪比最优的影响份额：ρ_i ∝ K_i/C_i。"""
    a = K / C
    return a / a.sum()


def rho_cap(K: np.ndarray, C: np.ndarray) -> np.ndarray:
    """每个用户自身的份额上限 ρ_i^cap = (K_i/C_i)/Σ(K_j/C_j)。"""
    return rho_optimal(K, C)


def group_share(rho: np.ndarray, groups: np.ndarray, g: int) -> float:
    return float(rho[groups == g].sum())


def rho_group_cap(K: np.ndarray, C: np.ndarray, groups: np.ndarray) -> dict[int, float]:
    cap = rho_cap(K, C)
    return {int(g): float(cap[groups == g].sum()) for g in np.unique(groups)}


def snr_max(K: np.ndarray, C: np.ndarray) -> float:
    """最大可实现信噪比：Σ_i K_i/C_i。"""
    return float((K / C).sum())


def snr(rho: np.ndarray, K: np.ndarray, C: np.ndarray) -> float:
    """给定份额的可实现信噪比：1 / max_i(ρ_i C_i / K_i)。"""
    return float(1.0 / np.max(rho * C / K))


def price(rho: np.ndarray, K: np.ndarray, C: np.ndarray) -> float:
    """相对最优分配的信噪比损失倍数（噪声需放大的倍数）。"""
    return snr_max(K, C) / snr(rho, K, C)


def noise_std(rho: np.ndarray, K: np.ndarray, C: np.ndarray, total_signal: float = 1.0) -> float:
    """让该份额可行的最小噪声标准差（在 Σμ = total_signal 的尺度上）。"""
    return float(total_signal * np.max(rho * C / K))


def rho_lambda(K: np.ndarray, C: np.ndarray, lam: float) -> np.ndarray:
    """λ 单参数族：λ=0 取最优分配，λ=1 取人人等份额。"""
    if not (0.0 <= lam <= 1.0):
        raise ValueError("lambda must be in [0,1]")
    n = len(K)
    return (1.0 - lam) * rho_optimal(K, C) + lam / n


def lambda_for_group_share(
    K: np.ndarray,
    C: np.ndarray,
    groups: np.ndarray,
    g: int,
    target_share: float,
) -> float:
    """反解使组 g 份额等于 target 的 λ。不可达时抛 ValueError。"""
    rho0 = rho_optimal(K, C)
    n = len(K)
    n_g = int((groups == g).sum())
    base = float(rho0[groups == g].sum())
    equal = n_g / n
    if equal == base:
        raise ValueError("degenerate: optimal share already equals equal share")
    lam = (target_share - base) / (equal - base)
    if not (-1e-9 <= lam <= 1.0 + 1e-9):
        raise ValueError(
            f"target share {target_share} unreachable: "
            f"range is [{min(base, equal):.4f}, {max(base, equal):.4f}]"
        )
    return float(np.clip(lam, 0.0, 1.0))


class InfluenceTable:
    """把一组档位规格转成逐用户的 (K, C, ρ(λ)) 与组级诊断。"""

    def __init__(self, specs: Sequence[TierSpec], cfg: AccountantConfig):
        self.specs = list(specs)
        self.cfg = cfg
        self.K = kappa_profile(specs, cfg)
        self.C = _expand(specs, "C")
        self.q = _expand(specs, "q")
        self.eps = _expand(specs, "eps")
        self.groups = np.concatenate(
            [np.full(sp.n_users, g, dtype=int) for g, sp in enumerate(specs)]
        )

    def at(self, lam: float) -> dict:
        rho = rho_lambda(self.K, self.C, lam)
        s = noise_std(rho, self.K, self.C)
        return dict(
            lam=lam,
            rho=rho,
            noise=s,
            snr=snr(rho, self.K, self.C),
            price=price(rho, self.K, self.C),
            group_shares={
                int(g): group_share(rho, self.groups, g)
                for g in np.unique(self.groups)
            },
        )

    def sweep(self, lams: Sequence[float]) -> list[dict]:
        return [self.at(l) for l in lams]
