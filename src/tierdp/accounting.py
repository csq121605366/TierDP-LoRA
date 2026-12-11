"""逐档用户级隐私会计。

机制设定（与 `docs/research-plan-v1.md` §2.2 一致）
------------------------------------------------
每步对用户 i 独立做 Poisson 采样（概率 q_i）；用户内部聚合后把**整条 LoRA
梯度向量**裁剪到 C_i，乘以事前固定的权重 w_i，全体求和后加共同高斯噪声
N(0, s^2 I)，再按事前固定的公开因子归一化。

对用户 i 而言，删去其全部记录只改变它自己那一项的分布，因此它的单步保证
恰好是 **Poisson 采样高斯机制（PSGM）**：

    采样率  q_i
    噪声倍率 sigma_i = s / (w_i C_i)      （噪声标准差除以敏感度）
    每步隐私支出率 kappa_i = q_i w_i C_i / s = q_i / sigma_i

本模块提供：
  * 精确整数阶 RDP（闭式二项展开）
  * RDP -> (eps, delta) 标准转换
  * 给定 (eps, delta, T, q) 反解 kappa 上限 K_i
  * dp-accounting 的 PLD 独立实现，用作交叉核验
  * 数值积分的 RDP，用作闭式实现的单元测试基准
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable, Sequence

import numpy as np
from scipy.special import gammaln, logsumexp

__all__ = [
    "default_alphas",
    "rdp_psgm",
    "rdp_gaussian",
    "rdp_numeric",
    "rdp_to_eps",
    "eps_psgm",
    "kappa_for_eps",
    "sigma_for_kappa",
    "tier_table",
    "eps_pld",
    "AccountantConfig",
]


# --------------------------------------------------------------------------
# 阶数网格
# --------------------------------------------------------------------------

@lru_cache(maxsize=8)
def default_alphas(max_order: int = 512) -> tuple[int, ...]:
    """整数阶 RDP 网格。PSGM 的闭式只在整数阶成立，故只用整数。"""
    return tuple(range(2, max_order + 1))


@lru_cache(maxsize=8)
def _log_binom_table(max_order: int) -> tuple[np.ndarray, ...]:
    """预计算每个整数阶的二项系数对数，避免重复调用 gammaln。"""
    out = []
    for a in range(2, max_order + 1):
        k = np.arange(a + 1, dtype=np.float64)
        out.append(gammaln(a + 1.0) - gammaln(k + 1.0) - gammaln(a - k + 1.0))
    return tuple(out)


# --------------------------------------------------------------------------
# 单步 RDP
# --------------------------------------------------------------------------

def rdp_gaussian(sigma: float, alpha: int) -> float:
    """高斯机制（q=1）的精确 RDP：alpha / (2 sigma^2)。"""
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    return alpha / (2.0 * sigma * sigma)


def rdp_psgm(q: float, sigma: float, alpha: int, max_order: int = 512) -> float:
    """Poisson 采样高斯机制在整数阶 alpha 上的精确 RDP。

    对 q=1 退化为普通高斯机制。公式见 Mironov et al. (2019) 与
    Zhu & Wang 的采样放大分析；此处直接对二项混合做 log-sum-exp。
    """
    if not (0.0 <= q <= 1.0):
        raise ValueError(f"q must be in [0,1], got {q}")
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    if alpha < 2:
        raise ValueError("alpha must be >= 2")
    if max_order < alpha:
        max_order = alpha
    if q == 0.0:
        return 0.0
    if q == 1.0:
        return rdp_gaussian(sigma, alpha)

    log_binom = _log_binom_table(max_order)[alpha - 2]
    k = np.arange(alpha + 1, dtype=np.float64)
    log_terms = (
        log_binom
        + k * np.log(q)
        + (alpha - k) * np.log1p(-q)
        + (k * k - k) / (2.0 * sigma * sigma)
    )
    return float(logsumexp(log_terms) / (alpha - 1))


def rdp_vector(
    q: float, sigma: float, alphas: Sequence[int] | None = None
) -> np.ndarray:
    """一次算完整条阶数网格的 RDP，供转换与反解复用。"""
    alphas = tuple(alphas) if alphas is not None else default_alphas()
    max_order = max(alphas)
    return np.array([rdp_psgm(q, sigma, int(a), max_order) for a in alphas])


def rdp_numeric(q: float, sigma: float, alpha: int, n_grid: int = 20001) -> float:
    """数值积分版本的单步 RDP，仅用于验证闭式实现。

    P = q N(1, sigma^2) + (1-q) N(0, sigma^2),  Q = N(0, sigma^2)，
    D_alpha(P||Q) = 1/(alpha-1) log ∫ p(z)^alpha q(z)^(1-alpha) dz。
    """
    if alpha <= 1.0:
        raise ValueError("alpha must be > 1")
    lo, hi = -10.0 * sigma - 1.0, 10.0 * sigma + 2.0
    z = np.linspace(lo, hi, n_grid)
    log_n0 = -0.5 * (z / sigma) ** 2 - np.log(sigma * np.sqrt(2 * np.pi))
    log_n1 = -0.5 * ((z - 1.0) / sigma) ** 2 - np.log(sigma * np.sqrt(2 * np.pi))
    # log p(z) 用 logaddexp 组合混合成分
    log_p = np.logaddexp(np.log(q) + log_n1, np.log1p(-q) + log_n0)
    log_integrand = alpha * log_p + (1 - alpha) * log_n0
    dx = z[1] - z[0]
    log_int = logsumexp(log_integrand) + np.log(dx)
    return float(log_int / (alpha - 1))


# --------------------------------------------------------------------------
# RDP -> (eps, delta)
# --------------------------------------------------------------------------

def rdp_to_eps(
    rdp: np.ndarray,
    alphas: Sequence[int],
    delta: float,
    return_order: bool = False,
    mode: str = "improved",
):
    """RDP -> (eps, delta) 转换。

    mode="standard"：eps = min_alpha [ R_alpha + log(1/delta)/(alpha-1) ]
    mode="improved"：Balle et al. (2020) 的改进转换，同阶数下更紧：
        eps = min_alpha [ R_alpha + log((alpha-1)/alpha)
                          - (log delta + log alpha)/(alpha-1) ]
    """
    if not (0.0 < delta < 1.0):
        raise ValueError("delta must be in (0,1)")
    alphas = np.asarray(alphas, dtype=np.float64)
    rdp = np.asarray(rdp, dtype=np.float64)
    mask = np.isfinite(rdp)
    if not mask.any():
        raise ValueError("all RDP values are non-finite")
    a = alphas[mask]
    r = rdp[mask]
    if mode == "standard":
        eps = r + np.log(1.0 / delta) / (a - 1.0)
    elif mode == "improved":
        eps = r + np.log((a - 1.0) / a) - (np.log(delta) + np.log(a)) / (a - 1.0)
    else:
        raise ValueError(f"unknown mode {mode!r}")
    j = int(np.argmin(eps))
    if return_order:
        return float(eps[j]), float(a[j])
    return float(eps[j])


def eps_psgm(
    q: float,
    sigma: float,
    steps: int,
    delta: float,
    alphas: Sequence[int] | None = None,
    return_order: bool = False,
    mode: str = "improved",
):
    """T 步同参数组合后的 (eps, delta)。"""
    alphas = tuple(alphas) if alphas is not None else default_alphas()
    rdp_t = steps * rdp_vector(q, sigma, alphas)
    if return_order:
        return rdp_to_eps(rdp_t, alphas, delta, return_order=True, mode=mode)
    return rdp_to_eps(rdp_t, alphas, delta, mode=mode)


# --------------------------------------------------------------------------
# 由预算反解 kappa
# --------------------------------------------------------------------------

def sigma_for_kappa(q: float, kappa: float) -> float:
    """sigma = q / kappa（因为 kappa = q/sigma）。"""
    if kappa <= 0:
        raise ValueError("kappa must be positive")
    return q / kappa


def kappa_for_eps(
    q: float,
    eps: float,
    delta: float,
    steps: int,
    alphas: Sequence[int] | None = None,
    kappa_lo: float = 1e-10,
    kappa_hi: float = 1.0,
    tol: float = 1e-10,
) -> float:
    """给定 (q, eps, delta, T)，二分求最大可行的 kappa_i = q_i w_i C_i / s。

    eps 关于 kappa 单调递增，故二分成立。
    """
    alphas = tuple(alphas) if alphas is not None else default_alphas()

    def eps_at(kappa: float) -> float:
        sig = sigma_for_kappa(q, kappa)
        return eps_psgm(q, sig, steps, delta, alphas)

    if eps_at(kappa_hi) < eps:
        raise ValueError(
            f"budget eps={eps} not reachable within kappa_hi={kappa_hi}"
        )
    if eps_at(kappa_lo) > eps:
        raise ValueError("kappa_lo already exceeds budget; eps too small")

    lo, hi = kappa_lo, kappa_hi
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if eps_at(mid) <= eps:
            lo = mid
        else:
            hi = mid
        if hi - lo <= tol * max(1.0, lo):
            break
    return lo


@dataclass(frozen=True)
class AccountantConfig:
    """一组会计参数。"""

    delta: float
    steps: int
    max_order: int = 512

    @property
    def alphas(self) -> tuple[int, ...]:
        return default_alphas(self.max_order)


def tier_table(
    qs: Sequence[float],
    epsilons: Sequence[float],
    cfg: AccountantConfig,
) -> list[dict]:
    """逐档反解 K_i，并回代核验 eps_hat <= eps_i。

    返回每个档位的字典：q, eps_target, kappa_max, sigma_at_kappa,
    eps_hat, alpha_star, slack_ratio。
    """
    if len(qs) != len(epsilons):
        raise ValueError("qs and epsilons must have the same length")
    rows = []
    for q, eps in zip(qs, epsilons):
        k = kappa_for_eps(q, eps, cfg.delta, cfg.steps, cfg.alphas)
        sig = sigma_for_kappa(q, k)
        eps_hat, a_star = eps_psgm(
            q, sig, cfg.steps, cfg.delta, cfg.alphas, return_order=True
        )
        rows.append(
            dict(
                q=q,
                eps_target=eps,
                kappa_max=k,
                sigma_at_kappa=sig,
                eps_hat=eps_hat,
                alpha_star=a_star,
                slack_ratio=eps_hat / eps,
            )
        )
    return rows


# --------------------------------------------------------------------------
# 独立实现：dp-accounting 的 PLD / RDP
# --------------------------------------------------------------------------

def eps_pld(q: float, sigma: float, steps: int, delta: float) -> float:
    """用 Google dp-accounting 的 PLD 会计给出 eps，作为独立交叉核验。

    PLD 通常比整数阶 RDP 更紧，故应满足 eps_pld <= eps_rdp（在相同 delta 下）。
    """
    from dp_accounting import dp_event, pld

    event = dp_event.PoissonSampledDpEvent(q, dp_event.GaussianDpEvent(sigma))
    if steps > 1:
        event = dp_event.SelfComposedDpEvent(event, steps)
    acc = pld.PLDAccountant()
    acc.compose(event)
    return float(acc.get_epsilon(delta))


def eps_dp_accounting_rdp(q: float, sigma: float, steps: int, delta: float) -> float:
    """dp-accounting 自带的 RDP 会计，用作第二重交叉核验。"""
    from dp_accounting import dp_event, rdp

    event = dp_event.PoissonSampledDpEvent(q, dp_event.GaussianDpEvent(sigma))
    if steps > 1:
        event = dp_event.SelfComposedDpEvent(event, steps)
    acc = rdp.RdpAccountant()
    acc.compose(event)
    return float(acc.get_epsilon(delta))
