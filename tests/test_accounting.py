"""E0：会计单元测试。

覆盖四类核验：
  1. 闭式 RDP 与数值积分一致；
  2. 与 dp-accounting 的独立实现（RDP 与 PLD）一致/有序；
  3. 单调性、边界与组合；
  4. 逐档反解的往返一致性与预算不超支。
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from tierdp.accounting import (
    AccountantConfig,
    default_alphas,
    eps_dp_accounting_rdp,
    eps_pld,
    eps_psgm,
    kappa_for_eps,
    rdp_gaussian,
    rdp_numeric,
    rdp_psgm,
    rdp_to_eps,
    sigma_for_kappa,
    tier_table,
)


# ---------------------------------------------------------------- 闭式正确性

@pytest.mark.parametrize("q", [0.005, 0.01, 0.05, 0.2, 0.5])
@pytest.mark.parametrize("sigma", [0.8, 1.5, 3.0, 8.0])
@pytest.mark.parametrize("alpha", [2, 3, 4, 6])
def test_closed_form_matches_numeric(q, sigma, alpha):
    closed = rdp_psgm(q, sigma, alpha)
    numeric = rdp_numeric(q, sigma, alpha)
    assert closed == pytest.approx(numeric, rel=2e-3, abs=1e-9)


def test_gaussian_limit():
    for sigma in (1.0, 3.0, 10.0):
        for alpha in (2, 5, 10):
            assert rdp_psgm(1.0, sigma, alpha) == pytest.approx(
                alpha / (2 * sigma**2)
            )


def test_q_zero_gives_zero():
    for alpha in (2, 4):
        assert rdp_psgm(0.0, 5.0, alpha) == 0.0


# ---------------------------------------------------------------- 单调性

def test_monotone_in_q():
    alphas = default_alphas()
    prev = -np.inf
    for q in (0.001, 0.005, 0.01, 0.02, 0.05):
        e = eps_psgm(q, 10.0, 100, 1e-5, alphas)
        assert e >= prev
        prev = e


def test_monotone_in_sigma_and_steps():
    e_lo = eps_psgm(0.02, 4.0, 500, 1e-5)
    e_hi = eps_psgm(0.02, 8.0, 500, 1e-5)
    assert e_hi < e_lo
    assert eps_psgm(0.02, 4.0, 1000, 1e-5) > e_lo


# ---------------------------------------------------------------- kappa 不变性

def test_kappa_invariance_small_kappa():
    """固定 kappa，扫 q；在 kappa<=1e-3 时单步成本变化应小于 1%。"""
    alpha = 32
    for kappa in (3e-4, 1e-3):
        vals = []
        for q in (0.01, 0.05, 0.1, 0.3, 0.6, 1.0):
            sigma = sigma_for_kappa(q, kappa)
            if q == 1.0:
                vals.append(rdp_gaussian(sigma, alpha))
            else:
                vals.append(rdp_psgm(q, sigma, alpha))
        vals = np.array(vals)
        spread = vals.max() / vals.min()
        assert spread < 1.01, f"kappa={kappa}: spread={spread}"
        assert vals.min() == pytest.approx(alpha * kappa**2 / 2, rel=5e-3)


def test_kappa_invariance_breaks_at_large_kappa():
    """大 kappa 且极小采样率时，实际成本高于 alpha*kappa^2/2（保守方向）。"""
    alpha = 32
    kappa = 3e-3
    q = 0.01
    sigma = sigma_for_kappa(q, kappa)
    r = rdp_psgm(q, sigma, alpha)
    assert r > 1.05 * alpha * kappa**2 / 2


# ---------------------------------------------------------------- 与独立实现对比

@pytest.mark.parametrize("q,sigma", [(0.01, 5.0), (0.05, 4.0), (0.2, 8.0)])
def test_matches_dp_accounting_rdp(q, sigma):
    ours = eps_psgm(q, sigma, 50, 1e-5)
    theirs = eps_dp_accounting_rdp(q, sigma, 50, 1e-5)
    # 两者同为 RDP 路线。我们的阶数网格更宽（到 512），因此应不劣于对方；
    # 同时不应偏离一个数量级（否则说明某一方有数学错误）。
    assert ours <= theirs * 1.02
    assert ours >= theirs * 0.5


def test_improved_conversion_tighter_than_standard():
    q, sigma, steps, delta = 0.01, 5.0, 50, 1e-5
    alphas = default_alphas()
    rdp_t = steps * np.array([rdp_psgm(q, sigma, a) for a in alphas])
    std = rdp_to_eps(rdp_t, alphas, delta, mode="standard")
    imp = rdp_to_eps(rdp_t, alphas, delta, mode="improved")
    assert imp < std


@pytest.mark.parametrize("q,sigma", [(0.01, 5.0), (0.05, 4.0)])
def test_pld_is_tighter_than_rdp(q, sigma):
    rdp_eps = eps_psgm(q, sigma, 200, 1e-5)
    pld_eps = eps_pld(q, sigma, 200, 1e-5)
    assert pld_eps <= rdp_eps * 1.001


# ---------------------------------------------------------------- 反解与逐档

def test_solver_roundtrip():
    cfg = AccountantConfig(delta=1e-5, steps=500)
    for eps in (0.5, 1.0, 3.0, 8.0):
        k = kappa_for_eps(0.05, eps, cfg.delta, cfg.steps, cfg.alphas)
        eps_hat = eps_psgm(
            0.05, sigma_for_kappa(0.05, k), cfg.steps, cfg.delta, cfg.alphas
        )
        assert eps_hat == pytest.approx(eps, rel=1e-5)


def test_tier_table_respects_budgets():
    cfg = AccountantConfig(delta=1e-5, steps=1000)
    qs = [0.02, 0.02, 0.02, 0.02]
    epss = [1.0, 2.0, 4.0, 8.0]
    rows = tier_table(qs, epss, cfg)
    kappas = [r["kappa_max"] for r in rows]
    assert kappas == sorted(kappas), "更宽松的预算必须允许更大的 kappa"
    for r in rows:
        assert r["eps_hat"] <= r["eps_target"] * (1 + 1e-9)
        assert r["slack_ratio"] == pytest.approx(1.0, abs=1e-4)


def test_kappa_weakly_increasing_in_q():
    """固定预算时 kappa 上限随 q 弱增：采样放大恰好被权重放大的敏感度抵消，
    高阶修正略微偏向稠密采样（与 T6 一致）。"""
    cfg = AccountantConfig(delta=1e-5, steps=1000)
    ks = [
        kappa_for_eps(q, 2.0, cfg.delta, cfg.steps, cfg.alphas)
        for q in (0.02, 0.05, 0.1, 0.3, 0.6, 1.0)
    ]
    for a, b in zip(ks, ks[1:]):
        assert b >= a * 0.995, f"kappa 不应随 q 下降: {ks}"
    assert ks[-1] <= ks[0] * 2.0, "弱增，不应出现数量级差异"


def test_kappa_flat_in_large_sigma_regime():
    """当 sigma=q/kappa 较大（>=5）时，kappa 对 q 的依赖降到 10% 以内。"""
    cfg = AccountantConfig(delta=1e-5, steps=1000)
    k1 = kappa_for_eps(0.2, 2.0, cfg.delta, cfg.steps, cfg.alphas)
    k2 = kappa_for_eps(1.0, 2.0, cfg.delta, cfg.steps, cfg.alphas)
    assert abs(k2 / k1 - 1.0) < 0.1
