"""M1：分配与前沿模块的单测。

每条测试对应 theory-m1.md 的一个命题。
"""

from __future__ import annotations

import numpy as np
import pytest

from tierdp.allocation import (
    TierSpec,
    InfluenceTable,
    lambda_for_group_share,
    noise_std,
    price,
    rho_lambda,
    rho_optimal,
    snr,
    snr_max,
)
from tierdp.accounting import AccountantConfig


K = np.array([0.008, 0.0145, 0.0265, 0.046])
C = np.ones(4)


def test_optimal_allocation_binds_all_constraints():
    rho = rho_optimal(K, C)
    assert rho.sum() == pytest.approx(1.0)
    # 定理 1：所有约束同时取等
    kappa = rho * C / K
    assert np.allclose(kappa, kappa[0])


def test_optimal_allocation_attains_max_snr():
    rho = rho_optimal(K, C)
    assert snr(rho, K, C) == pytest.approx(snr_max(K, C))
    assert price(rho, K, C) == pytest.approx(1.0)


def test_any_other_allocation_has_lower_snr():
    rng = np.random.default_rng(0)
    for _ in range(50):
        x = rng.random(4)
        rho = x / x.sum()
        assert snr(rho, K, C) <= snr_max(K, C) * (1 + 1e-12)


def test_price_increases_toward_equal_share():
    prices = [price(rho_lambda(K, C, l), K, C) for l in np.linspace(0, 1, 11)]
    assert prices == sorted(prices)
    assert prices[0] == pytest.approx(1.0)


def test_equal_share_price_equals_max_ratio():
    rho = rho_lambda(K, C, 1.0)
    expected = float(np.max(0.25 * C / K) * np.sum(K / C))
    assert price(rho, K, C) == pytest.approx(expected)
    # 等价写法：Phi = (1/N) / rho_cap_strictest
    cap = rho_optimal(K, C)
    assert expected == pytest.approx(0.25 / cap.min())


def test_lambda_family_monotone_group_share():
    shares = [rho_lambda(K, C, l)[:2].sum() for l in np.linspace(0, 1, 11)]
    assert shares == sorted(shares)


def test_lambda_for_group_share_roundtrip():
    groups = np.array([0, 0, 1, 1])
    target = 0.40
    lam = lambda_for_group_share(K, C, groups, 0, target)
    rho = rho_lambda(K, C, lam)
    assert rho[groups == 0].sum() == pytest.approx(target)


def test_unreachable_target_raises():
    groups = np.array([0, 0, 1, 1])
    with pytest.raises(ValueError):
        lambda_for_group_share(K, C, groups, 0, 0.95)


def test_noise_std_scales_with_signal():
    rho = rho_lambda(K, C, 0.3)
    s1 = noise_std(rho, K, C, total_signal=1.0)
    s2 = noise_std(rho, K, C, total_signal=2.0)
    assert s2 == pytest.approx(2 * s1)


def test_full_compensation_matches_uniform_min_budget_at_share_level():
    """推论 1 的份额层面：λ=1 与全员 K_min 给出同一均匀份额。"""
    rho_full = rho_lambda(K, C, 1.0)
    rho_min = rho_optimal(np.full(4, K.min()), C)
    assert np.allclose(rho_full, rho_min)


def test_influence_table_shares_sum_to_one():
    specs = [
        TierSpec(eps=1.0, q=0.1, C=1.0, n_users=20),
        TierSpec(eps=8.0, q=0.1, C=1.0, n_users=20),
    ]
    t = InfluenceTable(specs, AccountantConfig(delta=1e-5, steps=1000))
    for lam in (0.0, 0.5, 1.0):
        info = t.at(lam)
        assert info["rho"].sum() == pytest.approx(1.0)
        assert sum(info["group_shares"].values()) == pytest.approx(1.0)
