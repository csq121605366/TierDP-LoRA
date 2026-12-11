"""M2：逐用户裁剪/加权机制的正确性测试。

用一个小线性模型做黄金参照：逐用户用 autograd.grad 单独求梯度，
再手工裁剪、加权、求和，与 dp_step 的输出逐位比较。
"""

from __future__ import annotations

import torch

from tierdp.mechanism import FlatParams, dp_step


class ToyModel(torch.nn.Module):
    def __init__(self, d_in: int = 4):
        super().__init__()
        self.w = torch.nn.Linear(d_in, 1, bias=True)

    def loss_on(self, batch):
        x, y = batch["x"], batch["y"]
        return ((self.w(x) - y) ** 2).mean()


def _reference(model, batches, weights, C, params):
    """独立路径：autograd.grad 逐用户求梯度后手工裁剪加权。"""
    total = None
    for batch, w in zip(batches, weights):
        grads = torch.autograd.grad(model.loss_on(batch), params, retain_graph=False)
        g = torch.cat([x.reshape(-1) for x in grads])
        n = g.norm()
        scale = min(1.0, C / (n + 1e-12))
        contrib = w * scale * g
        total = contrib if total is None else total + contrib
    return total


def _make_data(n_users=3, n_ex=2, d=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [
        dict(
            x=torch.randn(n_ex, d, generator=g),
            y=torch.randn(n_ex, 1, generator=g),
        )
        for _ in range(n_users)
    ]


def test_dp_step_matches_reference():
    torch.manual_seed(0)
    model = ToyModel(4)
    params = [p for p in model.parameters() if p.requires_grad]
    flat = FlatParams(params)
    batches = _make_data()
    weights = [0.5, 0.3, 0.2]
    C = 0.7

    model.zero_grad(set_to_none=True)
    dp_step(model, flat, batches, weights, C, noise_std=0.0, loss_fn=model.loss_on)
    got = flat.flatten_grads().detach().clone()

    ref = _reference(model, batches, weights, C, params)
    assert torch.allclose(got, ref, atol=1e-6)


def test_noise_matches_scale():
    torch.manual_seed(0)
    model = ToyModel(200)
    params = [p for p in model.parameters() if p.requires_grad]
    flat = FlatParams(params)
    batches = _make_data(d=200)
    weights = [1.0 / 3] * 3

    gen = torch.Generator().manual_seed(1)
    model.zero_grad(set_to_none=True)
    dp_step(model, flat, batches, weights, 1e9, noise_std=0.1,
            gen=gen, loss_fn=model.loss_on)
    noisy = flat.flatten_grads().detach().clone()

    model.zero_grad(set_to_none=True)
    dp_step(model, flat, batches, weights, 1e9, noise_std=0.0,
            loss_fn=model.loss_on)
    clean = flat.flatten_grads().detach().clone()

    diff = (noisy - clean)
    assert diff.numel() == flat.total
    # 每条坐标的噪声应接近 N(0, 0.1^2)
    assert abs(float(diff.std()) - 0.1) < 0.03


def test_per_user_sensitivity_bound():
    """改变一个用户的全部数据，累加向量的变化不超过 w_i * C。"""
    torch.manual_seed(0)
    model = ToyModel(4)
    params = [p for p in model.parameters() if p.requires_grad]
    flat = FlatParams(params)
    batches = _make_data()
    weights = [0.6, 0.3, 0.1]
    C = 1.0

    model.zero_grad(set_to_none=True)
    dp_step(model, flat, batches, weights, C, 0.0, loss_fn=model.loss_on)
    a = flat.flatten_grads().detach().clone()

    batches2 = [dict(b) for b in batches]
    batches2[0] = dict(x=batches[0]["x"] * 3.0 + 1.0, y=batches[0]["y"] - 2.0)
    model.zero_grad(set_to_none=True)
    dp_step(model, flat, batches2, weights, C, 0.0, loss_fn=model.loss_on)
    b = flat.flatten_grads().detach().clone()

    delta = float((a - b).norm())
    # 用户 0 的贡献被裁剪到 C，权重 w0；两项之差最多 2*w0*C
    assert delta <= 2 * weights[0] * C * (1 + 1e-5)


def test_clipping_actually_binds():
    torch.manual_seed(0)
    model = ToyModel(4)
    params = [p for p in model.parameters() if p.requires_grad]
    flat = FlatParams(params)
    batches = _make_data()
    diag = dp_step(model, flat, batches, [1 / 3] * 3, C=1e-4, noise_std=0.0,
                   loss_fn=model.loss_on)
    assert all(diag.clipped)
    # 每个用户贡献的范数不超过 C，总和不超过 3C
    assert float(flat.flatten_grads().norm()) <= 3 * 1e-4 + 1e-9
