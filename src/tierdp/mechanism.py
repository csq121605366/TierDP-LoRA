"""逐用户裁剪、加权与加噪的机制实现。

对应 `docs/theory-m1.md` §1.2：
  1. 独立以 q_i 抽用户；
  2. 用户内聚合一份小批量梯度；
  3. 把整条 LoRA 梯度向量裁剪到 C_i；
  4. 乘事前固定权重 w_i = rho_i / q_i，求和；
  5. 加共同高斯噪声 N(0, s^2)，按 Σrho = 1 归一化后更新。

实现方式是最朴素的"逐用户反向"，作为 ghost clipping 的正确性基准。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

__all__ = ["FlatParams", "StepDiagnostics", "dp_step", "evaluate"]


class FlatParams:
    """把可训练参数拼成一条扁平向量，便于计算整向量范数与加噪。"""

    def __init__(self, params: list[torch.nn.Parameter]):
        self.params = params
        self.sizes = [p.numel() for p in params]
        self.total = int(sum(self.sizes))

    def flatten_grads(self) -> torch.Tensor:
        return torch.cat([p.grad.reshape(-1) for p in self.params])

    def set_grads(self, flat: torch.Tensor) -> None:
        off = 0
        for p, n in zip(self.params, self.sizes):
            p.grad = flat[off:off + n].view_as(p).clone()
            off += n

    def clear_grads(self) -> None:
        for p in self.params:
            p.grad = None


@dataclass
class StepDiagnostics:
    losses: list[float] = field(default_factory=list)
    grad_norms: list[float] = field(default_factory=list)
    clipped: list[bool] = field(default_factory=list)
    n_selected: int = 0


def dp_step(
    model: torch.nn.Module,
    flat: FlatParams,
    batches: list[dict],
    weights: list[float],
    C: float,
    noise_std: float,
    gen: torch.Generator | None = None,
    loss_fn=None,
) -> StepDiagnostics:
    """一次机制步：逐用户反向、裁剪、加权求和、加噪，写入 p.grad。

    调用方负责在之后执行 optimizer.step() 并清零梯度。
    这里不抽样：传入的 batches 已经是抽中的用户。
    """
    accum = torch.zeros(flat.total, device=flat.params[0].device, dtype=flat.params[0].dtype)
    diag = StepDiagnostics(n_selected=len(batches))
    for batch, w in zip(batches, weights):
        model.zero_grad(set_to_none=True)
        if loss_fn is None:
            if "labels" not in batch:
                pad = batch.get("attention_mask", torch.ones_like(batch["input_ids"])) == 0
                batch = dict(batch, labels=batch["input_ids"].masked_fill(pad, -100))
            out = model(**batch)
            loss = out.loss
        else:
            loss = loss_fn(batch)
        loss.backward()
        g = flat.flatten_grads()
        norm = float(g.norm())
        scale = min(1.0, C / (norm + 1e-12))
        accum.add_(g, alpha=w * scale)
        diag.losses.append(float(loss.detach()))
        diag.grad_norms.append(norm)
        diag.clipped.append(norm > C)
    if noise_std > 0:
        noise = torch.randn(
            accum.shape, device=accum.device, dtype=accum.dtype, generator=gen
        )
        accum.add_(noise, alpha=noise_std)
    flat.set_grads(accum)
    return diag


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    ids: dict[str, torch.Tensor],
    masks: dict[str, torch.Tensor],
    users: list[str],
    batch_size: int = 8,
) -> dict[str, float]:
    """逐用户 teacher-forcing 平均损失。"""
    model.eval()
    dev = next(model.parameters()).device
    out: dict[str, float] = {}
    for u in users:
        x, m = ids[u], masks[u]
        total_loss, total_tok = 0.0, 0.0
        for i in range(0, len(x), batch_size):
            xb = x[i:i + batch_size].to(dev)
            mb = m[i:i + batch_size].to(dev)
            logits = model(input_ids=xb, attention_mask=mb).logits
            shift_logits = logits[:, :-1].contiguous()
            shift_labels = xb[:, 1:].contiguous()
            shift_mask = mb[:, 1:].contiguous()
            loss = torch.nn.functional.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                reduction="none",
            ).view(shift_labels.shape)
            total_loss += float((loss * shift_mask).sum())
            total_tok += float(shift_mask.sum())
        out[u] = total_loss / max(total_tok, 1.0)
    model.train()
    return out
