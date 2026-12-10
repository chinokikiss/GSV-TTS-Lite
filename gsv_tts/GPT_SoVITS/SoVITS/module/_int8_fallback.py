"""Pure-PyTorch fallback for the optional native V5 INT8 extension.

The native int8_ops package is an optional acceleration layer. When it is
not present, normal inference remains importable and uses PyTorch SDPA /
dequantized linear operations instead of failing at module import time.
"""

from __future__ import annotations

import torch
from torch.nn import functional as F


def is_available(device=None) -> bool:
    return False


def int8_attention(q, k, v, *, scale=None, attn_mask=None):
    return F.scaled_dot_product_attention(
        q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False, scale=scale
    )


def int8_linear(
    x, weight, weight_scale, bias=None, out_dtype=None, convrot=False,
    convrot_groupsize=256,
):
    if weight.dtype == torch.int8:
        scale = weight_scale.to(device=weight.device, dtype=torch.float32).reshape(-1, 1)
        if scale.shape[0] == 1 and weight.shape[0] != 1:
            scale = scale.expand(weight.shape[0], 1)
        weight = weight.to(torch.float32) * scale
    else:
        weight = weight.to(torch.float32)
    bias_fp32 = None if bias is None else bias.to(torch.float32)
    result = F.linear(x.to(torch.float32), weight, bias_fp32)
    return result.to(out_dtype or x.dtype)


def quantize_int8_convrot_weight(weight, group_size=256):
    if weight.ndim != 2:
        raise ValueError("INT8 weight must be a matrix")
    if group_size < 1 or group_size & (group_size - 1) or weight.shape[-1] % group_size:
        raise ValueError("group_size must be a positive power of two dividing input channels")
    value = weight.detach().to(torch.float32)
    scale = (value.abs().amax(dim=1, keepdim=True) / 127.0).clamp_min(1e-30)
    quantized = (value / scale).round().clamp(-127, 127).to(torch.int8)
    return quantized, scale.squeeze(-1)
