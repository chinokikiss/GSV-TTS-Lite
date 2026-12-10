"""Minimal, numerically compatible RoPE/XPos primitives for the V5 DiT.

The implementation intentionally mirrors the small subset of x-transformers
used by this project. It keeps the same buffer names and tensor arithmetic so
existing checkpoints and FP16 inference remain compatible.
"""

from collections import OrderedDict
from threading import RLock

import torch
from torch import nn


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    paired = x.reshape(*x.shape[:-1], -1, 2)
    first, second = paired.unbind(dim=-1)
    return torch.stack((-second, first), dim=-1).flatten(-2)


def _apply_rotary_with_trig(
    tensor: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    scale=1.0,
    inverse: bool = False,
) -> torch.Tensor:
    with torch.autocast(tensor.device.type, enabled=False):
        original_dtype = tensor.dtype
        seq_len = tensor.shape[-2]
        cos = cos[:, -seq_len:, :]
        sin = sin[:, -seq_len:, :]
        if isinstance(scale, torch.Tensor):
            scale = scale[:, -seq_len:, :]

        if tensor.ndim == 4 and cos.ndim == 3:
            cos = cos.unsqueeze(1)
            sin = sin.unsqueeze(1)
            if isinstance(scale, torch.Tensor):
                scale = scale.unsqueeze(1)

        rotary_dim = cos.shape[-1]
        rotating, unrotated = tensor[..., :rotary_dim], tensor[..., rotary_dim:]

        # Multiplication by scalar 1.0 is an identity; skip the two extra kernels.
        if not isinstance(scale, torch.Tensor) and scale == 1.0:
            scaled_cos, scaled_sin = cos, sin
        else:
            scaled_cos = cos * scale
            scaled_sin = sin * scale

        if inverse:
            scaled_sin = -scaled_sin

        rotated = rotating * scaled_cos + _rotate_half(rotating) * scaled_sin
        return torch.cat((rotated, unrotated), dim=-1).type(original_dtype)


def apply_rotary_pos_emb(
    tensor: torch.Tensor,
    freqs: torch.Tensor,
    scale=1.0,
    inverse: bool = False,
) -> torch.Tensor:
    """Apply RoPE to a tensor, matching x-transformers' public operation."""
    with torch.autocast(tensor.device.type, enabled=False):
        return _apply_rotary_with_trig(tensor, freqs.cos(), freqs.sin(), scale, inverse)


def apply_rotary_pos_emb_qk(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    query_scale=1.0,
    key_scale=1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate Q/K while sharing one cos/sin evaluation across both tensors."""
    return (
        _apply_rotary_with_trig(query, cos, sin, query_scale),
        _apply_rotary_with_trig(key, cos, sin, key_scale),
    )


class RotaryEmbedding(nn.Module):
    """RoPE/XPos embedding with a small bounded cos/sin cache."""

    def __init__(
        self,
        dim: int,
        use_xpos: bool = False,
        scale_base: float = 512,
        interpolation_factor: float = 1.0,
        base: float = 10000,
        base_rescale_factor: float = 1.0,
        cache_max_entries: int = 8,
    ):
        super().__init__()
        base *= base_rescale_factor ** (dim / (dim - 2))
        inv_freq = 1.0 / (
            base ** (torch.arange(0, dim, 2).float() / dim)
        )
        self.register_buffer("inv_freq", inv_freq)

        if interpolation_factor < 1.0:
            raise ValueError("interpolation_factor must be >= 1.0")
        self.interpolation_factor = interpolation_factor

        if not use_xpos:
            self.register_buffer("scale", None)
        else:
            scale = (torch.arange(0, dim, 2) + 0.4 * dim) / (1.4 * dim)
            self.scale_base = scale_base
            self.register_buffer("scale", scale)

        self._cache_max_entries = max(1, int(cache_max_entries))
        self._trig_cache = OrderedDict()
        self._cache_lock = RLock()

    def clear_cache(self) -> None:
        with self._cache_lock:
            self._trig_cache.clear()

    def _apply(self, fn, recurse=True):
        self.clear_cache()
        result = super()._apply(fn, recurse=recurse)
        self.clear_cache()
        return result

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        self.clear_cache()
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        self.clear_cache()

    def forward_from_seq_len(self, seq_len: int):
        positions = torch.arange(seq_len, device=self.inv_freq.device)
        return self.forward(positions)

    def forward_cos_sin_from_seq_len(self, seq_len: int):
        """Return cached (cos, sin, xpos_scale) for all DiT blocks to share."""
        key = (
            int(seq_len),
            self.inv_freq.device.type,
            self.inv_freq.device.index,
            self.inv_freq.dtype,
        )
        with self._cache_lock:
            cached = self._trig_cache.get(key)
            if cached is not None:
                self._trig_cache.move_to_end(key)
                return cached

            freqs, scale = self.forward_from_seq_len(seq_len)
            with torch.autocast(self.inv_freq.device.type, enabled=False):
                cos = freqs.cos()
                sin = freqs.sin()
            cached = (cos, sin, scale)
            self._trig_cache[key] = cached
            while len(self._trig_cache) > self._cache_max_entries:
                self._trig_cache.popitem(last=False)
            return cached

    def forward(self, positions: torch.Tensor, offset: int = 0):
        # offset is retained for API compatibility with x-transformers; the
        # upstream implementation used by this project does not apply it.
        del offset
        with torch.autocast(positions.device.type, enabled=False):
            max_pos = positions.max() + 1
            if positions.ndim == 1:
                positions = positions.unsqueeze(0)

            freqs = torch.einsum(
                "b i , j -> b i j",
                positions.type_as(self.inv_freq),
                self.inv_freq,
            ) / self.interpolation_factor
            freqs = torch.stack((freqs, freqs), dim=-1).flatten(-2)

            if self.scale is None:
                return freqs, 1.0

            power = (positions - (max_pos // 2)) / self.scale_base
            scale = self.scale ** power.unsqueeze(-1)
            scale = torch.stack((scale, scale), dim=-1).flatten(-2)
            return freqs, scale
