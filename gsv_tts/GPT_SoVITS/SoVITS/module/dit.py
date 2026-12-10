import logging
import threading
import weakref
from collections import OrderedDict

import torch
from torch import nn
from torch.nn import functional as F
from .rotary import RotaryEmbedding

from .dit_modules import (
    AdaLayerNormZero_Final,
    ConvNeXtV2Block,
    ConvPositionEmbedding,
    ConvRotInt8Linear,
    DiTBlock,
    Int8Linear,
    TimestepEmbedding,
    precompute_freqs_cis,
)
try:
    from .int8_ops import is_available as int8_ops_available
except ImportError:
    from ._int8_fallback import is_available as int8_ops_available

logger = logging.getLogger(__name__)


class TextEmbedding(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.register_buffer(
            "freqs_cis", precompute_freqs_cis(channels, 4096), persistent=False
        )
        self.text_blocks = nn.Sequential(
            *[ConvNeXtV2Block(channels, channels * 2) for _ in range(4)]
        )

    def forward(self, text, mask=None):
        if text.shape[1] <= self.freqs_cis.shape[0]:
            x = text + self.freqs_cis[: text.shape[1]].unsqueeze(0)
        else:
            positions = torch.arange(text.shape[1], device=text.device).clamp(max=4095)
            x = text + self.freqs_cis[positions].unsqueeze(0)
        if mask is None:
            return self.text_blocks(x)
        keep = mask[..., None]
        x = x.masked_fill(~keep, 0.0)
        for block in self.text_blocks:
            x = block(x, keep)
        return x


class InputEmbedding(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.proj = nn.Linear(100 * 2 + 512, channels)
        self.conv_pos_embed = ConvPositionEmbedding(channels)

    def forward(self, x, condition, text):
        x = self.proj(torch.cat((x, condition, text), dim=-1))
        return self.conv_pos_embed(x) + x


class DiT(nn.Module):
    def __init__(self, dim=1024, depth=22, heads=16):
        super().__init__()
        self.time_embed = TimestepEmbedding(dim)
        self.text_embed = TextEmbedding(512)
        self.input_embed = InputEmbedding(dim)
        self.rotary_embed = RotaryEmbedding(64)
        self.transformer_blocks = nn.ModuleList(
            [DiTBlock(dim, heads, 64, ff_mult=2) for _ in range(depth)]
        )
        self.norm_out = AdaLayerNormZero_Final(dim)
        self.proj_out = nn.Linear(dim, 100)
        self._modulation_cache_max_bytes = 64 * 2**20
        self._modulation_cache = OrderedDict()
        self._modulation_cache_lock = threading.RLock()
        self._modulation_cache_bytes = 0
        self._modulation_cache_hits = 0
        self._modulation_cache_misses = 0
        self._modulation_cache_evictions = 0
        self._modulation_cache_weight_signature = None
        self._inference_optimized = False
        self.runtime_generation = 0
        self._runtime_invalidators = []
        self._kitchen_backend = None
        self.register_load_state_dict_post_hook(self._on_load_state_dict)

    def optimize_for_inference(self, use_int8=True, convrot_group_size=256):
        if self._inference_optimized:
            return
        for block in self.transformer_blocks:
            block.attn.fuse_qkv()
        first_weight = self.transformer_blocks[0].attn.to_qkv.weight
        if (
            use_int8
            and first_weight.is_cuda
            and first_weight.dtype == torch.float16
            and int8_ops_available(first_weight.device)
        ):
            for block in self.transformer_blocks:
                block.attn.to_qkv = Int8Linear(block.attn.to_qkv)
                block.attn.to_out[0] = Int8Linear(block.attn.to_out[0])
                block.attn.use_int8_attention = True
                block.ff.ff[0][0] = ConvRotInt8Linear(block.ff.ff[0][0], convrot_group_size)
                block.ff.ff[2] = ConvRotInt8Linear(block.ff.ff[2], convrot_group_size)
            logger.info(
                f"V5 DiT optimizations enabled: Fused QKV, W8A8 Attn, FFN ConvRot G{convrot_group_size}, INT8 Attn."
            )
        elif use_int8:
            logger.info("V5 DiT optimizations enabled: Fused QKV (FP16 fallback; INT8 CUDA ops unavailable).")
        self._inference_optimized = True

    def _on_load_state_dict(self, module, incompatible_keys):
        self.invalidate_runtime()

    def invalidate_runtime(self):
        self.clear_modulation_cache()
        self.runtime_generation += 1
        for reference in self._runtime_invalidators:
            callback = reference()
            if callback is not None:
                callback()

    def add_runtime_invalidator(self, callback):
        self._runtime_invalidators.append(weakref.WeakMethod(callback))

    def _apply(self, fn, recurse=True):
        self.invalidate_runtime()
        return super()._apply(fn, recurse)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        if self._inference_optimized and prefix + "transformer_blocks.0.attn.to_q.weight" in state_dict:
            self.invalidate_runtime()
            parameter = next(self.time_embed.parameters())
            def linear(inputs, outputs, bias):
                layer = nn.Linear(inputs, outputs, bias=bias, device="meta", dtype=parameter.dtype)
                return layer.to_empty(device=parameter.device)
            for block in self.transformer_blocks:
                attention = block.attn
                for name in ("to_q", "to_k", "to_v"):
                    setattr(attention, name, linear(attention.dim, attention.inner_dim, True))
                attention.to_qkv = None
                attention.use_int8_attention = False
                output = attention.to_out[0]
                attention.to_out[0] = linear(output.weight.shape[1], output.weight.shape[0], output.bias is not None)
                for index, layer in [(0, block.ff.ff[0][0]), (2, block.ff.ff[2])]:
                    restored = linear(layer.weight.shape[1], layer.weight.shape[0], layer.bias is not None)
                    if index == 0:
                        block.ff.ff[0][0] = restored
                    else:
                        block.ff.ff[2] = restored
            self._inference_optimized = False
        return super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _modulation_parameter_signature(self):
        modules = [self.time_embed]
        modules.extend(block.attn_norm for block in self.transformer_blocks)
        modules.append(self.norm_out)
        signature = []
        for module in modules:
            for parameter in module.parameters():
                try:
                    version = parameter._version
                except RuntimeError:
                    # Inference tensors intentionally do not track version counters.
                    version = None
                signature.append((parameter.data_ptr(), version))
        return tuple(signature)

    def set_modulation_cache_max_bytes(self, max_bytes):
        max_bytes = int(max_bytes)
        if max_bytes < 0:
            raise ValueError("Modulation cache budget must be non-negative")
        with self._modulation_cache_lock:
            self._modulation_cache_max_bytes = max_bytes
            while self._modulation_cache and self._modulation_cache_bytes > max_bytes:
                _, evicted = self._modulation_cache.popitem(last=False)
                self._modulation_cache_bytes -= sum(
                    tensor.numel() * tensor.element_size() for tensor in evicted
                )
                self._modulation_cache_evictions += 1

    def set_kitchen_backend(self, kitchen_backend=None):
        if kitchen_backend is not None and not callable(
            getattr(kitchen_backend, "int8_attention", None)
        ):
            raise TypeError("kitchen backend must expose int8_attention()")
        self._kitchen_backend = kitchen_backend
        for block in self.transformer_blocks:
            block.attn.kitchen_backend = kitchen_backend

    def clear_modulation_cache(self, reset_stats=False):
        with self._modulation_cache_lock:
            self._modulation_cache.clear()
            self._modulation_cache_bytes = 0
            self._modulation_cache_weight_signature = None
            if reset_stats:
                self._modulation_cache_hits = 0
                self._modulation_cache_misses = 0
                self._modulation_cache_evictions = 0

    def modulation_cache_info(self):
        with self._modulation_cache_lock:
            return {
                "entries": len(self._modulation_cache),
                "bytes": self._modulation_cache_bytes,
                "max_bytes": self._modulation_cache_max_bytes,
                "hits": self._modulation_cache_hits,
                "misses": self._modulation_cache_misses,
                "evictions": self._modulation_cache_evictions,
            }

    @torch.inference_mode()
    def prepare_modulation_schedule(self, timesteps, batch_size, device, dtype):
        with self._modulation_cache_lock:
            return self._prepare_modulation_schedule_locked(
                timesteps, batch_size, device, dtype
            )

    @torch.inference_mode()
    def _prepare_modulation_schedule_locked(
        self, timesteps, batch_size, device, dtype
    ):
        schedule = tuple(float(value) for value in timesteps)
        if not schedule:
            raise ValueError("modulation schedule must not be empty")
        device = torch.device(device)
        signature = self._modulation_parameter_signature()
        if signature != self._modulation_cache_weight_signature:
            self.clear_modulation_cache()
            self._modulation_cache_weight_signature = signature

        key = (schedule, int(batch_size), device.type, device.index, dtype)
        cached = self._modulation_cache.get(key)
        if cached is not None:
            self._modulation_cache.move_to_end(key)
            self._modulation_cache_hits += 1
            return cached

        self._modulation_cache_misses += 1
        depth = len(self.transformer_blocks)
        modulation_dim = self.transformer_blocks[0].attn_norm.linear.out_features
        final_dim = self.norm_out.linear.out_features
        block_modulations = torch.empty(
            (len(schedule), depth, batch_size, modulation_dim),
            device=device,
            dtype=dtype,
        )
        final_modulations = torch.empty(
            (len(schedule), batch_size, final_dim),
            device=device,
            dtype=dtype,
        )
        self._fill_modulation_schedule(schedule, batch_size, device, dtype, block_modulations, final_modulations)

        entry = (block_modulations, final_modulations)
        entry_bytes = sum(tensor.numel() * tensor.element_size() for tensor in entry)
        if entry_bytes <= self._modulation_cache_max_bytes:
            while self._modulation_cache and self._modulation_cache_bytes + entry_bytes > self._modulation_cache_max_bytes:
                _, evicted = self._modulation_cache.popitem(last=False)
                self._modulation_cache_bytes -= sum(tensor.numel() * tensor.element_size() for tensor in evicted)
                self._modulation_cache_evictions += 1
            self._modulation_cache[key] = entry
            self._modulation_cache_bytes += entry_bytes
        return entry

    def _fill_modulation_schedule(self, schedule, batch_size, device, dtype, block_modulations, final_modulations):
        for step_index, timestep in enumerate(schedule):
            time = torch.ones(batch_size, device=device, dtype=dtype) * timestep
            time = self.time_embed(time)
            for block_index, block in enumerate(self.transformer_blocks):
                modulation = block.attn_norm.linear(block.attn_norm.silu(time))
                block_modulations[step_index, block_index].copy_(modulation)
            final_modulations[step_index].copy_(
                self.norm_out.linear(self.norm_out.silu(time))
            )

    def prepare_static_cache(
        self, condition, lengths, features, mask=None, rope=None, use_mask=True
    ):
        condition = condition.transpose(2, 1)
        text = self.text_embed(features.transpose(2, 1), mask=mask if use_mask else None)
        projection = self.input_embed.proj

        def project(audio):
            return F.linear(
                torch.cat((audio, text), dim=-1),
                projection.weight[:, 100:],
                projection.bias,
            )

        if not use_mask:
            cache_mask = None
        elif mask is not None:
            cache_mask = mask
        else:
            cache_mask = self._mask(lengths, condition.shape[1])

        return {
            "condition": project(condition),
            "negative_condition": project(torch.zeros_like(condition)),
            "mask": cache_mask,
            "rope": (
                self.rotary_embed.forward_cos_sin_from_seq_len(condition.shape[1])
                if rope is None
                else rope
            ),
        }

    @staticmethod
    def _mask(lengths, frames):
        return (
            torch.arange(frames, dtype=lengths.dtype, device=lengths.device)[None, :]
            < lengths[:, None]
        )

    def forward(
        self,
        x,
        condition,
        lengths,
        time,
        features,
        text_cache=None,
        static_cache=None,
        negative=False,
        modulation=None,
    ):
        x = x.transpose(2, 1)
        time = self.time_embed(time) if modulation is None else None
        if static_cache is None:
            mask = self._mask(lengths, x.shape[1])
            rope = self.rotary_embed.forward_cos_sin_from_seq_len(x.shape[1])
            text_cache = (
                self.text_embed(features.transpose(2, 1))
                if text_cache is None
                else text_cache
            )
            condition = torch.zeros_like(condition) if negative else condition
            x = self.input_embed(x, condition.transpose(2, 1), text_cache)
        else:
            mask, rope = static_cache["mask"], static_cache["rope"]
            condition = static_cache["negative_condition" if negative else "condition"]
            x = F.linear(x, self.input_embed.proj.weight[:, :100]) + condition
            x = self.input_embed.conv_pos_embed(x, mask=mask) + x
        for index, block in enumerate(self.transformer_blocks):
            block_modulation = None if modulation is None else modulation[0][index]
            x = block(
                x,
                time,
                mask=mask,
                rope=rope,
                modulation=block_modulation,
            )
        final_modulation = None if modulation is None else modulation[1]
        return self.proj_out(
            self.norm_out(x, time, modulation=final_modulation)
        ), text_cache
