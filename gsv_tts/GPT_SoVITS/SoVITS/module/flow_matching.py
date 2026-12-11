import math

import torch
from torch import nn

from .cuda_graph import GraphRuntime

from .v5 import (
    V5_AUDIO_CHANNELS,
    V5_MAX_TARGET_CHUNK_FRAMES,
    V5_REFERENCE_FRAMES,
    V5_ROLLING_TAIL_FRAMES,
    V5_TEMPERATURE,
    V5_TOTAL_CHUNK_FRAMES,
    V5_VERSIONS,
    TaylorPolicy,
    guided_velocity,
    reference_tail,
)

__all__ = ["CFM", "V5_REFERENCE_FRAMES", "V5_VERSIONS", "synthesize_v5_mel"]


def _bucket_frames(frames, multiple):
    if multiple <= 1:
        return frames
    bucket = math.ceil(frames / multiple) * multiple
    return min(bucket, V5_TOTAL_CHUNK_FRAMES) if frames <= V5_TOTAL_CHUNK_FRAMES else bucket


class CFM(nn.Module):
    def __init__(self, dit):
        super().__init__()
        self.estimator = dit
        self.in_channels = V5_AUDIO_CHANNELS
        self.use_static_cache = True
        self.use_modulation_cache = True
        self.use_parallel_cfg = self.use_nomask = self.use_cuda_graph = self.use_cg_taylor = False
        self.taylor_threshold = 0.015
        self.taylor_policy = TaylorPolicy()
        self.graph_bucket_multiple = 32
        self.graph_runtime = GraphRuntime()
        self.graph_runtime.watch(self)
        self._graph_cache = self.graph_runtime.entries
        self._graph_cache_max = 16
        self.graph_cache_max_bytes = 256 * 2**20
        if hasattr(dit, "add_runtime_invalidator"):
            dit.add_runtime_invalidator(self.clear_runtime_cache)

    def clear_runtime_cache(self):
        self.graph_runtime.clear()
        rotary = getattr(self.estimator, "rotary_embed", None)
        if rotary is not None:
            rotary.clear_cache()

    def runtime_cache_info(self):
        info = self.graph_runtime.info()
        info["max_bytes"] = self.graph_cache_max_bytes
        return info

    def graph_context(self, device, dtype):
        return self.graph_runtime.use(device, dtype, self._graph_cache_max, self.graph_cache_max_bytes)

    def _apply(self, fn, recurse=True):
        self.clear_runtime_cache()
        return super()._apply(fn, recurse)

    def configure_optimizations(self, optimizations=None, kitchen_backend=None):
        if optimizations is not None:
            self.use_static_cache = bool(optimizations.enable_cfm_static_cache)
            self.use_modulation_cache = bool(optimizations.enable_modulation_cache)
            self.estimator.set_modulation_cache_max_bytes(
                optimizations.modulation_cache_max_bytes
            )
            self._graph_cache_max = int(optimizations.graph_cache_max_entries)
            self.graph_cache_max_bytes = int(optimizations.graph_cache_max_bytes)
            self.graph_bucket_multiple = int(optimizations.graph_bucket_multiple)
            self.taylor_threshold = float(optimizations.cg_taylor_threshold)
        self.estimator.set_kitchen_backend(kitchen_backend)
        self.clear_runtime_cache()

    def enable_v5_optimizations(
        self, use_int8=True, use_cuda_graph=True, use_parallel_cfg=True,
        bucket_multiple=32, use_cg_taylor=True, optimization_config=None,
        kitchen_backend=None,
    ):
        if bucket_multiple < 1:
            raise ValueError("Graph bucket size must be positive")
        self.configure_optimizations(optimization_config, kitchen_backend)
        if optimization_config is not None:
            use_int8 = bool(optimization_config.use_int8)
            use_cuda_graph = bool(optimization_config.enable_cuda_graph)
            use_parallel_cfg = bool(optimization_config.enable_parallel_cfg)
            use_cg_taylor = bool(optimization_config.enable_cg_taylor)
            bucket_multiple = int(optimization_config.graph_bucket_multiple)
        self.estimator.optimize_for_inference(use_int8=use_int8)
        self.use_nomask = self.use_static_cache
        if not self.use_static_cache:
            use_parallel_cfg = False
            use_cuda_graph = False
            use_cg_taylor = False
        if not use_cuda_graph or not use_parallel_cfg:
            use_cg_taylor = False
        self.use_parallel_cfg = use_parallel_cfg
        self.use_cuda_graph = use_cuda_graph
        self.use_cg_taylor = use_cg_taylor
        self.graph_bucket_multiple = bucket_multiple
        self.clear_runtime_cache()

    def _use_taylor(self, batch, steps, use_cfg):
        return self.use_cg_taylor and self.use_parallel_cfg and batch == 1 and use_cfg and steps > 4

    def _modulations(self, steps, device, dtype, batch_size=1):
        if self.use_modulation_cache:
            return self.estimator.prepare_modulation_schedule(tuple(index / steps for index in range(steps)), batch_size, device, dtype)
        return None

    def _solve_full(self, noise, features, prompt, valid, target, rope, steps, cfg_scale, use_cfg, padded, modulations):
        x = noise.masked_fill(~target, 0)
        cache = self.estimator.prepare_static_cache(prompt, None, features, mask=valid if padded else None, rope=rope, use_mask=padded)
        parallel = use_cfg and self.use_parallel_cfg
        batch = x.shape[0]
        if parallel:
            cache = {
                "condition": torch.cat((cache["condition"], cache["negative_condition"])),
                "mask": torch.cat((valid, valid)) if padded else None,
                "rope": cache["rope"],
            }
        step = 1 / steps
        for index in range(steps):
            time = torch.full((batch * (2 if parallel else 1),), index * step, device=x.device, dtype=x.dtype)
            modulation = None if modulations is None else (modulations[0][index], modulations[1][index])
            velocity, _ = self.estimator(torch.cat((x, x)) if parallel else x, None, None, time, None, static_cache=cache, modulation=modulation)
            if parallel:
                positive, negative = velocity.transpose(2, 1).split(batch)
                velocity = guided_velocity(positive, negative, cfg_scale)
            else:
                velocity = velocity.transpose(2, 1)
                if use_cfg:
                    negative, _ = self.estimator(x, None, None, time, None, static_cache=cache, negative=True, modulation=modulation)
                    velocity = guided_velocity(velocity, negative.transpose(2, 1), cfg_scale)
            x = (x + step * velocity).masked_fill(~target, 0)
        return x

    def _capture_graph(self, batch, frames, padded, steps, use_cfg, device, dtype):
        entry = self.graph_runtime.cfm_buffers(batch, frames)
        for name in ("noise", "features", "prompt_x"):
            entry[name].zero_()
        for name in ("valid_mask", "target_mask", "cfg_scale"):
            entry[name].fill_(1)
        rope = self.estimator.rotary_embed.forward_cos_sin_from_seq_len(frames)
        modulations = self._modulations(steps, device, dtype, batch * (2 if use_cfg and self.use_parallel_cfg else 1))
        def run():
            entry["output"].copy_(self._solve_full(entry["noise"], entry["features"], entry["prompt_x"], entry["valid_mask"], entry["target_mask"], rope, steps, entry["cfg_scale"], use_cfg, padded, modulations))
        entry.update(graph=self.graph_runtime.capture(run), rope=rope, modulations=modulations)
        return entry

    def _evict_graph(self):
        self.graph_runtime.synchronize()
        self._graph_cache.popitem(last=False)
        self.graph_runtime._measure()

    def _run_graph(self, noise, features, prompt, steps, cfg_rate):
        with self.graph_context(noise.device, noise.dtype):
            return self._run_graph_locked(noise, features, prompt, steps, cfg_rate)

    def _run_graph_locked(self, noise, features, prompt, steps, cfg_rate):
        batch, _, frames = noise.shape
        device, dtype = noise.device, noise.dtype
        capacity = _bucket_frames(frames, self.graph_bucket_multiple)
        padded = frames < capacity
        use_cfg = cfg_rate > 1e-5
        taylor = self._use_taylor(batch, steps, use_cfg)
        key = ("cfm", batch, capacity, padded, steps, use_cfg, device, dtype, taylor, self.use_cuda_graph, self.use_parallel_cfg, self.use_modulation_cache, self.taylor_policy)
        def factory():
            if taylor:
                from .cg_taylor import TaylorCFMStage
                return TaylorCFMStage(self.estimator, capacity, steps, device, dtype, padded, self.use_cuda_graph, policy=self.taylor_policy, runtime=self.graph_runtime)
            return self._capture_graph(batch, capacity, padded, steps, use_cfg, device, dtype)
        entry = self.graph_runtime.get(key, factory)
        if taylor:
            return entry.run(noise, features, prompt, self.taylor_threshold, cfg_rate=cfg_rate)
        if padded:
            entry["noise"].zero_()
            entry["features"].zero_()
        entry["noise"][..., :frames].copy_(noise)
        entry["features"][..., :frames].copy_(features)
        entry["prompt_x"].zero_()
        entry["prompt_x"][..., :prompt.shape[-1]].copy_(prompt)
        positions = entry["positions"]
        entry["valid_mask"].copy_((positions < frames)[None].expand(batch, -1))
        entry["target_mask"].copy_(((positions >= prompt.shape[-1]) & (positions < frames))[None, None].expand(batch, 1, -1))
        entry["cfg_scale"].fill_(cfg_rate)
        entry["graph"].replay()
        return entry["output"][..., :frames].clone()

    @torch.inference_mode()
    def inference(self, mu, x_lens, prompt, n_timesteps, temperature=V5_TEMPERATURE, inference_cfg_rate=1.3, generator=None):
        """Select reference eager, optimized full solver, or confidence-gated Taylor."""
        steps, cfg = int(n_timesteps), float(inference_cfg_rate)
        if steps < 1:
            raise ValueError("sample_steps must be positive")
        batch, frames = mu.shape[:2]
        if prompt.shape[-1] > frames:
            raise ValueError("Reference prompt cannot exceed CFM frames")
        x = torch.randn(batch, self.in_channels, frames, device=mu.device, dtype=mu.dtype, generator=generator) * float(temperature)
        features = mu.transpose(2, 1)
        if mu.is_cuda and (self.use_cuda_graph or self._use_taylor(batch, steps, cfg > 1e-5)):
            return self._run_graph(x, features, prompt, steps, cfg)
        prompt_x = torch.zeros_like(x)
        prompt_x[..., :prompt.shape[-1]] = prompt
        if self.use_parallel_cfg or self.use_nomask:
            positions = torch.arange(frames, device=mu.device)
            target = (positions >= prompt.shape[-1])[None, None].expand(batch, 1, -1)
            rope = self.estimator.rotary_embed.forward_cos_sin_from_seq_len(frames)
            modulations = self._modulations(steps, mu.device, mu.dtype, batch * (2 if cfg > 1e-5 and self.use_parallel_cfg else 1))
            return self._solve_full(x, features, prompt_x, None, target, rope, steps, cfg, cfg > 1e-5, False, modulations)
        return self._solve_reference(x, mu, x_lens, prompt_x, prompt.shape[-1], steps, cfg)

    def _solve_reference(self, x, mu, x_lens, prompt_x, prompt_len, n_timesteps, inference_cfg_rate):
        batch = x.shape[0]
        features = mu.transpose(2, 1)
        x[..., :prompt_len] = 0
        step = 1 / n_timesteps
        text_cache = None
        static_cache = (
            self.estimator.prepare_static_cache(prompt_x, x_lens, features)
            if self.use_static_cache
            else None
        )
        modulation_schedule = None
        prepare_modulations = getattr(
            self.estimator, "prepare_modulation_schedule", None
        )
        if self.use_modulation_cache and callable(prepare_modulations):
            modulation_schedule = prepare_modulations(
                tuple(index * step for index in range(n_timesteps)),
                batch,
                mu.device,
                mu.dtype,
            )
        for index in range(n_timesteps):
            time = torch.ones(x.shape[0], device=x.device, dtype=mu.dtype) * (
                index * step
            )
            modulation = (
                None
                if modulation_schedule is None
                else (
                    modulation_schedule[0][index],
                    modulation_schedule[1][index],
                )
            )
            estimator_kwargs = {
                "text_cache": text_cache,
                "static_cache": static_cache,
            }
            if modulation is not None:
                estimator_kwargs["modulation"] = modulation
            velocity, text_cache = self.estimator(
                x,
                prompt_x,
                x_lens,
                time,
                features,
                **estimator_kwargs,
            )
            estimator_kwargs["text_cache"] = text_cache
            velocity = velocity.transpose(2, 1)
            if inference_cfg_rate > 1e-5:
                negative, _ = self.estimator(
                    x,
                    prompt_x,
                    x_lens,
                    time,
                    features,
                    negative=True,
                    **estimator_kwargs,
                )
                negative = negative.transpose(2, 1)
                velocity = velocity + (velocity - negative) * inference_cfg_rate
            x = x + step * velocity
            x[:, :, :prompt_len] = 0
        return x


@torch.inference_mode()
def synthesize_v5_mel(
    model,
    reference_features,
    target_features,
    reference_mel,
    sample_steps=None,
    cfg_rate=None,
):
    steps = (
        (4 if model.version == "v5turbo" else 32)
        if sample_steps is None
        else int(sample_steps)
    )
    cfg = (
        (1.3 if model.version == "v5dev" else 0.0)
        if cfg_rate is None
        else float(cfg_rate)
    )
    if target_features.shape[-1] == 0:
        raise ValueError("V5 semantic output is empty")
    reference_features, reference_mel = reference_tail(reference_features, reference_mel)
    reference_frames = reference_mel.shape[-1]
    chunk_frames = min(
        V5_TOTAL_CHUNK_FRAMES - reference_frames, V5_MAX_TARGET_CHUNK_FRAMES
    )
    original_mel = reference_mel
    original_features = reference_features
    rolling_mel = reference_mel
    rolling_features = reference_features
    results = []
    for index, start in enumerate(range(0, target_features.shape[-1], chunk_frames)):
        target = target_features[..., start : start + chunk_frames]
        if index == 0:
            prompt = original_mel
            features = original_features
        else:
            tail = min(
                V5_ROLLING_TAIL_FRAMES,
                reference_frames,
                rolling_mel.shape[-1],
                rolling_features.shape[-1],
            )
            prefix = reference_frames - tail
            prompt = torch.cat(
                (original_mel[..., :prefix], rolling_mel[..., -tail:]), dim=-1
            )
            features = torch.cat(
                (original_features[..., :prefix], rolling_features[..., -tail:]), dim=-1
            )
        mu = torch.cat((features, target), dim=-1).transpose(2, 1)
        lengths = torch.full(
            (mu.shape[0],), mu.shape[1], dtype=torch.long, device=mu.device
        )
        generated = model.cfm.inference(
            mu, lengths, prompt, steps, inference_cfg_rate=cfg
        )[..., prompt.shape[-1] :]
        results.append(generated)
        rolling_mel = generated[..., -reference_frames:].to(reference_mel.dtype)
        rolling_features = target[..., -reference_frames:]
    return torch.cat(results, dim=-1)
