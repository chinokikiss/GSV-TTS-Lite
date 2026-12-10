import torch
from torch.nn import functional as F

from .v5 import V5_AUDIO_CHANNELS, V5_FEATURE_CHANNELS, TaylorPolicy, guided_velocity


class TaylorCache:
    """First-order finite differences between full DiT steps."""

    def __init__(self, shape, device, dtype):
        self.value = torch.empty(shape, device=device, dtype=dtype)
        self.slope = torch.empty_like(self.value)
        self.prediction = torch.empty_like(self.value)
        self.last_step = None
        self.has_slope = False

    def reset(self):
        self.last_step = None
        self.has_slope = False

    def update(self, value, step):
        if self.last_step is not None:
            torch.sub(value, self.value, out=self.slope)
            self.slope.mul_(1 / (step - self.last_step))
            self.has_slope = True
        self.value.copy_(value)
        self.last_step = step

    def predict(self, step):
        self.prediction.copy_(self.value)
        if self.has_slope:
            self.prediction.add_(self.slope, alpha=step - self.last_step)
        return self.prediction


class GraphStage:
    def __init__(self, fn, inputs, capture, pool=None, stream=None):
        self.fn = fn
        self.inputs = inputs
        self.graph = None
        if capture:
            stream.wait_stream(torch.cuda.current_stream(inputs[0].device))
            with torch.cuda.stream(stream):
                for _ in range(3):
                    fn(*inputs)
            stream.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, pool=pool, stream=stream):
                self.output = fn(*inputs)
            stream.synchronize()
            torch.cuda.current_stream(inputs[0].device).wait_stream(stream)

    def run(self):
        if self.graph is None:
            return self.fn(*self.inputs)
        self.graph.replay()
        return self.output


class TaylorCFMStage:
    """Confidence-gated CFG solver with fixed input buffers and optional observer."""

    def __init__(self, model, frames, steps, device, dtype, padded, capture, cfg_rate=1.3, policy=None):
        self.steps, self.padded = steps, padded
        self.policy = policy or TaylorPolicy()
        self.default_cfg_rate = cfg_rate
        self.positions = torch.arange(frames, device=device)
        self.noise = torch.zeros(1, V5_AUDIO_CHANNELS, frames, device=device, dtype=dtype)
        self.features = torch.zeros(1, V5_FEATURE_CHANNELS, frames, device=device, dtype=dtype)
        self.prompt = torch.zeros_like(self.noise)
        self.valid_mask = torch.ones(1, frames, device=device, dtype=torch.bool)
        self.target_mask = torch.ones(1, 1, frames, device=device, dtype=torch.bool)
        self.cfg_scale = torch.ones(1, device=device, dtype=torch.float32)
        self.x = torch.zeros_like(self.noise)
        dim = model.input_embed.proj.out_features
        self.condition = torch.zeros(2, frames, dim, device=device, dtype=dtype)
        self.first = torch.zeros_like(self.condition)
        self.last = torch.zeros_like(self.condition)
        self.first_cache = TaylorCache(self.first.shape, device, dtype)
        self.last_cache = TaylorCache(self.last.shape, device, dtype)
        self.norm_input = torch.empty_like(self.first) if padded else None
        self.invalid_hidden = torch.empty(1, frames, 1, device=device, dtype=torch.bool) if padded else None
        rope = model.rotary_embed.forward_cos_sin_from_seq_len(frames)
        self.attention_mask = torch.ones(2, frames, device=device, dtype=torch.bool) if padded else None
        self.modulations, self.final_modulations = model.prepare_modulation_schedule(
            tuple(index / steps for index in range(steps)), 1, device, dtype
        )
        self.first_modulation = self.modulations[0, 0].clone()
        self.body_modulation = self.modulations[0, 1:].clone()
        self.final_modulation = self.final_modulations[0].clone()
        target_mask, attention_mask = self.target_mask, self.attention_mask
        x_out, condition_out, first_out, last_out = self.x, self.condition, self.first, self.last
        cfg_scale = self.cfg_scale

        def initialize(noise, features, prompt, valid):
            cache = model.prepare_static_cache(prompt, None, features, mask=valid if padded else None, rope=rope, use_mask=padded)
            x_out.copy_(noise).masked_fill_(~target_mask, 0)
            condition_out.copy_(torch.cat((cache["condition"], cache["negative_condition"])))
            return x_out

        def prefix(x, condition, modulation):
            h = torch.cat((x, x)).transpose(2, 1)
            h = F.linear(h, model.input_embed.proj.weight[:, :V5_AUDIO_CHANNELS]) + condition
            h = model.input_embed.conv_pos_embed(h, mask=attention_mask) + h
            first_out.copy_(model.transformer_blocks[0](h, mask=attention_mask, rope=rope, modulation=modulation))
            return first_out

        def body(first, modulations):
            h = first
            for index in range(1, len(model.transformer_blocks)):
                h = model.transformer_blocks[index](h, mask=attention_mask, rope=rope, modulation=modulations[index - 1])
            last_out.copy_(h)
            return last_out

        def head(last, modulation, x):
            output = model.proj_out(model.norm_out(last, modulation=modulation))
            positive, negative = output.transpose(2, 1).split(1)
            velocity = guided_velocity(positive, negative, cfg_scale)
            x_out.copy_(x + (1 / steps) * velocity).masked_fill_(~target_mask, 0)
            return x_out

        pool = torch.cuda.graph_pool_handle() if capture else None
        stream = torch.cuda.Stream(device=device) if capture else None
        self.initialize = GraphStage(initialize, (self.noise, self.features, self.prompt, self.valid_mask), capture, pool, stream)
        self.prefix = GraphStage(prefix, (self.x, self.condition, self.first_modulation), capture, pool, stream)
        self.body = GraphStage(body, (self.first, self.body_modulation), capture, pool, stream)
        self.head = GraphStage(head, (self.last, self.final_modulation, self.x), capture, pool, stream)

    def run(self, noise, features, prompt, threshold, cfg_rate=None, observe=None):
        frames = noise.shape[-1]
        if frames > self.noise.shape[-1] or (not self.padded and frames != self.noise.shape[-1]):
            raise ValueError("CFM input does not match the captured frame capacity")
        if features.shape[-1] != frames or prompt.shape[-1] > frames:
            raise ValueError("CFM conditioning lengths are inconsistent")
        if self.padded:
            self.noise.zero_()
            self.features.zero_()
        self.noise[..., :frames].copy_(noise)
        self.features[..., :frames].copy_(features)
        self.prompt[..., :prompt.shape[-1]].copy_(prompt)
        self.prompt[..., prompt.shape[-1]:].zero_()
        torch.lt(self.positions, frames, out=self.valid_mask[0])
        torch.ge(self.positions, prompt.shape[-1], out=self.target_mask[0, 0])
        self.target_mask.logical_and_(self.valid_mask[:, None])
        if self.padded:
            self.attention_mask.copy_(self.valid_mask.expand(2, -1))
            torch.logical_not(self.valid_mask[..., None], out=self.invalid_hidden)
        self.cfg_scale.fill_(self.default_cfg_rate if cfg_rate is None else cfg_rate)
        self.initialize.run()
        self.first_cache.reset()
        self.last_cache.reset()
        consecutive_skips = 0
        for index in range(self.steps):
            self.first_modulation.copy_(self.modulations[index, 0])
            self.final_modulation.copy_(self.final_modulations[index])
            first = self.prefix.run()
            force_full = (
                threshold == 0 or index < self.policy.warmup_steps
                or index >= self.steps - self.policy.tail_full_steps
                or consecutive_skips >= self.policy.max_skip
            )
            skip, error = False, None
            if not force_full and self.first_cache.last_step is not None:
                difference = self.first_cache.predict(index)
                difference.sub_(first)
                target = first
                if self.padded:
                    difference.masked_fill_(self.invalid_hidden, 0)
                    self.norm_input.copy_(first).masked_fill_(self.invalid_hidden, 0)
                    target = self.norm_input
                norm = torch.linalg.vector_norm(target, dtype=torch.float32).clamp_min(1e-12)
                error = (torch.linalg.vector_norm(difference, dtype=torch.float32) / norm).item()
                skip = error < threshold
            if skip:
                self.last.copy_(self.last_cache.predict(index))
                consecutive_skips += 1
            else:
                self.body_modulation.copy_(self.modulations[index, 1:])
                last = self.body.run()
                self.first_cache.update(first, index)
                self.last_cache.update(last, index)
                consecutive_skips = 0
            self.head.run()
            if observe is not None:
                observe(index, skip, error)
        return self.x[..., :frames].clone()
