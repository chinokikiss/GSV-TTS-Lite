import torch
from torch import nn
from torch.nn import functional as F

from .models import SynthesizerTrn, TextEncoder
from .module import modules
from .module.quantize import ResidualVectorQuantizer
from .module.flow_matching import CFM, V5_VERSIONS
from .module.dit import DiT
from .module.cuda_graph import release_graph_tensors


class WNEncoder(nn.Module):
    def __init__(self, channels, gin_channels):
        super().__init__()
        self.pre = nn.Conv1d(channels, channels, 1)
        self.enc = modules.WN(channels, 5, 1, 8, gin_channels=gin_channels)
        self.proj = nn.Conv1d(channels, channels, 1)

    def forward(self, x, x_lengths, g):
        x_mask = torch.arange(x.size(2), device=x.device)[None, :] < x_lengths[:, None]
        x_mask = x_mask.unsqueeze(1).to(x.dtype)
        x = self.pre(x) * x_mask
        x = self.enc(x, x_mask, g=g.detach())
        return self.proj(x) * x_mask


class SynthesizerTrnV5(nn.Module):
    def __init__(
        self,
        spec_channels,
        segment_size,
        inter_channels,
        hidden_channels,
        filter_channels,
        n_heads,
        n_layers,
        kernel_size,
        p_dropout,
        gin_channels=512,
        semantic_frame_rate="25hz",
        version="v5dev",
        **kwargs,
    ):
        super().__init__()
        if version not in V5_VERSIONS or semantic_frame_rate != "25hz":
            raise ValueError(
                "V5 requires a v5dev/v5turbo model with 25 Hz semantic tokens"
            )
        self.version = version
        self.enc_p = TextEncoder(
            inter_channels,
            hidden_channels,
            filter_channels,
            n_heads,
            n_layers,
            kernel_size,
            p_dropout,
        )
        self.ref_enc = modules.MelStyleEncoder(704, style_vector_dim=gin_channels)
        self.ssl_proj = nn.Conv1d(768, 768, 2, stride=2)
        self.quantizer = ResidualVectorQuantizer(dimension=768, n_q=1, bins=1024)
        self.bridge = nn.Sequential(nn.Conv1d(inter_channels, 512, 1), nn.LeakyReLU())
        self.wns1 = WNEncoder(512, gin_channels)
        self.linear_mel = nn.Conv1d(512, 100, 1)
        self.cfm = CFM(DiT())
        self.cfm.graph_runtime.watch(self)

    def _apply(self, fn, recurse=True):
        self.cfm.clear_runtime_cache()
        return super()._apply(fn, recurse)

    @torch.inference_mode()
    def decode_encp(self, codes, text, refer=None, ge=None, speed=1):
        if ge is None and refer is None:
            raise ValueError("refer is required when ge is not provided")
        frames = codes.size(2) * 4
        if speed != 1:
            frames = int(frames / speed) + 1
        lengths = torch.full((1,), frames, dtype=torch.long, device=codes.device)
        if not codes.is_cuda or not self.cfm.use_cuda_graph:
            return self._decode_encp(codes, text, refer, ge, speed, lengths)
        reference = ge is None
        condition = refer if reference else ge
        key = ("encoder", tuple(codes.shape), tuple(text.shape), tuple(condition.shape), reference, float(speed))
        def forward(tokens, phones, conditioning, mask_lengths):
            return self._decode_encp(tokens, phones, conditioning if reference else None, None if reference else conditioning, speed, mask_lengths)
        with self.cfm.graph_context(condition.device, condition.dtype) as runtime:
            return runtime.call(key, forward, (codes, text, condition, lengths), lambda: release_graph_tensors(self))

    def _decode_encp(self, codes, text, refer, ge, speed, y_lengths):
        if ge is None:
            refer_mask = torch.ones_like(refer[:, :1])
            ge = self.ref_enc(refer[:, :704] * refer_mask, refer_mask)
        quantized = torch.zeros((), device=codes.device)
        for index, indices in enumerate(codes):
            quantized = quantized + self.quantizer.vq.layers[index].decode(indices)
        quantized = F.interpolate(
            quantized, scale_factor=2, mode="nearest"
        )
        x = self.enc_p.infer(quantized, text, ge, speed, return_features=True)
        x = F.interpolate(self.bridge(x), scale_factor=2, mode="nearest")
        return self.wns1(x, y_lengths, ge), ge

    @torch.inference_mode()
    def initialize_runtime(
        self, dtype, device, use_cuda_graph=True,
        optimizations=None, kitchen_backend=None,
    ):
        device = torch.device(device)
        if device.type != "cuda":
            self.cfm.configure_optimizations(optimizations, kitchen_backend=None)
            self.cfm.clear_runtime_cache()
            self.cfm.use_cuda_graph = self.cfm.use_cg_taylor = False
            self.cfm.use_parallel_cfg = self.cfm.use_nomask = False
            return

        can_graph = (
            bool(optimizations.enable_cuda_graph)
            if optimizations is not None else use_cuda_graph
        )
        use_int8 = (
            bool(optimizations.use_int8) and dtype == torch.float16
            if optimizations is not None else dtype == torch.float16
        )
        use_parallel_cfg = (
            bool(optimizations.enable_parallel_cfg)
            if optimizations is not None else True
        )
        use_cg_taylor = (
            bool(optimizations.enable_cg_taylor)
            if optimizations is not None else True
        )
        bucket_multiple = (
            int(optimizations.graph_bucket_multiple)
            if optimizations is not None else 32
        )
        if optimizations is None and kitchen_backend is None:
            self.cfm.enable_v5_optimizations(
                use_int8=use_int8, use_cuda_graph=can_graph
            )
        else:
            self.cfm.enable_v5_optimizations(
                use_int8=use_int8,
                use_cuda_graph=can_graph,
                use_parallel_cfg=use_parallel_cfg,
                bucket_multiple=bucket_multiple,
                use_cg_taylor=use_cg_taylor,
                optimization_config=optimizations,
                kitchen_backend=kitchen_backend,
            )

    extract_latent = SynthesizerTrn.extract_latent
