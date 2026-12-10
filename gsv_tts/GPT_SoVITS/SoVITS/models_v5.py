import torch
from torch import nn
from torch.nn import functional as F

from .models import SynthesizerTrn, TextEncoder
from .module import modules
from .module.quantize import ResidualVectorQuantizer
from .module.flow_matching import CFM, V5_VERSIONS
from .module.dit import DiT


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

    @torch.inference_mode()
    def decode_encp(self, codes, text, refer=None, ge=None, speed=1):
        if ge is None:
            if refer is None:
                raise ValueError("refer is required when ge is not provided")
            refer_mask = torch.ones_like(refer[:, :1])
            ge = self.ref_enc(refer[:, :704] * refer_mask, refer_mask)
        y_length = codes.size(2) * 4
        if speed != 1:
            y_length = int(y_length / speed) + 1
        y_lengths = torch.LongTensor([y_length]).to(codes.device)
        quantized = F.interpolate(
            self.quantizer.decode(codes), scale_factor=2, mode="nearest"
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
