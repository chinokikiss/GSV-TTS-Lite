import warnings

warnings.filterwarnings("ignore")

import math
import torch
from torch import nn
from torch.nn import functional as F

from .module import modules
from .module import attentions
from torch.nn import Conv1d, ConvTranspose1d
from torch.nn.utils import weight_norm, remove_weight_norm
from .module.commons import init_weights
from .module.mrte_model import MRTE
from .module.quantize import ResidualVectorQuantizer

from ..G2P import Symbols

V2PRO_SET = {"v2Pro", "v2ProPlus"}


class ResidualCouplingBlock(nn.Module):
    def __init__(
        self,
        channels,
        hidden_channels,
        kernel_size,
        dilation_rate,
        n_layers,
        n_flows=4,
        gin_channels=0,
    ):
        super().__init__()
        self.channels = channels
        self.hidden_channels = hidden_channels
        self.kernel_size = kernel_size
        self.dilation_rate = dilation_rate
        self.n_layers = n_layers
        self.n_flows = n_flows
        self.gin_channels = gin_channels

        self.flows = nn.ModuleList()
        for i in range(n_flows):
            self.flows.append(
                modules.ResidualCouplingLayer(
                    channels,
                    hidden_channels,
                    kernel_size,
                    dilation_rate,
                    n_layers,
                    gin_channels=gin_channels,
                    mean_only=True,
                )
            )
            self.flows.append(modules.Flip())

    def forward(self, x, x_mask, g=None, reverse=True):
        if not reverse:
            for flow in self.flows:
                x, _ = flow(x, x_mask, g=g, reverse=reverse)
        else:
            for flow in reversed(self.flows):
                x = flow(x, x_mask, g=g, reverse=reverse)
        return x


class Generator(torch.nn.Module):
    def __init__(
        self,
        initial_channel,
        resblock,
        resblock_kernel_sizes,
        resblock_dilation_sizes,
        upsample_rates,
        upsample_initial_channel,
        upsample_kernel_sizes,
        gin_channels=0,
        is_bias=False,
    ):
        super(Generator, self).__init__()
        self.num_kernels = len(resblock_kernel_sizes)
        self.num_upsamples = len(upsample_rates)
        self.conv_pre = Conv1d(initial_channel, upsample_initial_channel, 7, 1, padding=3)
        resblock = modules.ResBlock1

        self.ups = nn.ModuleList()
        for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernel_sizes)):
            self.ups.append(
                weight_norm(
                    ConvTranspose1d(
                        upsample_initial_channel // (2**i),
                        upsample_initial_channel // (2 ** (i + 1)),
                        k,
                        u,
                        padding=(k - u) // 2,
                    )
                )
            )

        self.resblocks = nn.ModuleList()
        for i in range(len(self.ups)):
            ch = upsample_initial_channel // (2 ** (i + 1))
            for j, (k, d) in enumerate(zip(resblock_kernel_sizes, resblock_dilation_sizes)):
                self.resblocks.append(resblock(ch, k, d))

        self.conv_post = Conv1d(ch, 1, 7, 1, padding=3, bias=is_bias)
        self.ups.apply(init_weights)

        if gin_channels != 0:
            self.cond = nn.Conv1d(gin_channels, upsample_initial_channel, 1)
    
    def forward(self, x, g=None):
        x = self.conv_pre(x)
        if g is not None:
            x = x + self.cond(g)

        for i in range(self.num_upsamples):
            x = F.leaky_relu(x, modules.LRELU_SLOPE)
            x = self.ups[i](x)
            xs = None
            for j in range(self.num_kernels):
                if xs is None:
                    xs = self.resblocks[i * self.num_kernels + j](x)
                else:
                    xs += self.resblocks[i * self.num_kernels + j](x)
            x = xs / self.num_kernels
        x = F.leaky_relu(x)
        x = self.conv_post(x)
        x = torch.tanh(x)

        return x

    def remove_weight_norm(self):
        for l in self.ups:
            remove_weight_norm(l)
        for l in self.resblocks:
            l.remove_weight_norm()


class TextEncoder(nn.Module):
    def __init__(
        self,
        out_channels,
        hidden_channels,
        filter_channels,
        n_heads,
        n_layers,
        kernel_size,
        p_dropout,
        latent_channels=192,
    ):
        super().__init__()
        self.out_channels = out_channels
        self.hidden_channels = hidden_channels
        self.filter_channels = filter_channels
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.kernel_size = kernel_size
        self.p_dropout = p_dropout
        self.latent_channels = latent_channels

        self.ssl_proj = nn.Conv1d(768, hidden_channels, 1)

        self.encoder_ssl = attentions.Encoder(
            hidden_channels,
            filter_channels,
            n_heads,
            n_layers // 2,
            kernel_size,
            p_dropout,
        )

        self.encoder_text = attentions.Encoder(
            hidden_channels, filter_channels, n_heads, n_layers, kernel_size, p_dropout
        )

        symbols = Symbols.symbols
        self.text_embedding = nn.Embedding(len(symbols), hidden_channels)

        self.mrte = MRTE()

        self.encoder2 = attentions.Encoder(
            hidden_channels,
            filter_channels,
            n_heads,
            n_layers // 2,
            kernel_size,
            p_dropout,
        )

        self.proj = nn.Conv1d(hidden_channels, out_channels * 2, 1)

        self.y_overlap = None
    
    def infer(self, y, text, ge, speed, stream_mode=False, valid_start_idx=None, overlap_len=None, slice_indices=None):
        y_mask = torch.ones((1, 1, y.size(2)), dtype=y.dtype, device=y.device)
        y = self.ssl_proj(y * y_mask) * y_mask
        y = self.encoder_ssl(y * y_mask, y_mask)

        text_mask = torch.ones((1, 1, text.size(1)), dtype=text.dtype, device=text.device)
        text = self.text_embedding(text)
        text = text.transpose(1, 2)
        text = self.encoder_text(text * text_mask, text_mask)

        y = self.mrte(y, y_mask, text, text_mask, ge, slice_indices)
        y = self.encoder2(y * y_mask, y_mask)
        
        if stream_mode:
            y = y[:, :, valid_start_idx:]
            y_mask = y_mask[:, :, valid_start_idx:]
            alpha = torch.linspace(0, 1, overlap_len, dtype=y.dtype, device=y.device).view(1, 1, -1)
            if not self.y_overlap is None:
                y[:, :, :overlap_len] = self.y_overlap*(1-alpha) + y[:, :, :overlap_len]*alpha
            self.y_overlap = y[:, :, -overlap_len:]
        
        if speed != 1:
            y = F.interpolate(y, size=int(y.shape[-1] / speed) + 1, mode="linear")
            y_mask = F.interpolate(y_mask, size=y.shape[-1], mode="nearest")

        stats = self.proj(y) * y_mask
        m, logs = torch.split(stats, self.out_channels, dim=1)

        return m, logs, y_mask


class Bucket:
    dec_o: torch.Tensor = None
    flow_z_p_padded: torch.Tensor = None
    flow_y_mask_padded: torch.Tensor = None
    flow_ge: torch.Tensor = None
    vits_cuda_graph = None  # 改为通用类型，支持 None 或非 CUDA 设备
    sovits_cache: int = None

class SynthesizerTrn(nn.Module):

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
        resblock,
        resblock_kernel_sizes,
        resblock_dilation_sizes,
        upsample_rates,
        upsample_initial_channel,
        upsample_kernel_sizes,
        n_speakers=0,
        gin_channels=0,
        semantic_frame_rate="25hz",
        freeze_quantizer=None,
        version="v2",
        **kwargs,
    ):
        super().__init__()
        self.spec_channels = spec_channels
        self.inter_channels = inter_channels
        self.hidden_channels = hidden_channels
        self.filter_channels = filter_channels
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.kernel_size = kernel_size
        self.p_dropout = p_dropout
        self.resblock = resblock
        self.resblock_kernel_sizes = resblock_kernel_sizes
        self.resblock_dilation_sizes = resblock_dilation_sizes
        self.upsample_rates = upsample_rates
        self.upsample_initial_channel = upsample_initial_channel
        self.upsample_kernel_sizes = upsample_kernel_sizes
        self.segment_size = segment_size
        self.n_speakers = n_speakers
        self.gin_channels = gin_channels
        self.samples_per_frame = math.prod(self.upsample_rates)
        self.semantic_frame_rate = semantic_frame_rate
        self.version = version
        self.is_v2pro = self.version in V2PRO_SET

        self.enc_p = TextEncoder(
            inter_channels,
            hidden_channels,
            filter_channels,
            n_heads,
            n_layers,
            kernel_size,
            p_dropout,
        )
        self.dec = Generator(
            inter_channels,
            resblock,
            resblock_kernel_sizes,
            resblock_dilation_sizes,
            upsample_rates,
            upsample_initial_channel,
            upsample_kernel_sizes,
            gin_channels=gin_channels,
        )
        self.flow = ResidualCouplingBlock(inter_channels, hidden_channels, 5, 1, 4, gin_channels=gin_channels)

        self.ref_enc = modules.MelStyleEncoder(704, style_vector_dim=gin_channels)

        ssl_dim = 768

        # gsv_tts\Loader.py已经写死25hz了，暂定
        self.ssl_proj = nn.Conv1d(ssl_dim, ssl_dim, 2, stride=2)

        self.quantizer = ResidualVectorQuantizer(dimension=ssl_dim, n_q=1, bins=1024)
        self.freeze_quantizer = freeze_quantizer

        if self.is_v2pro:
            self.sv_emb = nn.Linear(20480, gin_channels)
            self.ge_to512 = nn.Linear(gin_channels, 512)
            self.prelu = nn.PReLU(num_parameters=gin_channels)

        self.cuda_graph_buckets = []

    @torch.inference_mode()
    def initialize_runtime(self, dtype, device, sovits_caches):
        batch_size = 1

        # 检查是否使用 CUDA Graph（仅 CUDA 设备支持）
        use_cuda_graph = device.type == "cuda"

        if use_cuda_graph:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            stream_context = torch.cuda.stream(s)
        else:
            stream_context = torch.no_grad()

        with stream_context:
            sovits_caches = sorted(sovits_caches)

            for i in range(-1, -len(sovits_caches)-1, -1):
                sovits_cache = sovits_caches[i]
                self.cuda_graph_buckets.insert(0, Bucket())
                bucket: Bucket = self.cuda_graph_buckets[0]
                bucket.sovits_cache = sovits_cache

                if i == -1:
                    bucket.flow_z_p_padded = torch.zeros((batch_size, self.enc_p.latent_channels, sovits_cache), dtype=dtype, device=device)
                    bucket.flow_y_mask_padded = torch.zeros((batch_size, 1, sovits_cache), dtype=dtype, device=device)
                    bucket.flow_ge = torch.zeros((batch_size, self.gin_channels, 1), dtype=dtype, device=device)
                else:
                    max_bucket: Bucket = self.cuda_graph_buckets[-1]
                    bucket.flow_z_p_padded = max_bucket.flow_z_p_padded[:, :, :sovits_cache]
                    bucket.flow_y_mask_padded = max_bucket.flow_y_mask_padded[:, :, :sovits_cache]
                    bucket.flow_ge = max_bucket.flow_ge

                # 预热运行
                for _ in range(3):
                    z = self.flow(bucket.flow_z_p_padded, bucket.flow_y_mask_padded, bucket.flow_ge)
                    self.dec(z * bucket.flow_y_mask_padded, g=bucket.flow_ge)

                if use_cuda_graph:
                    torch.cuda.current_stream().synchronize()

                    bucket.vits_cuda_graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(bucket.vits_cuda_graph):
                        z = self.flow(bucket.flow_z_p_padded, bucket.flow_y_mask_padded, bucket.flow_ge)
                        bucket.dec_o = self.dec(z * bucket.flow_y_mask_padded, g=bucket.flow_ge)

        if use_cuda_graph:
            torch.cuda.current_stream().wait_stream(s)

    def get_ge(self, refer, sv_emb=None):
        refer_mask = torch.ones((1, 1, refer.size(2)), dtype=refer.dtype, device=refer.device)
        ge = self.ref_enc(refer[:, :704] * refer_mask, refer_mask)
        if self.is_v2pro and sv_emb is not None:
            sv_emb = self.sv_emb(sv_emb)
            ge += sv_emb.unsqueeze(-1)
            ge = self.prelu(ge)
        return ge

    def flow_dec(self, z_p, y_mask, ge):
        z = self.flow(z_p, y_mask, ge)
        o = self.dec(z * y_mask, g=ge)
        return o

    @torch.inference_mode()
    def decode(self, codes, text, ge, noise_scale=0.5, speed=1, cuda_graph=True, stream_mode=False, valid_start_idx=None, overlap_len=None, slice_indices=None):
        quantized = self.quantizer.decode(codes)
        quantized = F.interpolate(quantized, size=quantized.shape[-1] * 2, mode="nearest")
        if ge.shape[-1] != 1: ge = F.interpolate(ge, size=ge.shape[-1] * 2, mode="nearest")

        m_p, logs_p, y_mask = self.enc_p.infer(
            quantized,
            text,
            self.ge_to512(ge.transpose(2, 1)).transpose(2, 1) if self.is_v2pro else ge,
            speed,
            stream_mode,
            valid_start_idx,
            overlap_len,
            slice_indices,
        )

        if speed != 1 and ge.shape[-1] != 1: ge = F.interpolate(ge, size=m_p.shape[-1], mode="nearest")

        z_p = m_p + torch.randn_like(m_p) * torch.exp(logs_p) * noise_scale

        if cuda_graph:
            z_current_length = z_p.size(-1)
            for bucket in self.cuda_graph_buckets:
                bucket: Bucket = bucket
                if bucket.sovits_cache >= z_current_length:
                    break
            else:
                bucket = None
        else:
            bucket = None

        if bucket and bucket.vits_cuda_graph is not None:
            bucket.flow_z_p_padded[..., :z_current_length].copy_(z_p)
            bucket.flow_y_mask_padded[..., :z_current_length].copy_(y_mask)
            if z_current_length < bucket.sovits_cache:
                # Longer chunks may have marked this shared mask's tail as valid.
                bucket.flow_y_mask_padded[..., z_current_length:].zero_()
            bucket.flow_ge.copy_(ge)

            bucket.vits_cuda_graph.replay()
            o = bucket.dec_o[:, :, :z_current_length * self.samples_per_frame]
        else:
            o = self.flow_dec(z_p, y_mask, ge)

        attn = self.enc_p.mrte.cross_attention.attn

        return o, attn[0, ...]

    def extract_latent(self, x):
        ssl = self.ssl_proj(x)
        quantized, codes, commit_loss, quantized_list = self.quantizer(ssl)
        return codes.transpose(0, 1)
