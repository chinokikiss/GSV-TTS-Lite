import torch
from torch import nn


def pack_conv_transpose1d_weight(weight, stride, layout="ncl"):
    """Pack K=2S weights into two shifted-grid taps without changing values."""
    if not isinstance(stride, int) or stride < 1:
        raise ValueError("stride must be a positive integer")
    if weight.ndim != 3 or weight.shape[-1] != 2 * stride:
        raise ValueError("Expected ConvTranspose1d weights with kernel_size == 2 * stride")
    if layout == "ncl":
        return weight.reshape(*weight.shape[:2], 2, stride).permute(2, 1, 3, 0).contiguous().flatten(1, 2)
    if layout == "nlc":
        return weight.reshape(*weight.shape[:2], 2, stride).permute(2, 3, 0, 1).contiguous()
    raise ValueError("layout must be ncl or nlc")


def conv_transpose1d(
    x, weight, bias, stride, padding, *,
    fuse_pre_lrelu=False, lrelu_slope=0.1,
    variant="interleaved", split_k=1, layout="ncl",
):
    """CUDA inference for K=2S, groups=1, dilation=1 and output_padding=0."""
    if layout not in ("ncl", "nlc") or variant not in ("interleaved", "combined"):
        raise ValueError("Unsupported convolution layout or kernel variant")
    if not isinstance(stride, int) or stride < 1 or not isinstance(padding, int) or padding < 0:
        raise ValueError("stride must be positive and padding nonnegative")
    if not isinstance(split_k, int) or split_k < 1 or split_k > 16:
        raise ValueError("split_k must be between 1 and 16")
    if x.ndim != 3 or x.dtype not in (torch.float16, torch.float32):
        raise ValueError("Expected a three-dimensional FP16 or FP32 tensor")
    if (
        not x.is_cuda or weight.device != x.device
        or weight.dtype != x.dtype or not weight.is_contiguous()
    ):
        raise ValueError("Input and contiguous packed weights must share a CUDA device and dtype")
    batch, channels, length = x.shape if layout == "ncl" else (x.shape[0], x.shape[2], x.shape[1])
    if batch < 1 or channels < 1 or length < 1:
        raise ValueError("Input dimensions must be positive")
    if layout == "ncl":
        if (
            weight.ndim != 3 or weight.shape[0] != 2
            or weight.shape[2] != channels or weight.shape[1] % stride
        ):
            raise ValueError("Invalid NCL packed weight dimensions")
        outputs = weight.shape[1] // stride
    else:
        if weight.ndim != 4 or weight.shape[:3] != (2, stride, channels):
            raise ValueError("Invalid NLC packed weight dimensions")
        outputs = weight.shape[3]
        if split_k != 1:
            raise ValueError("NLC currently requires split_k=1")
    out_length = (length + 1) * stride - 2 * padding
    if outputs < 1 or out_length < 1:
        raise ValueError("Convolution output dimensions must be positive")
    if bias is not None and (
        bias.shape != (outputs,) or bias.device != x.device
        or bias.dtype != x.dtype or not bias.is_contiguous()
    ):
        raise ValueError("Contiguous bias must match output channels, input device and dtype")
    from ._triton_conv_transpose import launch
    return launch(
        x, weight, bias, stride, padding, outputs, out_length,
        fuse_pre_lrelu, lrelu_slope, variant, split_k, layout,
    )


class TritonConvTranspose1d(nn.Module):
    """Prepacked inference layer; fused activation consumes the unactivated input."""

    def __init__(
        self, weight, bias, stride, padding, *,
        fuse_pre_lrelu=False, lrelu_slope=0.1,
        variant="interleaved", split_k=1, layout="ncl",
    ):
        super().__init__()
        self.stride, self.padding = stride, padding
        self.fuse_pre_lrelu, self.lrelu_slope = fuse_pre_lrelu, lrelu_slope
        self.variant, self.split_k, self.layout = variant, split_k, layout
        self.register_buffer("weight", pack_conv_transpose1d_weight(weight.detach(), stride, layout))
        self.register_buffer("bias", None if bias is None else bias.detach().contiguous())

    @classmethod
    def from_torch(cls, layer, **kwargs):
        if layer.groups != 1 or layer.dilation != (1,) or layer.output_padding != (0,):
            raise ValueError("Expected groups=1, dilation=1 and output_padding=0")
        if hasattr(layer, "weight_g"):
            raise ValueError("Remove weight normalization before packing")
        return cls(layer.weight, layer.bias, layer.stride[0], layer.padding[0], **kwargs)

    def forward(self, x):
        return conv_transpose1d(
            x, self.weight, self.bias, self.stride, self.padding,
            fuse_pre_lrelu=self.fuse_pre_lrelu, lrelu_slope=self.lrelu_slope,
            variant=self.variant, split_k=self.split_k, layout=self.layout,
        )
