import importlib.util
import unittest

import torch
from torch.nn import functional as F

from gsv_tts.GPT_SoVITS.SoVITS.module.conv_transpose import TritonConvTranspose1d, pack_conv_transpose1d_weight


class PackingTests(unittest.TestCase):
    def test_both_packing_layouts_preserve_weights(self):
        weight = torch.arange(7 * 5 * 12).reshape(7, 5, 12)
        ncl = pack_conv_transpose1d_weight(weight, 6)
        nlc = pack_conv_transpose1d_weight(weight, 6, 'nlc')
        self.assertTrue(torch.equal(ncl.reshape(2, 5, 6, 7).permute(3, 1, 0, 2).reshape_as(weight), weight))
        self.assertTrue(torch.equal(nlc.permute(2, 3, 0, 1).reshape_as(weight), weight))
        self.assertTrue(ncl.is_contiguous() and nlc.is_contiguous())

    def test_unsupported_convolutions_are_rejected(self):
        for layer in [torch.nn.ConvTranspose1d(4, 2, 3, stride=2), torch.nn.ConvTranspose1d(4, 2, 4, stride=2, groups=2), torch.nn.ConvTranspose1d(4, 2, 4, stride=2, dilation=2), torch.nn.ConvTranspose1d(4, 2, 4, stride=2, output_padding=1)]:
            with self.assertRaises(ValueError):
                TritonConvTranspose1d.from_torch(layer)


@unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec('triton'), 'CUDA and Triton required')
class KernelTests(unittest.TestCase):
    @torch.inference_mode()
    def test_shifted_grid_padding_strides_and_noncontiguous_input(self):
        torch.manual_seed(42)
        for stride in [1, 2, 3, 6, 8, 10]:
            for padding in sorted({0, stride // 2, stride + 1}):
                for fused in [False, True]:
                    with self.subTest(stride=stride, padding=padding, fused=fused):
                        layer = torch.nn.ConvTranspose1d(7, 5, 2 * stride, stride=stride, padding=padding, bias=fused, device='cuda', dtype=torch.float16)
                        x = torch.randn(2, 14, 22, device='cuda', dtype=torch.float16)[:, ::2, ::2]
                        reference = layer(F.leaky_relu(x, .1) if fused else x)
                        actual = TritonConvTranspose1d.from_torch(layer, fuse_pre_lrelu=fused)(x)
                        torch.testing.assert_close(actual, reference, rtol=2e-3, atol=2e-3)

    @torch.inference_mode()
    def test_advanced_variants_and_fp32_ieee(self):
        self.addCleanup(setattr, torch.backends.cudnn, 'allow_tf32', torch.backends.cudnn.allow_tf32)
        torch.backends.cudnn.allow_tf32 = False
        for dtype in [torch.float16, torch.float32]:
            layer = torch.nn.ConvTranspose1d(13, 9, 12, stride=6, padding=7, device='cuda', dtype=dtype)
            x = torch.randn(2, 13, 23, device='cuda', dtype=dtype)
            reference = layer(F.leaky_relu(x, .1))
            for options in [{'variant': 'combined'}, {'split_k': 2}, {'split_k': 4}, {'layout': 'nlc'}]:
                with self.subTest(dtype=dtype, options=options):
                    candidate = TritonConvTranspose1d.from_torch(layer, fuse_pre_lrelu=True, **options)
                    data = x if options.get('layout') != 'nlc' else x.transpose(1, 2).contiguous()
                    actual = candidate(data)
                    if options.get('layout') == 'nlc':
                        actual = actual.transpose(1, 2)
                    tolerance = 2e-3 if dtype == torch.float16 else 1e-5
                    torch.testing.assert_close(actual, reference, rtol=tolerance, atol=tolerance)


if __name__ == '__main__':
    unittest.main()
