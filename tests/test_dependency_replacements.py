import ast
import importlib.util
import unittest
from pathlib import Path

import numpy as np
import torch

from gsv_tts.GPT_SoVITS.SoVITS.module.audio import (
    _load_kaiser_best_filter,
    _slaney_mel_filterbank,
    resample_prompt,
)
from gsv_tts.GPT_SoVITS.SoVITS.module.rotary import (
    RotaryEmbedding,
    apply_rotary_pos_emb,
    apply_rotary_pos_emb_qk,
)


def _reference_resample_prompt(audio_tensor, sr0, sr1, filter_window, precision):
    if int(sr0) == int(sr1):
        return audio_tensor.clone()

    ratio = float(sr1) / float(sr0)
    scale = min(1.0, ratio)
    n_orig = audio_tensor.shape[-1]
    n_out = int(n_orig * ratio)
    interp_win = torch.from_numpy(filter_window.astype(np.float32)).to(
        audio_tensor.device
    )
    interp_delta = torch.diff(interp_win, append=interp_win[-1:])
    if ratio < 1.0:
        interp_win = interp_win * ratio
        interp_delta = interp_delta * ratio

    index_step = int(scale * precision)
    nwin = interp_win.numel()
    t_all = torch.arange(
        n_out, device=audio_tensor.device, dtype=torch.float32
    ) / ratio
    out = torch.zeros(
        (audio_tensor.shape[0], n_out),
        device=audio_tensor.device,
        dtype=audio_tensor.dtype,
    )
    chunk = 4096
    max_taps = (nwin + index_step - 1) // index_step
    taps = torch.arange(max_taps, device=audio_tensor.device).view(1, -1)

    for begin in range(0, n_out, chunk):
        t = t_all[begin : begin + chunk]
        n = torch.floor(t).long()
        frac = scale * (t - n.to(t.dtype))
        index_frac = frac * precision
        offset = torch.floor(index_frac).long()
        eta = index_frac - offset.to(index_frac.dtype)
        left_filter_index = offset.view(-1, 1) + taps * index_step
        left_count = torch.minimum(
            n + 1, (nwin - offset) // index_step
        ).view(-1, 1)
        left_valid = taps < left_count
        left_filter_safe = left_filter_index.clamp(0, nwin - 1)
        left_weight = (
            interp_win[left_filter_safe]
            + eta.view(-1, 1) * interp_delta[left_filter_safe]
        )
        left_idx = (n.view(-1, 1) - taps).clamp(0, n_orig - 1)
        left = (left_weight * left_valid).to(audio_tensor.dtype)
        left_values = audio_tensor[:, left_idx]

        frac_r = scale - frac
        index_frac = frac_r * precision
        offset = torch.floor(index_frac).long()
        eta = index_frac - offset.to(index_frac.dtype)
        right_filter_index = offset.view(-1, 1) + taps * index_step
        right_count = torch.minimum(
            n_orig - n - 1, (nwin - offset) // index_step
        ).view(-1, 1)
        right_valid = taps < right_count
        right_filter_safe = right_filter_index.clamp(0, nwin - 1)
        right_weight = (
            interp_win[right_filter_safe]
            + eta.view(-1, 1) * interp_delta[right_filter_safe]
        )
        right_idx = (n.view(-1, 1) + taps + 1).clamp(0, n_orig - 1)
        right = (right_weight * right_valid).to(audio_tensor.dtype)
        out[:, begin : begin + t.numel()] = (
            (left_values * left.unsqueeze(0)).sum(-1)
            + (audio_tensor[:, right_idx] * right.unsqueeze(0)).sum(-1)
        )
    return out


class DependencyReplacementTests(unittest.TestCase):
    def test_slaney_mel_is_bitwise_librosa_compatible(self):
        if importlib.util.find_spec("librosa") is None:
            self.skipTest("librosa is an optional reference dependency")
        import librosa

        expected = librosa.filters.mel(
            sr=32000, n_fft=1280, n_mels=100, fmin=0, fmax=None
        )
        actual = _slaney_mel_filterbank(
            sr=32000, n_fft=1280, n_mels=100, fmin=0, fmax=None
        )
        self.assertEqual(actual.dtype, np.float32)
        self.assertTrue(np.array_equal(expected, actual))

    def test_rotary_matches_x_transformers_bitwise(self):
        if importlib.util.find_spec("x_transformers") is None:
            self.skipTest("x-transformers is an optional reference dependency")
        from x_transformers.x_transformers import (
            RotaryEmbedding as ReferenceRotaryEmbedding,
            apply_rotary_pos_emb as reference_apply,
        )

        devices = ["cpu"]
        if torch.cuda.is_available():
            devices.append("cuda")

        for device in devices:
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                for use_xpos in (False, True):
                    reference = ReferenceRotaryEmbedding(
                        64, use_xpos=use_xpos
                    ).to(device=device, dtype=dtype)
                    actual = RotaryEmbedding(
                        64, use_xpos=use_xpos
                    ).to(device=device, dtype=dtype)

                    for seq_len in (1, 24, 150, 300, 512, 4096):
                        ref_freqs, ref_scale = reference.forward_from_seq_len(
                            seq_len
                        )
                        freqs, scale = actual.forward_from_seq_len(seq_len)
                        self.assertTrue(torch.equal(ref_freqs, freqs))
                        if isinstance(ref_scale, torch.Tensor):
                            self.assertTrue(torch.equal(ref_scale, scale))
                        else:
                            self.assertEqual(ref_scale, scale)

                        query = torch.randn(
                            1, 8, seq_len, 64, device=device, dtype=dtype
                        )
                        key = torch.randn_like(query)
                        expected_q = reference_apply(
                            query, ref_freqs, ref_scale
                        )
                        self.assertTrue(
                            torch.equal(
                                expected_q,
                                apply_rotary_pos_emb(query, freqs, scale),
                            )
                        )
                        expected_k = reference_apply(
                            key,
                            ref_freqs,
                            ref_scale ** (-1.0)
                            if isinstance(ref_scale, torch.Tensor)
                            else 1.0,
                        )
                        cos, sin, xpos_scale = (
                            actual.forward_cos_sin_from_seq_len(seq_len)
                        )
                        actual_q, actual_k = apply_rotary_pos_emb_qk(
                            query,
                            key,
                            cos,
                            sin,
                            xpos_scale,
                            xpos_scale ** (-1.0)
                            if isinstance(xpos_scale, torch.Tensor)
                            else 1.0,
                        )
                        self.assertTrue(torch.equal(expected_q, actual_q))
                        self.assertTrue(torch.equal(expected_k, actual_k))

                        # The bounded cache must reuse the same immutable trig tensors.
                        cos_again, sin_again, _ = (
                            actual.forward_cos_sin_from_seq_len(seq_len)
                        )
                        self.assertIs(cos, cos_again)
                        self.assertIs(sin, sin_again)

    def test_rotary_cache_can_be_released(self):
        rotary = RotaryEmbedding(64).cuda() if torch.cuda.is_available() else RotaryEmbedding(64)
        rotary.forward_cos_sin_from_seq_len(300)
        self.assertEqual(len(rotary._trig_cache), 1)
        rotary.clear_cache()
        self.assertEqual(len(rotary._trig_cache), 0)

    def test_kaiser_asset_matches_resampy_fp32_table(self):
        if importlib.util.find_spec("resampy") is None:
            self.skipTest("resampy is an optional reference dependency")
        import resampy

        expected, precision, _ = resampy.filters.get_filter("kaiser_best")
        actual, actual_precision = _load_kaiser_best_filter()
        self.assertEqual(precision, actual_precision)
        self.assertTrue(
            np.array_equal(expected.astype(np.float32), actual)
        )

    def test_prompt_resampling_is_bitwise_resampy_compatible(self):
        if importlib.util.find_spec("resampy") is None:
            self.skipTest("resampy is an optional reference dependency")
        import resampy

        filter_window, precision, _ = resampy.filters.get_filter(
            "kaiser_best"
        )
        devices = ["cpu"]
        if torch.cuda.is_available():
            devices.append("cuda")

        for device in devices:
            generator = torch.Generator(device=device).manual_seed(8128)
            audio = torch.randn(
                1, 144000, generator=generator, device=device, dtype=torch.float32
            )
            for sr0, sr1 in (
                (48000, 16000),
                (44100, 16000),
                (32000, 16000),
                (16000, 24000),
            ):
                expected = _reference_resample_prompt(
                    audio, sr0, sr1, filter_window, int(precision)
                )
                actual = resample_prompt(audio, sr0, sr1)
                self.assertTrue(
                    torch.equal(expected, actual),
                    msg=f"resampling mismatch: {sr0} -> {sr1} on {device}",
                )

    def test_runtime_source_has_no_legacy_imports(self):
        package_root = Path(__file__).resolve().parents[1] / "gsv_tts"
        forbidden = {"x_transformers", "librosa", "resampy", "psutil"}
        found = []
        for path in package_root.rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    found.extend(
                        (path, alias.name.split(".")[0])
                        for alias in node.names
                        if alias.name.split(".")[0] in forbidden
                    )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    root = node.module.split(".")[0]
                    if root in forbidden:
                        found.append((path, root))
        self.assertEqual(found, [])


if __name__ == "__main__":
    unittest.main()
