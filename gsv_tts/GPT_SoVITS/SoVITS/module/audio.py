from functools import lru_cache
from pathlib import Path
import threading

import numpy as np
import torch
from torch.nn import functional as F


def spectrogram(audio, n_fft, hop_length, win_length):
    window = _window(win_length, audio.device, audio.dtype)
    padding = int((n_fft - hop_length) / 2)
    audio = F.pad(audio.unsqueeze(1), (padding, padding), mode="reflect").squeeze(1)
    spectrum = torch.stft(
        audio,
        n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=False,
        pad_mode="reflect",
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    return torch.sqrt(torch.view_as_real(spectrum).pow(2).sum(-1) + 1e-08)


def reference_mel(audio):
    """Compute the fixed 32 kHz Slaney-mel representation expected by V5."""
    spectrum = spectrogram(audio, 1280, 320, 1280)
    basis = _mel_basis(audio.device, audio.dtype)
    mel = torch.log(torch.clamp(torch.matmul(basis, spectrum), min=1e-05))
    return (mel + 12) / 14 * 2 - 1


def denorm_spec(mel):
    return (mel + 1) / 2 * 14 - 12


_kaiser_filter_cache = {}
_kaiser_filter_lock = threading.RLock()


@lru_cache(maxsize=32)
def _window(length, device, dtype):
    return torch.hann_window(length).to(device=device, dtype=dtype)


def _hz_to_mel_slaney(frequencies):
    """Librosa-compatible Slaney Hz -> mel conversion (float64 intermediates)."""
    frequencies = np.asanyarray(frequencies)
    f_sp = 200.0 / 3
    mels = frequencies / f_sp

    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0

    if frequencies.ndim:
        log_mask = frequencies >= min_log_hz
        mels[log_mask] = (
            min_log_mel
            + np.log(frequencies[log_mask] / min_log_hz) / logstep
        )
    elif frequencies >= min_log_hz:
        mels = min_log_mel + np.log(frequencies / min_log_hz) / logstep
    return mels


def _mel_to_hz_slaney(mels):
    """Librosa-compatible Slaney mel -> Hz conversion."""
    mels = np.asanyarray(mels)
    f_sp = 200.0 / 3
    frequencies = f_sp * mels

    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0

    if mels.ndim:
        log_mask = mels >= min_log_mel
        frequencies[log_mask] = min_log_hz * np.exp(
            logstep * (mels[log_mask] - min_log_mel)
        )
    elif mels >= min_log_mel:
        frequencies = min_log_hz * np.exp(logstep * (mels - min_log_mel))
    return frequencies


def _slaney_mel_filterbank(
    sr=32000,
    n_fft=1280,
    n_mels=100,
    fmin=0.0,
    fmax=None,
    dtype=np.float32,
):
    """Build the same Slaney-normalized triangular bank as librosa.filters.mel.

    The operation order and float32 output cast intentionally match librosa
    0.10.2, allowing bitwise equality for the V5 reference configuration.
    """
    if fmax is None:
        fmax = float(sr) / 2

    n_mels = int(n_mels)
    weights = np.zeros((n_mels, int(1 + n_fft // 2)), dtype=dtype)
    fftfreqs = np.linspace(
        0.0, float(sr) / 2, int(1 + n_fft // 2), endpoint=True
    )

    min_mel = _hz_to_mel_slaney(fmin)
    max_mel = _hz_to_mel_slaney(fmax)
    mel_frequencies = _mel_to_hz_slaney(
        np.linspace(min_mel, max_mel, n_mels + 2)
    )

    mel_deltas = np.diff(mel_frequencies)
    ramps = np.subtract.outer(mel_frequencies, fftfreqs)

    # Vectorized equivalent of librosa's per-band loop. NumPy preserves the
    # same float64 intermediate arithmetic before assignment to float32.
    lower = -ramps[:-2] / mel_deltas[:-1, None]
    upper = ramps[2:] / mel_deltas[1:, None]
    weights[:] = np.maximum(0, np.minimum(lower, upper))

    # Slaney area normalization: constant energy per mel channel.
    enorm = 2.0 / (
        mel_frequencies[2 : n_mels + 2] - mel_frequencies[:n_mels]
    )
    weights *= enorm[:, None]
    return weights


@lru_cache(maxsize=16)
def _mel_basis(device, dtype):
    basis = _slaney_mel_filterbank(
        sr=32000, n_fft=1280, n_mels=100, fmin=0.0, fmax=None
    )
    return torch.from_numpy(basis).to(device=device, dtype=dtype)


@lru_cache(maxsize=1)
def _load_kaiser_best_filter():
    """Load the project's FP32 Kaiser-Best table (resampy 0.4.3 compatible)."""
    path = Path(__file__).resolve().parents[3] / "data" / "kaiser_best_f32.npz"
    with np.load(path, allow_pickle=False) as data:
        interp_win = data["half_window"]
        precision = int(data["precision"])
    if interp_win.dtype != np.float32 or interp_win.shape != (409601,):
        raise RuntimeError("Invalid bundled Kaiser-Best interpolation table")
    if precision != 8192:
        raise RuntimeError("Invalid bundled Kaiser-Best interpolation precision")
    return interp_win, precision


def _kaiser_best_gpu_filter(device):
    key = (device.type, device.index)
    with _kaiser_filter_lock:
        cached = _kaiser_filter_cache.get(key)
        if cached is not None:
            return cached

        interp_win_np, precision = _load_kaiser_best_filter()
        interp_win = torch.from_numpy(interp_win_np).to(device=device)
        interp_delta = torch.diff(interp_win, append=interp_win[-1:])
        cached = (interp_win, interp_delta, precision)
        _kaiser_filter_cache[key] = cached
        return cached


def clear_audio_caches():
    _window.cache_clear()
    _mel_basis.cache_clear()
    _load_kaiser_best_filter.cache_clear()
    with _kaiser_filter_lock:
        _kaiser_filter_cache.clear()


def resample_prompt(audio_tensor, sr0, sr1):
    """Resample with the original Kaiser-Best table and resampy interpolation."""
    if int(sr0) == int(sr1):
        return audio_tensor.clone()

    ratio = float(sr1) / float(sr0)
    scale = min(1.0, ratio)
    n_orig = audio_tensor.shape[-1]
    n_out = int(n_orig * ratio)
    interp_win, interp_delta, num_table = _kaiser_best_gpu_filter(
        audio_tensor.device
    )

    # Keep the original resampy operation order: downsampling scales both
    # coefficient tables before interpolation, preserving FP32 rounding.
    if ratio < 1.0:
        interp_win = interp_win * ratio
        interp_delta = interp_delta * ratio

    index_step = int(scale * num_table)
    nwin = interp_win.numel()
    t_all = torch.arange(
        n_out, device=audio_tensor.device, dtype=torch.float32
    ) / ratio
    out = torch.zeros(
        (audio_tensor.shape[0], n_out),
        device=audio_tensor.device,
        dtype=audio_tensor.dtype,
    )

    max_taps = (nwin + index_step - 1) // index_step
    taps = torch.arange(max_taps, device=audio_tensor.device).view(1, -1)
    # Bound temporary gather/index tensors for unusually aggressive ratios.
    chunk = max(1, min(4096, 1_048_576 // max_taps))

    for begin in range(0, n_out, chunk):
        t = t_all[begin : begin + chunk]
        n = torch.floor(t).long()
        frac = scale * (t - n.to(t.dtype))
        index_frac = frac * num_table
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
        index_frac = frac_r * num_table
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
