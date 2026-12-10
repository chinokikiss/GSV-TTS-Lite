from __future__ import annotations
import gc
import os
import math
import threading
import shutil
from concurrent.futures import ThreadPoolExecutor
from collections import OrderedDict
from dataclasses import dataclass, replace

import json
import torch
import logging
import av
import torchaudio
import numpy as np
from tqdm import tqdm
from pathlib import Path
from typing import Literal, Optional, Union
from torch.nn import functional as F
from safetensors.torch import save_model

from .Loader import get_gpt_weights, get_sovits_weights, get_v5_vocoder_path, Gpt, Sovits
from .Download import check_pretrained_models, download_model, download_cnroberta_int8
from .TextProcessor import get_phones_and_bert, cut_text, sub2text_index
from .GPT_SoVITS.Featurizer import CNHubert, CNRoberta
from .GPT_SoVITS.SV import ERes2Net
from .GPT_SoVITS.G2P import text_to_phonemes
from .Player import AudioQueue, AudioClip
from .Config import Config, global_config
from .runtime import (
    ModelMap, TensorCache, RefFeatureCache, RefFeatureCacheKey,
    model_path, model_generation, serialized,
)
from .runtime.async_runner import AsyncTTS
from .runtime.kitchen import load_kitchen
from .GPT_SoVITS.G2P import Pause


logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class TTSOptimizationConfig:
    """Per-instance optimization controls for the TTS runtime.

    Defaults preserve the current V5 inference behavior while keeping optional
    backends and the instance-owned async executor disabled.
    """

    enable_ref_cache: bool = True
    enable_flash_attn: bool = False
    enable_torch_compile: bool = False
    ref_cache_max_entries: int = 32
    ref_cache_max_bytes: int = 32 * 1024 * 1024
    use_kitchen: Union[bool, Literal["auto"]] = False
    enable_async: bool = False
    async_max_workers: int = 1
    enable_cfm_static_cache: bool = True
    enable_modulation_cache: bool = True
    modulation_cache_max_bytes: int = 64 * 1024 * 1024
    enable_cuda_graph: bool = True
    enable_parallel_cfg: bool = True
    enable_cg_taylor: bool = True
    cg_taylor_threshold: float = 0.015
    graph_cache_max_entries: int = 16
    graph_cache_max_bytes: int = 256 * 1024 * 1024
    graph_bucket_multiple: int = 32
    use_int8: bool = True

    def __post_init__(self):
        integer_limits = (
            "ref_cache_max_entries",
            "ref_cache_max_bytes",
            "async_max_workers",
            "modulation_cache_max_bytes",
            "graph_cache_max_entries",
            "graph_cache_max_bytes",
            "graph_bucket_multiple",
        )
        for name in integer_limits:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value < 0:
                raise ValueError(f"{name} must be non-negative")
        if self.async_max_workers < 1:
            raise ValueError("async_max_workers must be at least 1")
        if self.graph_bucket_multiple < 1:
            raise ValueError("graph_bucket_multiple must be at least 1")

        if not isinstance(self.use_kitchen, bool) and self.use_kitchen != "auto":
            raise ValueError("use_kitchen must be False, True, or 'auto'")

        for name in (
            "enable_ref_cache",
            "enable_flash_attn",
            "enable_torch_compile",
            "enable_async",
            "enable_cfm_static_cache",
            "enable_modulation_cache",
            "enable_cuda_graph",
            "enable_parallel_cfg",
            "enable_cg_taylor",
            "use_int8",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a bool")

        threshold = float(self.cg_taylor_threshold)
        if not math.isfinite(threshold) or threshold < 0:
            raise ValueError("cg_taylor_threshold must be finite and non-negative")
        object.__setattr__(self, "cg_taylor_threshold", threshold)


def _resolve_flash_attn(enabled):
    if not enabled:
        return False
    try:
        import flash_attn  # noqa: F401
    except ImportError:
        logger.error("Flash attention is not available; using the PyTorch attention path.")
        return False
    logger.info("Flash attention is available.")
    return True


def _resolve_kitchen_backend(use_kitchen, device, dtype=None):
    if use_kitchen is False:
        return None
    if torch.device(device).type != "cuda" or not torch.cuda.is_available():
        if use_kitchen is True:
            raise RuntimeError("use_kitchen=True requires an available CUDA device")
        logger.info("Optional kitchen backend skipped: CUDA is not available.")
        return None
    if dtype is not None and dtype != torch.float16:
        if use_kitchen is True:
            raise RuntimeError("use_kitchen=True requires float16 inference")
        logger.info("Optional kitchen backend skipped: float16 inference is required.")
        return None
    return load_kitchen(strict=use_kitchen is True)



class TTS(AsyncTTS):
    def __init__(
        self,
        gpt_cache: list[tuple[int, int]] = [(1, 512), (1, 768), (1, 1024), (4, 512), (4, 1024)],
        sovits_cache: list[int] = [50, 55],
        models_dir: str = None,
        device: str = None,
        dtype: str = None,
        use_flash_attn: Optional[bool] = None,
        use_bert: bool = False,
        use_jieba_fast: bool = False,
        always_load_cnhubert: bool = False,
        always_load_sv: bool = False,
        use_torch_compile: Optional[bool] = None,
        optimizations: Optional[Union[TTSOptimizationConfig, dict]] = None,
        **optimization_overrides,
    ):
        """
        Initializes GSV TTS engine.

        Args:
            gpt_cache (list[tuple[int, int]]): Static cache sizes for the GPT model's CUDA graph. Each tuple represents (batch_size, sequence_length).
            sovits_cache (list[int]): Static cache sizes for the SoVITS model's CUDA graph.
            models_dir (str): The directory path containing the pretrained model files.
            device (str): The device to run the model on.
            dtype (str): The data type for model inference (e.g., "float16", "float32").
            use_flash_attn (bool): Whether to enable Flash Attention for faster inference.
            use_torch_compile (bool): Compile post-attention operations in GPT token decoding.
            use_bert (bool): Whether to use BERT for enhanced Chinese semantic understanding. If True, BERT is loaded at initialization.
            use_jieba_fast (bool): Whether to use jieba-fast for faster Chinese text segmentation. `jieba-fast` needs to be installed.
            always_load_cnhubert (bool): Whether to keep the CNHubert model loaded in VRAM. Set to True to accelerate Voice Conversion.
            always_load_sv (bool): Whether to keep the Speaker Verification model loaded in VRAM. Set to True to accelerate Speaker Verification.
            optimizations (TTSOptimizationConfig | dict, optional): Per-instance inference optimization settings.
            optimization_overrides: Optional direct overrides for TTSOptimizationConfig fields.
        """

        self.tts_config = Config()
        if optimizations is None:
            self.opt = TTSOptimizationConfig()
        elif isinstance(optimizations, TTSOptimizationConfig):
            self.opt = optimizations
        elif isinstance(optimizations, dict):
            self.opt = TTSOptimizationConfig(**optimizations)
        else:
            raise TypeError("optimizations must be TTSOptimizationConfig, dict, or None")

        legacy_overrides = {}
        if use_flash_attn is not None:
            if not isinstance(use_flash_attn, bool):
                raise TypeError("use_flash_attn must be a bool or None")
            legacy_overrides["enable_flash_attn"] = use_flash_attn
        if use_torch_compile is not None:
            if not isinstance(use_torch_compile, bool):
                raise TypeError("use_torch_compile must be a bool or None")
            legacy_overrides["enable_torch_compile"] = use_torch_compile
        legacy_overrides.update(optimization_overrides)
        if legacy_overrides:
            try:
                self.opt = replace(self.opt, **legacy_overrides)
            except TypeError as exc:
                raise ValueError(f"Unknown optimization override: {exc}") from exc
        resolved_flash_attn = _resolve_flash_attn(self.opt.enable_flash_attn)
        if resolved_flash_attn != self.opt.enable_flash_attn:
            self.opt = replace(self.opt, enable_flash_attn=resolved_flash_attn)

        self._infer_lock = threading.RLock()
        self._kitchen_backend = None
        self._async_executor = None
        self._async_executor_workers = None
        self.tts_config.optimizations = self.opt

        if not device is None:
            self.tts_config.device = torch.device(device)
            if self.tts_config.device.type in ["mps", "cpu"]:
                self.tts_config.dtype = torch.float32
                sovits_cache = []
        if not dtype is None:
            dtype_map = {
                "float32": torch.float32,
                "float16": torch.float16,
            }

            self.tts_config.dtype = dtype_map.get(dtype.lower(), torch.float32)

        self._kitchen_backend = _resolve_kitchen_backend(
            self.opt.use_kitchen, self.tts_config.device, self.tts_config.dtype
        )
        self.tts_config.kitchen_backend = self._kitchen_backend

        self.always_load_cnhubert = always_load_cnhubert
        self.always_load_sv = always_load_sv
        if models_dir is None: models_dir = Path.home() / ".cache" / "gsv"
        self.models_dir = models_dir
        if global_config.models_dir is None: global_config.models_dir = models_dir
        if global_config.use_jieba_fast is None: global_config.use_jieba_fast = use_jieba_fast
        self.tts_config.use_flash_attn = self.opt.enable_flash_attn
        self.tts_config.use_torch_compile = self.opt.enable_torch_compile
        self.tts_config.gpt_cache = gpt_cache
        self.tts_config.sovits_cache = sovits_cache

        self.gpt_models: dict[str, Gpt] = ModelMap()
        self.sovits_models: dict[str, Sovits] = ModelMap()
        self.resample_transform_dict = {}
        self.spectrogram_transform_dict = {}
        self.spk_audio_cache = {}
        self.prompt_audio_cache = OrderedDict()
        self._prompt_variants = TensorCache()
        self._v5_request_audio = None
        self.ref_feature_cache = RefFeatureCache(
            max_entries=self.opt.ref_cache_max_entries if self.opt.enable_ref_cache else 0,
            max_bytes=self.opt.ref_cache_max_bytes if self.opt.enable_ref_cache else 0,
        )

        self.cnhubert_path = Path(self.models_dir) / "chinese-hubert-base"
        self.cnroberta_path = Path(self.models_dir) / "chinese-roberta-wwm-ext-large"
        self.sv_path = Path(self.models_dir) / "sv" / "pretrained_eres2netv2w24s4ep4.ckpt"
        self.default_gpt_path = Path(self.models_dir) / "s1v3.ckpt"
        self.default_sovits_path = Path(self.models_dir) / "s2Gv2ProPlus.pth"

        check_pretrained_models(self.models_dir)

        if use_bert:
            # CPU 场景：下载 INT8 ONNX 模型
            if self.tts_config.device.type == "cpu":
                int8_onnx_path = self.cnroberta_path / "cnroberta_int8_dynamic.onnx"
                if not int8_onnx_path.exists():
                    download_cnroberta_int8(dir=self.cnroberta_path)
            # GPU 场景：下载原始 PyTorch 模型
            elif not os.path.exists(self.cnroberta_path):
                download_model(
                    filename="chinese-roberta.zip",
                    dir=self.models_dir,
                )
            self.tts_config.cnroberta = CNRoberta(self.cnroberta_path, self.tts_config)

        self.cnhubert_model = None
        self.sv_model = None

        self.punctuation = tuple(Pause.pause_map.keys())

        self.samplerate = 32000
        self.gpt_hz = 25
        self.sovits_hz = 50

        self.audio_queue = AudioQueue(self.samplerate)
        self.audio_queues = {self.samplerate: self.audio_queue}

        logger.info(f"Device: {self.tts_config.device}, dtype: {self.tts_config.dtype}")
        if self.opt.enable_async:
            self._async_executor = ThreadPoolExecutor(
                max_workers=self.opt.async_max_workers,
                thread_name_prefix="gsv-tts",
            )
            self._async_executor_workers = self.opt.async_max_workers


    @serialized
    def configure_optimizations(self, **kwargs) -> TTSOptimizationConfig:
        """Atomically update instance-level optimization settings.

        Existing V5 models receive the new settings on their next runtime
        preparation. Reference-cache limits and the owned async executor are
        updated immediately; Flash Attention and torch.compile take effect on
        the next GPT model load.
        """
        if not kwargs:
            return self.opt

        allowed = set(TTSOptimizationConfig.__dataclass_fields__)
        unknown = set(kwargs) - allowed
        if unknown:
            raise ValueError(
                "Unknown optimization option(s): " + ", ".join(sorted(unknown))
            )
        try:
            new_opt = replace(self.opt, **kwargs)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid optimization configuration: {exc}") from exc

        resolved_flash_attn = _resolve_flash_attn(new_opt.enable_flash_attn)
        if resolved_flash_attn != new_opt.enable_flash_attn:
            new_opt = replace(new_opt, enable_flash_attn=resolved_flash_attn)

        new_kitchen = _resolve_kitchen_backend(
            new_opt.use_kitchen,
            self.tts_config.device,
            getattr(self.tts_config, "dtype", None),
        )

        old_executor = self._async_executor
        if new_opt.enable_async:
            if (
                old_executor is not None
                and self._async_executor_workers == new_opt.async_max_workers
            ):
                new_executor = old_executor
            else:
                new_executor = ThreadPoolExecutor(
                    max_workers=new_opt.async_max_workers,
                    thread_name_prefix="gsv-tts",
                )
        else:
            new_executor = None

        old_opt = self.opt
        cache_changed = (
            old_opt.enable_ref_cache != new_opt.enable_ref_cache
            or old_opt.ref_cache_max_entries != new_opt.ref_cache_max_entries
            or old_opt.ref_cache_max_bytes != new_opt.ref_cache_max_bytes
        )
        if cache_changed:
            old_cache = getattr(self, "ref_feature_cache", None)
            if old_cache is not None:
                old_cache.clear()
            new_cache = RefFeatureCache(
                max_entries=(
                    new_opt.ref_cache_max_entries if new_opt.enable_ref_cache else 0
                ),
                max_bytes=(
                    new_opt.ref_cache_max_bytes if new_opt.enable_ref_cache else 0
                ),
            )
        else:
            new_cache = self.ref_feature_cache

        self.opt = new_opt
        self.ref_feature_cache = new_cache
        self._kitchen_backend = new_kitchen
        self._async_executor = new_executor
        self._async_executor_workers = (
            new_opt.async_max_workers if new_executor is not None else None
        )
        self.tts_config.optimizations = new_opt
        self.tts_config.kitchen_backend = new_kitchen
        self.tts_config.use_flash_attn = new_opt.enable_flash_attn
        self.tts_config.use_torch_compile = new_opt.enable_torch_compile

        if ("enable_flash_attn" in kwargs or "enable_torch_compile" in kwargs) and getattr(self, "gpt_models", None):
            logger.warning(
                "Flash Attention / torch.compile selection applies when GPT models are loaded; "
                "unload and reload an existing GPT model to apply the new setting."
            )

        for sovits in getattr(self, "sovits_models", {}).values():
            sovits.optimizations = new_opt
            sovits.kitchen_backend = new_kitchen
            sovits._v5_runtime_signature = None

        if old_executor is not None and old_executor is not new_executor:
            old_executor.shutdown(wait=False)
        return self.opt

    def close(self):
        """Release the instance-owned async executor without blocking callers."""
        executor = self._async_executor
        self._async_executor = None
        self._async_executor_workers = None
        if executor is not None:
            executor.shutdown(wait=False)

    @serialized
    @torch.inference_mode()
    def infer(
        self,
        spk_audio_path: str | dict,
        prompt_audio_path: str,
        prompt_audio_text: str,
        text: str,
        text_language: Literal["auto", "ja", "zh", "en"] = "auto",
        prompt_language: Literal["auto", "ja", "zh", "en"] = "auto",
        return_subtitles: bool = False,
        top_k: int = 15,
        top_p: float = 1.0,
        temperature: float = 1.0,
        repetition_penalty: float = 1.35,
        noise_scale: float = 0.5,
        speed: float = 1.0,
        gpt_model: str = None,
        sovits_model: str = None,
    ):
        """
        Performs standard Text-to-Speech (TTS) inference to generate audio from text.

        Args:
            spk_audio_path (str | dict): Path(s) to the target speaker's reference audio file(s).
                - If a `str`, it's a single audio file path for the target speaker.
                - If a `dict`, it enables multi-speaker fusion. The format is `{"audio_file_path.wav": weight}`,
            prompt_audio_path (str): Path to the prompt audio file (reference audio for tone/style).
            prompt_audio_text (str): The transcription (text content) of the prompt audio.
            text (str): The target text to be synthesized into speech.
            text_language (str, optional): The language of the target text. Supported options are "auto" (auto-detect), "ja" (Japanese), "zh" (Chinese), and "en" (English).
            prompt_language (str, optional): The language of the prompt audio text. Supported options are "auto" (auto-detect), "ja" (Japanese), "zh" (Chinese), and "en" (English).
            return_subtitles (bool, optional): Whether to return subtitle information (timestamps) for the generated audio.
            top_k (int, optional): Sampling parameter for the GPT model. Limits the next token selection to the top K most probable tokens.
            top_p (float, optional): Sampling parameter for the GPT model. Limits the next token selection to a cumulative probability of P.
            temperature (float, optional): Sampling temperature for the GPT model. Higher values make the output more random/expressive; lower values make it more deterministic.
            repetition_penalty (float, optional): Penalty factor for repetition in the GPT model. Values > 1.0 penalize repetition.
            noise_scale (float, optional): Controls the standard deviation of the acoustic distribution in the SoVITS decoder. A certain amount of noise can enhance audio naturalness.
            speed (float, optional): Speed factor for the generated audio. 1.0 is normal speed, >1.0 is faster, <1.0 is slower.
            gpt_model (str, optional): The GPT model to use for the inference.
            sovits_model (str, optional): The SoVITS model to use for the inference.

        Returns:
            AudioClip: An object encapsulating the generation results, which includes:
                - audio_data (np.ndarray, float32): The generated raw audio waveform data.
                - samplerate (int): The sample rate of the generated audio.
                - audio_len_s (float): The duration of the generated audio in seconds.
                - subtitles (list): Subtitle data corresponding to the generated audio.
                - orig_text (str): The original input text.
        """

        try:
            if not self._check_pause(text):
                text += "."

            if len(text) > 20:
                logger.info(f"Starting inference for text: '{text[:20]}...'")
            else:
                logger.info(f"Starting inference for text: '{text}'")

            if gpt_model is None:
                if len(self.gpt_models) > 0:
                    gpt_model = list(self.gpt_models.keys())[0]
                else:
                    gpt_model = self.default_gpt_path
            if sovits_model is None:
                sovits_model = next(
                    (path for path, model in self.sovits_models.items() if not model.is_v5),
                    self.default_sovits_path,
                )

            logger.info(f"Using GPT model: {gpt_model}")
            logger.info(f"Using SoVITS model: {sovits_model}")

            sovits, ge = self._prepare_sovits_resources(sovits_model, spk_audio_path)
            gpt, prompt, phones1, bert1 = self._prepare_gpt_resources(gpt_model, prompt_audio_path, prompt_audio_text, prompt_language, sovits_model=sovits_model)
            vq_model = sovits.vq_model

            logger.info("Running GPT inference (Text-to-Semantic)...")
            pred_semantic, phones2_tensor, word2ph, norm_text = self._infer_semantic(
                gpt, prompt, phones1, bert1, text, text_language,
                top_k, top_p, temperature, repetition_penalty,
            )

            logger.info("Running SoVITS inference (Semantic-to-Waveform)...")
            audio, attn = vq_model.decode(
                pred_semantic, phones2_tensor, ge, noise_scale=noise_scale, speed=speed
            )

            audio = audio[0, 0, :]
            assign = self._viterbi_monotonic(attn)

            if return_subtitles:
                subtitles = self._get_subtitles(word2ph, assign, speed)

                if not self._check_pause(subtitles[-1]['text']):
                    subtitles.append({
                        "text": word2ph['word'][-1],
                        "start_s": subtitles[-1]['end_s'],
                        "end_s": subtitles[-1]['end_s']
                    })
                subtitles[-1]['end_s'] += 0.2

                subtitles = sub2text_index(subtitles, norm_text, text)
            else:
                subtitles = []

            head_offset = self._find_head_threshold_offsets(audio)
            audio = audio[head_offset:]
            if subtitles:
                self._increment_subtitle_times(subtitles, -head_offset/self.samplerate)
                subtitles[0]["start_s"] = max(0, subtitles[0]["start_s"])

            audio = audio.float().cpu().numpy()
            max_audio = np.abs(audio).max()
            if max_audio > 1:
                audio = audio / max_audio
            audio = np.concatenate([audio, np.zeros((int(0.2*self.samplerate),), dtype=audio.dtype)])

            audio_len_s = len(audio) / self.samplerate

            logger.info(f"Inference complete. Generated {audio_len_s:.2f}s of audio.")

            return AudioClip(self.audio_queue, audio, self.samplerate, audio_len_s, subtitles, text)

        finally:
            self._empty_cache(collect=False)

    @serialized
    @torch.inference_mode()
    def infer_v5(
        self,
        prompt_audio_path: str,
        prompt_audio_text: str,
        text: str,
        text_language: Literal["auto", "ja", "zh", "en"] = "auto",
        prompt_language: Literal["auto", "ja", "zh", "en"] = "auto",
        sample_steps: int = None,
        cfg_rate: float = None,
        speed: float = 1.0,
        top_k: int = 15,
        top_p: float = 1.0,
        temperature: float = 1.0,
        repetition_penalty: float = 1.35,
        gpt_model: str = None,
        sovits_model: str = None,
    ):
        """Synthesize untrimmed 48 kHz V5 audio without added silence.

        Uses one reference audio/transcript pair. Sampling defaults are 4 steps
        and CFG 0 for v5turbo, or 32 steps and CFG 1.30 for v5dev.
        """
        if not prompt_audio_text or not prompt_audio_text.strip():
            raise ValueError("V5 inference requires prompt_audio_text")
        if not text or not text.strip():
            raise ValueError("V5 inference requires text")
        if speed <= 0 or (sample_steps is not None and int(sample_steps) < 1):
            raise ValueError("speed and sample_steps must be positive")
        try:
            if not self._check_pause(text):
                text += "."
            if gpt_model is None:
                gpt_model = next(iter(self.gpt_models), self.default_gpt_path)
            if sovits_model is None:
                sovits_model = next(
                    (path for path, model in self.sovits_models.items() if model.is_v5),
                    Path(self.models_dir) / "v5" / "s2Gv5turbo.pth",
                )
            if sovits_model not in self.sovits_models:
                self.load_sovits_model(sovits_model)
            sovits = self.sovits_models[sovits_model]
            if not sovits.is_v5:
                raise ValueError("infer_v5 requires a v5dev or v5turbo model")
            sovits.prepare_v5_runtime()
            self._v5_request_audio = {}
            gpt, prompt, phones1, bert1 = self._prepare_gpt_resources(
                gpt_model, prompt_audio_path, prompt_audio_text,
                prompt_language, sovits_model=sovits_model,
            )
            refer = self._prepare_v5_reference_encoding(
                sovits, sovits_model, prompt_audio_path, prompt_audio_text,
                prompt_language, prompt, phones1,
            )
            pred_semantic, phones2_tensor, _, _ = self._infer_semantic(
                gpt, prompt, phones1, bert1, text, text_language,
                top_k, top_p, temperature, repetition_penalty,
            )
            audio = sovits.synthesize_v5(
                pred_semantic, phones2_tensor, prompt.unsqueeze(0),
                None, refer, speed, sample_steps, cfg_rate,
            )
            max_audio = audio.abs().max()
            audio = audio / max_audio.clamp_min(1)
            audio = audio.float().cpu().numpy()
            if sovits.samplerate not in self.audio_queues:
                self.audio_queues[sovits.samplerate] = AudioQueue(sovits.samplerate)
            audio_len_s = len(audio) / sovits.samplerate
            return AudioClip(
                self.audio_queues[sovits.samplerate], audio, sovits.samplerate,
                audio_len_s, [], text,
            )
        finally:
            self._v5_request_audio = None
            self._empty_cache(collect=False)

    @serialized
    @torch.inference_mode()
    def infer_stream(
        self,
        spk_audio_path: str | dict,
        prompt_audio_path: str,
        prompt_audio_text: str,
        text: str,
        text_language: Literal["auto", "ja", "zh", "en"] = "auto",
        prompt_language: Literal["auto", "ja", "zh", "en"] = "auto",
        return_subtitles: bool = False,
        is_cut_text: bool = True,
        cut_minlen: int = 10,
        cut_mute: int = 0.4,
        cut_mute_scale_map: dict = {"…": 2.0, ".": 1.5, "。": 1.5, "?": 1.5, "？": 1.5, "!": 1.5, "！": 1.5, ",": 1.0, "，": 1.0, ":": 1.0, "：": 1.0, ";": 1.0, "；": 1.0, "~": 1.0, "、": 0.8, "・": 0.8},
        stream_mode: Literal["token", "sentence"] = "token",
        stream_chunk: int = 25,
        overlap_len: int = 5,
        boost_first_chunk: bool = True,
        top_k: int = 15,
        top_p: float = 1.0,
        temperature: float = 1.0,
        repetition_penalty: float = 1.35,
        noise_scale: float = 0.5,
        speed: float = 1.0,
        gpt_model: str = None,
        sovits_model: str = None,
        debug: str = True,
    ):
        """
        Performs streaming Text-to-Speech (TTS) inference, yielding audio chunks in real-time.

        Args:
            spk_audio_path (str | dict): Path(s) to the target speaker's reference audio file(s).
                - If a `str`, it's a single audio file path for the target speaker.
                - If a `dict`, it enables multi-speaker fusion. The format is `{"audio_file_path.wav": weight}`,
            prompt_audio_path (str): Path to the prompt audio file (reference audio for tone/style).
            prompt_audio_text (str): The transcription (text content) of the prompt audio.
            text (str): The target text to be synthesized into speech.
            text_language (str, optional): The language of the target text. Supported options are "auto" (auto-detect), "ja" (Japanese), "zh" (Chinese), and "en" (English).
            prompt_language (str, optional): The language of the prompt audio text. Supported options are "auto" (auto-detect), "ja" (Japanese), "zh" (Chinese), and "en" (English).
            return_subtitles (bool, optional): Whether to return subtitle information (timestamps) for the generated audio.
            is_cut_text (bool, optional): Whether to split the input text into smaller segments based on punctuation.
            cut_minlen (int, optional): The minimum length of a text segment. Segments shorter than this will be merged.
            cut_mute (float, optional): Duration of silence (in seconds) to insert between text segments.
            cut_mute_scale_map (dict, optional): A mapping to scale the mute duration (cut_mute) for specific punctuation marks.
            stream_mode (Literal["token", "sentence"], optional): The strategy for streaming. "token" yields audio as a specific chunk size of GPT tokens is accumulated; "sentence" yields audio after completing full sentences.
            stream_chunk (int, optional): The number of tokens to process in one chunk when using 'token' mode.
            overlap_len (int, optional): The number of overlapping tokens between chunks to ensure smooth audio transitions.
            boost_first_chunk (bool, optional): If True, reduces initial latency but may introduce noise in short audio.
            top_k (int, optional): Sampling parameter for the GPT model. Limits the next token selection to the top K most probable tokens.
            top_p (float, optional): Sampling parameter for the GPT model. Limits the next token selection to a cumulative probability of P.
            temperature (float, optional): Sampling temperature for the GPT model. Higher values make the output more random/expressive; lower values make it more deterministic.
            repetition_penalty (float, optional): Penalty factor for repetition in the GPT model. Values > 1.0 penalize repetition.
            noise_scale (float, optional): Controls the standard deviation of the acoustic distribution in the SoVITS decoder. A certain amount of noise can enhance audio naturalness.
            speed (float, optional): Speed factor for the generated audio. 1.0 is normal speed, >1.0 is faster, <1.0 is slower.
            gpt_model (str, optional): The GPT model to use for the inference.
            sovits_model (str, optional): The SoVITS model to use for the inference.
            debug (bool, optional): When set to "False", certain outputs can be suppressed.

        Yields:
            AudioClip: An object encapsulating a chunk of the generated audio stream, which includes:
                - audio_data (np.ndarray, float32): The generated raw audio waveform data.
                - samplerate (int): The sample rate of the generated audio.
                - audio_len_s (float): The duration of the generated audio in seconds.
                - subtitles (list): Subtitle data specific to this chunk.
                - orig_text (str): The original input text.
        """

        try:
            if not self._check_pause(text):
                text += "."

            if len(text) > 20:
                logger.info(f"Starting Stream inference for text: '{text[:20]}...'")
            else:
                logger.info(f"Starting Stream inference for text: '{text}'")

            if stream_mode == "sentence": stream_chunk: int = 10000
            if not is_cut_text: cut_minlen = 10000
            cut_mute = cut_mute / speed

            if gpt_model is None:
                if len(self.gpt_models) > 0:
                    gpt_model = list(self.gpt_models.keys())[0]
                else:
                    gpt_model = self.default_gpt_path
            if sovits_model is None:
                sovits_model = next(
                    (path for path, model in self.sovits_models.items() if not model.is_v5),
                    self.default_sovits_path,
                )

            logger.info(f"Using GPT model: {gpt_model}")
            logger.info(f"Using SoVITS model: {sovits_model}")

            sovits, ge = self._prepare_sovits_resources(sovits_model, spk_audio_path)
            gpt, prompt, phones1, bert1 = self._prepare_gpt_resources(gpt_model, prompt_audio_path, prompt_audio_text, prompt_language, sovits_model=sovits_model)
            t2s_model = gpt.t2s_model
            vq_model = sovits.vq_model

            overlap_samples = overlap_len * vq_model.samples_per_frame

            cur_text_l = 0
            audio_len_s = 0
            last_end_s = 0

            text_cuts = cut_text(text, cut_minlen)
            for i, text_cut in enumerate(text_cuts):
                if debug: logger.info(f"Processing segment {i+1}/{len(text_cuts)}: '{text_cut}'")

                phones2, word2ph, bert2, norm_text = get_phones_and_bert(text_cut, self.tts_config, text_language)

                curr_phoneme_ids = torch.LongTensor(phones1 + phones2).to(self.tts_config.device).unsqueeze(0)
                curr_bert = torch.cat([bert1, bert2]).unsqueeze(0)

                generator = t2s_model.infer_stream(
                    curr_phoneme_ids,
                    prompt,
                    curr_bert,
                    top_k=top_k,
                    top_p=top_p,
                    temperature=temperature,
                    repetition_penalty=repetition_penalty,
                    stream_chunk=stream_chunk,
                    boost_first_chunk=boost_first_chunk if i == 0 else False,
                    debug=debug,
                )

                phones2_tensor = torch.LongTensor(phones2).to(self.tts_config.device).unsqueeze(0)

                last_subtitles_end = 0
                last_overlap_audio = None
                valid_start_idx = 0
                chunk_idx = 0
                for pred_semantic, is_final in generator:
                    audio, attn = vq_model.decode(
                        pred_semantic,
                        phones2_tensor,
                        ge,
                        noise_scale=noise_scale,
                        speed=speed,
                        stream_mode=True,
                        valid_start_idx=valid_start_idx,
                        overlap_len=overlap_len,
                    )

                    if not last_overlap_audio is None:
                        audio, offset = self._sola_algorithm(last_overlap_audio, audio, overlap_samples)
                    last_overlap_audio = audio[:, :, -overlap_samples:].clone()

                    if not is_final:
                        audio = audio[:, :, :-overlap_samples]
                        attn = attn[:, :-overlap_len, :]
                        valid_start_idx = attn.shape[1]

                    audio = audio[0, 0, :]

                    if return_subtitles:
                        assign = self._viterbi_monotonic(attn)
                        if self._is_normal_assign(assign) or is_final:
                            subtitles = self._get_subtitles(word2ph, assign, speed, last_end_s=last_end_s)
                        else:
                            subtitles = []
                    else:
                        subtitles = []

                    if chunk_idx == 0:
                        head_offset = self._find_head_threshold_offsets(audio)
                        audio = audio[head_offset:]
                    if subtitles:
                        self._increment_subtitle_times(subtitles, -head_offset/self.samplerate)
                        subtitles[0]["start_s"] = max(last_end_s, subtitles[0]["start_s"])

                    if is_final:
                        if text_cut[-1] in cut_mute_scale_map:
                            cut_mute_scale = cut_mute_scale_map[text_cut[-1]]
                        elif "…" in cut_mute_scale_map and text_cut[-3:] in ["...", "。。。"]:
                            cut_mute_scale = cut_mute_scale_map["…"]
                        else:
                            cut_mute_scale = 1.0

                        silence = torch.zeros((int(cut_mute * cut_mute_scale * self.samplerate),), dtype=audio.dtype, device=audio.device)
                        audio = torch.concatenate([audio, silence])

                        if subtitles:
                            if not self._check_pause(subtitles[-1]['text']):
                                subtitles.append({
                                    "text": word2ph['word'][-1],
                                    "start_s": subtitles[-1]['end_s'],
                                    "end_s": subtitles[-1]['end_s']
                                })
                            subtitles[-1]['end_s'] += cut_mute * cut_mute_scale
                            last_end_s = subtitles[-1]['end_s']

                    if subtitles:
                        subtitles = sub2text_index(subtitles, norm_text, text_cut)
                        self._increment_subtitle_indices(subtitles, cur_text_l)
                        new_subtitles = subtitles[last_subtitles_end:]
                        last_subtitles_end = len(subtitles)-1
                        if not is_final and new_subtitles: new_subtitles[-1]['end_s'] = None
                    else:
                        new_subtitles = []

                    audio = audio.float().cpu().numpy()

                    audio_len_s += len(audio) / self.samplerate

                    yield AudioClip(self.audio_queue, audio, self.samplerate, audio_len_s, new_subtitles, text)

                    chunk_idx += 1

                vq_model.enc_p.y_overlap = None
                cur_text_l += len(text_cut)

            if debug: logger.info(f"Stream inference complete. Generated {audio_len_s:.2f}s of audio.")

        finally:
            self._empty_cache(collect=False)

    @serialized
    @torch.inference_mode()
    def infer_batched(
        self,
        spk_audio_paths: str | dict | list[str | dict],
        prompt_audio_paths: str | list[str],
        prompt_audio_texts: str | list[str],
        texts: str | list[str],
        text_languages: Literal["auto", "ja", "zh", "en"] | list[str] = "auto",
        prompt_languages: Literal["auto", "ja", "zh", "en"] | list[str] = "auto",
        return_subtitles: bool = False,
        is_cut_text: bool = True,
        cut_minlen: int = 10,
        cut_mute: int = 0.4,
        cut_mute_scale_map: dict = {"…": 2.0, ".": 1.5, "。": 1.5, "?": 1.5, "？": 1.5, "!": 1.5, "！": 1.5, ",": 1.0, "，": 1.0, ":": 1.0, "：": 1.0, ";": 1.0, "；": 1.0, "~": 1.0, "、": 0.8, "・": 0.8},
        top_k: int = 15,
        top_p: float = 1.0,
        temperature: float = 1.0,
        repetition_penalty: float = 1.35,
        noise_scale: float = 0.5,
        speed: float = 1.0,
        bert_batch_size: int = 20,
        sovits_batch_size: int = 10,
        gpt_model: str = None,
        sovits_model: str = None,
    ) -> tuple[AudioClip]:
        """
        Performs batched Text-to-Speech (TTS) inference to generate multiple audio clips simultaneously.

        Args:
            spk_audio_paths (str | dict | list[str | dict]): Path(s) to the target speaker's reference audio file(s).
                - If a `str`, it's a single audio file path for the target speaker.
                - If a `dict`, it enables multi-speaker fusion. The format is `{"audio_file_path.wav": weight}`,
            prompt_audio_paths (str | list[str]): Path to the prompt audio file (reference audio for tone/style).
            prompt_audio_texts (str | list[str]): The transcription (text content) of the prompt audio.
            texts (str | list[str]): The target text to be synthesized into speech.
            text_languages (Literal["auto", "ja", "zh", "en"] | list[str], optional): The language of each target text. Supported options are "auto" (auto-detect), "ja" (Japanese), "zh" (Chinese), and "en" (English).
            prompt_languages (Literal["auto", "ja", "zh", "en"] | list[str], optional): The language of each prompt audio text. Supported options are "auto" (auto-detect), "ja" (Japanese), "zh" (Chinese), and "en" (English).
            return_subtitles (bool, optional): Whether to return subtitle information (timestamps) for the generated audio.
            is_cut_text (bool, optional): Whether to split the input text into smaller segments based on punctuation.
            cut_minlen (int, optional): The minimum length of a text segment. Segments shorter than this will be merged.
            cut_mute (float, optional): Duration of silence (in seconds) to insert between text segments.
            cut_mute_scale_map (dict, optional): A mapping to scale the mute duration (cut_mute) for specific punctuation marks.
            top_k (int, optional): Sampling parameter for the GPT model. Limits the next token selection to the top K most probable tokens.
            top_p (float, optional): Sampling parameter for the GPT model. Limits the next token selection to a cumulative probability of P.
            temperature (float, optional): Sampling temperature for the GPT model. Higher values make the output more random/expressive; lower values make it more deterministic.
            repetition_penalty (float, optional): Penalty factor for repetition in the GPT model. Values > 1.0 penalize repetition.
            noise_scale (float, optional): Controls the standard deviation of the acoustic distribution in the SoVITS decoder. A certain amount of noise can enhance audio naturalness.
            speed (float, optional): Speed factor for the generated audio. 1.0 is normal speed, >1.0 is faster, <1.0 is slower.
            bert_batch_size (int, optional): Number of samples to process in one Bert forward pass.
            sovits_batch_size (int, optional): Number of samples to process in one SoVITS forward pass.
            gpt_model (str, optional): The GPT model to use for the inference.
            sovits_model (str, optional): The SoVITS model to use for the inference.

        Returns:
            Tuple: A tuple of AudioClip objects in the same order as the input `texts`.
                Each AudioClip contains:
                - audio_data (np.ndarray, float32): The generated raw audio waveform data.
                - samplerate (int): The sample rate of the generated audio.
                - audio_len_s (float): The duration of the generated audio in seconds.
                - subtitles (list): Subtitle data specific to this chunk.
                - orig_text (str): The original input text.
        """

        try:
            if isinstance(texts, str):
                texts = [texts]

            texts = [t if self._check_pause(t) else t + "." for t in texts]

            if not is_cut_text: cut_minlen = 10000
            cut_mute = cut_mute / speed

            n = len(texts)

            logger.info(f"Starting batched TTS inference: processing {n} text segments.")

            if isinstance(spk_audio_paths, (str,dict)):
                spk_audio_paths = [spk_audio_paths]*n
            if isinstance(prompt_audio_paths, str):
                prompt_audio_paths = [prompt_audio_paths]*n
            if isinstance(prompt_audio_texts, str):
                prompt_audio_texts = [prompt_audio_texts]*n
            if isinstance(text_languages, str):
                text_languages = [text_languages]*n
            if isinstance(prompt_languages, str):
                prompt_languages = [prompt_languages]*n

            if gpt_model is None:
                if len(self.gpt_models) > 0:
                    gpt_model = list(self.gpt_models.keys())[0]
                else:
                    gpt_model = self.default_gpt_path
            if sovits_model is None:
                sovits_model = next(
                    (path for path, model in self.sovits_models.items() if not model.is_v5),
                    self.default_sovits_path,
                )

            logger.info(f"Using GPT model: {gpt_model}")
            logger.info(f"Using SoVITS model: {sovits_model}")

            if gpt_model not in self.gpt_models:
                self.load_gpt_model(gpt_model)
            if sovits_model not in self.sovits_models:
                self.load_sovits_model(sovits_model)

            gpt = self.gpt_models[gpt_model]
            sovits = self.sovits_models[sovits_model]

            t2s_model = gpt.t2s_model
            vq_model = sovits.vq_model

            all_segments = []
            segment_to_original_map = []

            for idx, text in enumerate(texts):
                text_cuts = cut_text(text, cut_minlen)
                for text_cut in text_cuts:
                    all_segments.append(text_cut)
                    segment_to_original_map.append(idx)

            n_orig = len(texts)
            n_segs = len(all_segments)

            def expand_input(inp):
                return [inp[segment_to_original_map[i]] for i in range(n_segs)]

            spk_audio_paths = expand_input(spk_audio_paths)
            prompt_audio_paths = expand_input(prompt_audio_paths)
            prompt_audio_texts = expand_input(prompt_audio_texts)
            text_languages = expand_input(text_languages)
            prompt_languages = expand_input(prompt_languages)

            orig_texts = texts
            texts = all_segments

            logger.info("Processing text to phones and BERT features...")

            all_phones2 = []
            all_word2ph = []
            all_bert2 = []
            all_norm_text = []

            for i in tqdm(range(0, len(texts), bert_batch_size)):
                batch_texts = texts[i : i + bert_batch_size]
                batch_text_languages = text_languages[i : i + bert_batch_size]

                batch_phones2, batch_word2ph, batch_bert2, batch_norm_text = get_phones_and_bert(batch_texts, self.tts_config, batch_text_languages)

                all_phones2.extend(batch_phones2)
                all_word2ph.extend(batch_word2ph)
                all_bert2.extend(batch_bert2)
                all_norm_text.extend(batch_norm_text)

            all_phoneme_ids = []
            all_prompts = []
            all_bert_features = []
            all_ge = []

            for items in zip(spk_audio_paths, prompt_audio_paths, prompt_audio_texts, all_phones2, all_bert2, prompt_languages):

                (spk_audio_path, prompt_audio_path, prompt_audio_text, phones2, bert2, prompt_language) = items

                _, prompt, phones1, bert1 = self._prepare_gpt_resources(
                    gpt_model, prompt_audio_path, prompt_audio_text, prompt_language,
                    sovits_model=sovits_model,
                )

                if isinstance(spk_audio_path, dict):
                    weight_sum = sum(spk_audio_path.values())

                    ge = None
                    for audio_path, weight in spk_audio_path.items():
                        if (audio_path not in self.spk_audio_cache) or (sovits_model not in self.spk_audio_cache[audio_path]["ge"]):
                            self.cache_spk_audio(audio_path, sovits_model=sovits_model)

                        if ge is None:
                            ge = self.spk_audio_cache[audio_path]["ge"][sovits_model] * (weight / weight_sum)
                        else:
                            ge += self.spk_audio_cache[audio_path]["ge"][sovits_model] * (weight / weight_sum)
                else:
                    if (spk_audio_path not in self.spk_audio_cache) or (sovits_model not in self.spk_audio_cache[spk_audio_path]["ge"]):
                        self.cache_spk_audio(spk_audio_path, sovits_model=sovits_model)

                    ge = self.spk_audio_cache[spk_audio_path]["ge"][sovits_model]

                phoneme_ids = torch.LongTensor(phones1 + phones2).to(self.tts_config.device)
                bert = torch.cat([bert1, bert2])

                all_phoneme_ids.append(phoneme_ids)
                all_prompts.append(prompt.squeeze(0))
                all_bert_features.append(bert)
                all_ge.append(ge.squeeze(0))

            logger.info("Running GPT batched inference (Text-to-Semantic)...")
            pred_semantic, semantic_orig_idx = t2s_model.infer_batched(
                all_phoneme_ids,
                all_prompts,
                all_bert_features,
                top_k=top_k,
                top_p=top_p,
                temperature=temperature,
                repetition_penalty=repetition_penalty,
            )

            semantic_lengths = torch.tensor([len(semantic) for semantic in pred_semantic], device=self.tts_config.device)

            idx_map = torch.argsort(semantic_lengths)

            # 将排序后的索引进行双端交错重排，平衡各 Batch 间的序列长度，避免因长短不一导致的计算负载不均
            n = len(idx_map)
            sorted_indices = torch.arange(n, device=self.tts_config.device)
            interleave_idx = torch.zeros(n, dtype=torch.long, device=self.tts_config.device)
            interleave_idx[0::2] = sorted_indices[:(n + 1) // 2]
            interleave_idx[1::2] = sorted_indices[(n + 1) // 2:].flip(0)

            idx_map = idx_map[interleave_idx]

            pred_semantic = [pred_semantic[i] for i in idx_map.tolist()]
            semantic_orig_idx = semantic_orig_idx[idx_map]
            semantic_lengths = semantic_lengths[idx_map]

            logger.info("Running SoVITS batched inference (Semantic-to-Waveform)...")

            generated_audios = []
            generated_subtitles = []
            num_samples = len(pred_semantic)

            for i in tqdm(range(0, num_samples, sovits_batch_size)):
                batch_end = min(i + sovits_batch_size, num_samples)

                semantic_list = pred_semantic[i:batch_end]
                curr_orig_indices = semantic_orig_idx[i:batch_end]
                curr_lengths = semantic_lengths[i:batch_end]

                ge_list = []
                phones2_list = []
                phone_lens = []
                for idx, length in enumerate(curr_lengths):
                    orig_idx = curr_orig_indices[idx]
                    ge_list.append(all_ge[orig_idx].expand(-1, length))
                    phones2_list.append(torch.LongTensor(all_phones2[orig_idx]).to(self.tts_config.device))
                    phone_lens.append(len(all_phones2[orig_idx]))

                curr_ge = torch.cat(ge_list, dim=1).unsqueeze(0)
                curr_semantic = torch.cat(semantic_list).unsqueeze(0).unsqueeze(0)
                curr_phones2 = torch.cat(phones2_list).unsqueeze(0)

                phone_lens = torch.tensor(phone_lens, device=self.tts_config.device)
                ends = torch.cumsum(phone_lens, dim=0)
                starts = ends - phone_lens
                pairs = torch.stack([starts, ends], dim=1)
                slice_indices = torch.repeat_interleave(pairs, curr_lengths * 2, dim=0)

                curr_word2ph = {
                    "word": [w for idx in curr_orig_indices for w in all_word2ph[idx]["word"]],
                    "ph": [p for idx in curr_orig_indices for p in all_word2ph[idx]["ph"]]
                }

                # ge [B, D, T]
                # semantic [n_q, B, N]

                audio_batch, attn = vq_model.decode(
                    curr_semantic, curr_phones2, curr_ge, noise_scale=noise_scale, speed=speed, cuda_graph=False, slice_indices=slice_indices
                )

                audio_batch = audio_batch[0, 0, :]

                if return_subtitles:
                    assign = self._viterbi_monotonic(attn)
                    subtitles = self._get_subtitles(curr_word2ph, assign, speed)

                    if not self._check_pause(subtitles[-1]['text']):
                        subtitles.append({
                            "text": curr_word2ph['word'][-1],
                            "start_s": subtitles[-1]['end_s'],
                            "end_s": subtitles[-1]['end_s']
                        })

                max_audio = torch.abs(audio_batch).max()
                if max_audio > 1.0:
                    audio_batch = audio_batch / max_audio

                if return_subtitles:
                    last_i = 0
                    for j in range(len(semantic_list)):
                        best_i = self._find_subtitles(subtitles, all_word2ph[curr_orig_indices[j]], last_i)
                        subtitle = subtitles[last_i:best_i]
                        last_i = best_i

                        last_actual_len = int(subtitle[0]["start_s"] * self.samplerate)
                        actual_len = int(subtitle[-1]["end_s"] * self.samplerate)
                        audio = audio_batch[last_actual_len:actual_len]

                        head_offset = self._find_head_threshold_offsets(audio)
                        tail_offset = self._find_tail_threshold_offsets(audio)
                        audio = audio[head_offset:-tail_offset].float().cpu().numpy()

                        subtitle[0]["start_s"] += head_offset / self.samplerate
                        subtitle[-1]["end_s"] -= tail_offset / self.samplerate

                        subtitle = sub2text_index(subtitle, all_norm_text[curr_orig_indices[j]], texts[curr_orig_indices[j]])

                        generated_audios.append(audio)
                        generated_subtitles.append(subtitle)
                else:
                    last_actual_len = 0
                    for j in range(len(semantic_list)):
                        actual_len = last_actual_len + curr_lengths[j] * 2 * vq_model.samples_per_frame / speed
                        audio = audio_batch[int(last_actual_len):int(actual_len)]
                        last_actual_len = actual_len

                        head_offset = self._find_head_threshold_offsets(audio)
                        tail_offset = self._find_tail_threshold_offsets(audio)
                        audio = audio[head_offset:-tail_offset].float().cpu().numpy()

                        generated_audios.append(audio)

            logger.info(f"Inference complete. Generated {len(generated_audios)} audio segments.")

            ordered_audios = [None] * len(generated_audios)
            ordered_subtitles = [None] * len(generated_audios)
            for current_pos, original_pos in enumerate(semantic_orig_idx.tolist()):
                ordered_audios[original_pos] = generated_audios[current_pos]
                if return_subtitles:
                    ordered_subtitles[original_pos] = generated_subtitles[current_pos]

            last_orig_idx = None
            final_ordered_audios = [[] for _ in range(n_orig)]
            final_ordered_subtitles = [[] for _ in range(n_orig)]
            for i, (audio_data, subtitle) in enumerate(zip(ordered_audios, ordered_subtitles)):
                orig_idx = segment_to_original_map[i]
                final_ordered_audios[orig_idx].append(audio_data)

                if texts[i][-1] in cut_mute_scale_map:
                    cut_mute_scale = cut_mute_scale_map[texts[i][-1]]
                elif "…" in cut_mute_scale_map and texts[i][-3:] in ["...", "。。。"]:
                    cut_mute_scale = cut_mute_scale_map["…"]
                else:
                    cut_mute_scale = 1.0
                silence = np.zeros((int(cut_mute * cut_mute_scale * self.samplerate),), dtype=audio_data.dtype)
                final_ordered_audios[orig_idx].append(silence)

                if return_subtitles:
                    if orig_idx != last_orig_idx:
                        cur_text_l = 0
                        last_orig_idx = orig_idx

                    subtitle[-1]["end_s"] += cut_mute * cut_mute_scale
                    self._increment_subtitle_indices(subtitle, cur_text_l)
                    final_ordered_subtitles[orig_idx].append(subtitle)

                    cur_text_l += len(texts[i])

            result = []
            for audio_list, subtitles_list, orig_text in zip(final_ordered_audios, final_ordered_subtitles, orig_texts):
                audio = np.concatenate(audio_list)
                audio_len_s = len(audio) / self.samplerate

                if return_subtitles:
                    subtitle = self._cat_subtitles(*subtitles_list)
                    result.append(AudioClip(self.audio_queue, audio, self.samplerate, audio_len_s, subtitle, orig_text))
                else:
                    result.append(AudioClip(self.audio_queue, audio, self.samplerate, audio_len_s, [], orig_text))

            return tuple(result)

        finally:
            self._empty_cache(collect=False)

    @torch.inference_mode()
    def infer_vc(
        self,
        spk_audio_path: str | dict,
        prompt_audio_path: str,
        prompt_audio_text: str,
        prompt_language: Literal["auto", "ja", "zh", "en"] = "auto",
        noise_scale: float = 0.5,
        speed: float = 1.0,
        sovits_model: str = None,
    ):
        """
        Performs Voice Conversion (VC) to change the timbre of the input audio to the target speaker.

        Args:
            spk_audio_path (str | dict): Path(s) to the target speaker's reference audio file(s).
                - If a `str`, it's a single audio file path for the target speaker.
                - If a `dict`, it enables multi-speaker fusion. The format is `{"audio_file_path.wav": weight}`,
            prompt_audio_path (str): Path to the prompt audio file (reference audio for tone/style).
            prompt_audio_text (str): The transcription (text content) of the prompt audio.
            prompt_language (str, optional): The language of the prompt audio text. Supported options are "auto" (auto-detect), "ja" (Japanese), "zh" (Chinese), and "en" (English). Defaults to "auto".
            noise_scale (float, optional): Controls the standard deviation of the acoustic distribution in the SoVITS decoder. A certain amount of noise can enhance audio naturalness.
            speed (float, optional): Speed factor for the generated audio. 1.0 is normal speed, >1.0 is faster, <1.0 is slower.
            sovits_model (str, optional): The SoVITS model to use for the inference.

        Returns:
            AudioClip: An object encapsulating the generation results, which includes:
                - audio_data (np.ndarray, float32): The generated raw audio waveform data.
                - samplerate (int): The sample rate of the generated audio.
                - audio_len_s (float): The duration of the generated audio in seconds.
                - subtitles (list): Subtitle data corresponding to the generated audio.
                - orig_text (str): The original input text.
        """

        try:
            if not self._check_pause(prompt_audio_text):
                prompt_audio_text += "."

            logger.info(f"Starting VC inference. Prompt audio: {prompt_audio_path}")

            if sovits_model is None:
                sovits_model = next(
                    (path for path, model in self.sovits_models.items() if not model.is_v5),
                    self.default_sovits_path,
                )

            logger.info(f"Using SoVITS model: {sovits_model}")

            sovits, ge = self._prepare_sovits_resources(sovits_model, spk_audio_path)
            vq_model = sovits.vq_model

            logger.info("Extracting semantic features from prompt audio...")
            if self.cnhubert_model is None:
                self.cnhubert_model = CNHubert(self.cnhubert_path, self.tts_config)

            prompt = self._get_prompt(self.cnhubert_model, sovits, prompt_audio_path)

            if not self.always_load_cnhubert:
                self.cnhubert_model = None

            logger.info("Processing text to phones and BERT features...")
            phones, word2ph, _, norm_text = get_phones_and_bert(prompt_audio_text, self.tts_config, prompt_language)

            phones_tensor = torch.LongTensor(phones).to(self.tts_config.device).unsqueeze(0)

            logger.info("Running SoVITS inference (Semantic-to-Waveform)...")
            audio, attn = vq_model.decode(
                prompt.unsqueeze(0), phones_tensor, ge, noise_scale=noise_scale, speed=speed
            )

            audio = audio[0, 0, :].float().cpu().numpy()
            assign = self._viterbi_monotonic(attn)
            subtitles = self._get_subtitles(word2ph, assign, speed)

            if not self._check_pause(subtitles[-1]['text']):
                subtitles.append({
                    "text": word2ph['word'][-1],
                    "start_s": subtitles[-1]['end_s'],
                    "end_s": subtitles[-1]['end_s']
                })
            subtitles[-1]['end_s'] += 0.2

            subtitles = sub2text_index(subtitles, norm_text, prompt_audio_text)

            max_audio = np.abs(audio).max()
            if max_audio > 1:
                audio = audio / max_audio
            audio = np.concatenate([audio, np.zeros((int(0.2*self.samplerate),), dtype=audio.dtype)])

            audio_len_s = len(audio) / self.samplerate

            logger.info(f"VC Inference complete. Generated {audio_len_s:.2f}s of audio.")

            return AudioClip(self.audio_queue, audio, self.samplerate, audio_len_s, subtitles, prompt_audio_text)

        finally:
            self._empty_cache(collect=False)

    def _infer_semantic(self, gpt, prompt, phones1, bert1, text, text_language, top_k, top_p, temperature, repetition_penalty):
        phones2, word2ph, bert2, norm_text = get_phones_and_bert(text, self.tts_config, text_language)
        device = self.tts_config.device
        all_phoneme_ids = torch.LongTensor(phones1 + phones2).to(device).unsqueeze(0)
        bert = torch.cat([bert1, bert2]).unsqueeze(0)
        pred_semantic = gpt.t2s_model.infer(
            all_phoneme_ids, prompt, bert, top_k=top_k, top_p=top_p,
            temperature=temperature, repetition_penalty=repetition_penalty,
        )
        phones2_tensor = torch.LongTensor(phones2).to(device).unsqueeze(0)
        return pred_semantic, phones2_tensor, word2ph, norm_text


    def _prepare_gpt_resources(self, gpt_model, prompt_audio_path, prompt_audio_text, prompt_language, sovits_model=None):
        if gpt_model not in self.gpt_models:
            self.load_gpt_model(gpt_model)

        if sovits_model is None:
            sovits_model = next(iter(self.sovits_models))
        cache_key = self._prompt_audio_cache_key(
            sovits_model, prompt_audio_path, prompt_audio_text, prompt_language
        )
        cached = self._get_prompt_variants().get(cache_key) if cache_key is not None else None
        if cached is None and cache_key is not None:
            current = self.prompt_audio_cache.get(prompt_audio_path)
            if current is not None and current.get("cache_key") == cache_key:
                cached = current
        if cached is None:
            self.cache_prompt_audio(
                prompt_audio_paths=prompt_audio_path, prompt_audio_texts=prompt_audio_text,
                prompt_language=prompt_language, sovits_model=sovits_model,
            )
        else:
            self.prompt_audio_cache[prompt_audio_path] = cached

        prompt = self.prompt_audio_cache[prompt_audio_path]["prompt"]
        phones1 = self.prompt_audio_cache[prompt_audio_path]["phones1"]
        bert1 = self.prompt_audio_cache[prompt_audio_path]["bert1"]

        gpt = self.gpt_models[gpt_model]

        return gpt, prompt, phones1, bert1

    @staticmethod
    def _audio_file_signature(audio_path):
        """Return a stat-based identity; disable caching when the source is not a local file."""
        try:
            path = os.path.normcase(os.path.realpath(os.fspath(audio_path)))
            stat = os.stat(path)
        except (OSError, TypeError, ValueError):
            return None
        return (
            path,
            getattr(stat, "st_dev", None),
            getattr(stat, "st_ino", None),
            stat.st_size,
            getattr(stat, "st_mtime_ns", int(stat.st_mtime * 1_000_000_000)),
            getattr(stat, "st_ctime_ns", int(stat.st_ctime * 1_000_000_000)),
        )

    def _prompt_audio_cache_key(self, sovits_model, prompt_audio_path, prompt_audio_text, prompt_language):
        model = self.sovits_models.get(sovits_model)
        model_identity = id(getattr(model, "vq_model", model)) if model is not None else None
        signature = self._audio_file_signature(prompt_audio_path)
        if signature is None:
            return None
        return (model_path(sovits_model), prompt_audio_text, prompt_language, signature, model_identity, model_generation(model))

    def _get_prompt_variants(self):
        cache = getattr(self, "_prompt_variants", None)
        if cache is None:
            cache = TensorCache()
            self._prompt_variants = cache
        return cache

    @property
    def v5_reference_cache(self):
        """Backward-compatible alias for the generic reference feature cache."""
        return getattr(self, "ref_feature_cache", None)

    @v5_reference_cache.setter
    def v5_reference_cache(self, cache):
        self.ref_feature_cache = cache

    def _get_ref_feature_cache(self):
        cache = getattr(self, "ref_feature_cache", None)
        if cache is None:
            opt = getattr(self, "opt", TTSOptimizationConfig())
            cache = RefFeatureCache(
                max_entries=opt.ref_cache_max_entries if opt.enable_ref_cache else 0,
                max_bytes=opt.ref_cache_max_bytes if opt.enable_ref_cache else 0,
            )
            self.ref_feature_cache = cache
        return cache

    def _get_v5_reference_cache(self):
        """Backward-compatible alias; new code uses _get_ref_feature_cache()."""
        return self._get_ref_feature_cache()

    def _make_v5_reference_cache_key(
        self, sovits, sovits_model, audio_path, prompt_audio_text, prompt_language
    ):
        signature = self._audio_file_signature(audio_path)
        if signature is None:
            return None

        data = sovits.hps.data
        return RefFeatureCacheKey(
            audio_path=signature[0],
            audio_signature=signature,
            prompt_audio_text=prompt_audio_text,
            prompt_language=prompt_language,
            sovits_model=str(sovits_model),
            model_identity=id(sovits.vq_model),
            model_version=str(sovits.hps.model.version),
            sampling_rate=int(data.sampling_rate),
            filter_length=int(data.filter_length),
            hop_length=int(data.hop_length),
            win_length=int(data.win_length),
            device=str(self.tts_config.device),
            dtype=str(self.tts_config.dtype),
            model_generation=model_generation(sovits),
        )

    def _prepare_v5_reference_encoding(
        self, sovits, sovits_model, audio_path, prompt_audio_text,
        prompt_language, prompt, prompt_phones,
    ):
        cache_enabled = getattr(
            getattr(self, "opt", None), "enable_ref_cache", True
        )
        cache = self._get_ref_feature_cache() if cache_enabled else None
        cache_key = (
            self._make_v5_reference_cache_key(
                sovits, sovits_model, audio_path, prompt_audio_text, prompt_language
            )
            if cache is not None else None
        )
        if cache is not None and cache_key is not None:
            cached = cache.get(cache_key)
            if cached is not None:
                logger.debug("V5 acoustic reference cache hit: %s", audio_path)
                return cached

        reference = self._prepare_v5_reference(sovits.hps, audio_path)
        prompt_codes = prompt.unsqueeze(0)
        prompt_phones_tensor = torch.as_tensor(
            prompt_phones, device=prompt.device
        ).unsqueeze(0)
        encoded = sovits.encode_v5_reference(
            prompt_codes, prompt_phones_tensor, reference
        )
        if cache is not None and cache_key is not None and cache.put(cache_key, encoded):
            logger.debug("Cached V5 acoustic reference: %s", audio_path)
        return encoded

    @serialized
    def get_reference_cache_info(self):
        """Return reference-feature cache counters and retained tensor bytes."""
        return self._get_ref_feature_cache().info()

    @serialized
    def get_v5_reference_cache_info(self):
        """Backward-compatible V5 reference-cache statistics API."""
        return self.get_reference_cache_info()

    def _prepare_sovits_resources(self, sovits_model, spk_audio_path):
        if sovits_model not in self.sovits_models:
            self.load_sovits_model(sovits_model)

        if self.sovits_models[sovits_model].is_v5:
            raise ValueError("Use infer_v5 for V5 models")

        if isinstance(spk_audio_path, dict):
            weight_sum = sum(spk_audio_path.values())

            ge = None
            for audio_path, weight in spk_audio_path.items():
                if (audio_path not in self.spk_audio_cache) or (sovits_model not in self.spk_audio_cache[audio_path]["ge"]):
                    self.cache_spk_audio(audio_path, sovits_model=sovits_model)

                if ge is None:
                    ge = self.spk_audio_cache[audio_path]["ge"][sovits_model] * (weight / weight_sum)
                else:
                    ge += self.spk_audio_cache[audio_path]["ge"][sovits_model] * (weight / weight_sum)
        else:
            if (spk_audio_path not in self.spk_audio_cache) or (sovits_model not in self.spk_audio_cache[spk_audio_path]["ge"]):
                self.cache_spk_audio(spk_audio_path, sovits_model=sovits_model)

            ge = self.spk_audio_cache[spk_audio_path]["ge"][sovits_model]

        sovits = self.sovits_models[sovits_model]

        return sovits, ge

    @serialized
    def verify_speaker(self, speaker1_audio: str, speaker2_audio: str):
        """
        Verifies the similarity between two speaker audio files.

        Args:
            speaker1_audio (str): Path to the first speaker's audio file.
            speaker2_audio (str): Path to the second speaker's audio file.

        Returns:
            numpy.ndarray: A similarity score between the two speakers' embeddings.
        """

        try:
            if not self.sovits_models:
                logger.error('No SoVITS models are currently loaded! Cannot verify speaker.')
                return

            model = self.sovits_models[next(iter(self.sovits_models))]

            if self.sv_model is None:
                self.sv_model = ERes2Net(self.sv_path, self.tts_config)

            if speaker1_audio in self.spk_audio_cache:
                sv_emb1 = self.spk_audio_cache[speaker1_audio]["sv_emb"]
            else:
                _, audio_tensor = self._get_spec(model.hps, speaker1_audio)
                sv_emb1 = self.sv_model.compute_embedding3(audio_tensor)

            if speaker2_audio in self.spk_audio_cache:
                sv_emb2 = self.spk_audio_cache[speaker2_audio]["sv_emb"]
            else:
                _, audio_tensor = self._get_spec(model.hps, speaker2_audio)
                sv_emb2 = self.sv_model.compute_embedding3(audio_tensor)

            similarity = torch.cosine_similarity(sv_emb1, sv_emb2, dim=-1, eps=1e-6)

            if not self.always_load_sv:
                self.sv_model = None

            return similarity.item()

        finally:
            self._empty_cache()

    def init_language_module(self, *languages: str):
        """
        Pre-loads the necessary language processing modules.

        Args:
            *languages (str): Variable number of language codes (e.g., "en", "zh", "ja").
        """
        if isinstance(languages, str): languages = [languages]
        for language in languages:
            if language in ["en", "zh", "ja"]:
                text_to_phonemes(" ", language)
                logger.info(f'Loaded language module: {language}')
            else:
                logger.warning(f'Language "{language}" not found.')

    @serialized
    def load_gpt_model(self, *model_paths: str):
        """
        Loads GPT model weights from the specified paths into memory.

        Args:
            *model_paths (str): Variable number of paths to GPT model checkpoints.
        """
        if not model_paths:
            model_paths = (self.default_gpt_path,)
        if not isinstance(self.gpt_models, ModelMap):
            self.gpt_models = ModelMap(self.gpt_models)
        for model_path in dict.fromkeys(os.path.normcase(os.path.realpath(os.fspath(path))) for path in model_paths):
            self.gpt_models[model_path] = get_gpt_weights(model_path, self.tts_config)
            logger.info(f'Loaded GPT model: {model_path}')

    def _invalidate_sovits_model_caches(self, model_path):
        self._get_ref_feature_cache().invalidate_model(model_path)
        canonical = os.path.normcase(os.path.realpath(os.fspath(model_path)))
        self._get_prompt_variants().invalidate(lambda key: key[0] == canonical)
        for audio_path, cached in list(self.prompt_audio_cache.items()):
            cache_key = cached.get("cache_key")
            if cache_key and os.path.normcase(os.path.realpath(str(cache_key[0]))) == os.path.normcase(os.path.realpath(str(model_path))):
                del self.prompt_audio_cache[audio_path]

    @serialized
    def load_sovits_model(self, *model_paths: str):
        """
        Loads SoVITS model weights from the specified paths into memory.

        Args:
            *model_paths (str): Variable number of paths to SoVITS model checkpoints.
        """
        if not model_paths:
            model_paths = (self.default_sovits_path,)
        if not isinstance(self.sovits_models, ModelMap):
            self.sovits_models = ModelMap(self.sovits_models)
        for model_path in dict.fromkeys(os.path.normcase(os.path.realpath(os.fspath(path))) for path in model_paths):
            self._invalidate_sovits_model_caches(model_path)
            self.sovits_models[model_path] = get_sovits_weights(model_path, self.tts_config)
            logger.info(f'Loaded SoVITS model: {model_path}')

    @serialized
    def unload_gpt_model(self, *model_paths: str):
        """
        Unloads GPT models from memory to free up resources.

        Args:
            *model_paths (str): Variable number of paths to GPT models to unload.
        """
        try:
            for model_path in model_paths:
                if model_path in self.gpt_models:
                    del self.gpt_models[model_path]
                    logger.info(f'Unloaded GPT model: {model_path}')
                else:
                    logger.warning(f'GPT model {model_path} not found.')
        finally:
            self._empty_cache()

    @serialized
    def unload_sovits_model(self, *model_paths: str):
        """
        Unloads SoVITS models from memory to free up resources.

        Args:
            *model_paths (str): Variable number of paths to SoVITS models to unload.
        """
        try:
            for model_path in model_paths:
                if model_path in self.sovits_models:
                    self._invalidate_sovits_model_caches(model_path)
                    del self.sovits_models[model_path]
                    for audio in self.spk_audio_cache.values():
                        if model_path in audio["ge"]:
                            del audio["ge"][model_path]
                    logger.info(f'Unloaded SoVITS model: {model_path}')
                else:
                    logger.warning(f'SoVITS model {model_path} not found.')
        finally:
            self._empty_cache()

    @serialized
    def get_gpt_list(self):
        """
        Retrieves a list of currently loaded GPT models.

        Returns:
            list[str]: A list of file paths for the loaded GPT models.
        """
        return list(self.gpt_models.keys())

    @serialized
    def get_sovits_list(self):
        """
        Retrieves a list of currently loaded SoVITS models.

        Returns:
            list[str]: A list of file paths for the loaded SoVITS models.
        """
        return list(self.sovits_models.keys())

    @serialized
    @torch.inference_mode()
    def cache_spk_audio(self, *spk_audio_paths: str, sovits_model:str=None):
        """
        Processes and caches speaker audio embeddings for voice cloning.

        Args:
            *spk_audio_paths (str): Variable number of paths to speaker audio files.
        """
        try:
            if not self.sovits_models:
                logger.error('No SoVITS models are currently loaded! Cannot cache speaker audio.')
                return

            if sovits_model is None:
                sovits_model = next(iter(self.sovits_models))

            if sovits_model not in self.sovits_models:
                logger.error(f'The SoVITS model {sovits_model} is not currently loaded! Cannot cache speaker audio.')
                return

            model = self.sovits_models[sovits_model]
            if model.is_v5:
                raise ValueError("V5 speaker conditioning is prepared by infer_v5")

            if self.sv_model is None:
                self.sv_model = ERes2Net(self.sv_path, self.tts_config)

            for spk_audio_path in spk_audio_paths:
                refers, audio_tensor = self._get_spec(model.hps, spk_audio_path)
                if spk_audio_path not in self.spk_audio_cache:
                    sv_emb = self.sv_model.compute_embedding3(audio_tensor)
                    ge = model.vq_model.get_ge(refers, sv_emb)
                    self.spk_audio_cache[spk_audio_path] = {
                        "ge": ModelMap({sovits_model: ge}),
                        "sv_emb": sv_emb,
                    }
                elif sovits_model not in self.spk_audio_cache[spk_audio_path]["ge"]:
                    ge = model.vq_model.get_ge(refers, self.spk_audio_cache[spk_audio_path]["sv_emb"])
                    self.spk_audio_cache[spk_audio_path]["ge"][sovits_model] = ge
                logger.info(f'Cached speaker audio: {spk_audio_path}')

            if not self.always_load_sv:
                self.sv_model = None

        finally:
            self._empty_cache()

    @serialized
    @torch.inference_mode()
    def cache_prompt_audio(self, prompt_audio_paths: str|list[str], prompt_audio_texts: str|list[str], prompt_language: Literal["auto", "ja", "zh", "en"] = "auto", sovits_model: str = None):
        """
        Pre-processes and caches prompt audio data for faster inference.

        Args:
            prompt_audio_paths (str | list[str]): Path(s) to the prompt audio file(s).
            prompt_audio_texts (str | list[str]): Transcription(s) of the prompt audio.
                If a single string is provided with multiple paths, it will be applied to all.
            prompt_language (str, optional): The language of the prompt audio text. Defaults to "auto".
        """
        try:
            if not self.sovits_models:
                logger.error('No SoVITS models are currently loaded! Cannot cache prompt audio.')
                return

            if sovits_model is None:
                sovits_model = next(iter(self.sovits_models))
            model = self.sovits_models[sovits_model]

            if self.cnhubert_model is None:
                self.cnhubert_model = CNHubert(self.cnhubert_path, self.tts_config)

            if isinstance(prompt_audio_paths, str):
                prompt_audio_paths = [prompt_audio_paths]
            if isinstance(prompt_audio_texts, str):
                prompt_audio_texts = [prompt_audio_texts]*len(prompt_audio_paths)

            for prompt_audio_path, prompt_audio_text in zip(prompt_audio_paths, prompt_audio_texts):
                if not prompt_audio_text or not prompt_audio_text.strip():
                    raise ValueError(
                        "Prompt audio text is empty. "
                        "Please provide the text transcription for the reference audio (风格参考音频对应文本)."
                    )
                prompt = self._get_prompt(self.cnhubert_model, model, prompt_audio_path)
                phones1, _, bert1, _ = get_phones_and_bert(prompt_audio_text, self.tts_config, prompt_language)
                self.prompt_audio_cache[prompt_audio_path] = {
                    "prompt": prompt,
                    "phones1": phones1,
                    "bert1": bert1,
                    "cache_key": self._prompt_audio_cache_key(
                        sovits_model, prompt_audio_path, prompt_audio_text, prompt_language
                    ),
                }
                entry = self.prompt_audio_cache[prompt_audio_path]
                self._get_prompt_variants().put(entry["cache_key"], entry)
                if not isinstance(self.prompt_audio_cache, OrderedDict):
                    self.prompt_audio_cache = OrderedDict(self.prompt_audio_cache)
                self.prompt_audio_cache.move_to_end(prompt_audio_path)
                while len(self.prompt_audio_cache) > 32:
                    self.prompt_audio_cache.popitem(last=False)
                logger.info(f'Cached prompt audio: {prompt_audio_path}')

            if not self.always_load_cnhubert:
                self.cnhubert_model = None

        finally:
            self._empty_cache(collect=False)

    @serialized
    def del_spk_audio(self, *spk_audio_list: str):
        """
        Removes speaker audio embeddings from the cache.

        Args:
            *spk_audio_list (str): Variable number of paths to speaker audio files to remove from cache.
        """
        for spk_audio in spk_audio_list:
            if spk_audio in self.spk_audio_cache:
                del self.spk_audio_cache[spk_audio]
                logger.info(f'Deleted speaker audio from cache: {spk_audio}')
            else:
                logger.warning(f'Speaker audio {spk_audio} not found in cache.')

    @serialized
    def del_prompt_audio(self, *prompt_audio_list: str):
        """
        Removes prompt audio data from the cache.

        Args:
            *prompt_audio_list (str): Variable number of paths to prompt audio files to remove from cache.
        """
        for prompt_audio in prompt_audio_list:
            self._get_ref_feature_cache().invalidate_audio(prompt_audio)
            canonical = model_path(prompt_audio)
            self._get_prompt_variants().invalidate(lambda key: key[3][0] == canonical)
            if prompt_audio in self.prompt_audio_cache:
                del self.prompt_audio_cache[prompt_audio]
                logger.info(f'Deleted prompt audio from cache: {prompt_audio}')
            else:
                logger.warning(f'Prompt audio {prompt_audio} not found in cache.')

    @serialized
    def get_spk_audio_list(self):
        """
        Retrieves a list of cached speaker audio files.

        Returns:
            list[str]: A list of file paths for the cached speaker audio.
        """
        return list(self.spk_audio_cache.keys())

    @serialized
    def get_prompt_audio_list(self):
        """
        Retrieves a list of cached prompt audio files.

        Returns:
            list[str]: A list of file paths for the cached prompt audio.
        """
        return list(self.prompt_audio_cache.keys())

    @serialized
    def to_safetensors(self, checkpoint_path: str, output_dir: str = None):
        """
        Converts a PyTorch checkpoint to safetensors format.

        Args:
            checkpoint_path (str): Path to the source PyTorch (.pth or .ckpt) file.
            output_dir (str, optional): Path to the target directory where the converted file will be saved.
        """
        try:
            def to_dict(obj):
                if hasattr(obj, "__dict__"):
                    return {k: to_dict(v) for k, v in obj.__dict__.items()}
                elif isinstance(obj, list):
                    return [to_dict(v) for v in obj]
                elif isinstance(obj, (str, int, float, bool, type(None))):
                    return obj
                else:
                    return str(obj)

            if output_dir is None:
                output_dir, _ = os.path.splitext(checkpoint_path)

            os.makedirs(output_dir, exist_ok=True)

            if Path(checkpoint_path).suffix == ".pth":
                sovits = get_sovits_weights(checkpoint_path, self.tts_config)
                save_model(sovits.vq_model, os.path.join(output_dir, "model.safetensors"))
                if sovits.is_v5:
                    source = get_v5_vocoder_path(checkpoint_path)
                    target = Path(output_dir) / "vocoder.pth"
                    if model_path(source) != model_path(target):
                        shutil.copy2(source, target)
                with open(os.path.join(output_dir, "hps.json"), "w") as f:
                    json.dump(to_dict(sovits.hps), f, indent=4, ensure_ascii=False)
                del sovits

            elif Path(checkpoint_path).suffix == ".ckpt":
                gpt = get_gpt_weights(checkpoint_path, self.tts_config)
                save_model(gpt.t2s_model, os.path.join(output_dir, "model.safetensors"))
                with open(os.path.join(output_dir, "config.json"), "w") as f:
                    json.dump(gpt.config, f, indent=4, ensure_ascii=False)
                del gpt

            logger.info(f"Successfully converted and saved to: {output_dir}")

        finally:
            self._empty_cache()


    @serialized
    def free_memory(self):
        """
        Explicitly releases Python garbage and cached GPU memory.

        Inference calls no longer run the full Python garbage collection on exit
        (it costs ~0.1 s per call on a loaded engine), so call this when the engine
        goes idle, before loading other models, or before handing the GPU to
        another process.
        """
        cache = getattr(self, "ref_feature_cache", None)
        if cache is not None:
            cache.clear()
        for sovits in getattr(self, "sovits_models", {}).values():
            if sovits.is_v5:
                sovits.vq_model.cfm.clear_runtime_cache()
                sovits.vq_model.cfm.estimator.clear_modulation_cache()
        from .GPT_SoVITS.SoVITS.module.audio import clear_audio_caches
        clear_audio_caches()
        self._empty_cache(collect=True)


    def _check_pause(self, text: str):
        return text.endswith(self.punctuation) or text[-3:] in ["...", "。。。"]

    def _get_prompt(self, cnhubert_model: CNHubert, sovits_model: Sovits, audio_path: str):
        """Retain checkpoint-derived V5 padding for reference semantic token alignment."""
        wav, sr = self._load_v5_audio(audio_path) if sovits_model.is_v5 else self._load_audio(audio_path)
        wav = wav.to(self.tts_config.device)

        if sovits_model.is_v5:
            from .GPT_SoVITS.SoVITS.module.audio import resample_prompt
            wav16k = resample_prompt(wav.mean(0, keepdim=True).float(), sr, 16000)[0]
            if not 48000 <= wav16k.shape[-1] <= 160000:
                raise ValueError("V5 reference audio must be between 3 and 10 seconds")
        else:
            wav16k = self._resample(wav, sr, 16000).mean(dim=0)
        wav16k = wav16k.to(self.tts_config.dtype)

        silence_samples = int(sovits_model.hps.data.sampling_rate * 0.3) if sovits_model.is_v5 else 4800
        silence = torch.zeros(silence_samples, device=wav16k.device, dtype=wav16k.dtype)
        wav16k = torch.cat([wav16k, silence])

        ssl_content = cnhubert_model.model(wav16k.unsqueeze(0))["last_hidden_state"].transpose(1, 2)
        codes = sovits_model.vq_model.extract_latent(ssl_content)
        prompt_semantic = codes[0, 0]
        prompt = prompt_semantic.unsqueeze(0).to(self.tts_config.device)
        return prompt

    def _load_v5_audio(self, audio_path):
        request = getattr(self, "_v5_request_audio", None)
        key = (model_path(audio_path), self._audio_file_signature(audio_path))
        if request is not None and key in request:
            return request[key]
        audio, sr = self._load_audio(audio_path, mono=False)
        result = audio.to(self.tts_config.device).float().mean(0, keepdim=True), sr
        if request is not None:
            request[key] = result
        return result

    def _prepare_v5_reference(self, hps, audio_path):
        from .GPT_SoVITS.SoVITS.module.audio import reference_mel, spectrogram

        audio, sr = self._load_v5_audio(audio_path)
        audio = audio.to(self.tts_config.device).float().mean(0, keepdim=True)
        if sr != hps.data.sampling_rate:
            audio = self._resample(audio, sr, hps.data.sampling_rate)
        peak = audio.abs().max()
        spec_audio = audio / peak.clamp(1, 2)
        spec = spectrogram(spec_audio, hps.data.filter_length, hps.data.hop_length, hps.data.win_length)
        mel = reference_mel(audio)
        return {"spec": spec.to(self.tts_config.dtype), "mel": mel.to(self.tts_config.dtype)}

    def _resample(self, audio_tensor, sr0, sr1):
        key = "%s-%s" % (sr0, sr1)
        if key not in self.resample_transform_dict:
            self.resample_transform_dict[key] = torchaudio.transforms.Resample(sr0, sr1).to(self.tts_config.device)
        return self.resample_transform_dict[key](audio_tensor)

    def _get_spec(self, hps, filename):
        sr1 = int(hps.data.sampling_rate)
        audio, sr0 = self._load_audio(filename)

        audio = audio.to(self.tts_config.device).float()
        if audio.shape[0] == 2:
            audio = audio.mean(0).unsqueeze(0)
        if sr0 != sr1:
            audio = self._resample(audio, sr0, sr1)

        maxx = audio.abs().max()
        if maxx > 1:
            audio /= min(2, maxx)

        key = "%s-%s-%s" % (hps.data.filter_length, hps.data.hop_length, hps.data.win_length)
        if key not in self.spectrogram_transform_dict:
            self.spectrogram_transform_dict[key] = torchaudio.transforms.Spectrogram(
                n_fft=hps.data.filter_length,
                win_length=hps.data.win_length,
                hop_length=hps.data.hop_length,
                center=True,
                pad_mode="reflect",
                power=1.0,
            ).to(self.tts_config.device)
        spectrogram_torch = self.spectrogram_transform_dict[key]

        spec = spectrogram_torch(audio)
        spec = spec.to(self.tts_config.dtype)

        audio = self._resample(audio, sr1, 16000)
        audio = audio.to(self.tts_config.dtype)

        return spec, audio

    def _sola_algorithm(self, f1_overlap, f2, overlap_len, search_len: int = 320):
        query = f1_overlap
        key = f2[:, :, :overlap_len + search_len]

        corr = F.conv1d(key, query)
        ones_kernel = torch.ones_like(query)
        energy = F.conv1d(key**2, ones_kernel) + 1e-8
        norm_corr = corr / torch.sqrt(energy)
        offset = norm_corr.argmax(dim=-1)

        f2_aligned = f2[:, :, offset.item():]
        alpha = torch.linspace(0, 1, overlap_len, device=self.tts_config.device, dtype=self.tts_config.dtype).view(1, 1, -1)
        f2_overlap = f2_aligned[:, :, :overlap_len]
        f_faded = f1_overlap * (1 - alpha) + f2_overlap * alpha
        f2_real = torch.cat([f_faded, f2_aligned[:, :, overlap_len:]], dim=-1)
        return f2_real, offset

    def _find_head_threshold_offsets(self, audio, threshold=0.02, frame_length=512, hop_length=256, search_len=64000, margin=3200):
        search_audio_head = audio[:search_len]
        frames_head = search_audio_head.unfold(0, frame_length, hop_length)
        rms_head = torch.sqrt(torch.mean(frames_head**2, dim=1))

        head_mask = rms_head > threshold
        head_indices = torch.nonzero(head_mask)

        if head_indices.numel() > 0:
            head_frame_idx = head_indices[0].item()
            head_offset = head_frame_idx * hop_length
            head_offset = max(0, head_offset-margin)
        else:
            head_offset = search_audio_head.shape[0]

        return head_offset

    def _find_tail_threshold_offsets(self, audio, threshold=0.01, frame_length=512, hop_length=256, search_len=64000, margin=3200):
        search_audio_tail = audio[-search_len:]
        actual_len = search_audio_tail.shape[0]
        frames_tail = search_audio_tail.unfold(0, frame_length, hop_length)
        rms_tail = torch.sqrt(torch.mean(frames_tail**2, dim=1))

        tail_mask = rms_tail > threshold
        tail_indices = torch.nonzero(tail_mask)

        if tail_indices.numel() > 0:
            tail_frame_idx = tail_indices[-1].item()
            tail_offset = actual_len - (tail_frame_idx * hop_length)
            tail_offset = max(1, tail_offset-margin)
        else:
            tail_offset = search_audio_tail.shape[0]

        return tail_offset

    def _get_subtitles(self, word2ph, assign, speed, last_end_s = 0):
        frame_time = (1 / self.sovits_hz) / speed

        ph_end_s = []
        cur_ph = int(assign[0])
        for f in range(1, assign.shape[-1]):
            ph = int(assign[f])
            if ph != cur_ph:
                ph_end_s.append(f * frame_time)
                cur_ph = ph
        ph_end_s.append(assign.shape[-1] * frame_time)

        idx = -1
        if assign[0] == -1:
            end_s = last_end_s + ph_end_s.pop(0)
        else:
            end_s = last_end_s
        subtitles = []
        for i in range(len(word2ph["word"])):
            word, ph = word2ph["word"][i], word2ph["ph"][i]

            idx += ph
            if idx >= len(ph_end_s): break

            start_s = end_s
            end_s = ph_end_s[idx] + last_end_s

            subtitles.append({
                "text": word,
                "start_s": start_s,
                "end_s": end_s
            })

        if end_s - last_end_s != ph_end_s[-1]:
            start_s = end_s
            end_s = ph_end_s[-1] + last_end_s

            subtitles.append({
                "text": word,
                "start_s": start_s,
                "end_s": end_s
            })

        return subtitles

    def _find_subtitles(self, subtitles, word2ph, last_i):
        target_seq = " ".join(word2ph["word"])
        w = len(word2ph["word"])
        for i in range(last_i, len(subtitles)-w+1):
            sub_text = " ".join([subtitle["text"] for subtitle in subtitles[i:i+w]])
            if sub_text == target_seq:
                break
        else:
            i = len(subtitles)-w
        return i+w

    def _cat_subtitles(self, *subtitles_list):
        last_end_s = 0
        result = []
        for subtitles in subtitles_list:
            m = subtitles[0]["start_s"] - last_end_s
            for subtitle in subtitles:
                subtitle["start_s"] -= m
                subtitle["end_s"] -= m
                result.append(subtitle)
            last_end_s = subtitles[-1]["end_s"]

        return result

    def _increment_subtitle_indices(self, subtitles, increment):
        for subtitle in subtitles:
            subtitle["orig_idx_start"] += increment
            subtitle["orig_idx_end"] += increment

    def _increment_subtitle_times(self, subtitles, increment):
        for subtitle in subtitles:
            subtitle["start_s"] += increment
            if subtitle["end_s"]:
                subtitle["end_s"] += increment

    def _viterbi_monotonic(self, attn: torch.Tensor):
        B, T, N = attn.shape
        device = attn.device

        max_idx = torch.argmax(attn, dim=-1)
        mask = (max_idx != N - 1)

        masked_attn = attn * mask.unsqueeze(-1).float()
        sum_attn = torch.sum(masked_attn, dim=0)
        count = torch.sum(mask, dim=0).unsqueeze(-1)

        default_distribution = torch.full((T, N), 1.0 / N, device=device)
        default_distribution[:, N-1] = 0.9 / N
        default_distribution[:, 1] = 1.1 / N

        default_distribution /= default_distribution.sum(dim=-1, keepdim=True)

        normal_attn = torch.where(
            count > 0,
            sum_attn / (count + 1e-9),
            default_distribution
        )


        normal_attn_argmax = torch.argmax(normal_attn, dim=-1)

        is_zero = (normal_attn_argmax == 0)

        first_zero_idx = torch.where(is_zero)[0][0] if is_zero.any() else torch.tensor(0, device=device)

        dp = torch.zeros((T, N), device=device)
        ptr = torch.zeros((T, N), dtype=torch.long, device=device)

        dp[0] = normal_attn[0]

        for t in range(1, T):
            prev_dp = dp[t-1]
            prev_dp_shifted = torch.cat([torch.tensor([-float('inf')], device=device), prev_dp[:-1]])

            stacked = torch.stack([prev_dp, prev_dp_shifted], dim=0)
            max_vals, relative_indices = torch.max(stacked, dim=0)

            dp[t] = normal_attn[t] + max_vals
            ptr[t] = torch.arange(N, device=device) - relative_indices

        assign_path = torch.zeros(T, dtype=torch.long, device=device)
        assign_path[-1] = torch.argmax(dp[-1])

        for t in range(T - 2, -1, -1):
            assign_path[t] = ptr[t+1, assign_path[t+1]]

        assign_path[:first_zero_idx] = -1

        return assign_path

    def _is_normal_assign(self, assign, threshold=0.5):
        x = assign[assign != -1]

        if len(x) == 0:
            return False

        _, counts = torch.unique_consecutive(x, return_counts=True)
        singletons = (counts == 1).sum().float()
        ratio = singletons / len(counts)

        return ratio < threshold

    def _load_audio(self, audio_path, mono=True):
        # 摆脱FFmpeg繁琐的手动安装
        with av.open(audio_path) as container:
            stream = container.streams.audio[0]
            resampler = av.AudioResampler(
                format='flt' if mono else 'fltp',
                layout='mono' if mono else stream.layout, rate=stream.rate,
            )

            frames = []
            for frame in container.decode(stream):
                for resampled_frame in resampler.resample(frame):
                    frames.append(resampled_frame.to_ndarray())

            audio_data = np.concatenate(frames, axis=1)
            return torch.from_numpy(audio_data), stream.rate

    def _empty_cache(self, collect: bool = True):
        if not collect:
            return
        try:
            gc.collect()
            if self.tts_config.device.type == "cuda":
                torch.cuda.empty_cache()
            elif self.tts_config.device.type == "mps":
                torch.mps.empty_cache()
        except:
            pass
