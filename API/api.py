"""HTTP API for GPT-SoVITS Lite. Run with python API/api.py."""

import argparse
import asyncio
import base64
import json
import logging
import os
import re
import sys
import threading
import uuid
from contextlib import aclosing, asynccontextmanager, closing
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse

project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from API.audio import encode_clips, pack_audio, prompt_transcript
from API.audio_inputs import AudioSession
from API.path_safety import is_network_or_device_path
from API.schemas import APIV2Request, BatchedRequest, SingleRequest, StreamRequest

output_dir = project_root / "output"
MODEL_SWITCHING_ENV = "GSV_ALLOW_MODEL_SWITCHING"
default_models = {}
gpt_cache = None
sovits_cache = None
tts = None
asr = None


class ModelCache:
    def __init__(self, models, unload, limit):
        self.models = models
        self.unload = unload
        self.limit = limit
        self.recent_requests = []

    def prepare(self, path):
        recent = [p for p in self.recent_requests if p in self.models and p != path]
        if len(recent) >= self.limit:
            self.unload(recent.pop(0))
        recent.append(path)
        self.recent_requests = recent


@asynccontextmanager
async def lifespan(app):
    global tts, asr, gpt_cache, sovits_cache
    from gsv_tts import TTS

    models_dir = models_root()
    output_dir.mkdir(exist_ok=True)
    tts = TTS(
        models_dir=str(models_dir),
        use_flash_attn=config.use_flash_attn,
        use_torch_compile=config.use_torch_compile,
        use_bert=config.use_bert,
        use_jieba_fast=config.use_jieba_fast,
    )
    default_models.update(gpt_model=tts.default_gpt_path, sovits_model=tts.default_sovits_path)
    gpt_cache = ModelCache(tts.gpt_models, tts.unload_gpt_model, config.max_gpt_models)
    sovits_cache = ModelCache(tts.sovits_models, tts.unload_sovits_model, config.max_sovits_models)
    if config.use_asr:
        try:
            import torch
            from huggingface_hub import snapshot_download
            from qwen_asr import Qwen3ASRModel

            path = models_dir / "qwen3_asr"
            if not (path / "config.json").exists():
                snapshot_download("Qwen/Qwen3-ASR-0.6B", local_dir=str(path))
            asr = Qwen3ASRModel.from_pretrained(
                str(path),
                dtype=torch.bfloat16,
                device_map="cuda:0",
                local_files_only=True,
            )
        except Exception:
            logging.exception("ASR initialization failed")

    yield


app = FastAPI(title="GSV-TTS HTTP API", lifespan=lifespan)


_WEIGHT_PATH_ERROR = "Model path is not available within the configured models directory"


def models_root():
    """Return the canonical model directory; weight paths are confined to it."""
    if is_network_or_device_path(config.models_dir):
        raise ValueError(_WEIGHT_PATH_ERROR)
    try:
        root = Path(config.models_dir).expanduser().resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ValueError(_WEIGHT_PATH_ERROR) from exc
    if not root.is_dir():
        raise ValueError(_WEIGHT_PATH_ERROR)
    return root


def weight_path(value):
    if not value:
        raise ValueError("weights_path is required")
    if is_network_or_device_path(value):
        raise ValueError(_WEIGHT_PATH_ERROR)
    try:
        raw = Path(value).expanduser()
    except (OSError, RuntimeError, TypeError) as exc:
        raise ValueError(_WEIGHT_PATH_ERROR) from exc
    root = models_root()
    candidates = [raw] if raw.is_absolute() else [root / raw, project_root / raw]
    for candidate in candidates:
        try:
            resolved = candidate.resolve(strict=True)
            resolved.relative_to(root)
        except (OSError, RuntimeError, ValueError):
            continue
        if resolved.exists():
            return str(resolved)
    raise ValueError(_WEIGHT_PATH_ERROR)


def select_models(request):
    pair = default_models.copy()
    for key in ("gpt_model", "sovits_model"):
        value = getattr(request, key)
        if value is not None:
            try:
                pair[key] = weight_path(value)
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
    return pair


def prepare_models(args):
    gpt_cache.prepare(args["gpt_model"])
    sovits_cache.prepare(args["sovits_model"])


async def infer(method, voice, **args):
    def run_inference():
        with tts._infer_lock:
            prepare_models(args)
            return method(*voice, **args)

    return await asyncio.to_thread(run_inference)


async def set_default(key, weights_path, cache, load_model):
    try:
        if not weights_path:
            raise ValueError("weights_path is required")
        path = weight_path(weights_path)

        def load():
            with tts._infer_lock:
                cache.prepare(path)
                if path not in cache.models:
                    load_model(path)
                default_models[key] = path

        await asyncio.to_thread(load)
        return {"message": "success"}
    except Exception:
        # Downstream loaders can include model paths and parser details in exceptions.
        # Keep those in the server log; callers get a fixed message.
        logging.exception("Failed to set default %s", key)
        return JSONResponse({"message": "Model could not be loaded"}, status_code=400)


def model_switching_enabled():
    return os.environ.get(MODEL_SWITCHING_ENV, "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


@app.get("/set_gpt_weights")
async def set_gpt_weights(weights_path: str = None):
    if not model_switching_enabled():
        raise HTTPException(403, "Model switching is disabled on this server")
    return await set_default("gpt_model", weights_path, gpt_cache, tts.load_gpt_model)


@app.get("/set_sovits_weights")
async def set_sovits_weights(weights_path: str = None):
    if not model_switching_enabled():
        raise HTTPException(403, "Model switching is disabled on this server")
    return await set_default("sovits_model", weights_path, sovits_cache, tts.load_sovits_model)


async def voice_inputs(request, session):
    speaker = await session.resolve(request.speaker_audio)
    prompt = await session.resolve(request.prompt_audio)
    return speaker, prompt, await prompt_transcript(request.prompt_text, prompt, asr)


def options(request):
    args = request.model_dump(exclude={"speaker_audio", "prompt_audio", "prompt_text"})
    return args | select_models(request)


def save_clip(clip):
    filename = f"tts_{uuid.uuid4().hex}.wav"
    clip.save(str(output_dir / filename))
    return filename


@app.post("/tts/single")
async def single(request: SingleRequest):
    async with AudioSession() as session:
        voice = await voice_inputs(request, session)
        clip = await infer(tts.infer, voice, **options(request))
    return {
        "success": True,
        "audio_len": clip.audio_len_s,
        "filename": save_clip(clip),
        "prompt_text_used": voice[2],
    }


@app.post("/tts/batch")
@app.post("/tts/batched")
async def batched(request: BatchedRequest):
    async with AudioSession() as session:
        voice = await voice_inputs(request, session)
        clips = await infer(
            tts.infer_batched,
            voice,
            **options(request),
        )
    result = {
        "success": True,
        "count": len(clips),
        "filenames": [save_clip(c) for c in clips],
        "prompt_text_used": voice[2],
    }
    if request.return_subtitles:
        result["subtitles"] = [c.subtitles for c in clips if c.subtitles]
    return result


async def stream_clips(voice, media_type=None, **args):
    loop = asyncio.get_running_loop()
    queue = asyncio.Queue()
    stopped = threading.Event()

    def produce():
        try:
            with tts._infer_lock:
                if stopped.is_set():
                    return
                prepare_models(args)
                with closing(tts.infer_stream(*voice, **args)) as clips:
                    parts = encode_clips(clips, media_type) if media_type else clips
                    for part in parts:
                        if stopped.is_set():
                            break
                        loop.call_soon_threadsafe(queue.put_nowait, part)
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    worker = loop.run_in_executor(None, produce)
    try:
        while (clip := await queue.get()) is not None:
            yield clip
        await worker
    finally:
        stopped.set()


@app.post("/tts/stream")
async def stream(request: StreamRequest):
    args = options(request)
    session = AudioSession()
    try:
        voice = await voice_inputs(request, session)
    except BaseException:
        session.cleanup()
        raise

    async def events():
        duration = 0
        try:
            async with aclosing(stream_clips(voice, **args, debug=False)) as clips:
                async for clip in clips:
                    duration = clip.audio_len_s
                    data = {
                        "audio": base64.b64encode(clip.audio_data.tobytes()).decode(),
                        "sample_rate": clip.samplerate,
                        "duration": clip.audio_len_s,
                        "subtitles": clip.subtitles,
                        "text": clip.orig_text,
                    }
                    yield f"event: audio\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
            yield f"event: done\ndata: {json.dumps({'total_duration': duration})}\n\n"
        except Exception:
            error_id = uuid.uuid4().hex[:12]
            logging.exception("streaming synthesis failed [%s]", error_id)
            yield f"event: error\ndata: {json.dumps({'error': 'audio generation failed', 'ref': error_id})}\n\n"

    return StreamingResponse(
        session.manage_stream(events()),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


CUT_METHOD2MINLEN = {
    "cut0": 999,
    "cut1": 40,
    "cut2": 40,
    "cut3": 20,
    "cut4": 20,
    "cut5": 10,
}


@app.post("/tts")
async def tts_post(request: APIV2Request):
    if not request.text or not request.ref_audio_path:
        raise HTTPException(400, "text and ref_audio_path are required")
    if request.media_type not in {"wav", "raw", "ogg", "aac"}:
        raise HTTPException(400, "Unsupported media_type")
    if request.streaming_mode not in (0, 1, 2, 3) or (request.streaming_mode and request.batch_infer):
        raise HTTPException(400, "Invalid streaming_mode for this request")
    if isinstance(request.text, list) and not request.batch_infer:
        raise HTTPException(400, "A text list requires batch_infer")
    if request.text_split_method not in CUT_METHOD2MINLEN:
        raise HTTPException(400, "Unknown text_split_method")
    args = dict(
        top_k=request.top_k,
        top_p=request.top_p,
        temperature=request.temperature,
        repetition_penalty=request.repetition_penalty,
        speed=request.speed_factor,
        **select_models(request),
    )
    split = dict(
        is_cut_text=request.text_split_method != "cut0",
        cut_mute=request.fragment_interval,
        cut_minlen=CUT_METHOD2MINLEN[request.text_split_method],
    )
    session = AudioSession()
    try:
        reference = await session.resolve(request.ref_audio_path)
        speaker = reference
        if request.aux_ref_audio_paths:
            speaker = {reference: 1.0}
            for path in request.aux_ref_audio_paths:
                speaker[await session.resolve(path)] = 1.0
        transcript = await prompt_transcript(request.prompt_text, reference, asr)
    except BaseException:
        session.cleanup()
        raise
    voice = speaker, reference, transcript
    if request.streaming_mode:
        parts = stream_clips(
            voice,
            media_type=request.media_type,
            **args,
            **split,
            text=request.text,
            stream_mode="token",
            stream_chunk=max(1, request.min_chunk_length),
            overlap_len=max(1, request.overlap_length),
            boost_first_chunk=request.streaming_mode == 1,
            debug=False,
        )
        try:
            first = await anext(parts, None)
        except BaseException:
            session.cleanup()
            raise
        if first is None:
            session.cleanup()
            raise HTTPException(500, "TTS produced no audio")

        async def chunks():
            async with aclosing(parts):
                yield first
                async for part in parts:
                    yield part

        return StreamingResponse(
            session.manage_stream(chunks()),
            media_type=f"audio/{request.media_type}",
        )
    async with session:
        if request.batch_infer:
            clips = await infer(
                tts.infer_batched,
                voice,
                **args,
                **split,
                texts=request.text,
            )
            if not clips:
                raise HTTPException(500, "tts failed")
            rate, audio = clips[0].samplerate, np.concatenate([c.audio_data for c in clips])
        else:
            clip = await infer(
                tts.infer,
                voice,
                **args,
                text=request.text,
            )
            rate, audio = clip.samplerate, clip.audio_data
        encoded = await asyncio.to_thread(pack_audio, audio, rate, request.media_type)
        return Response(encoded, media_type=f"audio/{request.media_type}")


@app.get("/tts")
async def tts_v2_get(
    text: str = None,
    text_lang: str = None,
    ref_audio_path: str = None,
    aux_ref_audio_paths: list[str] = None,
    prompt_lang: str = None,
    prompt_text: str = "",
    top_k: int = 15,
    top_p: float = 1.0,
    temperature: float = 1.0,
    text_split_method: str = "cut5",
    batch_size: int = 1,
    batch_threshold: float = 0.75,
    split_bucket: bool = True,
    speed_factor: float = 1.0,
    fragment_interval: float = 0.3,
    seed: int = -1,
    media_type: str = "wav",
    streaming_mode: bool | int = False,
    parallel_infer: bool = True,
    repetition_penalty: float = 1.35,
    sample_steps: int = 32,
    super_sampling: bool = False,
    overlap_length: int = 5,
    min_chunk_length: int = 25,
    batch_infer: bool = False,
    gpt_model: str = None,
    sovits_model: str = None,
):
    return await tts_post(APIV2Request(**locals()))


@app.get("/audio/{filename}")
async def get_audio(filename: str):
    """Return only a generated UUID-named audio file inside output_dir."""
    # save_clip() is the only producer and always emits this exact format. A strict
    # allowlist rejects both POSIX separators and Windows backslash/drive traversal.
    if re.fullmatch(r"tts_[0-9a-f]{32}\.wav", filename) is None:
        raise HTTPException(status_code=404, detail="file not found")

    output_root = output_dir.resolve()
    try:
        file_path = (output_root / filename).resolve(strict=True)
        file_path.relative_to(output_root)
    except (OSError, RuntimeError, ValueError):
        raise HTTPException(status_code=404, detail="file not found") from None
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="file not found")
    return FileResponse(file_path, media_type="audio/wav")


@app.get("/")
async def root():
    return {
        "message": "GSV-TTS HTTP API",
        "docs": "/docs",
        "version": "1.0",
        "endpoints": {
            "single": "/tts/single",
            "stream": "/tts/stream",
            "batched": "/tts/batched",
            "batch": "/tts/batch",
            "tts": "/tts",
            "audio": "/audio/{filename}",
        },
        "features": {"auto_asr": asr is not None},
    }


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def arguments():
    parser = argparse.ArgumentParser(description="GSV-TTS HTTP API")
    parser.add_argument(
        "--models_dir",
        type=Path,
        default=Path("models"),
    )
    parser.add_argument("-p", "--port", type=int, default=9880)
    parser.add_argument("--max_gpt_models", type=positive_int, default=1)
    parser.add_argument("--max_sovits_models", type=positive_int, default=1)
    parser.add_argument(
        "--use_asr",
        action="store_true",
    )
    parser.add_argument("--use_flash_attn", action="store_true")
    parser.add_argument("--use_torch_compile", action="store_true")
    parser.add_argument("--use_bert", action="store_true")
    parser.add_argument("--use_jieba_fast", action="store_true")
    return parser


config = arguments().parse_args([])


def run():
    import uvicorn

    global config
    config = arguments().parse_args()
    uvicorn.run(app, host="0.0.0.0", port=config.port)


if __name__ == "__main__":
    run()
