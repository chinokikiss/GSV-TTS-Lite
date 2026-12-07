"""HTTP API for GPT-SoVITS Lite. Run with python API/api.py."""

import argparse
import asyncio
import base64
import json
import logging
import sys
import tempfile
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse

project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from API.audio import pack_audio, prepare_audio, prompt_transcript, wave_header_chunk
from API.schemas import APIV2Request, BatchedRequest, SingleRequest, StreamRequest

output_dir = project_root / "output"
default_models = {}
tts = asr = None


@asynccontextmanager
async def lifespan(app):
    global tts, asr
    from gsv_tts import TTS

    models_dir = config.models_dir.resolve()
    output_dir.mkdir(exist_ok=True)
    tts = TTS(
        models_dir=str(models_dir),
        use_flash_attn=config.use_flash_attn,
        use_bert=config.use_bert,
        use_jieba_fast=config.use_jieba_fast,
        sovits_cache=[50],
    )
    default_models.update(gpt_model=tts.default_gpt_path, sovits_model=tts.default_sovits_path)
    if config.use_asr:
        try:
            import torch
            from huggingface_hub import snapshot_download
            from qwen_asr import Qwen3ASRModel

            path = models_dir / "qwen3_asr"
            if not (path / "config.json").exists():
                snapshot_download("Qwen/Qwen3-ASR-0.6B", local_dir=str(path))
            asr = Qwen3ASRModel.from_pretrained(
                str(path), dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True
            )
        except Exception:
            logging.exception("ASR initialization failed")

    yield


app = FastAPI(title="GSV-TTS HTTP API", lifespan=lifespan)


def weight_path(value):
    path = Path(value)
    if not path.is_absolute() and (project_root / path).exists():
        path = project_root / path
    if not path.exists() or not value:
        raise ValueError(f"Model path does not exist: {value}")
    return path.resolve()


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


async def set_default(key, weights_path):
    try:
        if not weights_path:
            raise ValueError("weights_path is required")
        path = weight_path(weights_path)

        def load():
            with tts._infer_lock:
                if key == "gpt_model":
                    if path not in tts.get_gpt_list():
                        tts.load_gpt_model(path)
                elif path not in tts.get_sovits_list():
                    tts.load_sovits_model(path)
                default_models[key] = path

        await asyncio.to_thread(load)
        return {"message": "success"}
    except Exception as exc:
        return JSONResponse({"message": str(exc)}, status_code=400)


@app.get("/set_gpt_weights")
async def set_gpt_weights(weights_path: str = None):
    return await set_default("gpt_model", weights_path)


@app.get("/set_sovits_weights")
async def set_sovits_weights(weights_path: str = None):
    return await set_default("sovits_model", weights_path)


async def voice_inputs(speaker, prompt, text, extras, directory):
    paths = {}
    for path in dict.fromkeys([speaker, prompt, *extras]):
        paths[path] = await prepare_audio(path, Path(directory), project_root)
    audio = paths[prompt]
    speaker = {paths[p]: 1.0 for p in [speaker, *extras]} if extras else paths[speaker]
    return speaker, audio, await prompt_transcript(text, audio, asr)


def audio_args(voice, batched=False):
    keys = (
        ("spk_audio_paths", "prompt_audio_paths", "prompt_audio_texts")
        if batched
        else ("spk_audio_path", "prompt_audio_path", "prompt_audio_text")
    )
    return dict(zip(keys, voice))


def options(request):
    return request.model_dump(
        exclude={
            "speaker_audio",
            "prompt_audio",
            "prompt_text",
            "gpt_model",
            "sovits_model",
        }
    ) | select_models(request)


def save_clip(clip):
    filename = f"tts_{uuid.uuid4().hex}.wav"
    clip.save(str(output_dir / filename))
    return filename


@app.post("/tts/single")
async def single(request: SingleRequest):
    with tempfile.TemporaryDirectory() as directory:
        voice = await voice_inputs(
            request.speaker_audio, request.prompt_audio, request.prompt_text, [], directory
        )
        clip = await tts.infer_async(**audio_args(voice), **options(request))
        return {
            "success": True,
            "audio_len": clip.audio_len_s,
            "filename": save_clip(clip),
            "prompt_text_used": voice[2],
        }


@app.post("/tts/batch")
@app.post("/tts/batched")
async def batched(request: BatchedRequest):
    with tempfile.TemporaryDirectory() as directory:
        voice = await voice_inputs(
            request.speaker_audio, request.prompt_audio, request.prompt_text, [], directory
        )
        clips = await tts.infer_batched_async(**audio_args(voice, True), **options(request))
        result = {
            "success": True,
            "count": len(clips),
            "filenames": [save_clip(c) for c in clips],
            "prompt_text_used": voice[2],
        }
        if getattr(request, "return_subtitles", False):
            result["subtitles"] = [c.subtitles for c in clips if c.subtitles]
        return result


async def stream_clips(directory, **args):
    loop = asyncio.get_running_loop()
    queue = asyncio.Queue()
    stopped = threading.Event()

    def produce():
        try:
            with directory, tts._infer_lock:
                if stopped.is_set():
                    return
                for clip in tts.infer_stream(**args):
                    if stopped.is_set():
                        break
                    loop.call_soon_threadsafe(queue.put_nowait, clip)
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
    directory = tempfile.TemporaryDirectory()
    try:
        voice = await voice_inputs(
            request.speaker_audio, request.prompt_audio, request.prompt_text, [], directory.name
        )
    except BaseException:
        directory.cleanup()
        raise

    async def events():
        duration = 0
        try:
            async for clip in stream_clips(directory, **audio_args(voice), **args, debug=False):
                duration += clip.audio_len_s
                data = {
                    "audio": base64.b64encode(clip.audio_data.tobytes()).decode(),
                    "sample_rate": clip.samplerate,
                    "duration": clip.audio_len_s,
                    "subtitles": clip.subtitles,
                    "text": clip.orig_text,
                }
                yield f"event: audio\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
            yield f"event: done\ndata: {json.dumps({'total_duration': duration})}\n\n"
        except Exception as exc:
            yield f"event: error\ndata: {json.dumps({'error': str(exc)})}\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


CUT_METHOD2MINLEN = {
    "cut0": 999,
    "cut1": 50,
    "cut2": 50,
    "cut3": 20,
    "cut4": 20,
    "cut5": 10,
}


async def synthesize(req):
    if not req.text or not req.ref_audio_path:
        raise HTTPException(400, "text and ref_audio_path are required")
    if req.media_type not in {"wav", "raw", "ogg", "aac"}:
        raise HTTPException(400, "Unsupported media_type")
    if req.streaming_mode not in (0, 1, 2, 3) or (req.streaming_mode and req.batch_infer):
        raise HTTPException(400, "Invalid streaming_mode for this request")
    if isinstance(req.text, list) and not req.batch_infer:
        raise HTTPException(400, "A text list requires batch_infer")
    if req.text_split_method not in CUT_METHOD2MINLEN:
        raise HTTPException(400, "Unknown text_split_method")
    args = dict(
        top_k=req.top_k,
        top_p=req.top_p,
        temperature=req.temperature,
        repetition_penalty=req.repetition_penalty,
        speed=req.speed_factor,
        **select_models(req),
    )
    split = dict(
        is_cut_text=req.text_split_method != "cut0",
        cut_mute=req.fragment_interval,
        cut_minlen=CUT_METHOD2MINLEN[req.text_split_method],
    )
    directory = tempfile.TemporaryDirectory()
    try:
        voice = await voice_inputs(
            req.ref_audio_path,
            req.ref_audio_path,
            req.prompt_text,
            req.aux_ref_audio_paths or [],
            directory.name,
        )
        if req.streaming_mode:

            async def chunks():
                first = True
                async for clip in stream_clips(
                    directory,
                    **audio_args(voice),
                    **args,
                    **split,
                    text=req.text,
                    stream_mode="token",
                    stream_chunk=max(1, req.min_chunk_length),
                    overlap_len=max(1, req.overlap_length),
                    boost_first_chunk=req.streaming_mode == 1,
                    debug=False,
                ):
                    if first and req.media_type == "wav":
                        yield wave_header_chunk(sample_rate=clip.samplerate)
                    first = False
                    fmt = "raw" if req.media_type == "wav" else req.media_type
                    yield pack_audio(clip.audio_data, clip.samplerate, fmt)

            return StreamingResponse(chunks(), media_type=f"audio/{req.media_type}")
        if req.batch_infer:
            clips = await tts.infer_batched_async(
                **audio_args(voice, True), **args, **split, texts=req.text
            )
            if not clips:
                raise HTTPException(500, "tts failed")
            rate, audio = clips[0].samplerate, np.concatenate([c.audio_data for c in clips])
        else:
            clip = await tts.infer_async(**audio_args(voice), **args, text=req.text)
            rate, audio = clip.samplerate, clip.audio_data
        return Response(
            pack_audio(audio, rate, req.media_type), media_type=f"audio/{req.media_type}"
        )
    except BaseException:
        if req.streaming_mode:
            directory.cleanup()
        raise
    finally:
        if not req.streaming_mode:
            directory.cleanup()


@app.post("/tts")
async def tts_post(request: APIV2Request):
    return await synthesize(request)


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
    return await synthesize(APIV2Request(**locals()))


@app.get("/audio/{filename}")
async def get_audio(filename: str):
    """获取生成的音频文件"""
    file_path = output_dir / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="文件未找到")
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
        "features": {"url_support": True, "auto_asr": asr is not None},
    }


def arguments():
    parser = argparse.ArgumentParser(description="GSV-TTS HTTP API")
    parser.add_argument(
        "--models_dir",
        type=Path,
        default=Path("models"),
    )
    parser.add_argument("-p", "--port", type=int, default=9880)
    parser.add_argument(
        "--use_asr",
        action="store_true",
    )
    parser.add_argument("--use_flash_attn", action="store_true")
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
