import asyncio
import subprocess
import uuid
import wave
from io import BytesIO

import httpx
import numpy as np
import soundfile as sf
from fastapi import HTTPException


async def prepare_audio(path, directory, project_root):
    if not path.startswith(("http://", "https://")):
        local = project_root / path
        return str(local) if local.exists() else path
    async with httpx.AsyncClient(timeout=60, follow_redirects=True) as client:
        response = await client.get(path)
        response.raise_for_status()
    target = directory / uuid.uuid4().hex
    target.write_bytes(response.content)
    return str(target)


async def prompt_transcript(text, audio, asr):
    if text:
        return text
    if asr is None:
        raise HTTPException(500, "ASR模型未启用，请提供 prompt_text")
    results = await asyncio.to_thread(asr.transcribe, audio)
    if results:
        item = results[0]
        text = item.get("text", "") if isinstance(item, dict) else getattr(item, "text", str(item))
    if not text:
        raise HTTPException(400, "无法识别提示音频，请提供 prompt_text")
    return text


def pack_audio(data, rate, media_type):
    audio = np.asarray(data)
    if media_type in ("wav", "ogg"):
        buffer = BytesIO()
        sf.write(buffer, audio, rate, format=media_type)
        return buffer.getvalue()

    if audio.dtype != np.int16:
        audio = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    pcm = audio.tobytes()
    if media_type == "raw":
        return pcm
    command = [
        "ffmpeg",
        "-f",
        "s16le",
        "-ar",
        str(rate),
        "-ac",
        "1",
        "-i",
        "pipe:0",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-vn",
        "-f",
        "adts",
        "pipe:1",
    ]
    return subprocess.run(command, input=pcm, capture_output=True, check=True).stdout


def wave_header_chunk(frame_input=b"", channels=1, sample_width=2, sample_rate=32000):
    wav_buf = BytesIO()
    with wave.open(wav_buf, "wb") as vfout:
        vfout.setnchannels(channels)
        vfout.setsampwidth(sample_width)
        vfout.setframerate(sample_rate)
        vfout.writeframes(frame_input)
    wav_buf.seek(0)
    return wav_buf.read()
