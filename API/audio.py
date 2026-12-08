import asyncio
import struct
from io import BytesIO
from itertools import chain

import av
import numpy as np
import soundfile as sf
from fastapi import HTTPException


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

    if media_type == "aac":
        return b"".join(encode_compressed((audio,), rate, media_type))
    if audio.dtype != np.int16:
        audio = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    return audio.tobytes()


class EncoderOutput:
    """Non-seekable output so the muxer can only append to the HTTP stream."""

    def __init__(self):
        self.pending = bytearray()

    def write(self, data):
        self.pending.extend(data)
        return len(data)

    def drain(self):
        data = bytes(self.pending)
        self.pending.clear()
        return data


def encode_compressed(blocks, rate, media_type):
    output = EncoderOutput()
    is_ogg = media_type == "ogg"
    with av.open(
        output, "w",
        format="ogg" if is_ogg else "adts",
        options={"page_duration": "20000"} if is_ogg else {},
    ) as container:
        stream = container.add_stream("libvorbis" if is_ogg else "aac", rate=rate)
        stream.layout = "mono"
        if not is_ogg:
            stream.bit_rate = 192000
        position = 0
        for block in blocks:
            samples = np.asarray(block)
            if not samples.size:
                continue
            if samples.dtype == np.int16:
                samples = samples.astype(np.float32) / 32768
            samples = np.ascontiguousarray(samples, dtype=np.float32).reshape(1, -1)
            frame = av.AudioFrame.from_ndarray(samples, format="fltp", layout="mono")
            frame.sample_rate = rate
            frame.pts = position
            position += frame.samples
            for packet in stream.encode(frame):
                container.mux(packet)
            if output.pending:
                yield output.drain()
        for packet in stream.encode(None):
            container.mux(packet)
    if output.pending:
        yield output.drain()


def encode_clips(clips, media_type):
    first = next((clip for clip in clips if clip.audio_data.size), None)
    if first is None:
        return
    rate = first.samplerate
    blocks = chain((first.audio_data,), (clip.audio_data for clip in clips))
    if media_type in ("ogg", "aac"):
        yield from encode_compressed(blocks, rate, media_type)
    else:
        for index, block in enumerate(blocks):
            pcm = pack_audio(block, rate, "raw")
            if index == 0 and media_type == "wav":
                pcm = wave_header_chunk(rate) + pcm
            if pcm:
                yield pcm


def wave_header_chunk(sample_rate):
    # Lengths are unknown until the HTTP stream ends. PCM is mono, 16-bit.
    unknown_size = 0xFFFFFFFF
    pcm_format = struct.pack("<HHIIHH", 1, 1, sample_rate, sample_rate * 2, 2, 16)
    return (
        b"RIFF" + struct.pack("<I", unknown_size) + b"WAVE"
        + b"fmt " + struct.pack("<I", len(pcm_format)) + pcm_format
        + b"data" + struct.pack("<I", unknown_size)
    )
