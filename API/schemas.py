from typing import Optional, Union

from pydantic import BaseModel


class ModelSelection(BaseModel):
    gpt_model: str | None = None
    sovits_model: str | None = None


class VoiceRequest(ModelSelection):
    speaker_audio: str
    prompt_audio: str
    prompt_text: str | None = None
    top_k: int = 15
    top_p: float = 1.0
    temperature: float = 1.0
    repetition_penalty: float = 1.35
    noise_scale: float = 0.5
    speed: float = 1.0


class SingleRequest(VoiceRequest):
    text: str
    top_k: int = 5
    top_p: float = 0.9


class SplitRequest(VoiceRequest):
    is_cut_text: bool = True
    cut_minlen: int = 10
    cut_mute: float = 0.3


class StreamRequest(SplitRequest):
    text: str
    stream_mode: str = "token"
    stream_chunk: int = 25
    overlap_len: int = 5
    boost_first_chunk: bool = True


class BatchedRequest(SplitRequest):
    texts: list[str]
    return_subtitles: bool = False


class APIV2Request(ModelSelection):
    text: Union[str, list[str], None] = None
    text_lang: Optional[str] = None
    ref_audio_path: Optional[str] = None
    aux_ref_audio_paths: Optional[list[str]] = None
    prompt_lang: Optional[str] = None
    prompt_text: Optional[str] = ""
    top_k: int = 15
    top_p: float = 1.0
    temperature: float = 1.0
    text_split_method: str = "cut5"
    batch_size: int = 1
    batch_threshold: float = 0.75
    split_bucket: bool = True
    speed_factor: float = 1.0
    fragment_interval: float = 0.3
    seed: int = -1
    media_type: str = "wav"
    streaming_mode: Union[bool, int] = False
    parallel_infer: bool = True
    repetition_penalty: float = 1.35
    sample_steps: int = 32
    super_sampling: bool = False
    overlap_length: int = 5
    min_chunk_length: int = 25
    batch_infer: bool = False
