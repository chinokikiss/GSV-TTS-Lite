<div align="center">
  <a href="Project_Link_Placeholder">
    <img src="huiyeji.gif" alt="Logo" width="240" height="254">
  </a>

  <h1>GSV-TTS-Lite</h1>

  <p>
    A high-performance inference engine specifically designed for the GPT-SoVITS text-to-speech model
  </p>

  <p align="center">
      <a href="LICENSE">
        <img src="https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge" alt="License">
      </a>
      <a href="https://www.python.org/">
        <img src="https://img.shields.io/badge/Python-3.10+-blue.svg?style=for-the-badge&logo=python&logoColor=white" alt="Python Version">
      </a>
      <a href="https://github.com/chinokikiss/GSV-TTS-Lite/stargazers">
        <img src="https://img.shields.io/github/stars/chinokikiss/GSV-TTS-Lite?style=for-the-badge&color=yellow&logo=github" alt="GitHub stars">
      </a>
      <a href="https://pepy.tech/project/gsv-tts-lite">
        <img src="https://img.shields.io/pepy/dt/gsv-tts-lite?style=for-the-badge&color=brightgreen" alt="Downloads">
      </a>
      <a href="https://deepwiki.com/chinokikiss/GSV-TTS-Lite">
        <img src="https://img.shields.io/badge/Documentation-DeepWiki-blueviolet.svg?style=for-the-badge&logo=gitbook" alt="Documentation">
      </a>
  </p>

  <p>
    <a href="README_EN.md">
      <img src="https://img.shields.io/badge/English-66ccff?style=flat-square&logo=github&logoColor=white" alt="English">
    </a>
    &nbsp;
    <a href="README.md">
      <img src="https://img.shields.io/badge/简体中文-ff99cc?style=flat-square&logo=github&logoColor=white" alt="Chinese">
    </a>
    &nbsp;
    <a href="README_JA.md">
      <img src="https://img.shields.io/badge/日本語-ffcc66?style=flat-square&logo=github&logoColor=white" alt="Japanese">
    </a>
  </p>
</div>

<div align="center">
  <img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif">
</div>

## About

The original motivation for this project was the pursuit of ultimate performance. While using the original GPT-SoVITS, I found that the inference latency often struggled to meet the demands of real-time interaction due to the computing power bottlenecks of the RTX 3050 (Laptop).

To break through these limitations, **GSV-TTS-Lite** was developed as an inference backend based on **GPT-SoVITS (V2/V2Pro/V2ProPlus)**. Through deep optimization techniques, this project successfully achieves millisecond-level real-time response in low-VRAM environments.

Beyond the leap in performance, **GSV-TTS-Lite** implements the **decoupling of timbre and style**, supporting independent control over the speaker's voice and emotion. It also features **character-level timestamps alignment** and **voice conversion (timbre transfer)**.

To facilitate integration for developers, **GSV-TTS-Lite** features a significantly streamlined code architecture and is available on PyPI as the `gsv-tts-lite` library, supporting one-click installation via `pip`.

The currently supported languages are **Chinese, Japanese, and English**. Supported model families include **V2, V2Pro, V2ProPlus, V5 Dev, and V5 Turbo**.
## Performance Comparison

> [!NOTE]
> **Test Environment**: NVIDIA GeForce RTX 3050 (Laptop)

| Backend | Settings | TTFT (First Packet) | RTF (Real-time Factor) | VRAM | Speedup |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Original** | `streaming_mode=3` | 436 ms | 0.381 | 1.6 GB | - |
| **Lite Version** | `Flash_Attn=Off` | 150 ms | 0.125 | **0.8 GB** | ⚡ **2.9x** Speed |
| **Lite Version** | `Flash_Attn=On` | **133 ms** | **0.108** | **0.8 GB** | 🔥 **3.3x** Speed |

As shown, **GSV-TTS-Lite** achieves **3x ~ 4x** speed improvements while **halving** the VRAM usage! 🚀

| GPU Model | Throughput (tok/s) | FlashAttention2 |
| :--- | :---: | :---: |
| **RTX-PRO-6000** | 1122.72 | Enable |
| **H200** | 886.47 | Enable |
| **A100** | 660.73 | Enable |
| **T4** | 281.06 | Disabled |

**Core optimization technologies:** CUDA Graph, Nested KV Cache, and Continuous Batching.
<br>

## Deployment (For Developers)

### Prerequisites

- **CUDA Toolkit**
> [!IMPORTANT]
> The current version supports CUDA, MPS (Apple Silicon), and CPU inference through PyTorch.
> For CPU runs with `use_bert=True`, CN-RoBERTa can optionally use the INT8 ONNX Runtime model (`pip install gsv-tts-lite[cpu-onnx]`). Without that extra, it automatically falls back to PyTorch. Other inference paths continue to use PyTorch; MPS also uses the PyTorch backend.

### Installation Steps

#### 1. Environment Configuration
It is recommended to create a virtual environment using Python >=3.10.
```bash
# NVIDIA GPU (CUDA 12.8)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

# Apple Silicon (MPS) or Linux/Windows (CPU Only)
pip install torch torchvision torchaudio
```
#### 2.	Install GSV-TTS-Lite
If you have prepared the above basic environment, you can directly execute the following command to complete the integration:
```bash 
pip install gsv-tts-lite==0.4.8
```

### WebUI Visual Interface

1. **Install Dependencies**：
  ```bash
  cd WebUI
  pip install -r requirements.txt
  ```
2. **Start the Program**：
  ```bash
  python web.py
  ```

### API Service Interface

1. **Install Dependencies**：
  ```bash
  cd API
  pip install -r requirements.txt
  ```
2. **Core Documentation**：
   [Go to API Detailed Guide Directory ➔](https://github.com/chinokikiss/GSV-TTS-Lite/tree/main/API)

### Python SDK Interface

> [!TIP]
> The program will automatically download the required pre-trained models upon the first run.

#### 1. Basic Inference
```python
from gsv_tts import TTS

tts = TTS()
# tts = TTS(use_bert=True) # Recommended setting for better Chinese synthesis results.
# tts = TTS(use_flash_attn=True) # Recommended setting if Flash Attention is installed.

# Load GPT model weights from the specified path into memory; loads the default model here.
tts.load_gpt_model()

# Load SoVITS model weights from the specified path into memory; loads the default model here.
tts.load_sovits_model()

# Pre-load and cache resources to significantly reduce latency during the first inference.
# tts.init_language_module("ja")
# tts.cache_spk_audio("examples\laffey.mp3")
# tts.cache_prompt_audio(
#     prompt_audio_paths="examples\AnAn.ogg",
#     prompt_audio_texts="ちが……ちがう。レイア、貴様は間違っている。",
# )

# infer is the most rudimentary and basic inference method, suitable only for short text. It is generally recommended to use infer_batched instead of infer.
audio = tts.infer(
    spk_audio_path="examples\laffey.mp3", # Voice reference audio (Timbre)
    prompt_audio_path="examples\AnAn.ogg", # Style reference audio (Prompt)
    prompt_audio_text="ちが……ちがう。レイア、貴様は間違っている。", # The corresponding text for the style reference audio
    text="へぇー、ここまでしてくれるんですね。", # Target text to be generated
    # gpt_model = None, # Path to the GPT model for inference; defaults to the first loaded GPT model.
    # sovits_model = None, # Path to the SoVITS model for inference; defaults to the first loaded SoVITS model.
)

audio.play()
tts.audio_queue.wait()
# tts.audio_queue.stop() # Stop playback
```
https://github.com/user-attachments/assets/72635b40-7287-4318-a5e9-aea93adfabf9

#### 2. Stream Inference / Subtitle Synchronization
```python
import time
import queue
import threading
from gsv_tts import TTS

class SubtitlesQueue:
    def __init__(self):
        self.q = queue.Queue()
        self.t = None
    
    def process(self):
        last_i = 0
        last_t = time.time()

        while True:
            subtitles, text = self.q.get()
            
            if subtitles is None:
                break

            for subtitle in subtitles:
                if subtitle["start_s"] > time.time() - last_t:
                    time.sleep(subtitle["start_s"] - (time.time() - last_t))

                if subtitle["end_s"] and subtitle["end_s"] > time.time() - last_t:
                    if subtitle["orig_idx_end"] > last_i:
                        print(text[last_i:subtitle["orig_idx_end"]], end="", flush=True)
                        last_i = subtitle["orig_idx_end"]
                        time.sleep(subtitle["end_s"] - (time.time() - last_t))

        self.t = None
    
    def add(self, subtitles, text):
        self.q.put((subtitles, text))
        if self.t is None:
            self.t = threading.Thread(target=self.process, daemon=True)
            self.t.start()

tts = TTS(sovits_cache=[50, 55]) # 50 = stream_chunk * 2 = 25 * 2, 55 = stream_chunk * 2 + overlap_len = 25 * 2 + 5

# infer, infer_stream, and infer_batched all support returning character-level timestamps; infer_stream is used here just as an example.
subtitlesqueue = SubtitlesQueue()

# infer_stream implements token-level streaming output, significantly reducing first-token latency and enabling a ultra-low latency real-time feedback experience.
generator = tts.infer_stream(
    spk_audio_path="examples\laffey.mp3",
    prompt_audio_path="examples\AnAn.ogg",
    prompt_audio_text="ちが……ちがう。レイア、貴様は間違っている。",
    text="へぇー、ここまでしてくれるんですね。",
    stream_chunk = 25,
    overlap_len = 5,
    return_subtitles=True,
    debug=False,
)

for audio in generator:
    audio.play()
    subtitlesqueue.add(audio.subtitles, audio.orig_text)

tts.audio_queue.wait()
subtitlesqueue.add(None, None)
print()
```
https://github.com/user-attachments/assets/3d2758b3-a283-48b0-960e-a9389dd73129

#### 3. Batched Inference
```python
from gsv_tts import TTS

# TTS parameter gpt_cache: Static cache configuration for the GPT model's CUDA graph.
    # Expects a list of tuples: [(batch_size, sequence_length), ...].
    # Defining specific segments for batch_size and sequence_length based on your needs helps optimize CUDA memory usage and inference performance.
    # Note:
    # 1. The maximum batch_size determines the maximum throughput for batch processing.
    # 2. The maximum sequence_length within a batch determines the maximum generation length per request.

tts = TTS()

# infer_batched is optimized specifically for long-form text and multi-sentence synthesis scenarios. This mode not only offers significant advantages in processing efficiency but also supports assigning different reference audios to different sentences within the same batch, providing high synthesis freedom and flexibility.
audios = tts.infer_batched(
    spk_audio_paths="examples\laffey.mp3",
    prompt_audio_paths="examples\AnAn.ogg",
    prompt_audio_texts="ちが……ちがう。レイア、貴様は間違っている。",
    texts=["へぇー、ここまでしてくれるんですね。", "The old map crinkled in Leo’s trembling hands."],
    bert_batch_size=20,
    sovits_batch_size=10,
)

for i, audio in enumerate(audios):
    audio.save(f"audio{i}.wav")
```
https://github.com/user-attachments/assets/c2edeb24-b2a8-4360-9d68-8866efbed30c

#### 4. Voice Conversion
```python
from gsv_tts import TTS

tts = TTS(always_load_cnhubert=True)

# Although infer_vc supports zero-shot voice conversion and offers convenience, its conversion quality still has room for improvement compared to specialized voice conversion models like RVC or SVC.
audio = tts.infer_vc(
    spk_audio_path="examples\laffey.mp3",
    prompt_audio_path="examples\AnAn.ogg",
    prompt_audio_text="ちが……ちがう。レイア、貴様は間違っている。",
)

audio.play()
tts.audio_queue.wait()
```

#### 5. Speaker Verification
```python
from gsv_tts import TTS

tts = TTS(always_load_sv=True)

# verify_speaker is used to compare the speaker characteristics of two audio clips to determine if they are the same person.
similarity = tts.verify_speaker("examples\laffey.mp3", "examples\AnAn.ogg")
print("Speaker Similarity:", similarity)
```

<details>
<summary><strong>6. Other Function Interfaces</strong></summary>

### 1. Model Management

#### `init_language_module(languages)`
Preload necessary language processing modules.

#### `load_gpt_model(model_paths)`
Load GPT model weights from specified paths into memory.

#### `load_sovits_model(model_paths)`
Load SoVITS model weights from specified paths into memory.

#### `unload_gpt_model(model_paths)` / `unload_sovits_model(model_paths)`
Unload models from memory to free up resources.

#### `get_gpt_list()` / `get_sovits_list()`
Get the list of currently loaded models.

#### `to_safetensors(checkpoint_path)`
Converts PyTorch checkpoint files (.pth or .ckpt) into the safetensors format.

### 2. Audio Cache Management

#### `cache_spk_audio(spk_audio_paths)`
Preprocess and cache speaker reference audio data.

#### `cache_prompt_audio(prompt_audio_paths, prompt_audio_texts, prompt_audio_languages)`
Preprocess and cache prompt reference audio data.

#### `del_spk_audio(spk_audio_list)` / `del_prompt_audio(prompt_audio_paths)`
Remove audio data from the cache.

#### `get_spk_audio_list()` / `get_prompt_audio_list()`
Get the list of audio data in the cache.

### 3. Asynchronous Invocations

#### `infer_async(...)`
Asynchronous version of the `infer` method.

#### `infer_stream_async(...)`
Asynchronous version of the `infer_stream` method.

#### `infer_batched_async(...)`
Asynchronous version of the `infer_batched` method.

</details>

## V5 Inference

V5 models use the dedicated `infer_v5()` entry point. It returns untrimmed 48 kHz audio:

```python
audio = tts.infer_v5(
    prompt_audio_path="examples/AnAn.ogg",
    prompt_audio_text="ちが……ちがう。レイア、貴様は間違っている。",
    text="Hello. The weather is nice today.",
    text_language="en",
    prompt_language="ja",
    sovits_model="models/v5/s2Gv5dev.pth",
)
audio.save("v5.wav")
```

The default sampling settings are 32 steps with CFG 1.30 for V5 Dev, and 4 steps with CFG 0 for V5 Turbo. V5 requires a V5 Dev or V5 Turbo SoVITS checkpoint.

On CUDA, CG-Taylor can be selected when CUDA Graph and parallel CFG are enabled, the batch size is 1, CFG is enabled, and `sample_steps > 4`. It uses first-order finite-difference prediction for intermediate DiT activations and gates reuse with a relative L2 error threshold (default: 0.015). The default policy runs the first 3 steps and the final step in full, and allows at most 5 consecutive skipped body evaluations. Initialization, Prefix, Body, and Head are captured as separate CUDA Graph stages. The default V5 Turbo path (4 steps, CFG=0) does not trigger Taylor skipping. CPU inference uses the reference solver path.

CG-Taylor is an approximate inference path and is not guaranteed to be bitwise identical to full computation. Set `TTSOptimizationConfig(enable_cg_taylor=False)` to disable it, or set `cg_taylor_threshold=0` to force full body evaluation at every step. Disabling Taylor does not disable INT8 optimization.

V5 inference, reference-feature cache access, and `free_memory()` are serialized by a re-entrant lock on each TTS instance. The inference hot path avoids a full Python garbage-collection pass; call `tts.free_memory()` when the engine is idle or before releasing GPU resources. V5 reference semantic input retains the checkpoint-compatible 9,600-sample tail silence (0.6 seconds at 16 kHz) required for semantic-token alignment.

Model loading/unloading and synchronous V2 inference entry points use the same instance lock. Streaming inference holds the lock while the generator is being consumed and releases it when the generator completes or is closed. Model paths are normalized so equivalent `Path` and string forms, including Windows case and separator variants, resolve to the same model record. Explicitly loading a model again still replaces the existing instance.

The CFM CUDA Graph cache is bounded by both entry count and retained GPU-memory budget. Defaults are 16 entries and 256 MiB, configurable through `graph_cache_max_entries` and `graph_cache_max_bytes`. Changing the CFG scale reuses dynamic input buffers; changes to parallel CFG, step count, bucket, device, or dtype select a corresponding graph. Reloading weights or moving a model invalidates derived runtime caches. `free_memory()` clears graph, modulation, and acoustic-reference caches before releasing cached GPU memory. The configured cache budget limits retained entries; graph capture can still require temporary allocations.

When exporting a V5 checkpoint with `to_safetensors()`, the matching `vocoder.pth` is included, and the export directory can be used directly as the model path. V5 uses a fixed 32 kHz acoustic reference path and a 48 kHz vocoder. Non-default `speed` interpolation and mask lengths follow the upstream formulas for checkpoint compatibility.

INT8 layer migration and `half()` preserve FP32 quantization scales. CPU inference uses the dequantized reference implementation; moving the model back to CUDA allows the INT8 kernel path to be used again. Reloading an original checkpoint into an already optimized DiT restores the unfused layers, which are optimized again during runtime initialization. For direct `Sovits.synthesize_v5()` calls, raw references use the `spec/mel` format and require prompt tokens and phones; pre-encoded references use `features/ge/mel` and do not read prompt arguments. Treat cached tensors as read-only.

## Explicit Optimization Configuration

Inference optimizations are controlled per TTS instance through the public `TTSOptimizationConfig` dataclass. V5 optimization switches are not read from runtime environment variables:

```python
from gsv_tts import TTS, TTSOptimizationConfig

optimizations = TTSOptimizationConfig(
    enable_ref_cache=True,
    ref_cache_max_entries=32,
    ref_cache_max_bytes=32 * 1024 * 1024,
    use_kitchen=False,       # False / True / "auto"
    enable_async=True,
    async_max_workers=2,
    enable_cg_taylor=True,
    cg_taylor_threshold=0.015,
    graph_cache_max_entries=16,
    graph_cache_max_bytes=256 * 1024 * 1024,
)

tts = TTS(optimizations=optimizations)

# Update selected settings after construction.
# Existing V5 models apply them on the next runtime preparation.
tts.configure_optimizations(
    enable_cg_taylor=False,
    graph_cache_max_bytes=128 * 1024 * 1024,
)

# Async methods remain available. With enable_async=True, this instance
# uses its own ThreadPoolExecutor.
async def synthesize():
    audio = await tts.arun(...)
    await tts.aclose()
    return audio
```

Additional options include `enable_flash_attn`, `enable_torch_compile`, `enable_cfm_static_cache`, `enable_modulation_cache`, `modulation_cache_max_bytes`, `enable_cuda_graph`, `enable_parallel_cfg`, `graph_bucket_multiple`, and `use_int8`.

Flash Attention and `torch.compile` are selected when GPT models are loaded. If a GPT model is already loaded, unload and reload it after changing either option. Disabling `enable_cfm_static_cache` also disables the dependent parallel-CFG, CUDA-Graph, and Taylor paths and falls back to the reference solver.

`use_kitchen=False` is the default and does not probe or import an optional backend. `"auto"` attempts to discover a compatible `kitchen` or `comfy_kitchen` INT8-attention backend and falls back to the PyTorch path if unavailable. `True` requires CUDA, FP16 inference, and a usable kernel; otherwise it raises an explicit error. Kitchen is an optional runtime backend and is not part of the project dependency list.

With `enable_async=True`, the TTS instance creates and owns a thread pool. With `enable_async=False`, async methods remain usable through asyncio's default executor. Call `await tts.aclose()` to shut down the instance-owned executor.

## Runtime and Dependencies

Runtime components are organized under `gsv_tts/runtime/`:

- `cache.py`: thread-safe tensor LRU caches, the V5 `RefFeatureCache`, model-path normalization, and inference serialization.
- `async_runner.py`: `infer_async()`, `infer_stream_async()`, `infer_batched_async()`, `arun()`, and `aclose()`.
- `kitchen.py`: on-demand discovery of the optional `kitchen` / `comfy_kitchen` INT8-attention backend. The default configuration does not probe or import it.

The optimized runtime does not require additional third-party cache, async-I/O, or JSON packages. `flash-attn` and `kitchen` / `comfy_kitchen` are optional backends, not mandatory dependencies; install them separately only if needed. Install PyTorch separately according to the target CUDA, MPS, or CPU environment.

## Flash Attn
If you are looking for **lower latency** and **higher throughput**, it is highly recommended to enable `Flash Attention` support.
Since this library has specific compilation requirements, please install it manually based on your system:

*   **🐧 Linux / Build from Source**
    *   Official Repo: [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention)

*   **🪟 Windows Users**
    *   Pre-compiled Wheels: [lldacing/flash-attention-windows-wheel](https://huggingface.co/lldacing/flash-attention-windows-wheel/tree/main)

> [!TIP]
> After installation, enable it with `TTSOptimizationConfig(enable_flash_attn=True)`. This setting takes effect when GPT models are loaded. 🚀

## Credits
Special thanks to the following projects:
- [RVC-Boss/GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS)

## ⭐ Star History

[![Star History Chart](https://api.star-history.com/svg?repos=chinokikiss/GSV-TTS-Lite&type=Date)](https://star-history.com/#chinokikiss/GSV-TTS-Lite&Date)
