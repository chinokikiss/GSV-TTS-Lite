<div align="center">
  <a href="项目主页链接">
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

## 关于项目 (About)

本项目诞生的初衷源于对极致性能的追求。我在原版 GPT-SoVITS 的使用过程中，受限于 RTX 3050 (Laptop) 的算力瓶颈，推理延迟往往难以满足实时交互的需求。

为了打破这一限制，**GSV-TTS-Lite** 应运而生，它是基于 **GPT-SoVITS (V2/V2Pro/V2ProPlus)** 开发的推理后端。通过一些深度优化技术，本项目成功在低显存环境下实现了毫秒级的实时响应。

除了性能上的飞跃，**GSV-TTS-Lite** 还实现了**音色与风格的解耦**，支持独立控制说话人的音色与情感，并加入了**字级时间戳对齐**与**音色迁移**等特色功能。

为了便于开发者集成，**GSV-TTS-Lite** 大幅精简了代码架构，并已作为 `gsv-tts-lite` 库发布至 PyPI，支持通过 `pip` 一键安装。

目前支持的语言有 **中日英**，支持的模型系列包括 **V2**、**V2Pro**、**V2ProPlus**，以及 **V5 Dev** 和 **V5 Turbo**。
## 性能对比 (Performance)

> [!NOTE]
> **测试环境**：NVIDIA GeForce RTX 3050 (Laptop)

| 推理后端 (Backend)| 设置 (Settings) | 首包延迟 (TTFT) | 实时率 (RTF) | 显存 (VRAM) | 提升幅度 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Original** | `streaming_mode=3` | 436 ms | 0.381 | 1.6 GB | - |
| **Lite Version** | `Flash_Attn=Off` | 150 ms | 0.125 | **0.8 GB** | ⚡ **2.9x** Speed |
| **Lite Version** | `Flash_Attn=On` | **133 ms** | **0.108** | **0.8 GB** | 🔥 **3.3x** Speed |

可以看到，**GSV-TTS-Lite** 实现了 **3x ~ 4x** 速度提升，且显存占用 **减半**！🚀

| GPU Model | Throughput (tok/s) | FlashAttention2 |
| :--- | :---: | :---: |
| **RTX-PRO-6000** | 1122.72 | Enable |
| **H200** | 886.47 | Enable |
| **A100** | 660.73 | Enable |
| **T4** | 281.06 | Disabled |

**Core optimization technologies:** CUDA Graph, Nested KV Cache, and Continuous Batching.
<br>

## 开发者部署 (Deployment)

### 环境准备

- **CUDA Toolkit**
> [!IMPORTANT]
> 当前版本支持 **CUDA**、**MPS (Apple Silicon)** 及 **CPU** 推理后端。
> 在 CPU 环境下，启用 `use_bert=True` 时，CN-RoBERTa 可选用 INT8 ONNX Runtime 模型（需额外安装 `pip install gsv-tts-lite[cpu-onnx]`）；未安装时自动回退到 PyTorch。其他推理路径仍由 PyTorch 执行，MPS 使用 PyTorch 后端。

### 安装部署

#### 1. 环境配置
建议使用 Python>=3.10 创建虚拟环境。
```bash
# NVIDIA GPU (CUDA 12.8)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

# Apple Silicon (MPS) 或 Linux/Windows (仅 CPU)
pip install torch torchvision torchaudio
```
#### 2. 安装 GSV-TTS-Lite
若已准备好上述基础环境，可直接执行以下命令完成集成：
```bash 
pip install gsv-tts-lite==0.4.8
```

### WebUI 可视化界面

1. **安装依赖**：
  ```bash
  cd WebUI
  pip install -r requirements.txt
  ```
2. **启动程序**：
  ```bash
  python web.py
  ```

### API 服务接口

1. **安装依赖**：
  ```bash
  cd API
  pip install -r requirements.txt
  ```
2. **核心文档**：
   [进入 API 详细指南目录 ➔](https://github.com/chinokikiss/GSV-TTS-Lite/tree/main/API)

### Python SDK 接口调用

> [!TIP]
> 首次运行时，程序会自动下载所需的预训练模型。

#### 1. 基础推理
```python
from gsv_tts import TTS

tts = TTS(use_bert=True)
# tts = TTS(use_flash_attn=True) 如果安装了Flash Attention，建议这样设置

# 将 GPT 模型权重从指定路径加载到内存中，这里加载默认模型。
tts.load_gpt_model()

# 将 SoVITS 模型权重从指定路径加载到内存中，这里加载默认模型。
tts.load_sovits_model()

# 预加载与缓存资源，可显著减少首次推理的延迟
# tts.init_language_module("ja")
# tts.cache_spk_audio("examples\laffey.mp3")
# tts.cache_prompt_audio(
#     prompt_audio_paths="examples\AnAn.ogg",
#     prompt_audio_texts="ちが……ちがう。レイア、貴様は間違っている。",
# )

# infer 是最简单、最原始的推理方式，只适用于短文本推理，一般建议用 infer_batched 替代 infer 推理。
audio = tts.infer(
    spk_audio_path="examples\laffey.mp3", # 音色参考音频
    prompt_audio_path="examples\AnAn.ogg", # 风格参考音频
    prompt_audio_text="ちが……ちがう。レイア、貴様は間違っている。", # 风格参考音频对应的文本
    text="へぇー、ここまでしてくれるんですね。", # 目标生成文本
    # gpt_model = None, # 用于推理的GPT模型路径，默认用第一个加载的GPT模型推理
    # sovits_model = None, # 用于推理的SoVITS模型路径，默认用第一个加载的SoVITS模型推理
)

audio.play()
tts.audio_queue.wait()
# tts.audio_queue.stop() 停止播放
```
https://github.com/user-attachments/assets/72635b40-7287-4318-a5e9-aea93adfabf9

#### 2. 流式推理 / 字幕同步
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

tts = TTS(use_bert=True, sovits_cache=[50, 55]) # 50 = stream_chunk * 2 = 25 * 2, 55 = stream_chunk * 2 + overlap_len = 25 * 2 + 5

# infer、infer_stream、infer_batched、infer_vc 其实都支持字级时间戳的返回，这里只是通过 infer_stream 举个例子
subtitlesqueue = SubtitlesQueue()

# infer_stream 实现了 Token 级别的流式输出，显著降低了首字延迟，能够实现极低延迟的实时反馈体验。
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
```
https://github.com/user-attachments/assets/3d2758b3-a283-48b0-960e-a9389dd73129

#### 3. 批量推理
```python
from gsv_tts import TTS

# TTS类参数 gpt_cache: GPT 模型 CUDA graph 的静态缓存配置。
    # 参数为元组列表 [(batch_size, sequence_length), ...]。
    # 建议根据实际需求将 batch 和 sequence_length 分段定义，以优化 CUDA 显存利用率及推理性能。
    # 注意：
    # 1. 设置的最大 batch_size 决定了该模式下的最大并发吞吐量；
    # 2. 设置的同一批次下最大 sequence_length 决定了单次生成的最大长度限制。

tts = TTS(use_bert=True)

# infer_batched 专为长文本及多句合成场景优化。该模式不仅在处理效率上具有显著优势，更支持在同一批次（Batch）中为不同句子指定不同的参考音频，提供了极高的合成自由度与灵活性。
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

#### 4. 音色迁移
```python
from gsv_tts import TTS

tts = TTS(use_bert=True, always_load_cnhubert=True)

# infer_vc 虽然支持 Zero-shot 音色迁移，在便捷性上有一定优势，但在转换质量上，相较于 RVC、SVC 等专门的变声模型仍有提升空间。
audio = tts.infer_vc(
    spk_audio_path="examples\laffey.mp3",
    prompt_audio_path="examples\AnAn.ogg",
    prompt_audio_text="ちが……ちがう。レイア、貴様は間違っている。",
)

audio.play()
tts.audio_queue.wait()
```

#### 5. 声纹识别
```python
from gsv_tts import TTS

tts = TTS(use_bert=True, always_load_sv=True)

# verify_speaker 用于对比两段音频的说话人特征，判断其是否为同一人。
similarity = tts.verify_speaker("examples\laffey.mp3", "examples\AnAn.ogg")
print("声纹相似度：", similarity)
```

<details>
<summary><strong>6. 其他函数接口</strong></summary>

### 1. 模型管理

#### `init_language_module(languages)`
预加载必要的语言处理模块。

#### `load_gpt_model(model_paths)`
将 GPT 模型权重从指定路径加载到内存中。

#### `load_sovits_model(model_paths)`
将 SoVITS 模型权重从指定路径加载到内存中。

#### `unload_gpt_model(model_paths)` / `unload_sovits_model(model_paths)`
从内存中卸载模型以释放资源。

#### `get_gpt_list()` / `get_sovits_list()`
获取当前已加载模型的列表。

#### `to_safetensors(checkpoint_path)`
将 PyTorch 格式的模型权重文件（.pth 或 .ckpt）转换为 safetensors 格式。

### 2. 音频缓存管理

#### `cache_spk_audio(spk_audio_paths)`
预处理并缓存音色参考音频数据。

#### `cache_prompt_audio(prompt_audio_paths, prompt_audio_texts, prompt_audio_languages)`
预处理并缓存风格参考音频数据。

#### `del_spk_audio(spk_audio_paths)` / `del_prompt_audio(prompt_audio_paths)`
从缓存中移除音频数据。

#### `get_spk_audio_list()` / `get_prompt_audio_list()`
获取缓存中的音频数据列表。

### 3. 异步调用

#### `infer_async(...)`
`infer` 方法的异步版本。

#### `infer_stream_async(...)`
`infer_stream` 方法的异步版本。

#### `infer_batched_async(...)`
`infer_batched` 方法的异步版本。

</details>

## V5 推理

V5 使用独立入口 `infer_v5()`，返回未经静音裁剪的 48 kHz 音频：

```python
audio = tts.infer_v5(
    prompt_audio_path="examples/AnAn.ogg",
    prompt_audio_text="ちが……ちがう。レイア、貴様は間違っている。",
    text="こんにちは。今日はいい天気ですね。",
    text_language="ja",
    prompt_language="ja",
    sovits_model="models/v5/s2Gv5dev.pth",
)
audio.save("v5.wav")
```

CUDA 推理在启用 CUDA Graph 与并行 CFG、batch=1、CFG 开启且 `sample_steps > 4` 时可使用 CG-Taylor：基于一阶差分预测 DiT 中间层结果，并以相对 L2 误差阈值 0.015 进行门控。默认策略为前 3 步和末步完整计算，最多连续跳过 5 步。初始化、Prefix、Body、Head 分别捕获 CUDA Graph；Turbo 默认 4 步且 CFG=0，因此默认不会触发 Taylor 跳步。CPU 保留参考求解路径。

通过 `TTSOptimizationConfig(enable_cg_taylor=False)` 可关闭 Taylor；`cg_taylor_threshold` 可调整门控阈值，设为 `0` 强制每步完整计算。CG-Taylor 属于近似推理，不保证与完整计算 bit-for-bit 一致；关闭 Taylor 不会关闭已有 INT8 优化。

同一引擎的 V5 推理、参考音频缓存和 `free_memory()` 共用可重入锁，可兼容外层已有推理锁。推理热路径不执行完整 Python GC，空闲时可调用 `tts.free_memory()`。参考语义输入保留原始 V5 的 9600 点尾部静音：在 16 kHz 下为 0.6 秒，用于兼容原有 semantic token 对齐。

模型加载、卸载和同步 V2 入口同样使用该锁；stream 在消费结束或关闭生成器时释放锁。模型路径统一为规范路径，`Path`、字符串及 Windows 大小写/斜杠别名共用一份模型记录。显式再次加载模型仍会替换已有实例。

CFM graph 缓存同时受条数和显存字节预算约束，默认 16 条、256 MiB，可通过 `TTSOptimizationConfig.graph_cache_max_entries` 与 `graph_cache_max_bytes` 设置。更换 CFG 数值会复用动态输入缓冲；改变并行 CFG、步数、bucket、设备或数据类型会使用对应 graph。权重重载或模型迁移会清除派生缓存；`free_memory()` 会清除 graph、调制与声学参考缓存，再主动回收显存。预算限制保留的缓存，捕获新 graph 期间仍有临时分配。

`to_safetensors()` 导出 V5 时包含配套 `vocoder.pth`，导出目录可以直接作为模型路径。V5 固定使用 32 kHz 声学参考和 48 kHz vocoder，不支持替换为任意采样率配置。非默认 `speed` 的插值和 mask 长度沿用上游公式，以保持权重兼容。

INT8 层迁移和 `half()` 会保留 FP32 量化 scale；CPU 使用反量化参考实现，回到 CUDA 后继续使用 INT8 kernel。向已优化 DiT 重载原始 checkpoint 会恢复未融合层，后续运行时初始化重新完成优化。独立调用 `Sovits.synthesize_v5()` 时，原始参考格式为 `spec/mel`（需要 prompt tokens 和 phones），已编码参考格式为 `features/ge/mel`（不再读取 prompt 参数）；缓存张量应只读使用。

## 显式优化配置

推理优化统一通过 `TTSOptimizationConfig` 配置，不再从运行时环境变量读取 V5 优化开关：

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
# 也可以直接覆盖单项：tts = TTS(optimizations=optimizations, enable_ref_cache=False)

# 实例化后也可以调整；已加载的 V5 模型在下一次 runtime prepare 时应用新设置。
tts.configure_optimizations(
    enable_cg_taylor=False,
    graph_cache_max_bytes=128 * 1024 * 1024,
)

# 异步接口仍可直接使用；enable_async=True 时使用实例自有线程池。
async def synthesize():
    audio = await tts.arun(...)
    await tts.aclose()
    return audio
```

配置项还包括 `enable_flash_attn`、`enable_torch_compile`、`enable_cfm_static_cache`、`enable_modulation_cache`、`modulation_cache_max_bytes`、`enable_cuda_graph`、`enable_parallel_cfg`、`graph_bucket_multiple` 和 `use_int8`。Flash Attention 与 torch.compile 的选择在 GPT 模型加载时生效；若模型已经加载，修改配置后需要卸载并重新加载 GPT 模型。关闭 `enable_cfm_static_cache` 会同时关闭依赖该缓存路径的并行 CFG、CUDA Graph 与 Taylor 路径，回退到参考求解器。

`use_kitchen=False` 是默认值，不会探测或导入可选模块；`"auto"` 会尝试发现兼容的 `kitchen` / `comfy_kitchen` INT8 attention backend，不可用时回退到 PyTorch 路径；`True` 则要求 CUDA、FP16 和可用 kernel，否则抛出明确错误。Kitchen 是可选运行时后端，不加入项目依赖清单。

`enable_async=True` 会为该 TTS 实例创建线程池；设为 `False` 时，异步方法仍可用，但沿用 asyncio 默认 executor。实例关闭时调用 `await tts.aclose()` 释放自有线程池。

V5 的 CUDA Graph 路径自动共享 encoder、CFM、vocoder 的图池和 capture stream，无需额外开关。CFM 与 CG-Taylor 的输入、输出和 Taylor 状态使用跨 bucket 的固定缓冲；各 bucket 保持独立的连续 shape/stride，返回值会复制为调用方独占的 Tensor。encoder、vocoder 按精确 shape 缓存图，新 shape 的首次请求包含预热和捕获成本。

`graph_cache_max_entries` 和 `graph_cache_max_bytes` 统一约束这三段的图缓存。显存预算包含图池实际保留的工作区、固定缓冲及 capture stream 的库工作区；逐项 LRU 淘汰不会立即缩小共享池，超过预算时会释放整组图池并重新捕获当前请求。单个图仍超过预算或缓存上限为零时只执行本次请求，不保留图。不同 CUDA stream 的访问会通过事件排序，模型重载、设备/精度变化和 `free_memory()` 会清理图及缓冲。

## Runtime 与依赖

Runtime 内部模块集中在 `gsv_tts/runtime/`：

- `cache.py`：提供线程安全的 Tensor LRU、V5 `RefFeatureCache`、模型路径规范化及推理串行化锁。
- `async_runner.py`：提供 `infer_async()`、`infer_stream_async()`、`infer_batched_async()`、`arun()` 和 `aclose()`。
- `kitchen.py`：按需发现 `kitchen` / `comfy_kitchen` INT8 attention 后端；默认配置不会探测或导入可选模块。

优化运行时不要求额外安装缓存、异步或 JSON 第三方库。`flash-attn` 与 `kitchen` / `comfy_kitchen` 均为可选后端，不属于基础依赖；如需使用，请按目标平台单独安装。PyTorch 也应根据 CUDA、MPS 或 CPU 环境，按照上方安装说明单独安装。

## Triton 转置卷积实验

`K=2×stride` 的 CUDA 推理算子位于 `gsv_tts.GPT_SoVITS.SoVITS.module.conv_transpose`，支持 FP16/FP32、任意合法 padding、非二次幂 stride，以及可选前置 LeakyReLU 融合：

```python
from gsv_tts.GPT_SoVITS.SoVITS.module.conv_transpose import TritonConvTranspose1d

up = TritonConvTranspose1d.from_torch(conv, fuse_pre_lrelu=True)
y = up(x)
```

融合模式接收未经激活的 `x`；直接替换原 `Generator.ups` 并保留原 forward 时，使用默认的 `fuse_pre_lrelu=False`。权重先移除 weight norm，仅支持 `groups=1`、`dilation=1`、`output_padding=0`。Triton 延迟导入，作为可选算子使用；新 shape 应先预热，再捕获 CUDA Graph。

`variant="combined"` 合并两拍 GEMM，`split_k=2/4` 可用于短 chunk，`layout="nlc"` 使用 `[B,L,C]` 输入/输出。NLC 的布局转换成本需要由调用方计入。算子使用 FP32 累加，FP32 输入采用 IEEE dot；归约顺序可能与 cuDNN 不同，因此没有默认替换 vocoder。

独立实验：`python tests/bench_conv_transpose.py --seconds 1 3 10 --repeats 24`；结果包含逐层性能、NLC 转换开销、完整 vocoder 性能及波形误差。运行 `python tests/report_conv_transpose.py` 生成报告。

## Flash Attn
如果你追求**更低的延迟**和**更高的吞吐量**，强烈建议开启 `Flash Attention` 支持。
由于该库对编译环境有特定要求，请根据你的系统手动安装：

*   **🐧 Linux / 源码构建**
    *   官方仓库：[Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention)

*   **🪟 Windows 用户**
    *   预编译 Wheel 包：[lldacing/flash-attention-windows-wheel](https://huggingface.co/lldacing/flash-attention-windows-wheel/tree/main)

> [!TIP]
> 安装完成后，可通过 `TTSOptimizationConfig(enable_flash_attn=True)` 启用；该设置在 GPT 模型加载时生效。🚀

## 致谢 (Credits)
特别感谢以下项目：
- [RVC-Boss/GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS)

## ⭐ Star History

[![Star History Chart](https://api.star-history.com/svg?repos=chinokikiss/GSV-TTS-Lite&type=Date)](https://star-history.com/#chinokikiss/GSV-TTS-Lite&Date)
