# 🎙️ GSV-TTS-Lite API 使用指南

想把一段文本直接合成 WAV？一次生成多条台词？还是让客户端边收边播？这三种用法都可以通过 `API/api.py` 调用。

## 🚀 快速开始：先合成第一句话

在 **GSV-TTS-Lite 项目根目录**运行下面的命令。`--models_dir` 指向预训练模型目录，请把 `models` 换成你的实际路径。

```bash
python -m pip install -r API/requirements.txt
python API/api.py --models_dir models
```

默认端口是 **9880**。打开 [交互式接口文档](http://localhost:9880/docs) 就可以填写参数并发送请求。端口被占用时，可加 `--port 9881`。已有整合包的用户也可以直接运行现有的 API 启动脚本。

下面的 Python 示例使用项目自带的参考音频，生成的 `hello.wav` 保存在**客户端当前目录**。

```python
from pathlib import Path
import httpx

base = "http://localhost:9880"
response = httpx.post(f"{base}/tts", json={
    "text": "你好，欢迎使用语音合成服务。",
    "ref_audio_path": "AnAn.ogg",
    "prompt_text": "ちが……ちがう。レイア、貴様は間違っている。",
}, timeout=120)
response.raise_for_status()
Path("hello.wav").write_bytes(response.content)
```

## 🧭 我该用哪个接口？

| 想做什么 | 请求 | 成功时收到什么 |
|---|---|---|
| 直接取得音频，或接入 GPT-SoVITS API v2 客户端 | `GET /tts` 或 `POST /tts` | 音频字节，默认 WAV；也支持二进制流 |
| 合成一段，稍后下载 | `POST /tts/single` | JSON，包含 `filename`、`audio_len`（秒）、`prompt_text_used` 和 `success` |
| 一次合成多段，每段单独保存 | `POST /tts/batched`，别名 `POST /tts/batch` | JSON，包含 `filenames`、`count`、`prompt_text_used` 和 `success`；可选字幕 |
| 逐块接收音频和片段信息 | `POST /tts/stream` | SSE 事件，包含音频块、采样率和时长 |
| 下载服务端生成的 WAV | `GET /audio/{filename}` | WAV 文件，文件不存在时返回 404 |
| 查看服务信息或接口字段 | `GET /` 或 `GET /docs` | 服务信息或交互式文档 |

### 🎧 参考音频怎么填？

- **`/tts`** 使用 `ref_audio_path`，这段音频同时用于音色参考和提示。需要混合额外的音色参考时，用 POST JSON 传 `aux_ref_audio_paths` 列表，服务会给各段参考音频相同的权重。
- **`/tts/single`、`/tts/batched` 和 `/tts/stream`** 分别接收 `speaker_audio`（音色参考）和 `prompt_audio`（提示音频）。两者可以使用同一个文件。`prompt_text` 填写提示音频里实际说的话，待合成的内容放在 `text` 或 `texts` 中。
- 本地音频路径默认限制在项目的 `examples/` 目录内，相对路径相对于该目录，因此示例使用 `AnAn.ogg`。目录外的绝对路径、父目录穿越和指向目录外的符号链接都会被拒绝。
- 使用自定义参考音频目录时，在启动 API 前设置 `GSV_REFERENCE_AUDIO_ROOT`，将其指向实际存放参考音频的目录。PowerShell 示例：`$env:GSV_REFERENCE_AUDIO_ROOT = "D:\tts-reference"`。此配置会替换默认目录，而不是追加目录；客户端应使用相对于该目录的路径，不要通过把根目录设为项目根来保留旧写法。
- **远程参考音频默认关闭**。只有显式设置 `GSV_ALLOW_REMOTE_AUDIO=1`（或 `true`/`yes`/`on`）后，音频字段才接受 `http://` / `https://` URL；未开启时返回 400，且不会建立任何出站连接。开启后仍受逐跳地址校验、连接地址绑定、重定向限制、大小/类型/后缀限制和下载并发预算约束。该开关应只在你确认需要远程音频时启用，不能替代出网防火墙。
- **自动识别提示词**需要安装可用的 `qwen_asr` 并以 `--use_asr` 启动。服务成功加载 Qwen3-ASR 后，`prompt_text` 可以省略或留空。默认启动方式下，请直接提供提示词。

### 🎛️ 每次请求可以用不同的模型吗？

可以！所有合成接口都接受可选的 `gpt_model` 和 `sovits_model`，值为服务端权重路径。路径必须位于启动参数 `--models_dir` 指定的模型目录内；相对路径相对于该目录解析，目录外的绝对路径、父目录穿越和符号链接逃逸都会被拒绝。GET 使用查询参数，POST 使用 JSON 字段。下面是可以添加到合成请求中的两个字段：

```json
{
  "gpt_model": "voice_a.ckpt",
  "sovits_model": "voice_a.pth"
}
```

只传一项时，另一项使用服务当前的默认权重。两项都省略时，整次请求使用默认组合。API 负责选择路径，TTS 实例负责加载和复用权重。

要为**后续请求**修改默认值，调用 `GET /set_gpt_weights` 或 `GET /set_sovits_weights`，通过查询参数 `weights_path` 指定路径。成功返回 `{"message":"success"}`。按请求指定权重不会改写默认值。切换接口和合成请求共用模型缓存，默认权重被淘汰后，下次用到时会重新加载。`weights_path` 同样受上述模型目录边界约束。**模型切换接口默认禁用**；需要启用时在启动 API 前设置 `GSV_ALLOW_MODEL_SWITCHING=1`（或 `true`/`yes`/`on`），并建议仅在受信管理网络中暴露该服务。

## 📦 批量合成：一段台词，一个文件

把多段文本放进 `texts` 数组。服务把 WAV 保存到项目的 `output/`，客户端可用返回的文件名逐个下载。`/tts/batch` 与 `/tts/batched` 共用处理函数，参数和默认值完全相同。

```python
from pathlib import Path
import httpx

base = "http://localhost:9880"
with httpx.Client(base_url=base, timeout=120) as client:
    response = client.post("/tts/batched", json={
        "texts": ["第一段台词，准备开始。", "第二段台词，欢迎回来。"],
        "speaker_audio": "AnAn.ogg",
        "prompt_audio": "AnAn.ogg",
        "prompt_text": "ちが……ちがう。レイア、貴様は間違っている。",
        "return_subtitles": True,
    })
    response.raise_for_status()
    for filename in response.json()["filenames"]:
        audio = client.get(f"/audio/{filename}")
        audio.raise_for_status()
        Path(filename).write_bytes(audio.content)
```

💡 只生成一个文件时，使用 `/tts/single`，并把 `texts` 数组换成 `text` 字符串。单条响应的下载字段是 `filename`。

### 常用参数与默认值

| 参数 | `/tts/single` | `/tts/batched`、`/tts/stream` | 作用 |
|---|---:|---:|---|
| `top_k` / `top_p` | 5 / 0.9 | 15 / 1.0 | GPT 采样范围 |
| `temperature` / `repetition_penalty` | 1.0 / 1.35 | 1.0 / 1.35 | 采样温度与重复惩罚 |
| `noise_scale` / `speed` | 0.5 / 1.0 | 0.5 / 1.0 | 解码噪声强度与语速 |
| `is_cut_text` / `cut_minlen` | — | true / 10 | 是否切分文本、切分的最小长度 |
| `cut_mute` | — | 0.3 | 切句停顿基准秒数，实际时长还受标点和语速影响 |

`return_subtitles` 是批量文件接口的选项，默认 `false`。设为 `true` 时，响应增加 `subtitles` 字段，收集带字幕的结果。

## ⚡ 流式合成：客户端怎么接？

**`POST /tts/stream`** 接收与单条接口相同的文本和参考音频字段，返回 `text/event-stream`。默认 `stream_mode="token"`、`stream_chunk=25`、`overlap_len=5`、`boost_first_chunk=true`。按句生成可设置 `stream_mode="sentence"`。

| SSE 事件 | data 中的字段 | 客户端处理 |
|---|---|---|
| `audio` | `audio`、`sample_rate`、`duration`、`subtitles`、`text` | 将 `audio` 做 Base64 解码，得到该片段的原始采样字节；按 `sample_rate` 播放 |
| `done` | `total_duration` | 本次流正常结束，单位为秒 |
| `error` | `error` | 读取推理期间的错误信息 |

```python
import base64
import json
import httpx

with httpx.stream("POST", "http://localhost:9880/tts/stream", json={
    "text": "边生成边接收，第一段音频到了就可以开始处理。",
    "speaker_audio": "AnAn.ogg",
    "prompt_audio": "AnAn.ogg",
    "prompt_text": "ちが……ちがう。レイア、貴様は間違っている。",
}, timeout=120) as response:
    response.raise_for_status()
    event = None
    for line in response.iter_lines():
        if line.startswith("event: "):
            event = line[7:]
        elif line.startswith("data: "):
            data = json.loads(line[6:])
            if event == "audio":
                samples = base64.b64decode(data["audio"])
                print(f"收到 {len(samples)} 字节，采样率 {data['sample_rate']} Hz")
            elif event == "done":
                print(f"合成完成，共 {data['total_duration']:.2f} 秒")
            elif event == "error":
                raise RuntimeError(data["error"])
```

## 🔌 已有 API v2 客户端怎么接？

使用 `/tts`。GET 适合单段文本与简单参数，文本列表和辅助参考音频列表用 POST JSON 更方便。

| 需要的结果 | 关键字段 | 返回形式 |
|---|---|---|
| 完整音频 | `text` 为字符串，`streaming_mode=false`（默认） | 一个音频响应 |
| 二进制音频流 | `streaming_mode=true` 或 `1`、`2`、`3` | 分块返回音频；模式 1 启用首块加速，2 和 3 走同一条流式路径 |
| 批量后合并音频 | `batch_infer=true`，`text` 可为列表 | 按顺序拼接成一个音频响应；此模式要求关闭流式 |

- `media_type` 支持 `wav`（默认）、`raw`、`ogg` 和 `aac`。`raw` 为 16 位 PCM。流式 OGG 和 AAC 由 PyAV 连续编码。
- `speed_factor` 控制语速，默认 `1.0`。`top_k`、`top_p`、`temperature`、`repetition_penalty` 默认分别为 `15`、`1.0`、`1.0`、`1.35`。
- 在流式和批量模式下，`text_split_method` 支持 `cut0` 至 `cut5`，默认 `cut5`，`fragment_interval` 默认为 `0.3` 秒。流式的 `min_chunk_length` 默认 `25`，`overlap_length` 默认 `5`。
- 💡 **兼容字段的范围**：当前实现接收 `text_lang`、`prompt_lang`、`seed`、`batch_size`、`batch_threshold`、`split_bucket`、`parallel_infer`、`sample_steps`、`super_sampling`，这些字段目前不会传入底层推理。

## 🔍 常见问题

**Q：多个 HTTP 请求同时到达，会在 GPU 上同时推理吗？**

A：服务可以并发接收请求。同一个 TTS 实例通过锁依次执行推理。手里已有一组文本时，把它们放进一次批量请求，底层才能在同一批内组织计算。

**Q：在 Python 程序里能直接用吗？**

A：可以。导入 `from gsv_tts import TTS`，创建实例后，单条调用 `await tts.infer_async(...)`，批量调用 `await tts.infer_batched_async(...)`，流式使用 `async for clip in tts.infer_stream_async(...):`。Python 方法使用 `spk_audio_path`、`prompt_audio_path` 等底层参数名。完整示例见[项目 README](../README.md)。

**Q：怎样测试自己的环境？**

A：`python API/test_async_performance.py` 用于比较同步、异步与批量推理，运行前核对脚本的模型目录和参考音频。图形化试听也可以使用项目的 [WebUI](../WebUI/web.py)。
