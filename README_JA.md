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

## プロジェクトについて (About)

本プロジェクトは、極限までのパフォーマンス追求を初衷として誕生しました。原版 GPT-SoVITS の使用中、RTX 3050 (Laptop) の計算能力のボトルネックにより、推論遅延がリアルタイム交互のニーズを満たすことが難しい場合がありました。

この制限を打破するため、**GSV-TTS-Lite** が生まれました。これは **GPT-SoVITS (V2/V2Pro/V2ProPlus)** に基づいて開発された推論バックエンドです。いくつかの深層最適化技術により、本プロジェクトは低 VRAM 環境においてミリ秒級のリアルタイム応答を実現しました。

パフォーマンスの飛躍に加え、**GSV-TTS-Lite** は**音色とスタイルの分離**を実現し、話者の音色と感情を独立して制御可能にしました。さらに、**文字単位のタイムスタンプ同期**や**音色変換**などの特有機能を追加しました。

開発者の統合を容易にするため、**GSV-TTS-Lite** はコードアーキテクチャを大幅に簡素化し、`gsv-tts-lite` ライブラリとして PyPI に公開されました。`pip` によるワンクリックインストールをサポートしています。

現在サポートされている言語は**中国語、日本語、英語**で、対応モデルシリーズは **V2**、**V2Pro**、**V2ProPlus**、**V5 Dev**、**V5 Turbo** です。
## パフォーマンス比較 (Performance)

> [!NOTE]
> **テスト環境**：NVIDIA GeForce RTX 3050 (Laptop)

| 推論バックエンド (Backend)| 設定 (Settings) | 初包遅延 (TTFT) | リアルタイム率 (RTF) | VRAM (VRAM) | 向上幅 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Original** | `streaming_mode=3` | 436 ms | 0.381 | 1.6 GB | - |
| **Lite Version** | `Flash_Attn=Off` | 150 ms | 0.125 | **0.8 GB** | ⚡ **2.9x** 速度 |
| **Lite Version** | `Flash_Attn=On` | **133 ms** | **0.108** | **0.8 GB** | 🔥 **3.3x** 速度 |

ご覧の通り、**GSV-TTS-Lite** は **3x ~ 4x** の速度向上を実現し、VRAM 占有量も**半分**になりました！🚀

| GPU Model | Throughput (tok/s) | FlashAttention2 |
| :--- | :---: | :---: |
| **RTX-PRO-6000** | 1122.72 | Enable |
| **H200** | 886.47 | Enable |
| **A100** | 660.73 | Enable |
| **T4** | 281.06 | Disabled |

**Core optimization technologies:** CUDA Graph, Nested KV Cache, and Continuous Batching.
<br>

## 開発者向けデプロイ (Deployment)

### 環境準備

- **CUDA Toolkit**
> [!IMPORTANT]
> 現在のバージョンは CUDA、MPS (Apple Silicon)、CPU の各環境で PyTorch による推論をサポートしています。
> CPU 環境で `use_bert=True` を指定した場合、CN-RoBERTa はオプションの INT8 ONNX Runtime モデルを利用できます（`pip install gsv-tts-lite[cpu-onnx]`）。追加インストールがない場合は PyTorch に自動フォールバックします。それ以外の推論経路と MPS は PyTorch backend を使用します。

### インストールとデプロイ

#### 1. 環境設定
Python>=3.10 を使用して仮想環境を作成することを推奨します。
```bash
# NVIDIA GPU (CUDA 12.8) の場合
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

# Apple Silicon (MPS) または Linux/Windows (CPU のみ) の場合
pip install torch torchvision torchaudio
```
#### 2. GSV-TTS-Lite のインストール
上記の基本環境が準備できれば、以下のコマンドを実行するだけで統合が完了します：
```bash 
pip install gsv-tts-lite==0.4.8
```

### WebUI 可視化インターフェース

1. **依存関係のインストール**：
  ```bash
  cd WebUI
  pip install -r requirements.txt
  ```
2. **プログラムの起動**：
  ```bash
  python web.py
  ```

### API サービスインターフェース

1. **依存関係のインストール**：
  ```bash
  cd API
  pip install -r requirements.txt
  ```
2. **コアドキュメント**：
   [API 詳細ガイドディレクトリへ ➔](https://github.com/chinokikiss/GSV-TTS-Lite/tree/main/API)

### Python SDK インターフェース呼び出し

> [!TIP]
> 初回実行時、プログラムは必要な事前学習済みモデルを自動的にダウンロードします。

#### 1. 基本推論
```python
from gsv_tts import TTS

tts = TTS()
# tts = TTS(use_bert=True) より優れた中国語合成効果を得たい場合、この設定を推奨します
# tts = TTS(use_flash_attn=True) Flash Attention をインストール済みの場合、この設定を推奨します

# GPT モデルの重みを指定されたパスからメモリにロードします。ここではデフォルトモデルをロードします。
tts.load_gpt_model()

# SoVITS モデルの重みを指定されたパスからメモリにロードします。ここではデフォルトモデルをロードします。
tts.load_sovits_model()

# リソースを事前ロードおよびキャッシュし、初回推論の遅延を大幅に削減できます
# tts.init_language_module("ja")
# tts.cache_spk_audio("examples\laffey.mp3")
# tts.cache_prompt_audio(
#     prompt_audio_paths="examples\AnAn.ogg",
#     prompt_audio_texts="ちが……ちがう。レイア、貴様は間違っている。",
# )

# infer は最もシンプルで原始的な推論方式であり、短文の推論にのみ適しています。通常、infer の代わりに infer_batched を使用することが推奨されます。
audio = tts.infer(
    spk_audio_path="examples\laffey.mp3", # 音色参照オーディオ
    prompt_audio_path="examples\AnAn.ogg", # スタイル参照オーディオ
    prompt_audio_text="ちが……ちがう。レイア、貴様は間違っている。", # スタイル参照オーディオに対応するテキスト
    text="へぇー、ここまでしてくれるんですね。", # 生成対象テキスト
    # gpt_model = None, # 推論に使用する GPT モデルのパス。デフォルトでは最初にロードされた GPT モデルで推論します
    # sovits_model = None, # 推論に使用する SoVITS モデルのパス。デフォルトでは最初にロードされた SoVITS モデルで推論します
)

audio.play()
tts.audio_queue.wait()
# tts.audio_queue.stop() 再生を停止
```
https://github.com/user-attachments/assets/72635b40-7287-4318-a5e9-aea93adfabf9

#### 2. ストリーミング推論 / 字幕同期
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

# infer、infer_stream、infer_batched、infer_vc は実際すべて文字単位のタイムスタンプの返却をサポートしていますが、ここでは infer_stream を例に挙げています
subtitlesqueue = SubtitlesQueue()

# infer_stream は Token レベルのストリーミング出力を実装し、初字遅延を大幅に低減し、极低遅延のリアルタイムフィードバック体験を実現します。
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

#### 3. バッチ推論
```python
from gsv_tts import TTS

# TTSクラスの引数 gpt_cache: GPTモデルのCUDAグラフ用静的キャッシュ設定。
    # 設定値はタプルのリスト [(batch_size, sequence_length), ...] です。
    # 必要に応じてbatchとsequence_lengthを細分化して定義することで、CUDAメモリ使用効率と推論パフォーマンスを最適化できます。
    # 注意:
    # 1. 設定した最大 batch_size は、バッチ処理における最大スループットを決定します。
    # 2. 指定したバッチ内の最大 sequence_length は、一度に生成可能な最大テキスト長を決定します。

tts = TTS()

# infer_batched は長テキストおよび多文合成シーン向けに最適化されています。このモードは処理効率において顕著な優位性を持つだけでなく、同一バッチ（Batch）内で異なる文に対して異なる参照オーディオを指定することも支持し、極めて高い合成の自由度と柔軟性を提供します。
audios = tts.infer_batched(
    spk_audio_paths="examples\laffey.mp3",
    prompt_audio_paths="examples\AnAn.ogg",
    prompt_audio_texts="ちが……ちがう。レイア、貴様は間違っている。",
    texts=["へぇー、ここまでしてくれるんですね。", "The old map crinkled in Leo's trembling hands."],
    bert_batch_size=20,
    sovits_batch_size=10,
)

for i, audio in enumerate(audios):
    audio.save(f"audio{i}.wav")
```
https://github.com/user-attachments/assets/c2edeb24-b2a8-4360-9d68-8866efbed30c

#### 4. 音色変換
```python
from gsv_tts import TTS

tts = TTS(always_load_cnhubert=True)

# infer_vc は Zero-shot 音色変換をサポートしていますが、利便性において一定の優位性があるものの、変換品質においては RVC、SVC などの専用変声モデルと比較するとまだ向上の余地があります。
audio = tts.infer_vc(
    spk_audio_path="examples\laffey.mp3",
    prompt_audio_path="examples\AnAn.ogg",
    prompt_audio_text="ちが……ちがう。レイア、貴様は間違っている。",
)

audio.play()
tts.audio_queue.wait()
```

#### 5. 声紋認識
```python
from gsv_tts import TTS

tts = TTS(always_load_sv=True)

# verify_speaker は 2 つのオーディオの話者特徴を比較し、同一人物かどうかを判断するために使用します。
similarity = tts.verify_speaker("examples\laffey.mp3", "examples\AnAn.ogg")
print("声紋類似度：", similarity)
```

<details>
<summary><strong>6. その他の関数インターフェース</strong></summary>

### 1. モデル管理

#### `init_language_module(languages)`
必要な言語処理モジュールを事前にロードします。

#### `load_gpt_model(model_paths)`
GPT モデルの重みを指定されたパスからメモリにロードします。

#### `load_sovits_model(model_paths)`
SoVITS モデルの重みを指定されたパスからメモリにロードします。

#### `unload_gpt_model(model_paths)` / `unload_sovits_model(model_paths)`
リソースを解放するためにメモリからモデルをアンロードします。

#### `get_gpt_list()` / `get_sovits_list()`
現在ロードされているモデルのリストを取得します。

#### `to_safetensors(checkpoint_path)`
PyTorch 形式のモデル重みファイル（.pth または .ckpt）を safetensors 形式に変換します。

### 2. オーディオキャッシュ管理

#### `cache_spk_audio(spk_audio_paths)`
音色参照オーディオデータを前処理し、キャッシュします。

#### `cache_prompt_audio(prompt_audio_paths, prompt_audio_texts, prompt_audio_languages)`
スタイル参照オーディオデータを前処理し、キャッシュします。

#### `del_spk_audio(spk_audio_paths)` / `del_prompt_audio(prompt_audio_paths)`
キャッシュからオーディオデータを削除します。

#### `get_spk_audio_list()` / `get_prompt_audio_list()`
キャッシュ内のオーディオデータリストを取得します。

### 3. 非同期呼び出し

#### `infer_async(...)`
`infer` メソッドの非同期バージョン。

#### `infer_stream_async(...)`
`infer_stream` メソッドの非同期バージョン。

#### `infer_batched_async(...)`
`infer_batched` メソッドの非同期バージョン。

</details>

## V5 推論

V5 モデルでは専用の `infer_v5()` エントリーポイントを使用します。戻り値は無音部分をトリミングしていない 48 kHz の音声です。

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

サンプリングのデフォルト値は、V5 Dev が 32 steps / CFG 1.30、V5 Turbo が 4 steps / CFG 0 です。V5 推論には V5 Dev または V5 Turbo の SoVITS チェックポイントが必要です。

CUDA では、CUDA Graph と並列 CFG が有効で、batch size が 1、CFG が有効、かつ `sample_steps > 4` の場合に CG-Taylor が使用されます。DiT の中間活性を一次有限差分で予測し、相対 L2 誤差の閾値（デフォルト 0.015）によって予測結果の再利用を判定します。デフォルトポリシーでは最初の 3 steps と最後の step を必ず完全計算し、Body の連続スキップは最大 5 回です。初期化、Prefix、Body、Head はそれぞれ独立した CUDA Graph としてキャプチャされます。デフォルトの V5 Turbo 経路（4 steps、CFG=0）では Taylor によるスキップは発生しません。CPU 推論では参照 Solver 経路を使用します。

CG-Taylor は近似推論であり、完全計算と bit-for-bit で一致する保証はありません。`TTSOptimizationConfig(enable_cg_taylor=False)` で無効化できます。また、`cg_taylor_threshold=0` にすると各 step で Body を完全計算します。Taylor を無効化しても既存の INT8 最適化は無効になりません。

V5 推論、参照特徴キャッシュへのアクセス、`free_memory()` は、TTS インスタンスごとの再入可能ロックで直列化されます。推論のホットパスでは Python の完全な GC を実行しません。エンジンがアイドル状態になったとき、または GPU リソースを解放する前に `tts.free_memory()` を呼び出してください。V5 の参照セマンティック入力には、semantic token のアラインメントをチェックポイントと互換に保つため、9,600 サンプルの末尾無音（16 kHz で 0.6 秒）が保持されます。

モデルのロード・アンロードおよび同期 V2 推論のエントリーポイントも同じインスタンスロックを使用します。ストリーミング推論は Generator の消費中にロックを保持し、Generator の完了または close 時に解放します。モデルパスは正規化されるため、`Path` と文字列、Windows の大文字小文字や区切り文字の違いがあっても同じモデルレコードとして扱われます。明示的にモデルを再ロードした場合は、既存のインスタンスが置き換えられます。

CFM CUDA Graph キャッシュは、エントリ数と保持する GPU メモリ量の両方で制限されます。デフォルトは 16 エントリ、256 MiB で、`graph_cache_max_entries` と `graph_cache_max_bytes` から変更できます。CFG 値の変更では動的入力バッファを再利用し、並列 CFG、step 数、bucket、device、dtype が変わる場合は対応する graph を使用します。重みの再ロードやモデルの device 移動時には派生 Runtime キャッシュが無効化されます。`free_memory()` は graph、modulation、音響参照キャッシュを消去してから GPU キャッシュメモリを解放します。設定した予算が制限するのは保持されるキャッシュであり、graph のキャプチャ中には一時的なメモリ割り当てが発生する場合があります。

`to_safetensors()` で V5 チェックポイントをエクスポートすると、対応する `vocoder.pth` も出力され、エクスポート先ディレクトリをそのままモデルパスとして使用できます。V5 の音響参照経路は 32 kHz、vocoder は 48 kHz に固定されています。デフォルト以外の `speed` に対する補間と mask の長さは、チェックポイント互換性を保つため上流の式に従います。

INT8 レイヤーの移行と `half()` の実行後も FP32 の量子化 scale は保持されます。CPU 推論では dequantize した参照実装を使用し、CUDA に戻すと INT8 kernel 経路を再び使用できます。最適化済み DiT に元の checkpoint を再ロードすると fusion 前のレイヤーに戻り、次回の Runtime 初期化時に再び最適化されます。 `Sovits.synthesize_v5()` を直接呼び出す場合、raw reference は `spec/mel` 形式（prompt tokens と phones が必要）、encode 済み reference は `features/ge/mel` 形式（prompt 引数は読み込みません）です。キャッシュされた Tensor は読み取り専用として扱ってください。

## 明示的な最適化設定

推論最適化は、公開 dataclass `TTSOptimizationConfig` を使って TTS インスタンスごとに設定します。V5 の最適化スイッチは実行時環境変数から読み込みません。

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

# インスタンス生成後も設定を変更できます。
# ロード済み V5 モデルには、次回の Runtime prepare 時に反映されます。
tts.configure_optimizations(
    enable_cg_taylor=False,
    graph_cache_max_bytes=128 * 1024 * 1024,
)

# 非同期 API は引き続き利用できます。
# enable_async=True の場合、このインスタンス専用の ThreadPoolExecutor を使用します。
async def synthesize():
    audio = await tts.arun(...)
    await tts.aclose()
    return audio
```

その他の設定項目：`enable_flash_attn`、`enable_torch_compile`、`enable_cfm_static_cache`、`enable_modulation_cache`、`modulation_cache_max_bytes`、`enable_cuda_graph`、`enable_parallel_cfg`、`graph_bucket_multiple`、`use_int8`。

Flash Attention と `torch.compile` の選択は GPT モデルのロード時に反映されます。すでに GPT モデルをロードしている場合は、設定変更後にモデルをアンロードして再ロードしてください。`enable_cfm_static_cache` を無効にすると、依存する parallel CFG、CUDA Graph、Taylor 経路も無効になり、参照 Solver にフォールバックします。

`use_kitchen=False` がデフォルトであり、オプションモジュールの検出や import は行いません。`"auto"` は互換性のある `kitchen` / `comfy_kitchen` INT8 attention backend を検出し、利用できない場合は PyTorch 経路にフォールバックします。`True` は CUDA、FP16 推論、利用可能な kernel を要求し、条件を満たさない場合は明示的なエラーを発生させます。Kitchen はオプションの Runtime backend であり、プロジェクトの必須依存関係には含まれません。

`enable_async=True` の場合、TTS インスタンス専用の thread pool を作成します。`False` の場合も非同期メソッドは利用でき、asyncio の default executor を使用します。`await tts.aclose()` を呼び出すと、インスタンスが所有する executor を終了します。

## Runtime と依存関係

Runtime の内部モジュールは `gsv_tts/runtime/` にまとめられています。

- `cache.py`：スレッドセーフな Tensor LRU、V5 `RefFeatureCache`、モデルパスの正規化、推論の直列化を提供します。
- `async_runner.py`：`infer_async()`、`infer_stream_async()`、`infer_batched_async()`、`arun()`、`aclose()` を提供します。
- `kitchen.py`：オプションの `kitchen` / `comfy_kitchen` INT8 attention backend を必要時に検出します。デフォルト設定では検出も import も行いません。

最適化 Runtime のために、追加の cache、async I/O、JSON 用サードパーティパッケージをインストールする必要はありません。`flash-attn` と `kitchen` / `comfy_kitchen` はオプション backend であり、必須依存関係ではありません。必要な場合のみ個別にインストールしてください。PyTorch も CUDA、MPS、CPU の環境に応じて、上記の手順で個別にインストールしてください。

## Flash Attn
**より低い遅延**と**より高いスループット**を追求する場合、`Flash Attention` サポートを有効にすることを強く推奨します。
このライブラリはコンパイル環境に特定の要件があるため、システムに応じて手動でインストールしてください：

*   **🐧 Linux / ソースコードビルド**
    *   公式リポジトリ：[Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention)

*   **🪟 Windows ユーザー**
    *   事前コンパイル済み Wheel パッケージ：[lldacing/flash-attention-windows-wheel](https://huggingface.co/lldacing/flash-attention-windows-wheel/tree/main)

> [!TIP]
> インストール後、`TTSOptimizationConfig(enable_flash_attn=True)` で有効化できます。この設定は GPT モデルのロード時に反映されます。🚀

## 謝辞 (Credits)
以下のプロジェクトに特別な感謝を表します：
- [RVC-Boss/GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS)

## ⭐ Star History

[![Star History Chart](https://api.star-history.com/svg?repos=chinokikiss/GSV-TTS-Lite&type=Date)](https://star-history.com/#chinokikiss/GSV-TTS-Lite&Date)
