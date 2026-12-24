# Qwen3-ASR-1.7B 跑在 Apple 神经网络引擎上

把 **Qwen3-ASR-1.7B** 的音频编码器和文字解码器整个放到 Mac 或 iPhone 的 **ANE** 上运行：编码器和解码器都用 Core AI，
KV 缓存由主机管理；解码器权重 4 位，`k_proj` 和 `down_proj` 保留 INT8；上一版识别结果当草稿一次验证。
在 Mac mini（M6）上做流式听写，准确率和 GPU 持平，速度约快 1.8 倍，耗电少 56–63%，内存约 2.1 GB。

> 螺壳实验室的研究性发布：验证语音识别能否全程跑在 ANE 上，还没有用在螺壳产品里，不保证支持和更新。

完整文章和数据：[在 Mac 和 iPhone 的 ANE 上运行 Qwen3-ASR-1.7B](https://luoke.ai/zh/blog/qwen3-asr-ane-mac-iphone?utm_source=github&utm_medium=referral)

[English](README.md) · 模型权重：[Hugging Face](https://huggingface.co/luokelabs/Qwen3-ASR-1.7B-CoreAI-ANE) ·
文章：[LN-0008](https://github.com/luokelabs/luoke-research/blob/main/articles/2026/12/LN-0008-qwen3-asr-ane-mac-iphone.zh.md) ·
Mac 和 iPhone 的 Swift 实现：[roundtable-demo](https://github.com/luokelabs/roundtable-demo) · 工程笔记：[docs/](docs/)

| Mac mini M6 32 GB，300 条真人录音，流式 | ANE（本项目） | GPU，MLX 8 位 |
|---|---|---|
| 字准确率（AISHELL / Common Voice / ASCEND 中英混说） | 95.35%（98.82 / 92.38 / 91.56） | 95.57%（98.86 / 92.64 / 92.20） |
| 终稿延迟中位数，AISHELL，安静机器（带草稿） | **79 ms**¹ | 146 ms |
| 每次短 / 约 24 秒听写的整机耗电 | **10.8 J / 93 J**¹ | 29.2 J / 210 J |
| 内存（进程 + 常驻） | **约 2.1 GB** | 3.0–3.5 GB |
| 听写时 GPU 功耗 | **约 0.2 W** | 6.3 W |

| iPhone 17 Pro Max（A19 Pro），21 条录音，不带草稿 | ANE | GPU，MLX Swift（相同位宽） |
|---|---|---|
| 首个 token | **75 ms** | 约 165 ms |
| 每条录音 | **378 ms** | 约 530 ms |
| 每条录音净耗电 | **约 3.0 J** | 约 5.1 J |
| App 占用 CPU | **0.05 核** | 0.40 核 |
| 锁屏（后台音频保活） | **继续运行，21/21 一致** | 约 15 秒后被 iOS 结束 |

两张表是用第一版测的（fp16 编码器，`k_proj` 4 位）。现在这版在同样 300 条录音上是 95.40%，Mac 上的延迟和耗电没有重测
（[docs/results.md](docs/results.md)）。

¹ 用 INT8 解码器和 Python 运行时测的；本次发布的 4 位版本在全部 300 条上终稿中位数 / p90 为 70 / 131 ms。
细节、方法和注意事项见 [docs/results.md](docs/results.md)。

## 里面有什么

- `asr_ane.py`：运行时。CPU 算梅尔谱，编码器按 8 秒窗口跑（窗口满了就缓存），拼提示词，Core AI 解码器通过
  [ANEMLL Forge](https://github.com/Anemll/anemll-forge) 的 Swift 桥运行（IOSurface 缓冲只绑定一次、KV 历史在主机、
  请求之间复用相同前缀、一次最多验证 63 个草稿 token）。
- `transcribe.py`：命令行转写文件，`--stream` 按听写的方式逐秒重放。
- `export/encoder.py`、`export/decoder.py`：为 ANE 改写的模型和 Core AI 导出。
- `quant/`：合成校准语音、GPTQ 的 Hessian、4 位 LUT 量化、比较各种方案的 CPU 模拟。
- `eval/`：在 [luoke-bench](https://github.com/luokelabs/luoke-bench) 上做流式听写和功能测试，带同样草稿验证的 MLX GPU 对照，汇总。
- `scripts/`：安装、下载、完整重建（`build.sh`）、重任务的内存看门狗。

做 App 请用 [roundtable-demo](https://github.com/luokelabs/roundtable-demo) 里的 Swift 版（`Kit/Sources/RoundtableKit`）：
macOS 和 iOS 用同一份模型文件，直接调用 Core AI。

## 环境要求

- Apple 芯片的 Mac，macOS 27（Core AI）。模型约占 2.1 GB 内存，测试机是 32 GB。iPhone：A17 Pro 或更新、iOS 27（通过 Swift 版）。
- Xcode 27 命令行工具（`swiftc`），Python 3.13（`brew install python@3.13`，或装好
  [uv](https://docs.astral.sh/uv/) 让 `setup.sh` 自己取）。
- 模型约 2.1 GB，Core AI 编译缓存几 GB。请保持 15 GB 以上空闲磁盘：磁盘不够时 macOS 会清掉已编译的程序，
  加载报 `nilError`（运行 `fix_cache.py <模型目录> <模型目录>/cai_q4m`）。

## 快速开始

```bash
git clone https://github.com/luokelabs/qwen3-asr-ane && cd qwen3-asr-ane
scripts/setup.sh                 # 虚拟环境、固定版本的 ANEMLL Forge、Swift 桥
scripts/download.sh              # ANE 模型（约 1.9 GB）下到 ./models
.venv/bin/python transcribe.py models/Qwen3-ASR-1.7B-CoreAI-ANE meeting.m4a
.venv/bin/python transcribe.py models/Qwen3-ASR-1.7B-CoreAI-ANE meeting.m4a --stream     # 逐秒，带草稿
```

第一次加载要为 ANE 编译解码器（约一分钟，每个 macOS 版本一次），之后加载不到一秒。
在 MacBook Pro M3 Pro（36 GB，macOS 27.0.1）上也验证过：23.5 秒的中文录音一次转写 2.2 秒、结果正确；按流式重放（`--stream`）
终稿 214 ms，每秒一步 181–316 ms；第一次运行含编译共 37 秒。
`--language auto` 让模型自己判断语言；`--context "人名、术语"` 让它偏向这些词。

在 Python 里用：

```python
from asr_ane import AneASR
asr = AneASR("models/Qwen3-ASR-1.7B-CoreAI-ANE")
r = asr.transcribe(pcm_16k_float32, context="", language="Chinese", draft=previous_text)
print(r["text"], r["ms"])
```

按上面表格的方式测（先 `scripts/setup.sh --gpu --bench`、`scripts/download.sh --src`）：

```bash
.venv/bin/python eval/stream_eval.py ane logs/ane.jsonl
.venv/bin/python eval/stream_eval.py gpu logs/gpu.jsonl
.venv/bin/python eval/e2e_sum.py logs/ane.jsonl logs/gpu.jsonl
```

## 原理

- **编码器：Core AI 跑在 ANE 上。** 每次一个 8 秒窗口（`mel [1,128,800]` → 104 个 token），加一个键掩码，短窗口的结果和原模型一致。
  ANE 自带的 GELU 经过 24 层误差到 20%，换成 `x·σ(1.5957691·(x + 0.044715x³))` 后降到 fp16 的水平。
  全部用 1×1 卷积、LayerNorm 先除以最大值，整个编码器和 fp32 只差 1.5%。保持 fp16（0.6 GB）；另有 4 / 6 / 8 位混合版（0.23 GB），要和现在这版解码器一起用，见 [docs/quantization.md](docs/quantization.md)。覆盖安装 App 后不用重新编译，之前的 Core ML 版每次都要。
- **解码器：Core AI 跑在 ANE 上，KV 在主机。** 28 层分 4 块、每块 7 层（约 1.1 GB 的程序加载不了），输出头分 4 份。
  每次调用把 KV 历史当输入读、只输出新算的几行，由主机写回历史。解码 13.5 ms/token（GPU 13.3），
  Core ML 有状态解码器要 21.5（KV 2048 时 63）。
- **只留一个 64 行入口。** 1/8/64 行几个入口之间不共享常驻内存；一个 `p64` 入口同时做预填、解码和草稿验证，
  省 0.65 GB，一次最多验证 63 个草稿 token。
- **Qwen3 的超大激活值。** 从第 2 层起残差到 1 万左右：RMSNorm 先除以 `max|x|`，`down_proj` 输入乘 1/128、输出乘 128，
  INT8 矩阵乘就不会溢出 fp16。不影响速度。
- **4 位，`k_proj` 和 `down_proj` 保留 INT8。** 每 8 行输出共用一张 16 项的表，用 256 句合成语音（中文、英文、中英混说；macOS 自带语音，和任何测试集无关）做 GPTQ。
  全部 4 位时中英混说掉 3 个点；只把 `down_proj`（接收超大激活值的那个矩阵）留在按通道 INT8 就补回来了。
  `k_proj` 用 4 位时，带热词又自动识别语言，模型可能误判成没人说话。解码器每块 228 MB。
- **流式复用。** 听写每秒把全部音频重发一次。已经满的 8 秒窗口直接用缓存的编码结果，和上次相同的提示词行跳过预填
  （它们的 KV 还在历史里），上一版文字当草稿验证。复用前后输出完全一样。

更多见 [docs/engineering_notes.md](docs/engineering_notes.md) 和 [docs/quantization.md](docs/quantization.md)。

## 局限

- 只在一台 Mac mini M6 32 GB（macOS 27.0.1）和一台 iPhone 17 Pro Max（iOS 27.2.1）上测过；其他芯片 ANE 和 GPU 的比例不同。
- KV 历史 512 行：每次请求够约 25–30 秒音频加短上下文。更长的音频需要 KV 2048 的版本（16.4 ms/token，未发布）或切段。
- Mac 耗电是用 INT8 解码器和 Python 运行时测的，4 位版本还没重测。
- 只支持贪心解码（草稿验证对贪心是精确的）。
- 静音和噪声也可能出字，和原模型在 GPU 上一样；调用前请先做静音判断。

## 复现权重

`scripts/build.sh` 从 [mlx-community/Qwen3-ASR-1.7B-8bit](https://huggingface.co/mlx-community/Qwen3-ASR-1.7B-8bit)
（`scripts/download.sh --src`）跑完整条链：导出编码器、用 macOS 中文语音合成校准音频、算 Hessian、GPTQ、导出解码器、整理成发布格式。
全程没有完整计时。见 [docs/quantization.md](docs/quantization.md)。

## 许可和致谢

代码：Apache-2.0。模型权重：派生自 [Qwen/Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B)（Apache-2.0，
Copyright 2026 Alibaba Cloud），经由 [mlx-community/Qwen3-ASR-1.7B-8bit](https://huggingface.co/mlx-community/Qwen3-ASR-1.7B-8bit)。
Core AI 的 Swift 桥和 LUT / GPTQ 工具来自 [ANEMLL Forge](https://github.com/Anemll/anemll-forge)（MIT），由 `scripts/setup.sh` 下载。
GPU 对照用 [mlx-audio](https://github.com/Blaizzy/mlx-audio)（MIT）。见 [NOTICE](NOTICE)。
