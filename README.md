# Qwen3-ASR-1.7B on the Apple Neural Engine

Run all of **Qwen3-ASR-1.7B** (audio encoder and text decoder) on the **Apple Neural Engine (ANE)** of a Mac or an
iPhone: encoder and decoder both in Core AI, a host-owned KV cache, 4-bit decoder weights with `k_proj` and `down_proj` in INT8,
and the previous partial transcript verified as a draft. On a Mac mini (M6) streaming dictation is about 1.8× faster than
the GPU at matched accuracy, uses 56–63% less energy and about 2.1 GB of memory.

> Research release from Luoke Labs: an experiment in running speech recognition end to end on the ANE. Not yet used in
> our products; no support or update guarantees.

[中文说明](README_zh.md) · Model weights: [Hugging Face](https://huggingface.co/luokelabs/Qwen3-ASR-1.7B-CoreAI-ANE) ·
Write-up: [LN-0008](https://github.com/luokelabs/luoke-research/blob/main/articles/2026/12/LN-0008-qwen3-asr-ane-mac-iphone.en.md) ·
Swift runtime for Mac and iPhone: [roundtable-demo](https://github.com/luokelabs/roundtable-demo) · Notes: [docs/](docs/)

| Mac mini M6 32 GB, 300 real recordings, streaming | ANE (this repo) | GPU, MLX 8-bit |
|---|---|---|
| Character accuracy (AISHELL / Common Voice / ASCEND code-switch) | 95.35% (98.82 / 92.38 / 91.56) | 95.57% (98.86 / 92.64 / 92.20) |
| Final latency p50, AISHELL, quiet machine (with draft) | **79 ms**¹ | 146 ms |
| Whole-machine energy per short / ~24 s dictation | **10.8 J / 93 J**¹ | 29.2 J / 210 J |
| Memory (process + wired) | **≈2.1 GB** | 3.0–3.5 GB |
| GPU power while dictating | **≈0.2 W** | 6.3 W |

| iPhone 17 Pro Max (A19 Pro), 21 recordings, no draft | ANE | GPU, MLX Swift (same bit widths) |
|---|---|---|
| Time to first token | **75 ms** | ≈165 ms |
| Per recording | **378 ms** | ≈530 ms |
| Net energy per recording | **≈3.0 J** | ≈5.1 J |
| App CPU | **0.05 cores** | 0.40 cores |
| Screen locked (background audio) | **keeps running, 21/21 exact** | terminated by iOS after ~15 s |

The tables were measured with the first release (fp16 encoder, `k_proj` at 4 bits). The current build gives 95.40% on the same
300 recordings; its latency and energy on the Mac were not measured again ([docs/results.md](docs/results.md)).

¹ Measured with the INT8 decoder and the Python runtime; the 4-bit build (this release) gives 70 / 131 ms p50 / p90 over all
300 items. Details, methods and caveats: [docs/results.md](docs/results.md).

## What is in here

- `asr_ane.py`: the runtime. Log-mel on the CPU, the encoder in 8 s windows (cached once a window is complete), prompt
  assembly, the Core AI decoder over the [ANEMLL Forge](https://github.com/Anemll/anemll-forge) Swift bridge (IOSurface
  buffers bound once, host-owned KV history, prefix reuse between requests, draft verification up to 63 tokens per call).
- `transcribe.py`: transcribe files from the command line, or replay one as a streaming dictation (`--stream`).
- `export/encoder.py`, `export/decoder.py`: the model rewrites for the ANE and the Core AI export.
- `quant/`: synthetic calibration audio, GPTQ Hessians, 4-bit LUT quantization, a CPU simulator to compare variants.
- `eval/`: streaming dictation and feature tests on [luoke-bench](https://github.com/luokelabs/luoke-bench), the MLX GPU
  baseline with the same draft verification, summaries.
- `scripts/`: setup, download, the full rebuild (`build.sh`), a memory watchdog for heavy jobs.

For an app, use the Swift port in [roundtable-demo](https://github.com/luokelabs/roundtable-demo) (`Kit/Sources/RoundtableKit`):
the same model files on macOS and iOS, with Core AI called directly.

## Requirements

- Apple silicon Mac with macOS 27 (Core AI). The model needs about 2.1 GB of memory; measured on 32 GB. iPhone: A17 Pro or
  newer with iOS 27 (through the Swift runtime).
- Xcode 27 command line tools (`swiftc`), Python 3.13 (`brew install python@3.13`, or have
  [uv](https://docs.astral.sh/uv/) installed and `setup.sh` fetches it).
- ~2.1 GB for the model, a few GB for the Core AI compile cache. Keep 15+ GB of disk free: when the disk runs low, macOS
  evicts compiled programs and loading fails with `nilError` (run `fix_cache.py <model> <model>/cai_q4m`).

## Quick start

> The weights on Hugging Face are still the first release (Core ML encoder), which this code does not load. Until the new files are
> uploaded, build the model with `scripts/build.sh`.

```bash
git clone https://github.com/luokelabs/qwen3-asr-ane && cd qwen3-asr-ane
scripts/setup.sh                 # venv, ANEMLL Forge at the tested commit, Swift bridge
scripts/download.sh              # ANE model (~2.1 GB) into ./models
.venv/bin/python transcribe.py models/Qwen3-ASR-1.7B-CoreAI-ANE meeting.m4a
.venv/bin/python transcribe.py models/Qwen3-ASR-1.7B-CoreAI-ANE meeting.m4a --stream     # 1 s at a time, with drafts
```

The first load compiles the model for the ANE (about a minute, once per macOS build). Later loads take under a second.
Also checked on a MacBook Pro M3 Pro (36 GB, macOS 27.0.1): a 23.5 s Chinese recording transcribes correctly in 2.2 s in one
pass and in 214 ms for the final request when streamed (`--stream`, 181–316 ms per 1 s step); first run 37 s including the compile.
`--language auto` lets the model detect the language; `--context "names, terms"` biases it towards given words. With both, the
model may take speech for silence (`language None`), so the runtime does not allow that answer then.

From Python:

```python
from asr_ane import AneASR
asr = AneASR("models/Qwen3-ASR-1.7B-CoreAI-ANE")
r = asr.transcribe(pcm_16k_float32, context="", language="Chinese", draft=previous_text)
print(r["text"], r["ms"])
```

Benchmark like the tables above (`scripts/setup.sh --gpu --bench` and `scripts/download.sh --src` first):

```bash
.venv/bin/python eval/stream_eval.py ane logs/ane.jsonl
.venv/bin/python eval/stream_eval.py gpu logs/gpu.jsonl
.venv/bin/python eval/e2e_sum.py logs/ane.jsonl logs/gpu.jsonl
```

## How it works

- **Encoder on the ANE in Core AI.** One 8 s window per call (`mel [1,128,800]` → 104 tokens) with an additive key mask,
  so short windows give the same result as the original model. The ANE's GELU loses ~20% over 24 layers; the sigmoid form
  `x·σ(1.5957691·(x + 0.044715x³))` brings it down to the fp16 level. With 1×1
  convolutions and a max-scaled LayerNorm the whole encoder is 1.5% off fp32. Kept in fp16 (0.6 GB); a 4 / 6 / 8-bit version (0.23 GB)
  goes with this decoder, see [docs/quantization.md](docs/quantization.md). An app update does
  not trigger a new compile, as it did with the earlier Core ML encoder.
- **Decoder on the ANE in Core AI, host-owned KV.** 28 layers in 4 chunks of 7 (a ~1.1 GB program does not load), plus the
  LM head in 4 parts. Each call reads the KV history as inputs and returns only its new rows, which the host writes into
  the history. Decode takes 13.5 ms/token (GPU: 13.3), where a Core ML stateful decoder took 21.5 (63 at KV 2048).
- **One 64-row entry point.** Separate 1/8/64-row entries do not share resident memory; a single `p64` entry does prefill,
  decode and draft verification, saving 0.65 GB and allowing 63 draft tokens per call.
- **Qwen3's massive activations.** Residuals reach ~10⁴ from layer 2: RMSNorm divides by `max|x|` first, and `down_proj`
  inputs are scaled by 1/128 (outputs ×128) so INT8 matmuls do not overflow fp16. No speed cost.
- **4-bit with `k_proj` and `down_proj` in INT8.** One 16-entry LUT per 8 output rows, GPTQ on 256 synthetic sentences (Chinese,
  English, mixed; macOS voices, outside any test set). All-4-bit lost 3 points on code-switched speech; keeping `down_proj` (the matrix that
  receives the massive activations) at per-channel INT8 recovers it. With `k_proj` at 4 bits, a hot-word
  list plus automatic language could make the model answer "no speech". Decoder 4 × 228 MB.
- **Streaming reuse.** A dictation resends all audio every second. Finished 8 s windows reuse their encoder output, prompt
  rows equal to the previous request's skip prefill (their KV is still in the history), and the previous text is verified
  as a draft. Output is identical with and without reuse.

More in [docs/engineering_notes.md](docs/engineering_notes.md) and [docs/quantization.md](docs/quantization.md).

## Limitations

- Measured on one Mac mini M6 32 GB (macOS 27.0.1) and one iPhone 17 Pro Max (iOS 27.2.1). Other chips balance ANE and GPU differently.
- KV history of 512 rows: enough for ~25–30 s of audio per request with a short context. Longer audio needs a KV 2048 build
  (16.4 ms/token, not released) or splitting the audio.
- Mac energy was measured with the INT8 decoder and the Python runtime, not yet with the 4-bit build.
- Greedy decoding only (the draft verification is exact for greedy).
- Silence and noise can produce text, exactly as with the original model on the GPU; gate silence before calling the model.

## Reproducing the weights

`scripts/build.sh` runs the whole chain from [mlx-community/Qwen3-ASR-1.7B-8bit](https://huggingface.co/mlx-community/Qwen3-ASR-1.7B-8bit)
(`scripts/download.sh --src`): encoder export, calibration audio with the macOS voices, Hessians, GPTQ, decoder
export, release layout. Not timed end to end. See [docs/quantization.md](docs/quantization.md).

## License and credits

Code: Apache-2.0. Model weights: derived from [Qwen/Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) (Apache-2.0,
Copyright 2026 Alibaba Cloud), via [mlx-community/Qwen3-ASR-1.7B-8bit](https://huggingface.co/mlx-community/Qwen3-ASR-1.7B-8bit).
The Core AI Swift bridge and LUT / GPTQ helpers come from [ANEMLL Forge](https://github.com/Anemll/anemll-forge) (MIT), fetched
by `scripts/setup.sh`. The GPU baseline uses [mlx-audio](https://github.com/Blaizzy/mlx-audio) (MIT). See [NOTICE](NOTICE).
