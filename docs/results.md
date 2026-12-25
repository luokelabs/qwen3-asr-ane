# Results

All numbers from one Mac mini (M6, 32 GB, macOS 27.0.1, ~2.0 W idle) and one iPhone 17 Pro Max (A19 Pro, 12 GB,
iOS 27.2.1). Test sets and scorer: [luoke-bench](https://github.com/luokelabs/luoke-bench) voice part, scored with its
`score_text` (punctuation removed, lenient numerals), accuracy = 1 − total character errors / total characters
(AISHELL 2,196 + Common Voice 1,562 + ASCEND 782 characters). Full write-up: [LN-0008](https://github.com/luokelabs/luoke-research/blob/main/articles/2026/12/LN-0008-qwen3-asr-ane-mac-iphone.en.md).

## Mac: why Core AI, not Core ML

Five synthetic clips, decode times per token, whole-machine power.

| Decoder | Decode 1 tok | Verify 8 tok | Decode at KV 2048 | Per transcription | Power | Energy / call |
|---|---:|---:|---:|---:|---:|---:|
| GPU MLX, no draft | 13.3 ms | — | — | 492 ms | 22.6 W | 11.1 J |
| GPU MLX + previous draft | 13.3 | 16.9 | — | 218 | 30.4 | 6.6 |
| ANE Core ML (stateful, LUT8), no draft | 21.5 | — | 63.0 | 706 | 15.0 | 10.6 |
| ANE Core ML (LUT8) + draft | 21.5 | — | 63.0 | 405 | 14.8 | 6.0 |
| ANE Core AI (INT8), no draft | 13.5 | — | 16.4 | 445 | 18.0 | 8.0 |
| **ANE Core AI (INT8) + draft** | **13.5** | **14.3** | **16.4** | **168** | **18.4** | **3.1** |

The ANE cannot update a KV cache in place at a dynamic index, so a Core ML stateful decoder rewrites the whole cache with
masks; Core AI with the KV history owned by the host only reads it and returns the new rows.

## Mac: 300 real recordings, streaming

Streaming as a dictation app does it: 1 s more audio per request, a draft after each second, then the final on the
whole audio; every request passes the previous text as the draft. 300 items (AISHELL 150, Common Voice 100, ASCEND
Mandarin–English code-switch 50, mean 5.3 s) plus 20 long items (AISHELL clips of one speaker joined to 20–28 s).

| Quiet machine | GPU (MLX 8-bit + draft) | ANE (Core AI INT8 + draft + reuse) | |
|---|---:|---:|---|
| AISHELL 150, final p50 / p90 | 146 / 193 ms | **79 / 107 ms** | 1.85× faster |
| AISHELL drafts p50 / p90 | 162 / 220 ms | **90 / 133 ms** | 1.80× faster |
| Whole-machine power | 32.0 W | **20.6 W** | −36% |
| GPU rail / CPU rail | 6.3 / 1.2 W | **0.2 / 5.8 W** | GPU free |
| Energy per short dictation (total / net of idle) | 29.2 / 27.4 J | **10.8 / 9.7 J** | −63% |
| ~24 s dictations, final p50 / p90 | 295 / 479 ms | **173 / 484 ms** | |
| Energy per long dictation (total / net) | 210 / 198 J | **93 / 85 J** | −56% |
| Accuracy AISHELL / long | 98.86 / 98.94% | 98.77 / 98.86% | |

The CPU rail on the ANE side is mostly the Python driver; on the iPhone the Swift runtime uses 0.05 cores.
Power: SMC `PSTR` (whole machine), `PP1b` / `PP0b` (GPU / CPU) every 200 ms; energy per dictation = mean power × batch
time / items.

Accuracy over all 300 items, the same session for both backends: ANE INT8 95.46% vs GPU 95.57%, 279/300 identical text.
Feature items (hot words, context, short words, silence; 64 runs): 60/64 identical to the GPU; hot words 12/16 (GPU 13/16),
context 8/8, short words 7/7. The 6 silence / leakage items fail the same way on both: a property of the model.

Reuse (finished encoder windows, unchanged prompt rows) changes no output (150/150 AISHELL, 20/20 long) and takes long
dictations from 41 to 19 ms of encoder time and from 241 / 536 to 155 / 365 ms final p50 / p90.

## Memory and the released 4-bit build

| Decoder (300 items, fp16 encoder) | Chunk file | Total memory | AISHELL | CV | ASCEND | All 300 | Final p50 / p90 |
|---|---:|---:|---:|---:|---:|---:|---:|
| INT8, 3 entries, embeddings in RAM | 336 MB | 3.8 GB | 98.77 | 92.38 | 92.33 | 95.46 | — |
| INT8, one p64 entry, mmap embeddings | 336 MB | 2.7 GB | 98.77 | 92.45 | 92.20 | 95.46 | 68 / 144 ms |
| All 4-bit (per-8-row GPTQ) | 168 MB | 1.9 GB | 98.22 | 91.87 | 89.39 | 94.52 | 67 / 239 ms |
| **4-bit + `down_proj` INT8 (first release)** | **221 MB** | **2.1 GB** | **98.82** | **92.38** | **91.56** | **95.35** | **70 / 131 ms** |
| same, mixed zh/en calibration | 221 MB | 2.1 GB | 98.63 | 91.61 | 91.94 | 95.07 | 62 / 120 ms |

Total memory = process + wired ANE programs. The 151,936 × 2048 fp16 embedding table (0.59 GB) is memory-mapped and costs
almost nothing resident. In the second row the latency and AISHELL / ASCEND come from a run with an 8-bit LUT encoder; CV is
with the fp16 encoder again. Synthetic mixed-language calibration looked better in simulation but did not carry over to
real recordings, so the first release used Chinese calibration.

The current decoder (`k8mx`: mixed calibration, `k_proj` at INT8 too) with the 4 / 6 / 8-bit encoder, both in Core AI, measured
later on the same M6: 95.40% on the 300 items, no None and no lost digit on 78 digit clips with a dictionary, 1,304 MB of ANE
memory with the Core ML form of that encoder (the first release: 1,659 MB). Latency and energy above were not measured again
with it. iPhone numbers: [quantization.md](quantization.md).

## iPhone 17 Pro Max

Swift port (Core ML encoder, Core AI decoder, same files), 21 real recordings, no draft, cold, on battery, screen at 59%.
GPU baseline: an MLX Swift Qwen3 decoder at the same bit widths (4-bit group 64 + 8-bit `down_proj`).

| Median | ANE (Core AI) | GPU (MLX Swift) | GPU (Core AI on MPSGraph) |
|---|---:|---:|---:|
| Encoder, one 8 s window | **20 ms** | 30 ms | 57 ms |
| Prefill | **54 ms** | 134 ms | 435 ms |
| Time to first token | **75 ms** | 165 ms | 490 ms |
| Decode | 32 tok/s | **36 tok/s** | 3.7 tok/s |
| Per recording | **378 ms** | 530 ms | 3.2 s |
| Decode step under sustained load | 33 → 36 ms (3 min) | 27 → 35 ms (1.5 min) | 328 → 359 ms |
| App memory / CPU | 1.8 GB / **0.05 cores** | **1.6 GB** / 0.40 | 2.8 GB / 0.45 |
| Whole phone, sustained / idle | 6.7 / 0.8 W | 9.0 / 0.5 W | 5.8 / 0.6 W |
| Net energy per recording | **≈3.0 J** | ≈5.1 J | ≈26 J |
| Warm decoder load | **0.36 s** | 0.96 s | 15 s |
| Same tokens as the Mac | **21/21** | 9/21 | 19/21 |
| Screen locked, background audio keep-alive | **runs, 21/21 exact** | terminated after ~15 s | terminated (inferred) |

iOS does not let apps submit GPU work from the background, so the ANE is the only backend that can keep transcribing
with the screen locked. Power: Power Profiler battery drain converted at ~19 Wh, minus the idle baseline (±10–20% absolute,
the ordering is reliable).

## 13-inch iPad Air (M3)

iPadOS 27.3, Swift runtime, 300 recordings, single-pass without drafts.

| Metric | Result |
|---|---:|
| Transcription speed | 8.53× real time |
| Median time to first token | 92 ms |
| Median transcription latency | 579 ms |
| Decode speed | 26.66 tokens/s |
| Peak memory | 1.79 GiB |
| Recognition accuracy | 95.37% |

## Caveats

- One machine of each kind.
- Mac energy with the INT8 decoder and the Python runtime; not re-measured with the 4-bit build or Swift.
- iPhone numbers without the draft and reuse (estimated 100–150 ms per request with them, not measured on the phone).
- The 21-recording accuracy comparison on the iPhone (365 characters) checks correctness, not quality ranking.
