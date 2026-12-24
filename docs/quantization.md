# Quantization

Source: [mlx-community/Qwen3-ASR-1.7B-8bit](https://huggingface.co/mlx-community/Qwen3-ASR-1.7B-8bit) (MLX affine 8-bit,
group 64; the audio encoder is stored unquantized). Every script reads it and dequantizes to fp32 / fp16.
`scripts/build.sh` runs the chain below; the file names are the ones it writes under `work/`.

## Encoder: fp16, or mixed 4 / 6 / 8-bit

`export/encoder.py` → `e17m.aimodel` (Core AI, fp16, 635 MB). With `QUANT=<weights.npz>` it writes a 229 MB file with the
same interface: 40 matrices at 4 bits and 80 at 6 bits (one LUT per 8 rows), 29 at 8 bits (one per 16 rows). The values come
from a calibrated Core ML encoder, read back exactly by `quant/unpack_encoder.py`; nothing is quantized a second time.

It was measured with the current decoder (`k8mx`, below) only: use the two together. iPhone 17 Pro Max, iOS 27.3:

| | previous decoder + fp16 encoder | `k8mx` + mixed encoder |
|---|---:|---:|
| App memory after a few clips | 1,816 MB | **1,384 MB** |
| of which the encoder | 680 MB | **232 MB** |
| One encoder call | ~19 ms | 17.6 ms |
| 300 Chinese items, streamed | 95.46% (8-bit Core ML encoder) | 95.37% (difference −0.09, 95% interval −0.57 to +0.31) |
| 78 digit clips with a dictionary, None not banned | 34 None, 40 digits lost (8-bit Core ML encoder) | 0, 0 |
| Load after installing another build of the app over it | 0.2 s | 0.1 s |

The first load compiles for 15.4 s (fp16: 8.1 s). Against the previous decoder with an 8-bit Core ML encoder, Korean went from
93.83% to 94.95% and Japanese from 91.53% to 90.71% (75 clips each; the Japanese drop of 0.8 points is not settled).
An earlier uniform 8-bit LUT encoder in Core ML lost 1.1 points on Common Voice.

## Decoder: 4-bit LUT, `k_proj` and `down_proj` INT8 (`k8mx`)

1. **Calibration audio** (`quant/calib_tts.py`, `quant/calib_mix.py`): 128 Chinese + 48 English + 80 code-switched sentences,
   all synthetic. The Chinese ones are sentences from the alpaca-zh outputs, 10–45 characters, spoken
   by the eight macOS zh_CN voices (`say`), 16 kHz. 128 for calibration, 48 more (offset 128) held out. None of them come
   from the test sets.
2. **Hessians** (`quant/calib_h.py`): teacher-forced fp32 forward of the real ASR prompt (the encoder output of the
   calibration audio on the ANE, the reference text, `<|im_end|>`); H = XᵀX / n for the input of every linear layer
   (q, k, v share one, so do gate and up) and of the LM head.
3. **GPTQ** (`quant/quant4.py`, `FMT="LUT4 per-group-8 (anemll)"`): one 16-entry LUT per 8 consecutive output rows, GPTQ
   column by column with the Hessian, using ANEMLL Forge's rounders (`scripts/qwen3_lut_common.py`). Output: LUTs, 4-bit
   indices and per-channel scales for every matrix, plus SNR reports.
4. **Simulation** (`quant/q4sim.py`): the whole decoder in fp32 on the CPU with the quantized weights, teacher-forced on
   the held-out sentences: top-1 agreement with the unquantized model, agreement with the text, NLL. Much cheaper than an
   export plus a benchmark run; use it to screen variants, then confirm on real recordings (the mixed-calibration row below shows why).
5. **Export** (`export/decoder.py`, `QUANT=lut4 QG=8 KEEP8='L[0-9]+\.(dn|k)'`): the 4-bit matrices become fp16 weights with at
   most 16 values per 8-row group, palettized in `UNIQUE` mode (exact); the `k_proj` and `down_proj` matrices are left out of
   palettization and get per-channel INT8 afterwards. The LM head is 4-bit.

## What was tried

| Variant | Where it failed or won |
|---|---|
| 4-bit LUT without calibration (round to nearest) | 0.2% top-1 agreement on held-out sentences: unusable |
| 4-bit per-8-row LUT, GPTQ (all matrices) | 94.52% on 300 items; −3 points on code-switched ASCEND, p90 239 ms (more draft rejections) |
| **+ `down_proj` per-channel INT8** | **95.35%, p90 131 ms: the first release (`cai_q4m`)**; with a dictionary and automatic language it answers None and drops speech |
| + mixed zh / en / code-switch calibration (256 sentences) | better in simulation (74.8% → 97.3% agreement on synthetic code-switch), worse on real recordings (95.07%); also drops speech with a dictionary |
| `down_proj` + `k_proj` INT8, Chinese calibration (`k8dn8`) | no dropped speech in 78 dictionary clips; one Korean clip of 75 falls into an endless loop |
| **`down_proj` + `k_proj` INT8, mixed calibration (`k8mx`)** | **no None and no lost digit with a dictionary, no loop; 95.40% on the M6 and 95.37% on the iPhone with the mixed encoder: in use** |
| 8-bit LUT encoder | −1.1 points on CV |

`down_proj` is the matrix that receives Qwen3's massive activations (the product of gate and up); keeping only it at INT8
recovered both the code-switch accuracy and the tail latency for +53 MB per chunk.

## Sizes

| Part | Size |
|---|---:|
| `e17m.aimodel` (fp16 / mixed) | 635 / 229 MB |
| `cai_q4m/chunk0..3.aimodel` | 4 × 228 MB (first release 4 × 221) |
| `cai_q4m/head.aimodel` | 156 MB |
| `embed.f16` (memory-mapped) | 594 MB |
