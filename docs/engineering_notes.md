# Engineering notes

## Layout of the model

```
Qwen3-ASR-1.7B-CoreAI-ANE/
  e17m.aimodel              audio encoder, function main: mel [1,128,800] + key mask km [1,1,1,104] -> emb [1,104,2048]
  cai_q4m/
    chunk0..3.aimodel       7 decoder layers each, one entry p64 (64 rows per call), KV history 512 rows
    head.aimodel            final norm + tied LM head in 4 row parts (entries v1, v64)
    build.json              CAP, NCHUNK, TS, HEAD_TS, HP, quantization
  embed.f16                 151,936 x 2048 fp16 embeddings, raw (memory-mapped, rows read on demand)
  config.json, generation_config.json, preprocessor_config.json, tokenizer files (from Qwen3-ASR-1.7B)
```

Qwen3-ASR-1.7B: a 24-layer bidirectional audio encoder (d = 1024, 1 s chunks → 13 tokens, 8 s attention windows) and a
28-layer Qwen3 decoder (d = 2048, 16 query / 8 KV heads, head dim 128, tied 151,936-token vocabulary).

## One request (`asr_ane.AneASR.transcribe`)

1. Log-mel with the model's `WhisperFeatureExtractor` on the CPU.
2. Encoder per 8 s window. A window that is complete and bit-identical to last request's is taken from the cache.
3. Prompt: `<|im_start|>system\n{context}<|im_end|>\n<|im_start|>user\n<|audio_start|>{audio pads}<|audio_end|><|im_end|>\n<|im_start|>assistant\nlanguage {language}<asr_text>`,
   audio rows replaced by the encoder output (the format mlx-audio uses).
4. Prefill in 64-row steps, starting after the rows that equal the previous request's (their KV is still in the history).
5. Greedy decode. While the output follows the draft (the previous text of this dictation), one call verifies the next
   token and up to 63 draft tokens; the first mismatch ends the draft.

## Seven problems on the way

1. **GELU on the ANE.** Convolutions were exact (0.04%); the native erf / tanh GELU had 4.4% error per op and 20% over the
   encoder. `x·σ(1.5957691·(x + 0.044715x³))` gives 2.1% (fp16 CPU level), 8/8 identical transcripts.
   Those are the first, Core ML encoder's numbers; the Core AI one (1×1 convolutions, LayerNorm divided by `max|x|`) is 1.5% off.
2. **Massive activations.** From decoder layer 2 the residual reaches ~10,752: x² in RMSNorm and INT8 matmuls overflow fp16
   to `inf`. RMSNorm divides by `max|x|` first (the epsilon is scaled to match); `down_proj` gets its input × 1/128 and
   its output × 128. Exact in fp32 and free on the ANE. Write the divisor as `amax + 1e-3`: with `amax.clamp_min(1e-3)` the
   offline compile (`xcrun coreai-build`, iPhone 17 Pro) exits 0 but contains no ANE program. Transcripts are identical.
3. **KV cache.** The ANE has no in-place update at a dynamic index. A Core ML `MLState` decoder rewriting the cache with
   one-hot masks ran 21.5 ms/token (63 at KV 2048). With the history as an input and only the new rows as outputs, the host
   copies T rows per layer per call into IOSurface buffers that stay bound; 13.5 ms/token, 16.4 at KV 2048.
4. **Program size.** A 14-layer chunk (~1.06 GB) fails with `no procedureInfo entry`, and programs near 1.1 GB risk a kernel
   panic. 4 chunks × 7 layers (~0.5 GB in INT8) and the head in 4 parts load cleanly.
5. **Entry points.** A multifunction Core AI model with entries v1, v8 and p64 does not share resident memory between them
   (518 MB vs 346 MB per chunk). One p64 entry serves prefill, decode (1 valid row) and verification (up to 64 rows), saves
   0.65 GB and cuts calls per request from 4.98 to 4.06.
6. **4-bit.** Round-to-nearest 4-bit LUTs collapsed (0.2% top-1 agreement on 48 held-out sentences). Per-8-row LUTs with
   GPTQ restore it; `k_proj` and `down_proj` stay at per-channel INT8 (see quantization.md). The exact LUT values are kept by
   palettizing in `UNIQUE` mode: the exported weight already holds at most 16 distinct values per group.
7. **`nilError` at load.** With less than ~15 GB free disk, after other ANE work, or with a different Python binary, the
   system evicts compiled programs but keeps the cache entry; loading then fails at once. Evict the entry (key =
   `main.hash`) and load again: `fix_cache.py`. The Swift runtime in roundtable-demo does the same automatically.

## Why the encoder is Core AI too

The first release had a Core ML encoder. On an iPhone 17 Pro Max (iOS 27.3) the two run at the same speed (19 ms per window) and
take the same memory (680 MB), but installing a new build of the app over the old one made Core ML compile the encoder again
(4.8 s, both times tried); the Core AI one loaded in 0.2 s. The first load after a fresh install is slower: 8.1 s against 4.9 s
(one run each). TestFlight and App Store updates were not tested.

## Language detection with hot words

With `language=""` the model first writes `language X<asr_text>`; `language None` means no speech. Hot words in the prompt push the
first release's decoder towards None: 30 of 78 clean recordings of spoken digits, against 0 without hot words and 0 in 8-bit. The
cause is `k_proj` at 4 bits; the current decoder keeps it at INT8 and gives 0 of 78. As a second guard the runtime does not allow
None as the second token when a context is given, which also removed all 30. Without a context the model can
still answer None.

## Swift

[roundtable-demo](https://github.com/luokelabs/roundtable-demo) has the same pipeline in Swift (`QwenASR.swift`,
`CoreAIRun.swift`, `Mel.swift`) for macOS and iOS: 21/21 token-identical to this Python runtime on the M6
(23.1 ms per step, 56.7 s first compile), 33.2 ms per step on the iPhone 17 Pro Max (31.4 s first compile, 0.36 s warm load).
