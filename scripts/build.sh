#!/bin/bash
# Rebuild the model from mlx-community/Qwen3-ASR-1.7B-8bit: encoder export, calibration audio, GPTQ Hessians,
# 4-bit LUT weights, decoder export, release layout. Heavy steps run under scripts/memguard.sh.
#   scripts/build.sh [out dir]          (default models/Qwen3-ASR-1.7B-CoreAI-ANE-rebuild)
#   env ASR_SRC (source checkpoint), ASR_WORK (scratch, default ./work), QUANT (quantized encoder weights, see
#       docs/quantization.md; without it the encoder stays fp16, a pairing measured on Chinese only)
set -euo pipefail
cd "$(dirname "$0")/.."
P=.venv/bin/python; G=scripts/memguard.sh
SRC=${ASR_SRC:-models/Qwen3-ASR-1.7B-8bit}; W=${ASR_WORK:-work}; OUT=${1:-models/Qwen3-ASR-1.7B-CoreAI-ANE-rebuild}
mkdir -p "$W" "$OUT" logs

echo "== 1. audio encoder -> Core AI (fp16, or 4 / 6 / 8-bit with QUANT; sigmoid GELU, 8 s window with key mask)"
[ -d "$OUT/e17m.aimodel" ] || $G logs/encoder $P export/encoder.py "$SRC" "$OUT/e17m.aimodel"

echo "== 2. calibration audio (macOS voices): 128 zh + 48 en + 80 code-switched, and 48 zh + 48 en / code-switched held out"
[ -f "$W/calib/calib.jsonl" ] || $P quant/calib_tts.py "$W/calib" 128 0
[ -f "$W/calib_ho/calib.jsonl" ] || $P quant/calib_tts.py "$W/calib_ho" 48 128
[ -f "$W/calib_mix/calib.jsonl" ] || $P quant/calib_mix.py "$W/calib_mix" "$W/calib" 48 80 7
[ -f "$W/calib_mixho/calib.jsonl" ] || EXCL="$W/calib_mix/calib.jsonl" $P quant/calib_mix.py "$W/calib_mixho" - 16 32 8

echo "== 3. GPTQ Hessians (teacher-forced fp32 forward)"
[ -f "$W/calib_hm.pt" ] || $G logs/calib_h $P quant/calib_h.py "$SRC" "$OUT/e17m.aimodel" "$W/calib_mix" "$W/calib_hm.pt"
for h in calib_ho calib_mixho; do
  [ -f "$W/${h}_x0.pt" ] || X0ONLY=1 $P quant/calib_h.py "$SRC" "$OUT/e17m.aimodel" "$W/$h" "$W/$h.pt"
done

echo "== 4. 4-bit LUT weights: one 16-entry LUT per 8 output rows, GPTQ"
[ -f "$W/q4_g8mix.safetensors" ] || FMT="LUT4 per-group-8 (anemll)" $G logs/quant4 $P quant/quant4.py "$SRC" "$W/q4_g8mix" "$W/calib_hm.pt"
for h in calib_ho calib_mixho; do
  $P quant/q4sim.py "$SRC" "$W/${h}_x0.pt" "$W/$h" "g8mix_k8dn8=$W/q4_g8mix.safetensors:L\d+\.(dn|k)"
done | tee logs/q4sim.txt

echo "== 5. text decoder -> Core AI: 4 chunks x 7 layers + head, p64 entry, KV 512, k_proj and down_proj int8"
for c in 0 1 2 3 head; do
  ONLY=$c CAP=512 NCHUNK=4 TS=64 HEAD_TS=1,64 DS=128 QUANT=lut4 QG=8 QX="$W/q4_g8mix.safetensors" KEEP8='L[0-9]+\.(dn|k)' \
    $G logs/decoder_$c $P export/decoder.py "$SRC" "$OUT/cai_q4m"
done
mv "$OUT/cai_q4m/embed.f16" "$OUT/embed.f16"

echo "== 6. tokenizer and configs, first compile for the ANE"
for f in config.json generation_config.json preprocessor_config.json tokenizer_config.json vocab.json merges.txt chat_template.json; do
  [ -f "$SRC/$f" ] && cp "$SRC/$f" "$OUT/"
done
$P fix_cache.py "$OUT" "$OUT/cai_q4m"
echo "built $OUT"
