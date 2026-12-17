#!/bin/bash
# Benchmark the EdgeIn-Omni-2B Thinker text path on Apple Silicon.
# Usage: ./scripts/bench-edgein-thinker.sh [checkpoint] [binary] [--sequential-prefill]
#   checkpoint: directory with config.json/tokenizer.json/model-lm-0.safetensors
#   binary:     path to edgein-thinker release binary
# Prints machine info + timing for a fixed greedy generation. Copy the
# output into docs/edgein-benchmarks.md when testing a new machine.

set -eo pipefail
CKPT="${1:-models/edgein}"
BIN="${2:-target/release/edgein-thinker}"

EXTRA=()
if [[ "${3:-}" == "--sequential-prefill" ]]; then
  EXTRA+=(--sequential-prefill)
fi

echo "=== machine ==="
sysctl -n machdep.cpu.brand_string 2>/dev/null || echo "unknown CPU"
echo "cores: $(sysctl -n hw.ncpu)  memory: $(( $(sysctl -n hw.memsize) / 1073741824 )) GB"
sw_vers | tr '\n' ' '; echo
echo "binary: $BIN ($(stat -f '%Sm' "$BIN" 2>/dev/null || echo '?'))"
echo "checkpoint: $CKPT"

PROMPTS=(
  "What is the capital of France?"
  "用一句话解释什么是全双工语音对话。"
  "Write a short poem about a sunset over the ocean."
)
for p in "${PROMPTS[@]}"; do
  echo "=== prompt: $p ==="
  "$BIN" --checkpoint "$CKPT" --prompt "$p" --max-new 40 --no-stop --prime "${EXTRA[@]}" 2>&1 \
    | grep -E "prompt [0-9]+ chars|primed|prefill|first logits|timing|generated [0-9]+ tokens"
done
