#!/usr/bin/env bash
set -euo pipefail

RESULTS_PATH="${1:-bench/results/phase0-llamacli.json}"
PROMPTS_DIR="${PROMPTS_DIR:-bench/prompts}"
TARGET="${TARGET:?TARGET env var required (path to target gguf)}"
LLAMA_CLI="${LLAMA_CLI:?LLAMA_CLI env var required (path to llama-cli binary)}"
MAX_TOKENS="${MAX_TOKENS:-256}"
SEED="${SEED:-42}"
TEMP="${TEMP:-0.7}"
TOP_P="${TOP_P:-0.8}"
TOP_K="${TOP_K:-20}"
MIN_P="${MIN_P:-0.0}"
CTX_SIZE="${CTX_SIZE:-16384}"

mkdir -p "$(dirname "$RESULTS_PATH")"

first=1
printf '[\n' > "$RESULTS_PATH"

for bucket in code prose reasoning; do
    dir="$PROMPTS_DIR/$bucket"
    [[ -d "$dir" ]] || continue
    for f in "$dir"/*.txt; do
        [[ -e "$f" ]] || continue
        name="$(basename "$f" .txt)"
        prompt="$(cat "$f")"
        out_log="$(mktemp)"
        err_log="$(mktemp)"
        t0_ns=$(python3 -c 'import time; print(time.monotonic_ns())')
        "$LLAMA_CLI" \
            -m "$TARGET" \
            -p "/no_think $prompt" \
            -n "$MAX_TOKENS" \
            -c "$CTX_SIZE" \
            --jinja \
            --no-warmup \
            -st \
            --simple-io \
            --no-display-prompt \
            -s "$SEED" \
            --temp "$TEMP" \
            --top-p "$TOP_P" \
            --top-k "$TOP_K" \
            --min-p "$MIN_P" \
            -ctk q8_0 \
            -ctv q8_0 \
            -fa on \
            > "$out_log" 2> "$err_log" || true
        t1_ns=$(python3 -c 'import time; print(time.monotonic_ns())')
        wall_s=$(python3 -c "print(($t1_ns - $t0_ns) / 1e9)")
        prompt_tps=$(grep -oE 'Prompt:[[:space:]]*[0-9.]+ t/s' "$out_log" | tail -1 | grep -oE '[0-9.]+' | head -1 || true)
        gen_tps=$(grep -oE 'Generation:[[:space:]]*[0-9.]+ t/s' "$out_log" | tail -1 | grep -oE '[0-9.]+' | head -1 || true)
        prompt_tps="${prompt_tps:-0}"
        gen_tps="${gen_tps:-0}"
        prompt_token_count=$(printf "/no_think %s" "$prompt" | wc -w | tr -d ' ')
        ttft_ms=$(python3 -c "
p_tps = float('$prompt_tps')
n_tok = int('$prompt_token_count')
print(0.0 if p_tps <= 0 else 1000.0 * n_tok / p_tps)
")
        tokens=$(python3 -c "
g = float('$gen_tps')
w = float('$wall_s')
ttft = float('$ttft_ms') / 1000.0
gen_time = max(0.0, w - ttft)
print(int(round(g * gen_time)))
")
        echo "[$bucket/$name] gen=${gen_tps} t/s prompt=${prompt_tps} t/s wall=${wall_s}s tokens~${tokens}"
        rm -f "$out_log" "$err_log"
        if [[ $first -eq 1 ]]; then first=0; else printf ',\n' >> "$RESULTS_PATH"; fi
        python3 -c "
import json
print(json.dumps({
  'bucket': '$bucket',
  'name': '$name',
  'tokens': $tokens,
  'wall_s': float('$wall_s'),
  'tok_per_s': float('$gen_tps'),
  'ttft_ms': float('$ttft_ms'),
  'prompt_tok_per_s': float('$prompt_tps'),
  'spec_enabled': False,
  'draft_n': 0,
  'kernels_enabled': False
}, indent=2))" >> "$RESULTS_PATH"
    done
done

printf '\n]\n' >> "$RESULTS_PATH"
echo "Wrote $RESULTS_PATH."
