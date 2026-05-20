# Python 120 tok/s claim — verification

**Branch:** `stack/metal-capture`
**Date:** 2026-05-17
**Hardware:** Apple M3 Max, macOS 25.3, MLX 0.31.1 (Python), mlx-lm latest
**Prompt:** "Explain in detail the architecture of a transformer language model, including attention and feedforward layers." (19 tokens, temp=0, 200-token steady-state)

## 0. Verdict

**(b) 120 tok/s REPRODUCES.** It is not phantom. The original spec target is real and achievable on stock Python mlx-lm with the **default `mlx_lm.generate` CLI** on standard Qwen3-4B q4 g64 weights. The CAPTURE_FINDINGS.md baseline of 105 tok/s was undercounting Python — not because of the model or quantization, but because **our `bench_python_steady.py` harness was synchronous** (eval after every step) while `mlx_lm.generate` uses **`mx.async_eval` on a dedicated `mx.new_stream`** to overlap step N+1 graph construction with step N GPU execution.

**The model/weights are irrelevant to the gap.** The gap is entirely in the decode loop driver pattern.

## 1. Full results table

| # | Configuration | Harness | tok/s |
|---|---|---|---|
| 1 | `mlx-community/Qwen3-4B-4bit` (q4 g64, embed quantized, lm_head tied) | `mlx_lm.generate` CLI (async+stream) | **131.25** |
| 2 | local `qwen3-4b-st` + `nn.quantize(g=64,b=4)` in-memory | `mlx_lm.generate` CLI (async+stream) | not measured directly; see #5 |
| 3 | `mlx-community/Qwen3-4B-8bit` (q8 g64) | `mlx_lm.generate` CLI (async+stream) | 76.43 |
| 4 | local `qwen3-4b-st` un-quantized bf16 | `mlx_lm.generate` CLI (async+stream) | 42.89 |
| 5 | local `qwen3-4b-st` + `nn.quantize(g=64,b=4)` in-memory | our `bench_python_steady.py` (sync) | 106.30 |
| 6 | `mlx-community/Qwen3-4B-4bit` | our `bench_python_steady.py` (sync) | 106.68 |
| 7 | local `qwen3-4b-st` + `nn.quantize(g=64,b=4)` in-memory | replication of mlx_lm.generate inner loop (async_eval + new_stream) | **125.82** |
| 8 | `mlx-community/Qwen3-4B-4bit` | replication of mlx_lm.generate inner loop (async_eval + new_stream) | **128.55** |

Rows #5 and #6 confirm CAPTURE_FINDINGS's 105 tok/s on a sync harness, on **both** the local-bf16-quantized-in-memory weights *and* the pre-quantized mlx-community release. The model file makes essentially no difference (106.3 vs 106.7).

Rows #7 and #8 prove the async-eval harness pattern alone — same weights, same kernels — recovers **+22 to +28 tok/s** (≈22% throughput), pushing both configs to 126–129 tok/s. The CLI itself goes a hair further (131.25) because the prompt is fed through its proper prefill path rather than via our quick-and-dirty single-shot forward in the bench script.

## 2. What the async harness actually does

From `mlx_lm/generate.py:303–460`:

```python
generation_stream = mx.new_stream(mx.default_device())   # dedicated stream

with mx.stream(generation_stream):
    y, logprobs = _step(prompt)                          # first token
mx.async_eval(y, logprobs)                               # kick GPU, don't wait

while n < max_tokens:
    next_y, next_logprobs = _step(y)                     # build step N+1 graph
    mx.async_eval(next_y, next_logprobs)                 # queue it
    if n == 0: mx.eval(y)                                # only block on the
                                                         # *previous* result
    ...
```

The graph for token N+1 is constructed and queued on the dedicated stream **while token N is still executing on the GPU**. Our `bench_python_steady.py` calls `mx.eval(next_tok)` at the bottom of every loop iteration, fully serializing CPU graph-build and GPU execution.

The CAPTURE_FINDINGS forensic capture (5 decode steps wrapped in `mx.metal.start_capture/stop_capture`) **also enforces strict serialization** — that's why the capture-derived 105.2 tok/s figure matched our sync bench: the capture itself made the Python path look sync.

## 3. Config diffs (mlx-community vs local + in-memory quantize)

| Aspect | local-bf16 + `nn.quantize(g=64,b=4)` | mlx-community/Qwen3-4B-4bit |
|---|---|---|
| weight bits / group_size | 4 / 64 | 4 / 64 |
| `tie_word_embeddings` | True | True |
| embed_tokens quantized | Yes (`nn.quantize` quantizes Embedding) | Yes (`U32` weight + bf16 scales/biases) |
| lm_head quantized | No (tied → no separate lm_head module) | No (tied → no separate lm_head module) |
| activations | bf16 | bf16 |
| File size on disk | 7.5 GB (bf16 master) | 2.1 GB (q4 packed) |
| Same quantization layout? | Yes — both go through `mlx.nn.QuantizedLinear` / `QuantizedEmbedding` with identical params |

There is **no meaningful structural difference** between the two. Our existing local pipeline is bit-equivalent. This is consistent with rows #5 and #6 being indistinguishable (106.3 vs 106.7 tok/s).

## 4. Where does the original "120 tok/s" claim live in our repo?

Originating documents (grep `"120"` under `docs/superpowers/`):

- `docs/superpowers/specs/2026-05-15-mlx-cpp-qwen3-design.md:24` — "Phase 1 success bar: ≥120 tok/s on the bench corpus (1.5× stock llama-cli's 77.6 tok/s at Q4_K_M)."
- `docs/superpowers/specs/2026-05-15-mlx-cpp-qwen3-design.md:187,206,226,244` — repeated as the phase-5 gate.
- `docs/superpowers/specs/2026-05-16-triple-stack-attack.md:9` — "The Python mlx-lm reference is 120 tok/s = 1.55× [stock llama-cli]."
- `docs/superpowers/specs/2026-05-16-triple-stack-attack.md:100` — "Hard bar: ≥1.55× stock llama-cli (≥120 tok/s) on the bench corpus mean."

The number ties directly to **`mlx_lm.generate` CLI** output on stock Qwen3-4B 4-bit weights, which today measures **131.25 tok/s** on this hardware. So the 120 number is conservative; the real Python reference is higher.

## 5. Implications for the C++ engine

CAPTURE_FINDINGS concluded "no gap exists" because it compared our C++ (sync by construction — one `mx.eval` per step) against Python's *sync* steady-state harness (also one `mx.eval` per step). When Python runs in its native async configuration, it is **~24% faster** than what both harnesses measured. The structural advantage Python has — and which we previously misattributed to compile-graph differences and bf16 vs fp16 dtype — is mostly **CPU/GPU pipelining via `mx.async_eval`**.

The C++ MLX API does expose `async_eval` (`mx::async_eval` in `mlx/array.h`). Our C++ decode loop in `qwen3-bench` / `qwen3.cpp` calls `mx::eval(...)` every step. The single highest-leverage change available right now is to mirror the async-eval pattern:

```cpp
mx::async_eval({y});                  // queue token N
while (...) {
    auto next_y = step(y);            // build N+1 graph
    mx::async_eval({next_y});         // queue N+1
    if (n == 0) mx::eval({y});        // first time only
    y = next_y;
}
mx::eval({y});                        // drain at end
```

Expected impact: based on the +22–28 tok/s gain on Python, we should see the C++ engine move from 105 → ~125–130 tok/s with no kernel changes whatsoever. This makes the Candidate 1 (bf16 activations) and Candidate 2 (SwiGLU/residual compile cleanups) work in CAPTURE_FINDINGS §4 **second-priority** rather than primary.

## 6. Recommendation

1. **Re-anchor the project target.** The current Python reference on M3 Max for Qwen3-4B q4 g64 is **131 tok/s**, not 120. The "≥120 tok/s = 1.55× llama-cli" gate in the design spec was right in spirit but undercounted by ~10%. Update `docs/superpowers/specs/2026-05-15-mlx-cpp-qwen3-design.md` and `2026-05-16-triple-stack-attack.md` to reference 131 tok/s as Python parity.
2. **Implement `mx::async_eval` in the C++ decode loop** before any further kernel-level optimization. This is a single-file change in the bench/decode driver and should close most of the apparent gap by itself.
3. **Re-run the bench corpus** with the async-eval driver before deciding whether Candidates 1/2 from CAPTURE_FINDINGS are still worth pursuing — they may turn out to be the right next step, or may be in the noise.

## 7. Scripts added

- `scripts/bench_python_variants.py` — head-to-head sync bench across local+inmem-q4 and mlx-community releases.
- `scripts/bench_python_harness_diff.py` — same weights, sync vs async+stream harness comparison.
