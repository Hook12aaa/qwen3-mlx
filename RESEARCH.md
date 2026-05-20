# Research Log

How a C++ inference engine for Qwen3-4B went from 76 tok/s (stock llama-cli) to 125.77 tok/s (1.62×) on an M3 Max, and what I learned about optimising inference by getting it wrong five times first.

## The starting point

I had been running Qwen3-4B through Ollama for months. Ollama wraps llama.cpp in Go, adds a REST layer, and takes a cut for the privilege. Stock `llama-cli` on the same model gave me 76 tok/s. Python `mlx-lm` gave 131. I wanted to know how close I could get to mlx-lm's number using C++ and MLX without any of the Python overhead.

The first attempt was a llama.cpp-based harness with a self-bootstrapping optimizer. The idea came from [Meta-Harness](https://arxiv.org/abs/2603.28052): let the model propose mutations to its own inference config, evaluate them, keep the winners. It did not work. A 4B model cannot reason about its own inference harness. It produces random mutations, not insights. The optimizer was scrapped. What survived was the observation that llama.cpp on Metal was leaving 20+ tok/s on the table compared to MLX's quantized matmul kernels.

I rebuilt from scratch on MLX C++.

## The number

M3 Max, Qwen3-4B Q4_g64, 15-prompt corpus, 200 tokens each, greedy temp=0:

| Engine | tok/s | × llama-cli |
|---|---|---|
| llama-cli (Q4_K_M, stock) | 76 | 1.00× |
| **qwen3-mlx** | **125.77** | **1.62×** |
| Python mlx-lm CLI | 131.25 | 1.69× |

Mean 125.77, median 126.29, min 119.98, max 128.74. 49 tests pass. Greedy argmax matches the Python mlx-lm reference fixture token-for-token.

## What worked

One thing. Out of six attempts.

Qwen3-4B ties its input embeddings and its output projection (lm_head). The same weight tensor is used for both. I had been keeping that tensor in fp16 — 151,936 × 2,560 = 778 MB. Every decode step reads the full tensor for the lm_head matmul. On M3 Max at ~400 GB/s memory bandwidth, that is 1.95 ms per token just for the weight read.

The `mlx-community/Qwen3-4B-4bit` release quantizes the embedding table. Their version reads ~50 MB/token for the same matmul. I had not noticed this because my weight cache was generated locally with the embedding excluded from quantization.

The fix was two changes:
1. Lift the embedding exclusion in the weight loader so it flows through `mlx::core::quantize` like every other projection.
2. Replace `matmul(normed, transpose(embedding))` with `quantized_matmul(normed, embedding_w, scales, biases, transpose=true)`.

That moved the needle from 105 to 125.77. The entire 20 tok/s gap was bandwidth at the lm_head.

## What did not work

Five hypotheses, each verified wrong. I am recording them because three of them came from source-level forensic investigations that looked convincing and were not.

### 1. KV cache update pattern

A source-diff forensic compared our C++ KV cache update path against Python's `cache.py`. The report said our code does 4 Metal dispatches and 2 array rebinds per layer per step (144 extra command-buffer entries per token across 36 layers), while Python does a single in-place width-1 write. It said the buffer pointer was being rebound every step, defeating donation.

I built it. Rewrote the cache update path to match Python exactly. Added a pointer-stability test that prints `cache.k(0).buffer().raw_ptr()` across 10 decode steps. The pointer was already stable. The original code was already taking the donation fast path. MLX's `SliceUpdate::eval_gpu` picks `CopyType::Vector` when the buffer is contiguous, which ours was.

Result: 103.00 → 102.78 tok/s. Neutral. The forensic report was wrong because it inferred dispatch cost from source code without checking whether the runtime path was actually taken.

### 2. Async pipelining and dedicated GPU stream

Python's `mlx_lm.generate` uses `mx.new_stream(default_device())` + `mx.async_eval()` to overlap CPU graph build with GPU execution. A verification agent showed that switching from sync to async in Python gives a 19% lift (106 → 125 tok/s on the same model weights).

I added a dedicated GPU stream via `mx::new_stream(gpu)` and wrapped `Engine::generate` in `StreamContext`. The async_eval pattern was already in the code from an earlier phase.

Result: 105.4 → 105.12 tok/s. Neutral. The Python lift comes from hiding Python's per-op CPU overhead (graph node construction, interpreter overhead). C++ does not have that overhead. There is nothing to hide.

### 3. bf16 activations

A Metal capture showed that Python runs all activations in bf16 while our C++ uses fp16. The kernel names differ (`rmsbfloat16` vs `rmsfloat16`, `argmax_bfloat16` vs `argmax_float32`). The fp16 RMSNorm decomposes into a separate `col_reduce` dispatch that the bf16 variant fuses.

First attempt: cast inside the forward path per call. Result: 105 → 30 tok/s. The tied embedding table was being transposed and cast to bf16 every token — 778 MB of allocation per step.

Second attempt (by a parallel agent): cast once at load time in the weight loader. Result: 105.28 tok/s. Neutral. The 4 extra kernel dispatches per token (col_reduce, two astype copies, argmax_float32) cost too little time relative to the dominant quantized matmul to show up in wall-clock.

### 4. Dropping compile wrappers

The same Metal capture showed that our compiled SwiGLU lambda has 7 ops (Sigmoid + 4 Broadcasts + 2 Multiply) while Python's has 3 (Sigmoid + 2 Multiply). And we had a compiled `residual_add` kernel dispatched 36 times per step that Python does not compile at all. The capture data looked clear: unnecessary Broadcast nodes and a fragmented residual_add are adding dispatch overhead.

I dropped both compile wrappers. Replaced `compiled_swiglu_activation` with inline `multiply(multiply(gate, sigmoid(gate)), up)`. Replaced `compiled_residual_add` with `add(a, b)`.

Result: 105.4 → 96.83 tok/s. Regression. The compile wrappers were consolidating ops into single fused Metal kernels. The "extra" Broadcast nodes visible in the captured kernel source were inlined inside the shader and free at runtime. Removing the wrappers exploded the dispatch count. Source-reading of Metal compile graphs cannot predict runtime cost.

### 5. Per-layer compile

The plan was to wrap each transformer layer in `mx::compile` with the KV cache threaded as state in/out via a custom `compile_stateful` MLX patch. A companion `dynamic_slice_size` patch was meant to let the compiled function handle variable cache lengths without baking the slice size at trace time.

First attempt: blocked. The mask workaround for variable-length SDPA caused an 80× compute blow-up at ctx=16384.

Second attempt (after building the patches): blocked. `dynamic_slice_size` calls `eval()` inside `output_shapes()` to materialise the slice length as a concrete int. That works in eager mode but MLX's `InTracing` guard rejects it inside `compile`. The two patches cannot compose. Unblocking this requires a new MLX primitive (`DynamicSliceShapeless`) whose `output_shapes()` reads the size array without calling `eval()`. That is MLX-internals work, not an afternoon fix.

## What I learned

Three rounds of source-level forensics produced wrong hypotheses every time. The first said the KV cache update path was the bottleneck. The second said the compile-graph dispatch overhead was the bottleneck. The third said the async+stream driver loop was the bottleneck.

Each investigation was internally consistent, technically detailed, and wrong. The forensics correctly identified *differences* between our C++ and Python's code. They incorrectly assumed those differences were *the cause* of the performance gap. The actual cause — a 16× bandwidth difference in the tied lm_head matmul — was invisible to source-level and kernel-level analysis because it lived in the weight file layout, not the code.

The fix came from putting two safetensors files next to each other in a terminal and noticing that one had `tok_embeddings.weight: (151936, 2560) float16` and the other had `model.embed_tokens.weight: uint32 + scales + biases`. That was it. No profiler, no Metal capture, no subagent dispatch. Two `python3 -c "from safetensors import safe_open; ..."` one-liners.

If I were doing this again I would start with the weight layout comparison, not the kernel trace. The kernel trace is a truth about *what* the GPU is doing. The weight layout is a truth about *how much data* the GPU has to read. On a bandwidth-bound workload, the second question answers the first.

## Three more things I tried after hitting 125

After landing the embedding quantization, I re-attempted the three previously-blocked approaches against the new 125 baseline. All three failed.

**Per-layer compile (v2):** still structurally blocked by the `dynamic_slice_size` / `compile_stateful` incompatibility.

**Custom dynamic-SDPA Metal kernel (v2):** 125 → 74.88 tok/s. A 40% regression. Stock `mlx::core::fast::scaled_dot_product_attention` has seq_len-specialized fast paths that the hand-rolled kernel cannot match.

**REST speculative decoding (v2):** best draft_n gave 82.18 tok/s. A 35% regression. Counter-intuitive result: the higher the single-token baseline, the harder spec decoding wins. At 125 tok/s the verify-batch cost is too high relative to the accept rate a suffix-array corpus produces (1-10% on prose/reasoning). EAGLE-3 (a learned drafter with semantic matching) might fare better. A suffix array with syntactic matching does not.

125.77 tok/s appears to be the ceiling for this code shape on this hardware.
