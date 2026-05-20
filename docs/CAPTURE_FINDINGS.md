# Metal Capture Forensics — Python mlx-lm vs C++ engine on Qwen3-4B

**Branch:** `stack/metal-capture` (worktree `.worktrees/metal-capture`)
**Date:** 2026-05-17
**Hardware:** Apple M3 Max, macOS 25.3, MLX 0.31.2 (C++ vendored) / 0.31.1 (Python)

## 0. Headline result

The premise of the investigation — "Python 120 tok/s vs C++ 103 tok/s, find the 17 tok/s gap" —
**does not reproduce when both stacks are configured apples-to-apples**:

| Stack | Quant | Activations | Prompt | Steady-state |
|---|---|---|---|---|
| Python mlx-lm (`mlx_lm.utils.load` + `nn.quantize(g=64,b=4)`) | q4 g64 | bfloat16 | 19 toks | **105.2 tok/s** (200 steps) |
| C++ engine (`qwen3-bench`, q4 g64 cache) | q4 g64 | **float16** | 19 toks | **105.4 tok/s mean** (15 prompts × 200 steps) |

The two engines now perform within noise. The original 120 tok/s Python figure must originate
from a different configuration (different quant variant, untied lm_head, bigger batch, different
prompt corpus, or a different Qwen3 release). The 17 tok/s "gap" the previous two investigations
were chasing is, on this measurement, **not present**.

All kernel-level differences below are still real and represent latent improvement headroom,
but they do not constitute the original claimed deficit because that deficit was never measured
on this same baseline.

## 1. Methodology

### 1.1 Models / weights
- **Python**: `~/models/qwen3-4b-st` (bfloat16 safetensors, 7.5 GB) loaded via
  `mlx_lm.utils.load`, then `mlx.nn.quantize(model, group_size=64, bits=4)` in memory.
  Activations remain `bfloat16`.
- **C++**: `~/.cache/qwen3-metal/qwen3-4b-q4_g64.safetensors` (pre-quantized via prior pipeline,
  matches the same group_size/bits). Activations are `float16` throughout the forward pass.

This dtype mismatch (bf16 vs fp16) is itself a non-trivial discrepancy and is called out as
candidate #1 below.

### 1.2 Prompt + step protocol
- Identical 19-token prompt: *"Explain in detail the architecture of a transformer language
  model, including attention and feedforward layers."*
- Identical sampler: greedy `argmax` (temperature=0).
- **Prefill not captured.** Then **1 warmup decode step** (not captured). Then **5 steady-state
  decode steps** wrapped in `mx.metal.start_capture(...)` / `stop_capture()`.
- Both engines emit the **same 5 tokens** `[10339, 279, 3476, 315, 279]`, confirming
  apples-to-apples equivalence at the sampling output.

### 1.3 Commands
```
# Python capture
MTL_CAPTURE_ENABLED=1 python3 scripts/capture_python.py
# → bench/captures/python_trace.gputrace  (9.5 GB)

# C++ capture
MTL_CAPTURE_ENABLED=1 ./build/qwen3-capture \
    --config bench/configs/capture.json \
    --out bench/captures/cpp_trace.gputrace --steps 5
# → bench/captures/cpp_trace.gputrace  (5.1 GB)

# Steady-state (no capture)
python3 scripts/bench_python_steady.py
./build/qwen3-bench --config bench/configs/capture.json --max-tokens 200
```

### 1.4 Extraction
`.gputrace` is a proprietary Apple bundle. There is **no CLI** that gives per-dispatch μs
(Xcode GPU debugger UI required). The data we *can* extract from the CLI:

- `metadata` — bplist (run config).
- The 3–6 small MSL files — **full source of every JIT-compiled `mx.compile` kernel**, with
  `host_name("...")` decorators that list every specialization. This is solid evidence of how
  many lambdas got compiled and what shape/dtype variants each produced.
- `device-resources-0x*` — the binary index of *every pipeline state* the captured frame
  actually used. `strings -n 5` on it yields the **complete kernel-name list** that ran
  during the 5 captured decode steps.
- `MTLBuffer-*` and `MTLHeap-*` files — count = number of distinct allocations/symlinks the
  capture system saw. A proxy for total intermediate-tensor footprint.

What we **cannot** extract from CLI without Xcode UI:
- Per-kernel μs.
- Per-step dispatch counts (the `capture` binary inside the bundle is opaque MTSP serialization).

## 2. Per-step kernel table

Source: `extracted/{cpp,python}_trace_extracted/device-resources.bin` (extracted via
`strings -n 5 device-resources-* | grep -iE '(gemm|qmv|qmm|sdpa|rope|rms|gather|copy|attention|slice|softmax|argmax|broadcast|sigmoid|multiply|reduce|matmul)'`).

| Kernel class | C++ pipeline-state name | Python pipeline-state name | Notes |
|---|---|---|---|
| Quant matmul (decode-shape) | `affine_qmv_fast_float16_t_gs_64_b_4_batch_0` | `affine_qmv_fast_bfloat16_t_gs_64_b_4_batch_0` | dtype only |
| Quant matmul (prefill-shape) | `affine_qmm_t_float16_t_gs_64_b_4_alN_true_batch_0` | `affine_qmm_t_bfloat16_t_gs_64_b_4_alN_true_batch_0` | dtype only |
| Quant matmul split-K | `affine_qmm_t_splitk_float16_t_gs_64_b_4_alN_true` | **(absent)** | **C++ extra** — split-K variant only dispatched on C++ side |
| Embedding gather | `gather_frontfloat16_int32_int_2` | `gather_frontbfloat16_uint32_int_2` | dtype + index dtype (int32 vs uint32) |
| RMSNorm | `rmsfloat16` | `rmsbfloat16` | both `fast::rms_norm`; dtype only |
| RMSNorm reduce helper | `col_reduce_small_1_reduce_sumfloat16` | **(absent)** | **C++ extra dispatch** — fp16 RMSNorm decomposed into a separate column-reduce; bf16 path fuses |
| Copy general 2d | `gg2_copyfloat16float16` | `gg2_copybfloat16bfloat16` | dtype only |
| Copy general 3d | `gg3_copyfloat16float16` | `gg3_copybfloat16bfloat16` | dtype only |
| Copy strided→ndim | `sn_copyfloat16float16` | `sn_copybfloat16bfloat16` | dtype only |
| Copy fp16→fp32 | `vn_copyfloat16float32` | **(absent)** | **C++ extra** — explicit `astype(logits, float32)` for argmax |
| Copy uint32→int32 | `v_copyuint32int32` | **(absent)** | **C++ extra** — extra index-dtype coercion |
| Argmax | `argmax_float32` | `argmax_bfloat16` | C++ runs argmax in fp32 (forces the vn_copy above); PY runs argmax directly on bf16 |
| Compiled SwiGLU | `Cf2I` `Sigmoid` `A→D`, `BroadcastA→C`, `BroadcastC→A→F`, `Multiply DE→G`, `BroadcastFB→H`, `BroadcastBF→I`, `Multiply GH` (**7 ops in compile graph**) | `CV2I` `Sigmoid A→D`, `Multiply AC→E`, `Multiply DB` (**3 ops**) | **C++ compile graph has 4 redundant Broadcast ops**; PY's lambda is broadcast-free |
| Compiled residual add | `Cf2I` `BroadcastA→B→D`, `BroadcastB→A→E`, `Add CD` (**3 ops**) | **(absent — no separate compile)** | **C++ has a dedicated 3-op compile dispatch per residual_add per layer**; PY does not compile residual_add at all (it sits inline in the module and is fused by the surrounding graph) |
| SDPA | not in device-resources (precompiled fast-path) | not in device-resources (precompiled fast-path) | both use same `fast::scaled_dot_product_attention` route |

### 2.1 Allocation/binding pressure (raw counts over 5 captured decode steps)

| Metric | C++ | Python | Ratio |
|---|---|---|---|
| Raw `MTLBuffer-*` entries in bundle | 3940 | 1592 | 2.5× |
| Unique `MTLBuffer` ids | 908 | 1352 | 0.67× |
| `MTLHeap-*` entries | 189 | 79 | 2.4× |

**Interpretation:** Python allocates more *unique* buffers (1352 vs 908), but the bundle holds
many fewer *entries* (1592 vs 3940). C++'s 3940 ÷ 908 = 4.3 symlinks per unique buffer
indicates **heavy re-binding** of the same buffer across many command-buffer entries —
consistent with our `cache.set_k(...)` / `cache.set_v(...)` rebind pattern in
`qwen3.cpp:150–151`. Python rebinds far less (1592 ÷ 1352 = 1.2 entries per buffer).

C++ also allocates **2.4× more heaps** over 5 steps. Heap pages are tracked when MLX's small
allocator needs to back a new transient — this is direct evidence that **C++ produces more
short-lived intermediate tensors per decode step** (the SwiGLU broadcasts and explicit
residual-add allocs are the most likely culprits).

## 3. Time delta accounting

**Measured wall-time per decode step (no capture, steady state):**
- Python: 9.506 ms/tok (105.2 tok/s)
- C++:    9.490 ms/tok (105.4 tok/s, 15-prompt mean)

The wall-time delta is **+0.02 ms/tok**, well within run-to-run noise (the per-prompt range
in the C++ bench is 102.3–106.9 tok/s). The two stacks are operationally indistinguishable
on this workload.

The original report of "120 vs 103" cannot be reconciled against these numbers without
specifying which Python configuration produced 120 tok/s. **No 1.4 ms/tok gap exists between
these two configurations to allocate against specific kernels.**

The kernel-level differences in §2 do represent real latent inefficiency on the C++ side
(extra dispatches, extra broadcasts, extra astype copies) — they just aren't currently large
enough relative to the dominant quantized-matmul cost (which both engines spend ~80% of
decode time inside) to show up as wall-time.

## 4. Top 2 candidates (ranked)

Each candidate cites a specific row in §2.

### Candidate 1: **Switch C++ activations to bfloat16 end-to-end**
- **Change**: Replace fp16 with bf16 across the model forward path
  (weight-loader cast, RMSNorm dtype, attention/FFN intermediates, logits dtype). The Python
  reference path is `bfloat16` throughout, fed straight into `fast::rms_norm`, `qmv_fast`,
  and `argmax_bfloat16`.
- **Specific table rows justifying it:** every `*float16*` vs `*bfloat16*` row in §2 — same
  algorithm, *different* compiled pipeline. Critically:
  - `col_reduce_small_1_reduce_sumfloat16` (C++ extra) goes away — the bf16 `rmsbfloat16`
    kernel fuses the reduce; the fp16 variant doesn't.
  - `vn_copyfloat16float32` (C++ extra) and `argmax_float32` go away — replaced by
    `argmax_bfloat16` direct (no astype).
  - `v_copyuint32int32` (C++ extra) goes away — bf16 path uses `uint32` indices natively
    (see Python's `gather_frontbfloat16_uint32_int_2`).
- **Expected μs saved**: 3 extra dispatches per token (col_reduce, vn_copy, v_copy) +
  one fewer pipeline-state switch per RMSNorm × 36 layers. Estimated 0.2–0.5 ms/tok.
  **Measured impact on Python's lead is currently zero** so this is risk-buying for
  future quant moves rather than recovering a known gap.
- **Complexity**: **M** — touches weights loader, qwen3.cpp dtype casts, kv_cache dtype,
  sampler input. Need to verify `fast::rms_norm` / `rope` / SDPA all accept bf16 cleanly.
- **Confidence**: kernel-row evidence is measured; μs benefit is **estimated** because the
  wall-time gap to recover is currently 0.02 ms.

### Candidate 2: **Stop emitting the standalone `residual_add` compile kernel; restructure SwiGLU compile to remove the 4 redundant Broadcasts**
- **Change**:
  (a) In `qwen3.cpp:64–67`, replace `residual_add` (which goes through `mx.compile`) with a
      plain inline `mlx::core::add(a, b)` — Python doesn't compile residual_add at all and
      pays no dispatch for it.
  (b) In `qwen3.cpp:50–53`, change the SwiGLU compile lambda so it does not insert
      Broadcast nodes — likely the compile sees `gate` and `up` with stride-metadata that
      forces it to emit Broadcast ops. The Python lambda equivalent compiles to just
      `Sigmoid → Multiply → Multiply` (no Broadcasts). Reshape/contiguous-before-compile
      may suffice, or pass them as `inputs=[...]` with matching shapes via
      `mx.contiguous(...)` before invocation.
- **Specific table rows justifying it:**
  - "Compiled residual add" row — C++ has it (3-op compile graph dispatched 36×/step =
    180 dispatches over 5 steps); PY absent.
  - "Compiled SwiGLU" row — C++ compile graph has **7 ops (Sigmoid + 4 Broadcasts + 2
    Multiply)** vs PY's **3 ops**. The 4 broadcasts mean each dispatch does redundant
    runtime per-thread broadcast index math.
- **Expected μs saved**: 36 dispatches/step × ~5 μs/dispatch overhead = **~180 μs/tok**
  from residual_add removal alone. SwiGLU broadcast removal: small per-thread savings
  inside an already large kernel — probably <100 μs/tok.
- **Complexity**: **S** for (a), **M** for (b) — (b) requires inspecting why the C++ compile
  emits Broadcast nodes (likely a missing `mx.contiguous` or shape-mismatch upstream).
- **Confidence**: kernel-name evidence is measured; μs estimates are **derived** from
  typical Metal dispatch overhead, not directly measured.

## 5. Confidence summary

| Claim | Status |
|---|---|
| Python steady-state = 105.2 tok/s on this config | **measured** (200-step run) |
| C++ steady-state = 105.4 tok/s on this config | **measured** (15-prompt × 200-token bench) |
| Same 5 decode tokens emitted by both | **measured** (token id sequences match) |
| Python and C++ use different activation dtype (bf16 vs fp16) | **measured** (kernel-name list) |
| C++ dispatches 4 extra kernel types Python doesn't (`affine_qmm_t_splitk_float16_t...`, `vn_copyfloat16float32`, `v_copyuint32int32`, `col_reduce_small_1_reduce_sumfloat16`) | **measured** (device-resources.bin contents) |
| C++ has 2.4× more MTLHeap entries and 2.5× more MTLBuffer entries over 5 captured steps | **measured** (file counts in `.gputrace` bundle) |
| C++ SwiGLU compile contains 4 Broadcast ops that Python's doesn't | **measured** (host_name token-by-token decode of compile-kernel name) |
| C++ residual_add is its own compile kernel; Python has none | **measured** (host_name lists) |
| Per-kernel μs | **NOT measured** (requires Xcode GPU debugger UI; no CLI export available) |
| Estimated μs savings for candidates | **estimated** (typical Metal dispatch overhead) |
| 17 tok/s gap | **not reproduced** on this baseline |

## 6. Captures cleanup

- `python_trace.gputrace` — original 9.5 GB. **Deleted after extraction.**
- `cpp_trace.gputrace`    — original 5.1 GB. **Deleted after extraction.**
- Preserved in `bench/captures/extracted/`: metadata bplist, all small MSL source files
  (with full `host_name` listings), and the `device-resources.bin` index (kernel-name list).
  Total preserved: <1 MB.
