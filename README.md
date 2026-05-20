# qwen3-mlx

A case study in building and optimising a C++ inference engine on Apple Silicon using the MLX C++ API. Qwen3-4B at 125.77 tok/s (1.62× llama-cli). Includes a working OpenAI-compatible streaming server.

The interesting part is not the server. It is [RESEARCH.md](RESEARCH.md) — a log of six optimisation attempts, five of which were wrong, and the process of figuring out why source-level forensics kept producing incorrect hypotheses on a bandwidth-bound workload.

**Status:** 0.1.0 · MIT · Apple Silicon arm64 only · macOS 26+ · CMake 3.24+

## Why this exists

I wanted to understand what happens between "prompt in" and "token out" on Apple Silicon. Ollama and mlx-lm both work fine for running models. They do not teach you where the time goes or why one weight layout is 20 tok/s faster than another.

This started as a llama.cpp harness, pivoted to MLX C++ when I noticed llama.cpp's Metal backend was leaving performance on the table, and turned into an exercise in bandwidth-aware optimisation. One of six attempts worked: quantizing the tied embedding table so the lm_head matmul reads 50 MB/token instead of 778 MB. The other five were each verified wrong by direct measurement. [RESEARCH.md](RESEARCH.md) documents all six.

## Performance

M3 Max, Qwen3-4B Q4_g64, 15-prompt corpus, 200 tokens, greedy temp=0:

| Engine | tok/s | × llama-cli |
|---|---|---|
| llama-cli (Q4_K_M, stock) | 76 | 1.00× |
| **qwen3-mlx** | **125.77** | **1.62×** |
| Python mlx_lm CLI | 131.25 | 1.69× |

49 tests pass. Greedy argmax matches the Python mlx_lm reference fixture.

## Build

```bash
cmake -B build
cmake --build build -j
```

MLX 0.31.2 is vendored via FetchContent. First build clones MLX from source and compiles it (~5-8 min). Subsequent builds are incremental.

For paths containing spaces, FetchContent's git clone breaks:
```bash
cp -R <existing>/build/_deps/mlx-src build_mlx_src/
cmake -B build -DFETCHCONTENT_SOURCE_DIR_MLX=$(pwd)/build_mlx_src
```

## Binaries

| Binary | Purpose |
|---|---|
| `qwen3-serve` | OpenAI-compatible HTTP+SSE streaming server |
| `qwen3-chat` | Interactive streaming chat (stdin/stdout REPL) |
| `qwen3-bench` | Benchmark harness over a 15-prompt corpus |
| `qwen3_tests` | Catch2 test suite (49 cases) |

## Run

**Serve** (primary interface):

```bash
./build/qwen3-serve --model ~/models/qwen3-4b-st --port 8080
```

Then from Python, curl, or anything that hits the OpenAI API:

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8080/v1", api_key="x")
for chunk in client.chat.completions.create(
    model="qwen3-4b",
    messages=[{"role": "user", "content": "Hello!"}],
    stream=True,
):
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

**Chat** (direct terminal, no HTTP):

```bash
./build/qwen3-chat --config bench/configs/baseline.json --model-target ~/models/qwen3-4b-st
```

**Bench:**

```bash
./build/qwen3-bench --config bench/configs/baseline.json --prompts bench/prompts --results out.json
```

Weights: download `Qwen/Qwen3-4B` safetensors from Hugging Face to `~/models/qwen3-4b-st/`. On first run the engine quantizes to Q4_g64 and caches at `~/.cache/qwen3-metal/qwen3-4b-q4_g64.safetensors` (~2.6 GB).

## How it works

```
        POST /v1/chat/completions
                │
                ▼
┌─────────────────────────────┐
│  qwen3-serve                │
│  cpp-httplib (header-only)  │
│  OpenAI SSE framing         │
│  one-in-flight gate (429)   │
└─────────────┬───────────────┘
              ▼
┌─────────────────────────────┐
│  Engine::generate           │
│  ┌────────────────────────┐ │
│  │ prefill (full forward) │ │
│  │ decode loop:           │ │
│  │   forward_token        │ │
│  │   sample_on_device     │ │
│  │   async_eval           │ │
│  │   StreamingDetokenizer │ │
│  │   → TokenCallback      │ │
│  │   stop-sequence check  │ │
│  │   cancel check         │ │
│  └────────────────────────┘ │
└─────────────────────────────┘
```

**Decode path per token:** `quantized_matmul` (Q/K/V projections + gate/up/down FFN) → `fast::rms_norm` with per-layer q_norm/k_norm → `fast::rope` → `fast::scaled_dot_product_attention` (GQA, 32 heads, 8 KV heads) → compiled SwiGLU → residual add → `quantized_matmul` (tied lm_head, quantized embedding) → `argmax` on device → `async_eval` pipeline.

**Streaming detokenizer:** tokens are not emitted raw. `StreamingDetokenizer` buffers decoded bytes and only emits prefix-valid UTF-8. CJK, emoji, and byte-level BPE splits never produce `�`.

**OpenAI surface:** `POST /v1/chat/completions` (stream + non-stream), `GET /v1/models`, `GET /health`. Supports `temperature`, `top_p`, `top_k` (extension), `min_p` (extension), `seed`, `stop`, `max_tokens`, `thinking` (extension — enables Qwen3's `<think>` mode, exposed as `reasoning_content` in deltas).

## Repository layout

```
.
├── CMakeLists.txt
├── LICENSE                     MIT
├── README.md
├── RESEARCH.md                    optimisation journey + forensic log
├── cmake/
│   └── PatchMlx.cmake         bf16 ostream + space-safe preamble patches
├── patches/mlx/                applied to vendored MLX at configure time
├── src/
│   ├── core/
│   │   ├── engine.{h,cpp}     generate loop, cancel, streaming detokenizer
│   │   ├── config.{h,cpp}     RunConfig + SamplingConfig
│   │   └── types.h            Result<T>, Error, SpeedMetrics, ChatMessage
│   ├── model/
│   │   ├── qwen3.{h,cpp}      forward pass (prefill + per-token)
│   │   ├── weights.{h,cpp}    safetensors loader + Q4_g64 cache
│   │   ├── kv_cache.{h,cpp}   pre-allocated KV buffers
│   │   └── streaming_detokenizer.{h,cpp}
│   ├── sampling/
│   │   └── sampler.{h,cpp}    on-device argmax / top-k / top-p / min-p
│   ├── tokenizer/
│   │   ├── tokenizer.{h,cpp}  wraps mlc-ai/tokenizers-cpp
│   │   └── chat_template.{h,cpp}
│   ├── server/
│   │   ├── http_server.{h,cpp}       cpp-httplib routes + SSE wiring
│   │   ├── openai_protocol.{h,cpp}   request parse + response build
│   │   ├── session_manager.{h,cpp}   one-in-flight gate + cancel
│   │   └── sse_writer.{h,cpp}        chunked SSE framing
│   ├── main_serve.cpp
│   ├── main_chat.cpp
│   └── bench/bench.cpp
├── tests/
│   ├── test_*.cpp              Catch2 unit tests (49 cases)
│   ├── integration/
│   │   ├── test_serve.sh       curl smoke test
│   │   ├── test_openai_sdk.py  official openai SDK compat gate
│   │   └── load_test.py        sequential throughput gate
│   └── fixtures/               tokenizer + forward-reference JSON
├── bench/
│   ├── configs/baseline.json
│   ├── prompts/{code,prose,reasoning}/
│   └── results/final-125tps.json
└── docs/
    ├── specs/                  design docs
    ├── plans/                  implementation plans
    ├── CAPTURE_FINDINGS.md     Metal kernel-level forensics
    └── PYTHON_120_VERIFICATION.md
```

## Key principles

1. **No Python in the runtime.** The engine links MLX C++. Python exists only in test fixtures and the SDK compat test.
2. **Measure before optimising.** Five of six optimisation hypotheses were wrong. Each was verified by bench or Metal capture before being discarded. RESEARCH.md records every failure so the next person doesn't repeat them.
3. **OpenAI-compatible by default.** The official `openai` Python SDK v2.30.0 streams from `qwen3-serve` without modification.
4. **One in-flight, not concurrent.** Serves one request at a time; returns 429 on overlap. Continuous batching (M2) and prefix-cache KV reuse (M3) are designed but not yet implemented.
5. **Stream safely.** The `StreamingDetokenizer` buffers partial UTF-8 sequences until complete. No `�` in output.

## Known limitations

All optimisation work was done against single-token decode (batch size 1, one request at a time). Some of the hypotheses that tested neutral or negative — KV cache reuse, per-layer compile, REST speculative decoding — might behave differently under multi-turn or batched workloads where memory access patterns and amortisation change. I have not tested this yet. The research log in [RESEARCH.md](RESEARCH.md) records what was tried and why it failed at batch=1; revisiting under M2 continuous batching is on the list.

## Troubleshooting

- **First build takes 5-8 minutes** → MLX compiles from source via FetchContent. Subsequent builds are incremental (~5s).
- **`FetchContent` fails with `fatal: could not open ... tmp_pack`** → path contains spaces. Use the `DFETCHCONTENT_SOURCE_DIR_MLX` workaround above.
- **Server returns empty responses** → check that `~/models/qwen3-4b-st/` contains the safetensors + `config.json` + `tokenizer.json`. The engine needs all three.
- **`qwen3-chat` prints nothing** → the model may be generating `<think>` tokens before visible output. Wait, or pass `enable_thinking: false` in your config JSON.
- **49 tests but some skip** → tests tagged `[engine]` require `QWEN3_4B_ST` env var pointing to model weights. Without it they skip.

## Licence

MIT. See [LICENSE](LICENSE).
