# bench/results

| file | source |
| --- | --- |
| `final-125tps.json` | `./build/qwen3-bench --config bench/configs/baseline.json` — engine at 125.77 tok/s mean (1.62× llama-cli) |

Each entry is one prompt from `bench/prompts/{code,prose,reasoning}/`. Fields:

- `bucket`, `name` — prompt identity
- `tokens` — generated tokens (excludes `<think>` block when applicable)
- `wall_s` — end-to-end wall time
- `tok_per_s` — decode throughput (post-prefill)
- `ttft_ms` — time-to-first-token

For the llama-cli reference, `bench/run_llamacli.sh` parses `tok_per_s` from llama-cli's `[ Prompt: X t/s | Generation: Y t/s ]` line. Full result in [../../FINAL.md](../../FINAL.md).
