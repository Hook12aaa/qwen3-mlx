import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load

model, tokenizer = load("Qwen/Qwen3-4B")

nn.quantize(
    model,
    group_size=64,
    bits=4,
    class_predicate=lambda _, m: isinstance(m, nn.Linear),
)

prompt = "The capital of France is"
ids = tokenizer.encode(prompt, add_special_tokens=True)
x = mx.array([ids])

logits = model(x)
mx.eval(logits)

last = logits[0, -1, :].astype(mx.float32).tolist()
top_indices = sorted(range(len(last)), key=lambda i: -last[i])[:10]
top = {str(i): last[i] for i in top_indices}

out_path = Path(__file__).parent / "forward_reference.json"
with open(out_path, "w") as f:
    json.dump({
        "prompt": prompt,
        "prompt_token_ids": ids,
        "argmax": top_indices[0],
        "top10_logits": top,
        "reference_dtype": "bfloat16",
        "quantization": {"group_size": 64, "bits": 4},
    }, f, indent=2)

print(f"Wrote {out_path}")
print(f"Argmax token: {top_indices[0]} ({tokenizer.decode([top_indices[0]])!r})")
