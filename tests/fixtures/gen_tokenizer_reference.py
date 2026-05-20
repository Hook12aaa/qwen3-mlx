import json
from pathlib import Path
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")

prompts_dir = Path("bench/prompts")
out = {}
for f in sorted(prompts_dir.rglob("*.txt")):
    key = f.relative_to(prompts_dir).with_suffix("").as_posix()
    text = f.read_text()
    ids = tok.encode(text, add_special_tokens=True)
    out[key] = {"text": text, "ids": ids}

with open("tests/fixtures/tokenizer_reference.json", "w") as fp:
    json.dump(out, fp, indent=2)

print(f"Wrote {len(out)} prompt references.")
