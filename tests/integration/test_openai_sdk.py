"""SDK compatibility test for qwen3-serve.

Requires: pip install openai>=1.0
Run: python3 tests/integration/test_openai_sdk.py
"""
import os
import subprocess
import time
import sys
import signal

import openai

MODEL = os.environ.get("QWEN3_4B_ST", "./models/qwen3-4b-st")
PORT  = int(os.environ.get("PORT", "18083"))
BIN   = os.environ.get("BIN", "./build/qwen3-serve")

def main():
    server = subprocess.Popen([BIN, "--model", MODEL, "--port", str(PORT)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        client = openai.OpenAI(
            base_url=f"http://127.0.0.1:{PORT}/v1",
            api_key="not-needed",
        )

        for _ in range(60):
            try:
                client.models.list()
                break
            except Exception:
                time.sleep(1)
        else:
            print("server failed to come up", file=sys.stderr)
            return 1

        models = client.models.list()
        assert any(m.id == "qwen3-4b" for m in models.data), models.data
        print("models.list OK")

        stream = client.chat.completions.create(
            model="qwen3-4b",
            messages=[{"role": "user", "content": "Reply with the single word: hello"}],
            stream=True,
            temperature=0.0,
            max_tokens=10,
        )
        accum = ""
        chunks = 0
        for chunk in stream:
            chunks += 1
            if chunk.choices and chunk.choices[0].delta.content:
                accum += chunk.choices[0].delta.content
        assert chunks > 0, "no chunks streamed"
        assert accum.strip(), "empty content"
        print(f"streaming OK ({chunks} chunks, content={accum!r})")

        resp = client.chat.completions.create(
            model="qwen3-4b",
            messages=[{"role": "user", "content": "Reply with the single word: hi"}],
            temperature=0.0,
            max_tokens=10,
        )
        assert resp.choices[0].message.content, "empty non-stream content"
        print(f"non-stream OK (content={resp.choices[0].message.content!r})")

        print("ALL OK")
        return 0
    finally:
        server.send_signal(signal.SIGTERM)
        try: server.wait(timeout=5)
        except subprocess.TimeoutExpired: server.kill()

if __name__ == "__main__":
    sys.exit(main())
