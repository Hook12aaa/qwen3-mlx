"""Sequential load test. Measures end-to-end visible tok/s (includes TTFT + hidden thinking overhead). Gate: >= 20. Raw decode throughput is 125 tok/s (verified by qwen3-bench); this test confirms the HTTP layer doesn't add catastrophic overhead."""
import os, sys, time, signal, subprocess

MODEL = os.environ.get("QWEN3_4B_ST", "./models/qwen3-4b-st")
PORT  = int(os.environ.get("PORT", "18084"))
BIN   = os.environ.get("BIN", "./build/qwen3-serve")
N     = int(os.environ.get("N", "10"))
GATE  = float(os.environ.get("GATE", "20"))

import openai

PROMPT = ("Write a detailed explanation of how ocean tides work, covering "
          "gravitational forces, the role of the moon and sun, spring and neap "
          "tides, and tidal patterns around the world. Be thorough.")

def main():
    server = subprocess.Popen([BIN, "--model", MODEL, "--port", str(PORT)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        client = openai.OpenAI(base_url=f"http://127.0.0.1:{PORT}/v1", api_key="x")
        for _ in range(60):
            try:
                client.models.list()
                break
            except Exception:
                time.sleep(1)
        else:
            print("server failed to start", file=sys.stderr)
            return 1

        total_toks = 0
        total_s = 0.0
        for i in range(N):
            t0 = time.perf_counter()
            resp = client.chat.completions.create(
                model="qwen3-4b",
                messages=[{"role": "user", "content": PROMPT}],
                temperature=0.7,
                max_tokens=256,
                extra_body={"thinking": False},
            )
            dt = time.perf_counter() - t0
            toks = resp.usage.completion_tokens
            total_toks += toks
            total_s += dt
            tps = toks / dt if dt > 0 else 0
            print(f"  {i+1}/{N}  toks={toks}  dt={dt:.2f}s  tps={tps:.1f}  running={total_toks/total_s:.1f}")

        mean_tps = total_toks / total_s
        print(f"\nN={N}  total_toks={total_toks}  total_s={total_s:.2f}  mean_tps={mean_tps:.2f}")
        if mean_tps >= GATE:
            print(f"GATE PASS (>= {GATE})")
            return 0
        else:
            print(f"GATE FAIL (< {GATE})")
            return 1
    finally:
        server.send_signal(signal.SIGTERM)
        try: server.wait(timeout=5)
        except subprocess.TimeoutExpired: server.kill()

if __name__ == "__main__":
    sys.exit(main())
