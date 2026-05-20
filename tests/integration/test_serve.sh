#!/usr/bin/env bash
set -euo pipefail

MODEL="${QWEN3_4B_ST:-./models/qwen3-4b-st}"
PORT="${PORT:-18081}"
BIN="${BIN:-./build/qwen3-serve}"

if [[ ! -x "$BIN" ]]; then
    echo "BIN not found: $BIN" >&2
    exit 2
fi

"$BIN" --model "$MODEL" --port "$PORT" --host 127.0.0.1 &
SERVER_PID=$!
trap "kill $SERVER_PID 2>/dev/null || true; wait $SERVER_PID 2>/dev/null || true" EXIT

for i in {1..60}; do
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then break; fi
    sleep 1
done

echo "== health =="
curl -sf "http://127.0.0.1:$PORT/health" | grep -q '"status":"ok"'

echo "== /v1/models =="
curl -sf "http://127.0.0.1:$PORT/v1/models" | grep -q 'qwen3-4b'

echo "== streaming chat =="
RESP=$(curl -sN -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d '{"model":"qwen3-4b","messages":[{"role":"user","content":"Say hello in one word."}],"stream":true,"max_tokens":10,"temperature":0.0}')
echo "$RESP" | grep -q '^data: ' || { echo "no SSE data lines"; exit 1; }
echo "$RESP" | grep -q '\[DONE\]' || { echo "no [DONE] terminator"; exit 1; }

echo "== non-stream chat =="
curl -sf -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d '{"model":"qwen3-4b","messages":[{"role":"user","content":"Hi."}],"max_tokens":10,"temperature":0.0}' \
    | grep -q '"object":"chat.completion"'

echo "== reject n>1 =="
STATUS=$(curl -s -o /dev/null -w '%{http_code}' -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d '{"model":"qwen3-4b","messages":[{"role":"user","content":"Hi."}],"n":2}')
[[ "$STATUS" == "400" ]] || { echo "expected 400, got $STATUS"; exit 1; }

echo "== 429 on concurrent =="
(curl -sN -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d '{"model":"qwen3-4b","messages":[{"role":"user","content":"Count to 50."}],"stream":true,"max_tokens":50,"temperature":0.0}' \
    > /dev/null) &
sleep 0.1
STATUS=$(curl -s -o /dev/null -w '%{http_code}' -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d '{"model":"qwen3-4b","messages":[{"role":"user","content":"Hi."}],"max_tokens":5,"temperature":0.0}')
wait || true
[[ "$STATUS" == "429" ]] || { echo "expected 429, got $STATUS"; exit 1; }

echo "ALL OK"
