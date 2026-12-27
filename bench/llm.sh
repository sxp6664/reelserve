#!/usr/bin/env bash
# LLM-step experiment (needs Ollama): synchronous calls under a deadline vs asynchronous background generation.
# usage: bench/llm.sh [users] [rps]
set -euo pipefail
cd "$(dirname "$0")/.."
USERS=${1:-60}; RPS=${2:-2}
MODEL=${LLM_MODEL:-llama3.2:3b}
FE=frontend/build/install/reelserve-frontend/bin/reelserve-frontend
PY=.venv/bin/python
OUT=results/llm_$(date +%Y%m%d_%H%M); mkdir -p "$OUT"
curl -sf http://localhost:11434/api/tags >/dev/null || { echo "Ollama is not running: brew services start ollama"; exit 1; }

run() {   # $1 label, rest: frontend args
  local label=$1; shift
  $FE --artifacts artifacts/v1 --port 8080 --mode onnx --llm-model "$MODEL" "$@" > "$OUT/frontend_$label.log" 2>&1 &
  local fe=$!
  for _ in $(seq 60); do curl -sf http://localhost:8080/health >/dev/null && break; sleep 0.5; done
  curl -s "http://localhost:11434/api/generate" -d "{\"model\":\"$MODEL\",\"prompt\":\"hi\",\"stream\":false}" > /dev/null   # load the model
  echo "== $label"
  $PY bench/llmload.py --url http://localhost:8080 --users "$USERS" --rps "$RPS" --label "$label" --seed 7 --out "$OUT/$label.json" \
    | $PY -c "
import json,sys; r=json.load(sys.stdin); c,w,m=r['cold'],r['warm'],r['frontend_metrics']
cov=lambda p: round(100*(p['sources'].get('llm',0)+p['sources'].get('cache',0))/p['requests'],1)
print(f\"  1st visit: LLM title {cov(c)}%  page ms p50 {c['page_ms']['p50']} p95 {c['page_ms']['p95']}\")
print(f\"  queue drained in {r['queue_drain_s']} s; generated {m['llm_generated']}, failed {m['llm_gen_failed']}, dropped {m['llm_dropped']}; LLM call ms p50 {m['llm_generation']['p50_ms']} p90 {m['llm_generation']['p90_ms']}\")
print(f\"  2nd visit: LLM title {cov(w)}%  page ms p50 {w['page_ms']['p50']} p95 {w['page_ms']['p95']}\")
print('  examples:', (c['examples'] or [])[:3])"
  kill $fe; wait $fe 2>/dev/null || true
}

run sync_2000ms --llm-mode sync --llm-deadline-ms 2000
run async_1worker --llm-mode async --llm-workers 1 --llm-queue 64
run async_2workers --llm-mode async --llm-workers 2 --llm-queue 64
echo "results in $OUT"
