#!/usr/bin/env bash
# Capture real traffic, replay it faster, and compare a candidate model version against production on it.
#   1. production (v1) serves 30 s of load while recording every request
#   2. the recording is replayed at 1x, 2x and 4x speed to v1 and, as a shadow, to v2
#   3. report latency on both, how much v2's rankings agree with v1's, and each version's offline recall
# usage: bench/shadow.sh [rps] [seconds]
set -euo pipefail
cd "$(dirname "$0")/.."
RPS=${1:-100}; SECS=${2:-30}
FE=frontend/build/install/reelserve-frontend/bin/reelserve-frontend
PY=.venv/bin/python
OUT=results/shadow_$(date +%Y%m%d_%H%M); mkdir -p "$OUT"
[ -f artifacts/v2/manifest.json ] || $PY ml/train.py --dataset ml-latest-small --version v2 --dim 64
wait_http() { for _ in $(seq 60); do curl -sf "$1" >/dev/null && return 0; sleep 0.5; done; echo "timeout $1"; exit 1; }
start() { $FE --artifacts "artifacts/$1" --port "$2" --mode onnx --llm off "${@:3}" > "$OUT/frontend_$1_$2.log" 2>&1 & echo $!; }

echo "== recording ${SECS}s of traffic at ${RPS} req/s on v1"
P=$(start v1 8080 --capture "$OUT/capture.jsonl"); wait_http http://localhost:8080/health
$PY bench/httpload.py --url http://localhost:8080 --rps "$RPS" --seconds "$SECS" --n 2000 --k 10 > /dev/null
curl -s http://localhost:8080/metrics > /dev/null; kill $P; wait $P 2>/dev/null || true
echo "   recorded $(wc -l < "$OUT/capture.jsonl") requests"

A=$(start v1 8080); B=$(start v2 8081); wait_http http://localhost:8080/health; wait_http http://localhost:8081/health
for SPEED in 1 2 4; do
  echo "== replay ${SPEED}x  (primary v1, shadow v2)"
  $PY bench/replay.py --capture "$OUT/capture.jsonl" --primary http://localhost:8080 --shadow http://localhost:8081 --speed "$SPEED" \
      --label "replay ${SPEED}x" --out "$OUT/replay_${SPEED}x.json" | $PY -c "
import json,sys; r=json.load(sys.stdin); p,s,g=r['primary'],r['shadow'],r['agreement']
print(f\"   {r['replayed_rps']} req/s (recorded {r['recorded_rps']})  v1 p50/p99 {p['latency_ms']['p50']}/{p['latency_ms']['p99']} ms  v2 p50/p99 {s['latency_ms']['p50']}/{s['latency_ms']['p99']} ms  errors {p['errors']}/{s['errors']}\")
print(f\"   agreement: top-1 {g['top1_agreement']}  overlap@10 {g['overlap_at_k']}  rank corr {g['rank_correlation']}  over {g['compared']} requests\")"
done
kill $A $B; wait 2>/dev/null || true
$PY - <<'PY'
import json
for v in ("v1", "v2"):
    m = json.load(open(f"artifacts/{v}/manifest.json")); print(f"== offline recall@20 {v} (dim {m['dim']}):", m["recall@20"])
PY
echo "results in $OUT"
