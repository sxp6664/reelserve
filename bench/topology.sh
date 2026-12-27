#!/usr/bin/env bash
# Topology experiment (after Netflix's Dec 2026 serving post): same workload, four ways to run inference.
#   java       in-process, pure Java MLP
#   onnx       in-process, ONNX Runtime through JNI
#   colocated  KServe V2 gRPC to an engine process on the same machine (localhost)
#   remote     KServe V2 gRPC to the engine in a Docker container with its own CPU limit
# Each topology gets a warm-up (JIT, caches, CPU clocks) before measuring, and every load level is repeated.
# usage: bench/topology.sh [rps list] [candidates] [seconds] [repeats]   e.g. bench/topology.sh "20 50 100 150 200" 5000 20 2
set -euo pipefail
cd "$(dirname "$0")/.."
RPS_LIST=${1:-"20 50 100 150 200"}; N=${2:-5000}; SECS=${3:-20}; REPEATS=${4:-2}
FE=frontend/build/install/reelserve-frontend/bin/reelserve-frontend
PY=.venv/bin/python
OUT=results/topology_$(date +%Y%m%d_%H%M); mkdir -p "$OUT"
INST=${INSTANCES:-4}; CHUNK=${CHUNK:-2000}; DEADLINE=${DEADLINE_MS:-100}; MAXQ=${MAX_QUEUE:-32}; LIMIT=${LIMIT:-adaptive}
MODES=${MODES:-"java onnx colocated remote"}        # e.g. MODES=remote make topology
want() { [[ " $MODES " == *" $1 "* ]]; }

wait_http() { for _ in $(seq 60); do curl -sf "$1" >/dev/null && return 0; sleep 0.5; done; echo "timeout waiting for $1"; exit 1; }
run_mode() {  # $1 label, rest: frontend args
  local label=$1; shift
  $FE --artifacts artifacts/v1 --port 8080 --instances "$INST" --chunk "$CHUNK" --deadline-ms "$DEADLINE" --limit "$LIMIT" "$@" > "$OUT/frontend_$label.log" 2>&1 &
  local fe=$!; wait_http http://localhost:8080/health
  echo "== $label  warm-up 15 s"
  $PY bench/httpload.py --url http://localhost:8080 --rps 50 --seconds 15 --n "$N" --label warmup > /dev/null
  for rep in $(seq "$REPEATS"); do
    for r in $RPS_LIST; do
      echo -n "== $label  rps=$r  rep=$rep  "
      $PY bench/httpload.py --url http://localhost:8080 --rps "$r" --seconds "$SECS" --n "$N" --label "$label" \
          --out "$OUT/${label}_rps${r}_rep${rep}.json" | $PY -c "import json,sys; r=json.load(sys.stdin); print('p50', r['client_ms']['p50'], 'p99', r['client_ms']['p99'], 'errors', r['errors'], 'fallback%', r['fallback_pct'], 'fallback p50', r['fallback_client_p50_ms'], r['fallback_reasons'])"
    done
  done
  kill $fe; wait $fe 2>/dev/null || true
}

want java && run_mode java --mode java
want onnx && run_mode onnx --mode onnx

if want colocated; then
  $PY engine/server.py --artifacts artifacts/v1 --port 8001 --instances "$INST" --chunk "$CHUNK" --max-queue "$MAXQ" > "$OUT/engine_colocated.log" 2>&1 &
  ENG=$!; sleep 3
  run_mode colocated --mode remote --engine localhost:8001
  kill $ENG; wait $ENG 2>/dev/null || true
fi

if ! want remote; then :
elif command -v docker >/dev/null && docker info >/dev/null 2>&1; then
  ENGINE_INSTANCES=$INST ENGINE_CHUNK=$CHUNK ENGINE_MAX_QUEUE=$MAXQ docker compose up -d --build engine
  sleep 5
  run_mode remote --mode remote --engine localhost:8001
  docker compose logs engine > "$OUT/engine_remote.log" 2>&1 || true
  docker compose down
else
  echo "docker not running: skipped the remote (container) topology"
fi

$PY - "$OUT" <<'EOF'
import json, glob, os, sys, statistics as st
from collections import defaultdict
runs = defaultdict(list)
for f in glob.glob(os.path.join(sys.argv[1], "*_rps*_rep*.json")):
    r = json.load(open(f)); runs[(r["label"], r["offered_rps"])].append(r)
rows = []
for (lab, rps), rs in runs.items():
    med = lambda f: round(st.median(f(r) for r in rs), 1)
    rows.append((lab, rps, len(rs), med(lambda r: r["achieved_rps"]), sum(r["errors"] for r in rs), med(lambda r: r["fallback_pct"]),
                 med(lambda r: r["client_ms"]["p50"]), med(lambda r: r["client_ms"]["p99"]), med(lambda r: r["server_stage_p50_ms"]["inference"])))
print(f"\n{'topology':10s} {'rps':>5s} {'reps':>4s} {'achieved':>8s} {'errors':>6s} {'fallback%':>9s} {'p50 ms':>7s} {'p99 ms':>7s} {'infer p50':>9s}")
for r in sorted(rows, key=lambda x: (x[1], x[0])):
    print(f"{r[0]:10s} {r[1]:5.0f} {r[2]:4d} {r[3]:8.1f} {r[4]:6d} {r[5]:9.1f} {r[6]:7.1f} {r[7]:7.1f} {r[8]:9.1f}")
json.dump([dict(zip(["topology","rps","repeats","achieved_rps","errors","fallback_pct","p50_ms","p99_ms","inference_p50_ms"], r)) for r in rows],
          open(os.path.join(sys.argv[1], "summary.json"), "w"), indent=1)
EOF
echo "results in $OUT"
