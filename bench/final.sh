#!/usr/bin/env bash
# Final benchmark: every experiment in the README, with repeats, in one run (~30 min). Keep the Mac awake,
# Docker and Ollama running, and other apps closed.
set -euo pipefail
cd "$(dirname "$0")/.."
LOG=results/final_$(date +%Y%m%d_%H%M).txt; mkdir -p results
{
echo "### machine"; sysctl -n machdep.cpu.brand_string hw.memsize; sw_vers -productVersion; java -version 2>&1 | head -1
echo "### 1/5 topology: 4 topologies, 20-200 req/s, 3 runs each"
bench/topology.sh "20 50 100 150 200" 5000 20 3
echo "### 2/5 overload: 1-instance engine, 300-600 req/s, with and without the client limit, 2 runs each"
MODES=colocated INSTANCES=1 bench/topology.sh "300 400 500 600" 6298 20 2
LIMIT=off MODES=colocated INSTANCES=1 bench/topology.sh "300 400 500 600" 6298 20 2
echo "### 3/5 LLM step: sync vs async"
bench/llm.sh 60 2
echo "### 4/5 shadow comparison"
bench/shadow.sh 100 30
echo "### 5/5 chart"
.venv/bin/python bench/plot_topology.py "$(ls -td results/topology_* | sed -n 3p)"
} 2>&1 | tee "$LOG"
echo "full log: $LOG"
