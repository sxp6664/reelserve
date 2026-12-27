.PHONY: setup proto train test engine bench frontend frontend-test serve topology plot llm shadow final

PY ?= python3

setup:            ## create venv and install deps
	$(PY) -m venv .venv && .venv/bin/pip install -q -r requirements.txt

proto:            ## generate KServe V2 gRPC stubs
	mkdir -p engine/gen && .venv/bin/python -m grpc_tools.protoc -I proto --python_out=engine/gen --grpc_python_out=engine/gen proto/grpc_predict_v2.proto

train:            ## MovieLens latest-small -> artifacts/v1
	.venv/bin/python ml/train.py --dataset ml-latest-small --version v1

test: proto       ## unit + end-to-end gRPC tests
	.venv/bin/python -m pytest -q tests

engine:           ## run the inference engine (KServe V2 gRPC on :8001)
	.venv/bin/python engine/server.py --artifacts artifacts/v1 --instances 8 --chunk 8000

bench:            ## 30 s open-loop load test against the running engine
	.venv/bin/python bench/loadgen.py --rps 20 --seconds 30 --candidates 20000 --out results/week1_baseline.json --label "week1 baseline"

frontend:         ## build the Java workflow service (downloads Gradle 8 wrapper + libraries the first time)
	cd frontend && ( [ -x gradlew ] || gradle wrapper --gradle-version 8.14.3 ) && ./gradlew -q installDist

frontend-test: frontend   ## Java scorers must reproduce Python's scores on golden.npz
	frontend/build/install/reelserve-frontend/bin/reelserve-frontend selftest --artifacts artifacts/v1 --mode java
	frontend/build/install/reelserve-frontend/bin/reelserve-frontend selftest --artifacts artifacts/v1 --mode onnx

serve:            ## Java frontend on :8080 (MODE=java|onnx|remote)
	frontend/build/install/reelserve-frontend/bin/reelserve-frontend --artifacts artifacts/v1 --mode $${MODE:-java}

topology:         ## the four-topology experiment (needs `make frontend`; Docker optional)
	bench/topology.sh "20 50 100 150 200" 5000 20 2

plot:             ## redraw docs/topology_latency.png from the newest results/topology_* run
	.venv/bin/python bench/plot_topology.py

llm:              ## LLM row titles: synchronous (2 s deadline) vs async background generation (needs Ollama + llama3.2:3b)
	bench/llm.sh 60 2

shadow:           ## record traffic, replay it at 1x/2x/4x, compare model v2 (shadow) with v1
	bench/shadow.sh 100 30

final:            ## every experiment with repeats (~30 min); log in results/final_*.txt
	bench/final.sh
