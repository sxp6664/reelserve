# ReelServe

A small, laptop-scale take on how Netflix serves recommendation and LLM models: Java workflow
frontends, a separate inference cluster speaking the Open Inference Protocol (KServe V2) over gRPC,
pluggable engines, and latency measured the way production teams measure it.

Built after reading Netflix's *Inference in Netflix's Model Serving: From Classical ML to LLMs*
(Netflix Tech Blog, Dec 2026) and *Engineering AI Discover*.

## Architecture

```mermaid
flowchart LR
    C([Client]) -->|"GET /page, /recommend"| F

    subgraph F["Java workflow service"]
        direction TB
        R["Retrieval<br/>ALS top-N"] --> X["Features<br/>[N, D+2]"]
        X --> L{"Adaptive<br/>concurrency limit"}
        L -->|over limit| FB["Fallback:<br/>retrieval order"]
        T["Row title<br/>cache → template"]
    end

    L -->|"KServe V2 gRPC<br/>raw FP32 tensors<br/>100 ms deadline"| E

    subgraph E["Inference engine (Python)"]
        direction TB
        A["Admission:<br/>queue cap +<br/>deadline-aware shedding"] --> P["Model instance pool<br/>chunked ONNX Runtime"]
    end

    T -.->|"miss: async job"| Q["Bounded background<br/>LLM workers"]
    Q -->|"OpenAI-compatible API"| O["Ollama<br/>llama3.2 3B"]
    Q -.->|"cache title"| T

    TR["Training (offline)<br/>ALS + MLP ranker → ONNX<br/>taste summaries"] -.->|"artifacts/vN"| F
    TR -.-> E
    CAP["--capture"] -.-> RP["replay.py<br/>1×/2×/4×, shadow v2"]
```

The same model can also run **inside** the Java process (pure Java, or ONNX Runtime via JNI), or the engine
can sit in a Docker container: the topology is a config value, so benchmarks compare deployments, not code.

## Highlights

* **Four serving topologies, one codebase**, benchmarked from 20 to 200 req/s on an Apple M4 (3 runs each, zero
  errors): co-located gRPC costs about 1 ms over in-process ONNX (5.2 vs 3.9 ms median at 200 req/s).
* **Overload handled at the caller:** a client-side adaptive concurrency limit (AIMD, after Netflix's
  concurrency-limits) cut median latency at 600 req/s from 99 to 43 ms, p99 from 150 to 55 ms, answered
  fallbacks in 3 ms, and let the engine serve more (52 → 78 % of requests).
* **LLM off the request path:** asynchronous row-title generation keeps pages at 2 ms instead of 2 s, and every
  second visit gets the LLM title.
* **Shadow comparison on replayed traffic:** two model versions equal offline (recall@20 0.121 vs 0.123) put the
  same film first only 9 % of the time.
* **Honest negatives, measured:** a learned re-ranker that does not beat ALS at this data size, and a
  deadline-aware engine that still queues near saturation, are reported with their evidence.
* **Correctness first:** Java and ONNX scorers reproduce Python's scores to within 2×10⁻⁶; 10 automated tests,
  including an A/B test of load shedding.

## Status

| Week | Piece | State |
|---|---|---|
| 1 | Two-stage recommender (ALS retrieval + MLP ranker → ONNX), KServe V2 gRPC engine, open-loop load generator | done |
| 2 | Java workflow service (retrieval → features → inference → top-k, per-stage timings); four topologies switched by config; load shedding, per-request deadline and fallback; topology benchmark | done |
| 3–4 | LLM step: offline taste summaries, `/page` with an LLM-written row title (Ollama, OpenAI-compatible API); sync mode (hard deadline + template fallback) and async mode (instant page, bounded background generation, cache); output cleaning | done |
| 4 | Async generation (instant page, enhanced page later) | |
| 5 | Deadline-aware shedding + client-side adaptive concurrency limit; traffic capture (`--capture`) and open-loop replay at any speed | done |
| 6 | Shadow comparison of a candidate model on replayed production traffic (latency + ranking agreement) | done |

## Quick start (macOS / Linux)

```bash
make setup proto        # venv + deps + gRPC stubs
make test               # unit + end-to-end gRPC tests
make train              # MovieLens latest-small (~1 MB download) -> artifacts/v1
make engine             # terminal 1: inference engine on :8001
make bench              # terminal 2: 30 s open-loop load test -> results/week1_baseline.json

make frontend           # Java service (Gradle 8 wrapper + gRPC + ONNX Runtime, first build downloads them)
make frontend-test      # Java scorers reproduce Python's scores on golden.npz
make serve              # Java frontend on :8080   (MODE=onnx / MODE=remote also)
curl "localhost:8080/recommend?user=1&k=10&n=2000"
curl "localhost:8080/page?user=1"          # ranked row + LLM-written title (needs Ollama; --llm off for template titles)
make topology           # java vs onnx vs co-located vs remote (Docker), 20-200 rps, 2 runs each
make plot               # redraw docs/topology_latency.png from the newest run
make llm                # LLM row titles: sync (2 s deadline) vs async background generation (Ollama, llama3.2:3b)
make shadow             # record traffic, replay at 1x/2x/4x, compare candidate model v2 against v1
```

## Repository layout

| Path | What it is |
|---|---|
| `ml/` | MovieLens loading, ALS retrieval, MLP ranker (numpy) with ONNX export, training and offline evaluation |
| `engine/` | KServe V2 gRPC inference engine: instance pool, chunking, queue cap, deadline-aware shedding; Dockerfile |
| `frontend/` | Java service: retrieval, features, four scorers, adaptive limit, fallback, LLM row titles, capture |
| `proto/` | Open Inference Protocol (KServe V2) gRPC definition |
| `bench/` | Load generators (gRPC, HTTP, LLM), topology / overload / LLM / shadow experiments, replay, plots |
| `tests/` | Unit and end-to-end tests (Python); `selftest` for the Java scorers |

## Design notes

* **Ranker training uses the candidate set it will reorder.** Positives are held-out interactions that
  retrieval surfaced; negatives are other retrieved items. Training against random negatives teaches the
  ranker that "looks like a retrieved item" means negative, and it then anti-ranks at serving time.
* **One embedding basis.** The ranker is trained on validation-time ALS item embeddings; serving keeps those
  item vectors and folds users in on their full history. Separate ALS fits are not aligned.
* **Feature standardisation lives inside the ONNX graph**, so the serving contract stays raw features.
* **Open-loop load**: requests fire on a schedule regardless of completions, so queueing shows up in p99.
* **Latency breakdown** returned per request: admission wait, instance-pool queue, compute (engine) and
  retrieve / features / inference / rank (frontend).
* **One codebase, four topologies.** The inference step is an interface; the topology is a config value, as
  in Netflix's design, so the benchmark compares deployments, not code.
* **The LLM never blocks the page.** Taste summaries are computed offline (as Netflix does with its member
  model), the LLM call has a hard deadline, late or unusable answers fall back to a template title, model
  output is cleaned before display, and titles are cached per member and row.
* **Cross-language golden test.** Training writes fixed inputs and reference scores; the Java scorers must
  reproduce them (pure Java matches Python to 1e-6).

## Results

All numbers from real runs on an Apple M4 (16 GB, macOS 15.7, Java 21), MovieLens latest-small. Full log of the final run: `make final`.

### 1. Four ways to run the same model

![Topology benchmark](docs/topology_latency.png)

Each request ranks 5,000 candidates. Open-loop load, 15 s warm-up per topology, then 20 s per load level,
**3 runs each** (400–4,000 requests per point). **No request returned an error in any run.** Remote mode uses
the client-side adaptive limit (section 2), so requests the engine cannot take in time get the ALS ranking.

| At 200 requests/s | Median | p99 (3 runs) | Fallback |
|---|---|---|---|
| In-process ONNX Runtime (JNI) | 3.9 ms | 4.4 / 4.7 / 5.5 ms | 0 % |
| Co-located gRPC (localhost) | 5.2 ms | 7.2 / 7.1 / 7.4 ms | 0 % |
| In-process pure Java | 9.1 ms | 10.3 / 10.4 / 10.2 ms | 0 % |
| Remote gRPC (Docker, 4 CPUs) | 35.9 ms | 69 / 75 / 70 ms | 27 % (answered in ~3 ms) |

* **The network hop is cheap.** Co-located gRPC adds about 1.1–1.3 ms over in-process ONNX at 100–200 req/s,
  as Netflix reports for its own remote path.
* **The Docker engine saturates past 100 req/s** (0.8 % fallback at 150, 27 % at 200). On macOS, Docker adds a
  virtual machine boundary: a single co-located engine instance handles 400 req/s, so the limit here is the
  transport into the VM, not compute. Before the client limit existed, the same engine at 200 req/s fell back on
  98 % of requests after waiting out the 100 ms deadline (median 104 ms).
* **Pure Java has rare tail spikes**: one p99 of 705 ms in 15 runs, likely garbage collection from the ~700 KB of
  arrays each request allocates; not yet confirmed with GC logs.
* **At low load everything is slower** (all topologies at 20 req/s) because the M4 lowers its clock speed when
  lightly used.

### 2. Overload: let the caller shed load

The first benchmark showed the remote engine collapsing under load: requests queued until their deadline.
Three fixes, each measured:

1. **Queue cap** in the engine (reject when 32 requests wait).
2. **Deadline-aware admission** in the engine: reject a request at once if the queued work ahead of it cannot
   finish before the caller's gRPC deadline. On a flooded 1-instance engine (64 requests, 30 ms deadline,
   3 runs) timeouts fell from 43–52 to 0–2. But near saturation the single Python process becomes the queue
   itself, so even rejections waited in line (fallback p50 66–81 ms at 500–600 req/s).
3. **Client-side adaptive concurrency limit** in the Java frontend (AIMD, after Netflix's open-source
   concurrency-limits library): the frontend caps its in-flight calls, raises the cap on fast answers, cuts it on
   slow ones, and above the cap falls back without calling the engine.

| Co-located engine, 1 instance, 600 req/s (overloaded), 2 runs each | No client limit | Adaptive limit |
|---|---|---|
| Median latency | 99 ms | **43 ms** |
| p99 latency | 150 ms | **55 ms** |
| Served by the model (not fallback) | 52 % | **78 %** |
| Fallback answer, median latency (per run) | 104 / 17 ms | **3.1 / 3.0 ms** |

Shedding at the caller made fallbacks fast *and* let the engine serve more, because it stopped spending work on
requests that were going to time out. At 500 req/s the limit halved both the median (35 vs 70 ms) and the p99
(56 vs 105 ms).

### 3. The LLM step must be asynchronous

`/page` adds a row title written by llama3.2 (3B, Ollama, on the M4) from the member's offline taste summary
and the row's films, e.g. *"Galactic Quests for the Young"*, *"Dark Desires and Twisted Fates"*. 60 members
visit twice at 2 requests/s:

| Two runs | Page latency, median | LLM title, 1st visit | LLM title, 2nd visit |
|---|---|---|---|
| Synchronous, 2 s deadline | 2,003 ms | 5 % | 12–32 % |
| **Asynchronous, 1 background worker** | **2.0–2.2 ms** | 0 % (template) | **100 %** |
| Asynchronous, 2 background workers | 2.1–2.2 ms | 0 % (template) | **100 %** |

* One title takes 0.7–0.8 s when generated alone (median 711 and 773 ms in the two runs). Synchronous requests
  hit the model concurrently and slow each other past any page-friendly deadline, so pages waited the full 2 s
  and still mostly got the template.
* Asynchronous mode answers at once with a cached title or the template, queues generation on a bounded
  background pool, and serves the LLM title on the next visit: all 60 generated, none failed or dropped, in both runs.
* Two workers share the M4's GPU (1.2–1.4 s per call each) and finish the queue only 1.2–1.5× sooner: the
  local GPU, not the worker count, is the limit.
* This is the design Netflix describes for AI Discover: generative requests are asynchronous and the app shows
  a "thinking" state until the page is ready.

### 4. Shadow comparison: equal offline, very different online

`--capture` records production traffic; `bench/replay.py` replays it open-loop at any speed and can send every
request to a candidate version as a shadow. 30 s of traffic (3,000 requests) on v1 (32-dim embeddings) replayed
against v2 (64-dim):

| | v1 (production) | v2 (candidate) |
|---|---|---|
| Offline recall@20, ALS retrieval | 0.121 | 0.123 |
| Latency p50, replay at 1× / 2× / 4× | 2.7 / 2.6 / 2.7 ms | 3.2 / 3.2 / 3.1 ms |
| Errors | 0 | 0 |

On the same replayed requests the two versions put the **same film first only 9 % of the time**, and their top-10
lists overlap by **31 %** (rank correlation on shared items 0.12). Offline they look equal; switching would change
most of what members see. Replay kept the requested rate exactly (100 / 200 / 400 req/s), so the same
recording also serves as a load test.

### 5. The learned re-ranker did not beat ALS (yet)

| Ranking on held-out interactions | recall@20 |
|---|---|
| Popularity | 0.077 |
| ALS retrieval | **0.121** |
| ALS + MLP re-ranker | 0.103 |

With 609 users the re-ranker trains on about 2,250 positives. Checks on held-out users ruled out
train/serve skew: the ranker is weak by itself. Adding the retrieval score, a linear skip path and weight decay,
or blending ALS with the ranker by a validated weight, came no closer than noise to ALS
(0.122 vs 0.125 on fresh users). At this scale ALS already captures the signal; the two-stage pipeline stays as
the serving workload, and a larger dataset (MovieLens-25M) is the next test for the re-ranker.

Reproduce from a fresh clone: `make setup proto`, `make train`, `make frontend`, `make topology`, `make plot`, `make llm`.

Code: MIT licence. Data: MovieLens (GroupLens, F. M. Harper & J. A. Konstan, 2015), downloaded by `make train`, not included. Model serving design follows public Netflix Tech Blog posts; this is an independent project.
