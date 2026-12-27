#!/usr/bin/env python3
"""Open-loop load generator for the KServe V2 engine.

Open loop = requests are sent on a fixed schedule whether or not earlier ones finished, so queueing
shows up in the latency (a closed-loop client hides it). Reports client p50/p90/p99, achieved rate,
errors, and the engine's own breakdown (admission wait, pool queue, compute).

usage: python bench/loadgen.py --rps 50 --seconds 30 --candidates 20000 --out results/run1.json
"""
import argparse, asyncio, json, os, sys, time

import grpc
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "engine")); sys.path.insert(0, os.path.join(HERE, "..", "engine", "gen"))
import grpc_predict_v2_pb2 as pb  # noqa: E402
import grpc_predict_v2_pb2_grpc as pbg  # noqa: E402
from runtime import to_bytes  # noqa: E402


def build_requests(art, n_cand, k=32, seed=0):
    z = np.load(os.path.join(art, "features.npz"))
    X, Y, lp, Gn, prof = z["user_emb"], z["item_emb"], z["logpop"], z["genres_norm"], z["user_profile"]
    rng = np.random.default_rng(seed); reqs = []
    for _ in range(k):
        u = int(rng.integers(len(X))); items = rng.integers(0, len(Y), n_cand)      # with repetition if n_cand > items
        cand = np.hstack([Y[items], lp[items, None], (Gn[items] @ prof[u])[:, None]]).astype(np.float32)
        user = X[u][None].astype(np.float32)
        I = pb.ModelInferRequest.InferInputTensor
        reqs.append(pb.ModelInferRequest(model_name="ranker", inputs=[
            I(name="user", datatype="FP32", shape=list(user.shape)), I(name="candidates", datatype="FP32", shape=list(cand.shape))],
            raw_input_contents=[to_bytes(user), to_bytes(cand)]))
    return reqs


async def main(a):
    reqs = build_requests(a.artifacts, a.candidates)
    mb = reqs[0].ByteSize() / 1e6
    ch = grpc.aio.insecure_channel(a.target, options=[("grpc.max_send_message_length", 64 << 20), ("grpc.max_receive_message_length", 64 << 20)])
    stub = pbg.GRPCInferenceServiceStub(ch)
    await stub.ServerReady(pb.ServerReadyRequest(), timeout=10)
    for r in reqs[:3]:
        await stub.ModelInfer(r, timeout=30)                                              # warm-up
    lat, server, errs = [], [], 0
    n = int(a.rps * a.seconds); t_start = time.perf_counter(); tasks = []

    async def one(i):
        nonlocal errs
        t0 = time.perf_counter()
        try:
            resp = await stub.ModelInfer(reqs[i % len(reqs)], timeout=a.timeout)
            lat.append(1e3 * (time.perf_counter() - t0))
            server.append({k: v.double_param for k, v in resp.parameters.items()})
        except grpc.aio.AioRpcError:
            errs += 1
    for i in range(n):
        target = t_start + i / a.rps
        await asyncio.sleep(max(0, target - time.perf_counter()))
        tasks.append(asyncio.create_task(one(i)))
    await asyncio.gather(*tasks)
    wall = time.perf_counter() - t_start
    L = np.array(lat) if lat else np.array([np.nan])
    agg = lambda k: round(float(np.percentile([s[k] for s in server], 50)), 2) if server else None
    res = {"target": a.target, "offered_rps": a.rps, "achieved_rps": round(len(lat) / wall, 2), "requests": n,
           "errors": errs, "error_pct": round(100 * errs / n, 2), "candidates": a.candidates, "payload_mb": round(mb, 2),
           "client_ms": {p: round(float(np.percentile(L, q)), 1) for p, q in (("p50", 50), ("p90", 90), ("p99", 99))},
           "server_p50_ms": {k: agg(k) for k in ("server_ms", "admission_wait_ms", "pool_queue_ms", "compute_ms")},
           "label": a.label}
    print(json.dumps(res, indent=2))
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); json.dump(res, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="localhost:8001")
    ap.add_argument("--artifacts", default="artifacts/v1")
    ap.add_argument("--rps", type=float, default=20)
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--candidates", type=int, default=20000)
    ap.add_argument("--timeout", type=float, default=10)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", default="")
    asyncio.run(main(ap.parse_args()))
