#!/usr/bin/env python3
"""KServe V2 (Open Inference Protocol) gRPC inference server for the ranker.

usage: python engine/server.py --artifacts artifacts/v1 --port 8001 --instances 8 --chunk 8000
Any KServe V2 client works (Triton's tritonclient, KServe's, or ours in Java).
"""
import argparse, asyncio, os, sys, time
from collections import deque

import grpc
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "gen"))
import grpc_predict_v2_pb2 as pb  # noqa: E402  (generated: make proto)
import grpc_predict_v2_pb2_grpc as pbg  # noqa: E402
from runtime import Runtime, from_bytes, to_bytes  # noqa: E402

MODEL = "ranker"


class Service(pbg.GRPCInferenceServiceServicer):
    def __init__(self, rt, max_inflight, max_queue, deadline_aware=True):
        self.rt = rt
        self.sem = asyncio.Semaphore(max_inflight)
        self.max_inflight, self.max_queue, self.deadline_aware = max_inflight, max_queue, deadline_aware
        self.waiting = 0; self.inflight = 0
        self.shed = 0; self.shed_deadline = 0; self.skipped_late = 0
        self.work_ms = None                          # running average of one request's compute (ms of instance time)
        self.lat = deque(maxlen=5000); self.n = 0; self.errors = 0

    async def ServerLive(self, req, ctx):
        return pb.ServerLiveResponse(live=True)

    async def ServerReady(self, req, ctx):
        return pb.ServerReadyResponse(ready=True)

    async def ModelReady(self, req, ctx):
        return pb.ModelReadyResponse(ready=req.name == MODEL)

    async def ServerMetadata(self, req, ctx):
        return pb.ServerMetadataResponse(name="reelserve-engine", version="0.1", extensions=[])

    async def ModelMetadata(self, req, ctx):
        d = self.rt.dim; T = pb.ModelMetadataResponse.TensorMetadata
        return pb.ModelMetadataResponse(
            name=MODEL, versions=[self.rt.manifest["version"]], platform=self.rt.backend_name,
            inputs=[T(name="user", datatype="FP32", shape=[1, d]), T(name="candidates", datatype="FP32", shape=[-1, d + 2])],
            outputs=[T(name="score", datatype="FP32", shape=[-1, 1])])

    @staticmethod
    def _tensor(req, i, t):
        if req.raw_input_contents:
            return from_bytes(req.raw_input_contents[i], t.datatype, list(t.shape))
        return np.asarray(t.contents.fp32_contents, np.float32).reshape(list(t.shape))

    async def ModelInfer(self, req, ctx):
        t0 = time.perf_counter()
        if req.model_name != MODEL:
            await ctx.abort(grpc.StatusCode.NOT_FOUND, f"unknown model {req.model_name}")
        if self.sem.locked() and self.waiting >= self.max_queue:   # hard cap: fail fast instead of queueing
            self.shed += 1
            await ctx.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, "engine overloaded: queue full")
        remaining = ctx.time_remaining() if self.deadline_aware else None   # seconds left on the caller's deadline
        if remaining is not None and self.work_ms is not None:
            # expected finish = the work queued ahead of us plus our own, drained by the runtime's model instances
            ahead = self.waiting + self.inflight
            expected_s = self.work_ms / 1e3 * (ahead + 1) / self.rt.instances
            if expected_s > remaining:
                self.shed_deadline += 1
                await ctx.abort(grpc.StatusCode.RESOURCE_EXHAUSTED,
                                f"would miss deadline: expected {1e3 * expected_s:.0f} ms, {1e3 * remaining:.0f} ms left")
        try:
            ins = {t.name: self._tensor(req, i, t) for i, t in enumerate(req.inputs)}
            self.waiting += 1
            try:
                await self.sem.acquire()
            finally:
                self.waiting -= 1
            self.inflight += 1
            try:                                                   # bound in-flight requests (back-pressure)
                if self.deadline_aware and self.work_ms is not None:
                    left = ctx.time_remaining()
                    if left is not None and left * 1e3 < self.work_ms / self.rt.instances:   # cannot finish in time: skip
                        self.skipped_late += 1
                        await ctx.abort(grpc.StatusCode.DEADLINE_EXCEEDED, "deadline too close to start compute")
                t1 = time.perf_counter()
                scores, tm = await asyncio.get_running_loop().run_in_executor(None, self.rt.infer, ins["user"], ins["candidates"])
                ms = tm["compute_ms_sum"]
                self.work_ms = ms if self.work_ms is None else 0.9 * self.work_ms + 0.1 * ms
            finally:
                self.inflight -= 1
                self.sem.release()
        except (KeyError, ValueError) as e:
            self.errors += 1
            await ctx.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))
        P = pb.InferParameter
        out = pb.ModelInferResponse(model_name=MODEL, model_version=self.rt.manifest["version"], id=req.id,
                                    outputs=[pb.ModelInferResponse.InferOutputTensor(name="score", datatype="FP32", shape=list(scores.shape))],
                                    raw_output_contents=[to_bytes(scores)])
        total = 1e3 * (time.perf_counter() - t0)
        for k, v in {"server_ms": total, "admission_wait_ms": 1e3 * (t1 - t0), "pool_queue_ms": tm["queue_ms_max"],
                     "compute_ms": tm["compute_ms_sum"], "chunks": float(tm["chunks"])}.items():
            out.parameters[k].CopyFrom(P(double_param=v))
        self.lat.append(total); self.n += 1
        if self.n % 500 == 0:
            a = np.array(self.lat)
            print(f"[engine] {self.n} req  server p50 {np.percentile(a, 50):.1f} ms  p99 {np.percentile(a, 99):.1f} ms  errors {self.errors}  shed(queue) {self.shed}  shed(deadline) {self.shed_deadline}  skipped-late {self.skipped_late}", flush=True)
        return out


async def serve(a):
    rt = Runtime(a.artifacts, instances=a.instances, chunk=a.chunk, backend=a.backend, intra_threads=a.intra_threads)
    opts = [("grpc.max_receive_message_length", 64 << 20), ("grpc.max_send_message_length", 64 << 20)]
    server = grpc.aio.server(options=opts)
    pbg.add_GRPCInferenceServiceServicer_to_server(Service(rt, a.max_inflight, a.max_queue, deadline_aware=not a.no_deadline_shedding), server)
    server.add_insecure_port(f"{a.host}:{a.port}")
    await server.start()
    print(f"[engine] KServe V2 gRPC on {a.host}:{a.port}  model={MODEL} v={rt.manifest['version']}  backend={rt.backend_name}  "
          f"instances={a.instances} chunk={a.chunk} max_inflight={a.max_inflight} max_queue={a.max_queue} deadline_shedding={not a.no_deadline_shedding}", flush=True)
    await server.wait_for_termination()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default="artifacts/v1")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--instances", type=int, default=4, help="model instances (parallel workers)")
    ap.add_argument("--chunk", type=int, default=8000, help="candidates per engine call")
    ap.add_argument("--intra-threads", dest="intra_threads", type=int, default=1)
    ap.add_argument("--max-inflight", dest="max_inflight", type=int, default=16)
    ap.add_argument("--max-queue", dest="max_queue", type=int, default=32, help="requests allowed to wait; beyond this, reject at once")
    ap.add_argument("--no-deadline-shedding", dest="no_deadline_shedding", action="store_true",
                    help="only the queue cap sheds load (the previous behaviour), for A/B comparison")
    ap.add_argument("--backend", default="auto", choices=["auto", "onnx", "numpy"])
    asyncio.run(serve(ap.parse_args()))
