"""Model runtime: a pool of model instances that scores candidate chunks in parallel.

Mirrors the two knobs Netflix tuned in "Inference in Netflix's Model Serving" (Dec 2026):
  * instances : model instances per pod (they moved 24 -> 32)
  * chunk     : candidates per engine call  (they moved 8,000 -> 6,000)
and reports queue time separately from compute time, since their remote latency was dominated by
queueing and thread contention rather than the network.
"""
import json, os, threading, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

DTYPES = {"FP32": np.float32, "FP64": np.float64, "INT32": np.int32, "INT64": np.int64}
NP2V2 = {np.dtype(v): k for k, v in DTYPES.items()}


def to_bytes(arr):
    return np.ascontiguousarray(arr).tobytes()


def from_bytes(buf, datatype, shape):
    return np.frombuffer(buf, dtype=DTYPES[datatype]).reshape(shape)


class _NumpyBackend:
    def __init__(self, path):
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ml"))
        from model import Ranker
        self.r = Ranker.load_npz(path)

    def __call__(self, user, cand):
        return self.r.forward(user, cand).astype(np.float32)


class _OrtBackend:
    """One onnxruntime session per worker thread (sessions are independent model instances)."""
    def __init__(self, path, intra_threads=1):
        import onnxruntime as ort
        self.ort, self.path, self.intra = ort, path, intra_threads
        self.local = threading.local()

    def _sess(self):
        s = getattr(self.local, "s", None)
        if s is None:
            o = self.ort.SessionOptions(); o.intra_op_num_threads = self.intra; o.inter_op_num_threads = 1
            s = self.local.s = self.ort.InferenceSession(self.path, o, providers=["CPUExecutionProvider"])
        return s

    def __call__(self, user, cand):
        return self._sess().run(["score"], {"user": user, "candidates": cand})[0]


class Runtime:
    def __init__(self, artifact_dir, instances=4, chunk=8000, backend="auto", intra_threads=1):
        self.dir = artifact_dir
        self.manifest = json.load(open(os.path.join(artifact_dir, "manifest.json")))
        self.dim = int(self.manifest["dim"])
        onnx_path = os.path.join(artifact_dir, "ranker.onnx")
        if backend == "auto":
            try:
                import onnxruntime  # noqa: F401
                backend = "onnx" if os.path.exists(onnx_path) else "numpy"
            except ImportError:
                backend = "numpy"
        self.backend_name = backend
        self.model = _OrtBackend(onnx_path, intra_threads) if backend == "onnx" else _NumpyBackend(os.path.join(artifact_dir, "ranker.npz"))
        self.instances, self.chunk = instances, chunk
        self.pool = ThreadPoolExecutor(max_workers=instances, thread_name_prefix="instance")
        # warm every instance
        u = np.zeros((1, self.dim), np.float32); c = np.zeros((4, self.dim + 2), np.float32)
        list(self.pool.map(lambda _: self.model(u, c), range(instances)))

    def infer(self, user, cand):
        """user [1,D], cand [N,D+2] -> (scores [N,1], timings dict in ms)."""
        if user.shape != (1, self.dim) or cand.ndim != 2 or cand.shape[1] != self.dim + 2:
            raise ValueError(f"expected user [1,{self.dim}] and candidates [N,{self.dim + 2}], got {user.shape} {cand.shape}")
        t0 = time.perf_counter()
        starts = list(range(0, len(cand), self.chunk)) or [0]
        waits, computes = [], []

        def run(s, submitted):
            t1 = time.perf_counter(); waits.append(t1 - submitted)
            out = self.model(user, cand[s:s + self.chunk])
            computes.append(time.perf_counter() - t1)
            return out
        futs = [self.pool.submit(run, s, time.perf_counter()) for s in starts]
        scores = np.vstack([f.result() for f in futs]) if len(cand) else np.zeros((0, 1), np.float32)
        total = time.perf_counter() - t0
        return scores, {"total_ms": 1e3 * total, "queue_ms_max": 1e3 * max(waits),
                        "compute_ms_sum": 1e3 * sum(computes), "chunks": len(starts)}

    def close(self):
        self.pool.shutdown(wait=False)
