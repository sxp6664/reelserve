"""End-to-end: start the KServe V2 gRPC engine, check metadata, compare a remote inference with local numpy,
then run a short open-loop load test. Needs grpcio (run on the full install: make test)."""
import json, os, socket, subprocess, sys, tempfile, time
import numpy as np
import pytest

grpc = pytest.importorskip("grpc")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "ml"), os.path.join(ROOT, "engine"), os.path.join(ROOT, "engine", "gen")]
import grpc_predict_v2_pb2 as pb  # noqa: E402
import grpc_predict_v2_pb2_grpc as pbg  # noqa: E402
import model  # noqa: E402
from runtime import from_bytes, to_bytes  # noqa: E402


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


@pytest.fixture(scope="module")
def engine():
    art = tempfile.mkdtemp()
    subprocess.run([sys.executable, os.path.join(ROOT, "ml", "train.py"), "--dataset", "synthetic", "--out", art,
                    "--regs", "50", "--alphas", "5", "--epochs", "10"], check=True, capture_output=True)
    port = free_port()
    proc = subprocess.Popen([sys.executable, os.path.join(ROOT, "engine", "server.py"), "--artifacts", os.path.join(art, "v1"),
                             "--port", str(port), "--instances", "2", "--chunk", "500"])
    ch = grpc.insecure_channel(f"127.0.0.1:{port}"); stub = pbg.GRPCInferenceServiceStub(ch)
    for _ in range(50):
        try:
            if stub.ServerReady(pb.ServerReadyRequest(), timeout=1).ready: break
        except grpc.RpcError:
            time.sleep(0.2)
    yield stub, os.path.join(art, "v1"), port
    proc.terminate(); proc.wait(5)


def test_metadata(engine):
    stub, art, _ = engine
    md = stub.ModelMetadata(pb.ModelMetadataRequest(name="ranker"))
    assert [t.name for t in md.inputs] == ["user", "candidates"] and md.outputs[0].name == "score"


def test_remote_matches_local(engine):
    stub, art, _ = engine
    r = model.Ranker.load_npz(os.path.join(art, "ranker.npz")); d = r.d
    rng = np.random.default_rng(3)
    u = rng.random((1, d)).astype(np.float32); c = rng.random((1234, d + 2)).astype(np.float32)
    I = pb.ModelInferRequest.InferInputTensor
    resp = stub.ModelInfer(pb.ModelInferRequest(model_name="ranker", inputs=[
        I(name="user", datatype="FP32", shape=[1, d]), I(name="candidates", datatype="FP32", shape=[1234, d + 2])],
        raw_input_contents=[to_bytes(u), to_bytes(c)]))
    s = from_bytes(resp.raw_output_contents[0], "FP32", list(resp.outputs[0].shape))
    np.testing.assert_allclose(s, r.forward(u, c), rtol=1e-4, atol=1e-4)
    assert resp.parameters["chunks"].double_param == 3


def test_loadgen_runs(engine):
    _, art, port = engine
    out = os.path.join(tempfile.mkdtemp(), "r.json")
    subprocess.run([sys.executable, os.path.join(ROOT, "bench", "loadgen.py"), "--target", f"127.0.0.1:{port}",
                    "--artifacts", art, "--rps", "10", "--seconds", "2", "--candidates", "2000", "--out", out], check=True)
    res = json.load(open(out))
    assert res["errors"] == 0 and res["achieved_rps"] > 5


def _flood(art, extra_args, n_req=64, n=5000):
    """Start a 1-instance engine, warm it, then send n_req concurrent requests with a deadline of ~4 service times."""
    import concurrent.futures as cf
    port = free_port()
    proc = subprocess.Popen([sys.executable, os.path.join(ROOT, "engine", "server.py"), "--artifacts", art, "--port", str(port),
                             "--instances", "1", "--chunk", "100000", "--max-inflight", "1", "--max-queue", "1000", *extra_args])
    try:
        ch = grpc.insecure_channel(f"127.0.0.1:{port}", options=[("grpc.max_send_message_length", 64 << 20)])
        stub = pbg.GRPCInferenceServiceStub(ch)
        for _ in range(50):
            try:
                if stub.ServerReady(pb.ServerReadyRequest(), timeout=1).ready: break
            except grpc.RpcError:
                time.sleep(0.2)
        d = model.Ranker.load_npz(os.path.join(art, "ranker.npz")).d
        rng = np.random.default_rng(0)
        u = rng.random((1, d)).astype(np.float32); c = rng.random((n, d + 2)).astype(np.float32)
        I = pb.ModelInferRequest.InferInputTensor
        req = pb.ModelInferRequest(model_name="ranker", inputs=[I(name="user", datatype="FP32", shape=[1, d]),
                                   I(name="candidates", datatype="FP32", shape=[n, d + 2])], raw_input_contents=[to_bytes(u), to_bytes(c)])
        for _ in range(5): stub.ModelInfer(req, timeout=10)                 # warm-up sets the service-time estimate
        t = time.perf_counter(); stub.ModelInfer(req, timeout=10); svc = time.perf_counter() - t
        deadline = max(0.03, 4 * svc)

        def call():
            t0 = time.perf_counter()
            try:
                stub.ModelInfer(req, timeout=deadline); return "ok", time.perf_counter() - t0
            except grpc.RpcError as e:
                return e.code().name, time.perf_counter() - t0
        with cf.ThreadPoolExecutor(n_req) as pool:
            res = list(pool.map(lambda _: call(), range(n_req)))
        return res, deadline
    finally:
        proc.terminate(); proc.wait(5)


def test_deadline_aware_shedding_beats_queue_cap(engine):
    """A/B on the same overload: with deadline-aware shedding, requests the engine cannot serve in time are
    rejected early (RESOURCE_EXHAUSTED) instead of timing out (DEADLINE_EXCEEDED), so callers fall back sooner."""
    _, art, _ = engine
    summary = {}
    for name, args in (("queue cap only", ["--no-deadline-shedding"]), ("deadline-aware", [])):
        res, deadline = _flood(art, args)
        codes = [c for c, _ in res]
        unserved = sorted(dt for c, dt in res if c != "ok")
        summary[name] = dict(ok=codes.count("ok"), shed=codes.count("RESOURCE_EXHAUSTED"), timed_out=codes.count("DEADLINE_EXCEEDED"),
                             unserved_median_ms=round(1e3 * unserved[len(unserved) // 2], 1) if unserved else None,
                             deadline_ms=round(1e3 * deadline, 1))
        print(name, summary[name])
    a, b = summary["queue cap only"], summary["deadline-aware"]
    assert b["ok"] > 0 and b["shed"] > 0
    assert b["timed_out"] < a["timed_out"], "deadline-aware shedding should turn timeouts into early rejections"
    assert b["unserved_median_ms"] < a["unserved_median_ms"], "unserved requests should get their answer sooner"
