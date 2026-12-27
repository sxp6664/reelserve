"""Core tests that need only numpy (gRPC/ONNX parts are covered by tests/test_engine_grpc.py on a full install)."""
import os, subprocess, sys, tempfile
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "ml"), os.path.join(ROOT, "engine")]
import data, model  # noqa: E402
from runtime import Runtime, from_bytes, to_bytes  # noqa: E402

ART = tempfile.mkdtemp()


def setup_module():
    subprocess.run([sys.executable, os.path.join(ROOT, "ml", "train.py"), "--dataset", "synthetic", "--out", ART,
                    "--regs", "50", "--alphas", "5", "--epochs", "10"], check=True, capture_output=True)


def test_artifacts_published():
    for f in ("ranker.npz", "features.npz", "items.json", "manifest.json"):
        assert os.path.exists(os.path.join(ART, "v1", f)), f


def test_chunked_parallel_scoring_matches_single_call():
    rt = Runtime(os.path.join(ART, "v1"), instances=3, chunk=700, backend="numpy")
    z = np.load(os.path.join(ART, "v1", "features.npz")); d = rt.dim
    rng = np.random.default_rng(1)
    user = z["user_emb"][5][None].astype(np.float32)
    items = rng.integers(0, len(z["item_emb"]), 5000)
    cand = np.hstack([z["item_emb"][items], z["logpop"][items, None], rng.random((5000, 1))]).astype(np.float32)
    s, tm = rt.infer(user, cand)
    ref = model.Ranker.load_npz(os.path.join(ART, "v1", "ranker.npz")).forward(user, cand)
    assert s.shape == (5000, 1) and tm["chunks"] == 8
    np.testing.assert_allclose(s, ref, rtol=1e-5, atol=1e-5)
    rt.close()


def test_bad_shapes_rejected():
    rt = Runtime(os.path.join(ART, "v1"), instances=1, backend="numpy")
    try:
        rt.infer(np.zeros((1, rt.dim + 1), np.float32), np.zeros((3, rt.dim + 2), np.float32)); assert False
    except ValueError:
        pass
    rt.close()


def test_raw_tensor_roundtrip():
    a = np.random.default_rng(0).random((7, 34)).astype(np.float32)
    np.testing.assert_array_equal(from_bytes(to_bytes(a), "FP32", [7, 34]), a)


def test_two_stage_beats_popularity_on_synthetic():
    import json
    m = json.load(open(os.path.join(ART, "v1", "manifest.json")))
    assert m["recall@20"]["als+ranker"] > m["recall@20"]["popularity"], m["recall@20"]


def test_onnx_matches_numpy_if_available():
    try:
        import onnx, onnxruntime as ort  # noqa: F401
    except ImportError:
        return  # covered on the Mac install
    r = model.Ranker.load_npz(os.path.join(ART, "v1", "ranker.npz"))
    p = os.path.join(ART, "r.onnx"); r.to_onnx(p)
    s = ort.InferenceSession(p, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(2); d = r.d
    u = rng.random((1, d)).astype(np.float32); c = rng.random((100, d + 2)).astype(np.float32)
    np.testing.assert_allclose(s.run(["score"], {"user": u, "candidates": c})[0], r.forward(u, c), rtol=1e-4, atol=1e-4)
