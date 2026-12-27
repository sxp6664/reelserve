package dev.reelserve.frontend;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;

import java.nio.FloatBuffer;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

/** In-process ONNX Runtime through its JNI bindings: the analogue of Netflix's original in-JVM path. */
public final class OnnxScorer implements Scorer {
    private final OrtEnvironment env = OrtEnvironment.getEnvironment();
    private final Path model;
    private final int dim, chunk;
    private final ExecutorService pool;
    private final ThreadLocal<OrtSession> session;

    public OnnxScorer(Path model, int dim, int instances, int chunk) {
        this.model = model; this.dim = dim; this.chunk = chunk;
        pool = Executors.newFixedThreadPool(instances, r -> { Thread t = new Thread(r, "onnx-instance"); t.setDaemon(true); return t; });
        session = ThreadLocal.withInitial(() -> {               // one session (model instance) per worker thread
            try {
                OrtSession.SessionOptions o = new OrtSession.SessionOptions();
                o.setIntraOpNumThreads(1); o.setInterOpNumThreads(1);
                return env.createSession(model.toString(), o);
            } catch (Exception e) { throw new RuntimeException(e); }
        });
    }

    @Override public String name() { return "onnx (in-process, JNI)"; }

    private void run(float[] user, float[] cand, int from, int to, float[] out) throws Exception {
        int w = dim + 2, n = to - from;
        try (OnnxTensor u = OnnxTensor.createTensor(env, FloatBuffer.wrap(user), new long[]{1, dim});
             OnnxTensor c = OnnxTensor.createTensor(env, FloatBuffer.wrap(cand, from * w, n * w).slice(), new long[]{n, w});
             OrtSession.Result r = session.get().run(Map.of("user", u, "candidates", c))) {
            float[][] s = (float[][]) r.get(0).getValue();
            for (int i = 0; i < n; i++) out[from + i] = s[i][0];
        }
    }

    @Override
    public float[] score(float[] user, float[] cand, int n, Map<String, Double> extra) throws Exception {
        float[] out = new float[n];
        List<Future<?>> fs = new ArrayList<>();
        for (int s = 0; s < n; s += chunk) {
            int from = s, to = Math.min(n, s + chunk);
            fs.add(pool.submit(() -> { run(user, cand, from, to, out); return null; }));
        }
        for (Future<?> f : fs) f.get();
        extra.put("chunks", (double) fs.size());
        return out;
    }

    @Override public void close() { pool.shutdownNow(); }
}
