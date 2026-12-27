package dev.reelserve.frontend;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

/** In-process ranker in plain Java: x = standardise(concat(user*emb, cand)); relu(x W1 + b1) W2 + b2. */
public final class JavaMlpScorer implements Scorer {
    private final float[] w1, b1, w2, mu, sd;
    private final float b2;
    private final int f, h, dim, chunk;
    private final ExecutorService pool;

    public JavaMlpScorer(Path rankerNpz, int instances, int chunk) throws Exception {
        Map<String, Npy> z = Npy.loadNpz(rankerNpz);
        Npy W1 = z.get("W1");
        f = W1.rows(); h = W1.cols(); dim = (f - 2) / 2;
        w1 = W1.data; b1 = z.get("b1").data; w2 = z.get("W2").data; b2 = z.get("b2").data[0];
        mu = z.get("mu").data; sd = z.get("sd").data;
        this.chunk = chunk;
        pool = Executors.newFixedThreadPool(instances, r -> { Thread t = new Thread(r, "mlp-instance"); t.setDaemon(true); return t; });
    }

    @Override public String name() { return "java (in-process)"; }

    private void run(float[] user, float[] cand, int from, int to, float[] out) {
        int w = dim + 2; float[] x = new float[f]; float[] hid = new float[h];
        for (int r = from; r < to; r++) {
            int o = r * w;
            for (int d = 0; d < dim; d++) x[d] = cand[o + d] * user[d];
            System.arraycopy(cand, o, x, dim, w);
            for (int k = 0; k < f; k++) x[k] = (x[k] - mu[k]) / sd[k];
            System.arraycopy(b1, 0, hid, 0, h);
            for (int k = 0; k < f; k++) {
                float xv = x[k]; int row = k * h;
                for (int j = 0; j < h; j++) hid[j] += xv * w1[row + j];
            }
            float s = b2;
            for (int j = 0; j < h; j++) if (hid[j] > 0) s += hid[j] * w2[j];
            out[r] = s;
        }
    }

    @Override
    public float[] score(float[] user, float[] cand, int n, Map<String, Double> extra) throws Exception {
        float[] out = new float[n];
        List<Future<?>> fs = new ArrayList<>();
        for (int s = 0; s < n; s += chunk) {
            int from = s, to = Math.min(n, s + chunk);
            fs.add(pool.submit(() -> run(user, cand, from, to, out)));
        }
        for (Future<?> fu : fs) fu.get();
        extra.put("chunks", (double) fs.size());
        return out;
    }

    @Override public void close() { pool.shutdownNow(); }
}
