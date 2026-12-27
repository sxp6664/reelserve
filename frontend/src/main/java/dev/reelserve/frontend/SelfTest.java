package dev.reelserve.frontend;

import java.nio.file.Path;
import java.util.HashMap;
import java.util.Map;

/**
 * Cross-language check: the Java scorer(s) must reproduce Python's reference scores on golden.npz,
 * and the Java feature builder must match the training-time formula.
 * usage: selftest --artifacts ../artifacts/v1 [--mode java|onnx|remote] [--engine localhost:8001]
 */
public final class SelfTest {
    public static void main(String[] args) throws Exception {
        String[] rest = java.util.Arrays.copyOfRange(args, 1, args.length);
        Config cfg = new Config(rest);
        Catalog cat = new Catalog(cfg.artifacts);
        Map<String, Npy> g = Npy.loadNpz(cfg.artifacts.resolve("golden.npz"));
        float[] user = g.get("user").data, cand = g.get("candidates").data, ref = g.get("score").data;
        int n = g.get("candidates").rows();
        int fails = 0;
        try (Scorer s = Scorer.create(cfg, cat)) {
            float[] got = s.score(user, cand, n, new HashMap<>());
            double maxErr = 0;
            for (int i = 0; i < n; i++) maxErr = Math.max(maxErr, Math.abs(got[i] - ref[i]));
            boolean ok = maxErr < 1e-3;
            fails += ok ? 0 : 1;
            System.out.printf("%s scorer vs Python on %d golden candidates: max |diff| = %.2e  %s%n", s.name(), n, maxErr, ok ? "OK" : "FAIL");
        }
        // feature builder: genre cosine column for user 0 must lie in [-1, 1] and embedding columns must equal item_emb
        int[] items = {0, 1, 2};
        float[] x = cat.features(0, items);
        boolean featOk = true;
        for (int r = 0; r < items.length; r++) {
            for (int d = 0; d < cat.dim; d++) featOk &= x[r * (cat.dim + 2) + d] == cat.itemEmb[items[r] * cat.dim + d];
            float c = x[r * (cat.dim + 2) + cat.dim + 1]; featOk &= c >= -1.0001f && c <= 1.0001f;
        }
        fails += featOk ? 0 : 1;
        System.out.println("feature builder layout: " + (featOk ? "OK" : "FAIL"));
        int[] top = cat.retrieve(0, 10);
        boolean retOk = top.length == Math.min(10, cat.items);
        float[] q = cat.user(0);
        for (int k = 1; k < top.length; k++) retOk &= dot(cat, top[k - 1], q) >= dot(cat, top[k], q);
        fails += retOk ? 0 : 1;
        System.out.println("retrieval returns sorted top-k: " + (retOk ? "OK" : "FAIL"));
        System.out.println(fails == 0 ? "SELFTEST PASSED" : "SELFTEST FAILED (" + fails + ")");
        if (fails > 0) System.exit(1);
    }

    private static float dot(Catalog c, int i, float[] q) {
        float a = 0; for (int d = 0; d < c.dim; d++) a += c.itemEmb[i * c.dim + d] * q[d]; return a;
    }
}
