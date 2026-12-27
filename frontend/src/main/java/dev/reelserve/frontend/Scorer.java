package dev.reelserve.frontend;

import java.util.Map;

/**
 * The inference step. Three topologies from Netflix's Dec 2026 post, switched by config, not by code:
 *   java   - in-process, pure Java MLP           (embedded library)
 *   onnx   - in-process, ONNX Runtime via JNI     (their original JNI path)
 *   remote - KServe V2 gRPC to the inference engine; "co-located" vs "remote" is only the address
 */
public interface Scorer extends AutoCloseable {
    /** user [dim], candidates [n * (dim+2)] row-major -> scores [n]. Engine-side timings go into {@code extra}. */
    float[] score(float[] user, float[] candidates, int n, Map<String, Double> extra) throws Exception;

    String name();

    @Override default void close() throws Exception {}

    static Scorer create(Config c, Catalog cat) throws Exception {
        Scorer s = createRaw(c, cat);
        // remote calls get a client-side adaptive concurrency limit: start 16, between 1 and 256, x0.9 on a bad sample,
        // "good" = answered within half the deadline
        if (c.mode.equals("remote") && c.limit.equals("adaptive")) s = new LimitedScorer(s, 16, 1, 256, 0.9, Math.max(1, c.deadlineMs / 2));
        return s;
    }

    private static Scorer createRaw(Config c, Catalog cat) throws Exception {
        return switch (c.mode) {
            case "java" -> new JavaMlpScorer(c.artifacts.resolve("ranker.npz"), c.instances, c.chunk);
            // the two adapters below need external libraries; loaded by name so the core compiles without them
            case "onnx" -> (Scorer) Class.forName("dev.reelserve.frontend.OnnxScorer")
                    .getConstructor(java.nio.file.Path.class, int.class, int.class, int.class)
                    .newInstance(c.artifacts.resolve("ranker.onnx"), cat.dim, c.instances, c.chunk);
            case "remote" -> (Scorer) Class.forName("dev.reelserve.frontend.KServeScorer")
                    .getConstructor(String.class, int.class, long.class)
                    .newInstance(c.engine, cat.dim, c.deadlineMs);
            default -> throw new IllegalArgumentException("mode must be java | onnx | remote, got " + c.mode);
        };
    }
}
