package dev.reelserve.frontend;

import java.util.Arrays;

/** Rolling window of request latencies (ms) for p50/p90/p99. */
public final class Stats {
    private final double[] buf;
    private long n, errors, fallbacks;

    public Stats(int window) { buf = new double[window]; }

    public synchronized void add(double ms) { buf[(int) (n++ % buf.length)] = ms; }
    public synchronized void error() { errors++; }
    public synchronized void fallback() { fallbacks++; }
    public synchronized void reset() { n = 0; errors = 0; fallbacks = 0; }

    public synchronized String json() {
        int k = (int) Math.min(n, buf.length);
        double[] a = Arrays.copyOf(buf, k); Arrays.sort(a);
        return "{\"requests\":" + n + ",\"errors\":" + errors + ",\"fallbacks\":" + fallbacks + ",\"p50_ms\":" + pct(a, .50) + ",\"p90_ms\":" + pct(a, .90)
                + ",\"p99_ms\":" + pct(a, .99) + "}";
    }

    private static double pct(double[] a, double q) {
        if (a.length == 0) return 0;
        return Math.round(a[(int) Math.min(a.length - 1, Math.ceil(q * a.length) - 1)] * 100) / 100.0;
    }
}
