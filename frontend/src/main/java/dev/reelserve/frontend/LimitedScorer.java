package dev.reelserve.frontend;

import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Client-side adaptive concurrency limit around a (remote) scorer, after the AIMD strategy in Netflix's
 * open-source concurrency-limits library: the caller, not the overloaded server, decides to shed.
 *
 *   - a request is admitted only while in-flight < floor(limit); otherwise it fails at once (no network call),
 *     and the frontend answers with its fallback ranking
 *   - a success faster than the latency target raises the limit additively (+1 per limit's worth of successes)
 *   - a slow success, a timeout or a server rejection cuts it multiplicatively
 */
public final class LimitedScorer implements Scorer {
    /** Thrown when the limit is reached; carries no stack trace, so rejecting is cheap. */
    public static final class LimitExceeded extends Exception {
        LimitExceeded(String m) { super(m, null, false, false); }
    }

    private final Scorer inner;
    private final double minLimit, maxLimit, backoff;
    private final long targetNanos;
    private final AtomicInteger inflight = new AtomicInteger();
    private final AtomicLong rejected = new AtomicLong();
    private double limit;

    public LimitedScorer(Scorer inner, int initialLimit, int minLimit, int maxLimit, double backoff, long targetMs) {
        this.inner = inner; this.limit = initialLimit; this.minLimit = minLimit; this.maxLimit = maxLimit;
        this.backoff = backoff; this.targetNanos = targetMs * 1_000_000L;
    }

    @Override public String name() { return inner.name() + " + adaptive limit"; }

    public synchronized int limit() { return (int) limit; }
    public int inflight() { return inflight.get(); }
    public long rejected() { return rejected.get(); }

    private synchronized void onSample(boolean good) {
        limit = good ? Math.min(maxLimit, limit + 1.0 / limit) : Math.max(minLimit, limit * backoff);
    }

    @Override
    public float[] score(float[] user, float[] cand, int n, Map<String, Double> extra) throws Exception {
        int now = inflight.incrementAndGet();
        if (now > limit()) {
            inflight.decrementAndGet(); rejected.incrementAndGet();
            throw new LimitExceeded("client concurrency limit " + limit() + " reached");
        }
        long t0 = System.nanoTime();
        try {
            float[] s = inner.score(user, cand, n, extra);
            onSample(System.nanoTime() - t0 <= targetNanos);
            return s;
        } catch (Exception e) {
            onSample(false);                       // timeout, overload or error: back off
            throw e;
        } finally {
            inflight.decrementAndGet();
            extra.put("limit", (double) limit());
        }
    }

    @Override public void close() throws Exception { inner.close(); }
}
