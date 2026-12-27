package dev.reelserve.frontend;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicLong;

/**
 * The LLM step: a short row title for a member's ranked row, written by an LLM from the member's
 * precomputed taste summary and the row's titles. It never blocks the page.
 *
 *   sync  : call the LLM on the request path with a hard deadline; late or bad answers fall back
 *   async : answer at once with a cached title or the template; a small, bounded background pool generates
 *           the missing title and caches it, so the member's next visit gets it (as Netflix's AI Discover
 *           makes generative requests asynchronous)
 */
public final class RowTitler {
    public record Title(String text, String source, double ms) {}   // source: llm | cache | fallback:<reason>

    static final String SYSTEM = "You name rows on a movie streaming home page. Given what a member likes and the movies "
            + "in the row, reply with one catchy row title of at most 6 words. Reply with the title only: no quotes, no explanation.";

    private final LlmClient llm;
    private final long deadlineMs;
    private final String[] topGenres, summaries;
    private final Map<String, String> cache;
    private final boolean async;
    private final ThreadPoolExecutor pool;                 // async generation: few workers, bounded queue
    private final Set<String> pending = ConcurrentHashMap.newKeySet();
    private final Stats genStats = new Stats(5000);        // background LLM call latency
    final AtomicLong calls = new AtomicLong(), llmOk = new AtomicLong(), cacheHits = new AtomicLong(), fallbacks = new AtomicLong(),
            generated = new AtomicLong(), genFailed = new AtomicLong(), dropped = new AtomicLong();

    public RowTitler(Path tasteTsv, int users, LlmClient llm, long deadlineMs, int cacheSize) throws IOException {
        this(tasteTsv, users, llm, deadlineMs, cacheSize, false, 1, 64);
    }

    public RowTitler(Path tasteTsv, int users, LlmClient llm, long deadlineMs, int cacheSize, boolean async, int workers, int queue)
            throws IOException {
        this.llm = llm; this.deadlineMs = deadlineMs; this.async = async;
        pool = async && llm != null ? new ThreadPoolExecutor(workers, workers, 30, TimeUnit.SECONDS, new LinkedBlockingQueue<>(queue),
                r -> { Thread t = new Thread(r, "llm-worker"); t.setDaemon(true); return t; }) : null;
        topGenres = new String[users]; summaries = new String[users];
        List<String> lines = Files.exists(tasteTsv) ? Files.readAllLines(tasteTsv, StandardCharsets.UTF_8) : List.of();
        for (String l : lines) {
            String[] p = l.split("\t", 3);
            int u = Integer.parseInt(p[0]);
            if (u < users) { topGenres[u] = p.length > 1 ? p[1] : ""; summaries[u] = p.length > 2 ? p[2] : ""; }
        }
        cache = Collections.synchronizedMap(new LinkedHashMap<>(1024, 0.75f, true) {
            @Override protected boolean removeEldestEntry(Map.Entry<String, String> e) { return size() > cacheSize; }
        });
    }

    /** Template title from the member's top genres: always available, costs nothing. */
    String fallbackTitle(int user) {
        String g = topGenres[user] == null ? "" : topGenres[user];
        String[] p = g.isEmpty() ? new String[0] : g.split("\\|");
        return p.length >= 2 ? "Because you love " + p[0] + " & " + p[1] : p.length == 1 ? "More " + p[0] + " for you" : "Top picks for you";
    }

    /** One line, no quotes or markdown, at most 60 characters; null if nothing usable is left. */
    static String clean(String raw) {
        if (raw == null) return null;
        String s = raw.strip().split("\\R", 2)[0].strip();
        s = s.replaceAll("^(?i)(row )?title\\s*:\\s*", "").replaceAll("^[\"'*#\\s]+|[\"'*\\s]+$", "").strip();
        if (s.isEmpty() || s.length() > 60) return null;
        return s;
    }

    public Title title(int user, String[] rowTitles) {
        calls.incrementAndGet();
        long t0 = System.nanoTime();
        String key = user + "|" + String.join("|", rowTitles);
        String hit = cache.get(key);
        if (hit != null) { cacheHits.incrementAndGet(); return new Title(hit, "cache", ms(t0)); }
        if (llm == null) { fallbacks.incrementAndGet(); return new Title(fallbackTitle(user), "fallback:llm off", ms(t0)); }
        String prompt = prompt(user, rowTitles);
        if (async) {
            fallbacks.incrementAndGet();
            if (!pending.add(key)) return new Title(fallbackTitle(user), "fallback:pending", ms(t0));
            try {
                pool.execute(() -> generate(key, prompt));
                return new Title(fallbackTitle(user), "fallback:pending", ms(t0));
            } catch (RejectedExecutionException e) {           // queue full: shed, try again on a later visit
                pending.remove(key); dropped.incrementAndGet();
                return new Title(fallbackTitle(user), "fallback:queue full", ms(t0));
            }
        }
        String reason;
        try {
            String text = clean(llm.chat(SYSTEM, prompt, Duration.ofMillis(deadlineMs)).get(deadlineMs, TimeUnit.MILLISECONDS));
            if (text != null) {
                cache.put(key, text); llmOk.incrementAndGet();
                return new Title(text, "llm", ms(t0));
            }
            reason = "unusable output";
        } catch (java.util.concurrent.TimeoutException e) {
            reason = "deadline " + deadlineMs + " ms";
        } catch (Exception e) {
            Throwable c = e.getCause() != null ? e.getCause() : e;
            reason = c.getClass().getSimpleName();
        }
        fallbacks.incrementAndGet();
        return new Title(fallbackTitle(user), "fallback:" + reason, ms(t0));
    }

    private String prompt(int user, String[] rowTitles) {
        return "Member: " + (summaries[user] == null ? "" : summaries[user]) + "\nMovies in the row: "
                + String.join("; ", java.util.Arrays.copyOf(rowTitles, Math.min(6, rowTitles.length)));
    }

    /** Background generation (async mode): a generous timeout, since no page is waiting on it. */
    private void generate(String key, String prompt) {
        long t0 = System.nanoTime();
        try {
            String text = clean(llm.chat(SYSTEM, prompt, Duration.ofSeconds(30)).get(30, TimeUnit.SECONDS));
            if (text != null) { cache.put(key, text); generated.incrementAndGet(); } else genFailed.incrementAndGet();
            genStats.add((System.nanoTime() - t0) / 1e6);
        } catch (Exception e) {
            genFailed.incrementAndGet();
        } finally {
            pending.remove(key);
        }
    }

    int pendingCount() { return pending.size(); }

    String metricsJson() {
        return "\"llm_mode\":\"" + (llm == null ? "off" : async ? "async" : "sync") + "\",\"llm_calls\":" + calls.get()
                + ",\"llm_ok\":" + llmOk.get() + ",\"llm_cache_hits\":" + cacheHits.get() + ",\"llm_fallbacks\":" + fallbacks.get()
                + ",\"llm_pending\":" + pending.size() + ",\"llm_generated\":" + generated.get() + ",\"llm_gen_failed\":" + genFailed.get()
                + ",\"llm_dropped\":" + dropped.get() + ",\"llm_generation\":" + genStats.json();
    }

    private static double ms(long t0) { return Math.round((System.nanoTime() - t0) / 1e4) / 100.0; }
}
