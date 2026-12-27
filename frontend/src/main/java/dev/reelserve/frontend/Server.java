package dev.reelserve.frontend;

import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;

import java.io.IOException;
import java.net.InetSocketAddress;
import java.net.URI;
import java.nio.charset.StandardCharsets;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.concurrent.Executors;

/**
 * Workflow service: GET /recommend?user=U&k=20&n=200 runs retrieval -> features -> inference -> top-k,
 * and returns the items with a per-stage latency breakdown. GET /metrics, GET /health.
 */
public final class Server {
    private final Catalog cat;
    private final Scorer scorer;
    private final Stats stats = new Stats(20000);
    private final Config cfg;
    RowTitler titler;                       // LLM step for /page (null until configured)
    private java.io.BufferedWriter captureOut;   // traffic capture: one JSON line per request
    private final long startNanos = System.nanoTime();
    private final Stats pageStats = new Stats(20000);

    Server(Config cfg, Catalog cat, Scorer scorer) { this.cfg = cfg; this.cat = cat; this.scorer = scorer; }

    public static void main(String[] args) throws Exception {
        if (args.length > 0 && args[0].equals("selftest")) { SelfTest.main(args); return; }
        Config cfg = new Config(args);
        Catalog cat = new Catalog(cfg.artifacts);
        Scorer scorer = Scorer.create(cfg, cat);
        Server s = new Server(cfg, cat, scorer);
        s.titler = new RowTitler(cfg.artifacts.resolve("taste.tsv"), cat.users,
                cfg.llm ? new LlmClient(cfg.llmUrl, cfg.llmModel, 24) : null, cfg.llmDeadlineMs, 10_000,
                cfg.llmMode.equals("async"), cfg.llmWorkers, cfg.llmQueue);
        s.recommend(0, 10, Math.min(200, cat.items));            // warm-up
        if (!cfg.capture.isEmpty()) {
            s.captureOut = java.nio.file.Files.newBufferedWriter(java.nio.file.Path.of(cfg.capture), StandardCharsets.UTF_8);
            Runtime.getRuntime().addShutdownHook(new Thread(() -> { try { s.captureOut.close(); } catch (IOException ignored) {} }));
        }
        HttpServer http = HttpServer.create(new InetSocketAddress(cfg.port), 1024);
        http.setExecutor(Executors.newVirtualThreadPerTaskExecutor());
        http.createContext("/recommend", s::handleRecommend);
        http.createContext("/metrics", s::handleMetrics);
        http.createContext("/page", s::handlePage);
        http.createContext("/health", ex -> send(ex, 200, "{\"ok\":true,\"scorer\":\"" + scorer.name() + "\"}"));
        http.start();
        System.out.println("[frontend] http://localhost:" + cfg.port + "  " + cfg + "  scorer=" + scorer.name()
                + "  users=" + cat.users + " items=" + cat.items);
    }

    /** Ranked row: candidate indices in rank order, their scores, the fallback reason (null if none), stage timings. */
    record Ranked(int[] items, float[] scores, String fallback, Map<String, Double> timing, Map<String, Double> engine) {}

    /** One request through the whole workflow. Returns the response JSON. */
    String recommend(int user, int k, int n) throws Exception {
        Ranked r = rank(user, k, n);
        StringBuilder sb = new StringBuilder(256 + 80 * k);
        sb.append("{\"user\":").append(user).append(",\"scorer\":\"").append(scorer.name()).append("\",\"candidates\":")
          .append(r.timing.get("candidates").intValue()).append(",\"fallback\":").append(r.fallback == null ? "false" : "true");
        if (r.fallback != null) sb.append(",\"fallback_reason\":\"").append(esc(r.fallback)).append('"');
        sb.append(",\"items\":"); items(sb, r);
        sb.append(",\"timing_ms\":{"); timing(sb, r); sb.append("}}");
        return sb.toString();
    }

    private void items(StringBuilder sb, Ranked r) {
        sb.append('[');
        for (int j = 0; j < r.items.length; j++) {
            int i = r.items[j];
            if (j > 0) sb.append(',');
            sb.append("{\"id\":").append(cat.itemIds[i]).append(",\"title\":\"").append(esc(cat.titles[i]))
              .append("\",\"score\":").append(Math.round(r.scores[j] * 1e4) / 1e4).append('}');
        }
        sb.append(']');
    }

    private static void timing(StringBuilder sb, Ranked r) {
        boolean first = true;
        for (var e : r.timing.entrySet()) {
            if (e.getKey().equals("candidates")) continue;
            if (!first) sb.append(','); first = false;
            sb.append('"').append(e.getKey()).append("\":").append(e.getValue());
        }
        for (var e : r.engine.entrySet()) sb.append(",\"engine_").append(e.getKey()).append("\":").append(Math.round(e.getValue() * 100) / 100.0);
    }

    Ranked rank(int user, int k, int n) throws Exception {
        long t0 = System.nanoTime();
        int[] cand = cat.retrieve(user, n);
        long t1 = System.nanoTime();
        float[] x = cat.features(user, cand);
        long t2 = System.nanoTime();
        Map<String, Double> extra = new LinkedHashMap<>();
        float[] sc;
        String fallback = null;
        try {
            sc = scorer.score(cat.user(user), x, cand.length, extra);
        } catch (Exception e) {                          // deadline, overload or engine down: degrade, don't fail
            Throwable c = e.getCause() != null ? e.getCause() : e;
            fallback = c.getClass().getSimpleName() + ": " + String.valueOf(c.getMessage()).split("\n")[0];
            sc = cat.retrievalScores(user, cand);
            stats.fallback();
        }
        final float[] s = sc;
        long t3 = System.nanoTime();
        Integer[] order = new Integer[cand.length];
        for (int i = 0; i < order.length; i++) order[i] = i;
        java.util.Arrays.sort(order, (a, b) -> Float.compare(s[b], s[a]));
        long t4 = System.nanoTime();
        int m = Math.min(k, order.length);
        int[] top = new int[m]; float[] topS = new float[m];
        for (int r = 0; r < m; r++) { top[r] = cand[order[r]]; topS[r] = s[order[r]]; }
        Map<String, Double> timing = new LinkedHashMap<>();
        timing.put("candidates", (double) cand.length);
        timing.put("retrieve", ms(t0, t1)); timing.put("features", ms(t1, t2)); timing.put("inference", ms(t2, t3));
        timing.put("rank", ms(t3, t4)); timing.put("total", ms(t0, t4));
        stats.add((t4 - t0) / 1e6);
        return new Ranked(top, topS, fallback, timing, extra);
    }

    /** A home-page row: the ranked items plus an LLM-written title (deadline + fallback + cache). */
    String page(int user, int k, int n) throws Exception {
        long t0 = System.nanoTime();
        Ranked r = rank(user, k, n);
        String[] names = new String[r.items.length];
        for (int j = 0; j < names.length; j++) names[j] = cat.titles[r.items[j]];
        RowTitler.Title t = titler.title(user, names);
        double total = ms(t0, System.nanoTime());
        pageStats.add(total);
        StringBuilder sb = new StringBuilder(512 + 80 * k);
        sb.append("{\"user\":").append(user).append(",\"row\":{\"title\":\"").append(esc(t.text())).append("\",\"title_source\":\"")
          .append(esc(t.source())).append("\",\"items\":");
        items(sb, r);
        sb.append("},\"ranking_fallback\":").append(r.fallback == null ? "false" : "true")
          .append(",\"timing_ms\":{"); timing(sb, r);
        sb.append(",\"title\":").append(t.ms()).append(",\"page_total\":").append(total).append("}}");
        return sb.toString();
    }

    private void handlePage(HttpExchange ex) throws IOException {
        Map<String, String> q = query(ex.getRequestURI());
        capture("/page", q);
        try {
            int user = Integer.parseInt(q.getOrDefault("user", "0"));
            if (user < 0 || user >= cat.users) { send(ex, 400, "{\"error\":\"user must be 0.." + (cat.users - 1) + "\"}"); return; }
            int k = Integer.parseInt(q.getOrDefault("k", "10")), n = Integer.parseInt(q.getOrDefault("n", "500"));
            send(ex, 200, page(user, k, Math.max(1, n)));
        } catch (Exception e) {
            pageStats.error();
            send(ex, 500, "{\"error\":\"" + esc(String.valueOf(e)) + "\"}");
        }
    }

    /** Record a request (path, user, k, n, arrival time) for later replay. */
    private void capture(String path, Map<String, String> q) {
        if (captureOut == null) return;
        int u, k, n;
        try {                                    // record only well-formed requests (numbers only, nothing injected)
            u = Integer.parseInt(q.getOrDefault("user", "0")); k = Integer.parseInt(q.getOrDefault("k", "0"));
            n = Integer.parseInt(q.getOrDefault("n", "0"));
        } catch (NumberFormatException e) { return; }
        if (u < 0 || u >= cat.users) return;      // invalid requests are answered but not recorded
        String line = "{\"t_ms\":" + Math.round((System.nanoTime() - startNanos) / 1e5) / 10.0 + ",\"path\":\"" + path + "\",\"user\":"
                + u + ",\"k\":" + k + ",\"n\":" + n + "}\n";
        synchronized (this) { try { captureOut.write(line); } catch (IOException ignored) {} }
    }

    private void handleRecommend(HttpExchange ex) throws IOException {
        Map<String, String> q = query(ex.getRequestURI());
        capture("/recommend", q);
        try {
            int user = Integer.parseInt(q.getOrDefault("user", "0"));
            if (user < 0 || user >= cat.users) { send(ex, 400, "{\"error\":\"user must be 0.." + (cat.users - 1) + "\"}"); return; }
            int k = Integer.parseInt(q.getOrDefault("k", "20")), n = Integer.parseInt(q.getOrDefault("n", "200"));
            send(ex, 200, recommend(user, k, Math.max(1, n)));
        } catch (Exception e) {
            stats.error();
            send(ex, 500, "{\"error\":\"" + esc(String.valueOf(e)) + "\"}");
        }
    }

    private void handleMetrics(HttpExchange ex) throws IOException {
        if (query(ex.getRequestURI()).containsKey("reset")) stats.reset();
        if (captureOut != null) synchronized (this) { captureOut.flush(); }
        String j = stats.json();
        if (titler != null) j = j.substring(0, j.length() - 1) + "," + titler.metricsJson() + ",\"page\":" + pageStats.json() + "}";
        if (scorer instanceof LimitedScorer l)
            j = j.substring(0, j.length() - 1) + ",\"client_limit\":" + l.limit() + ",\"client_inflight\":" + l.inflight()
                    + ",\"client_rejected_total\":" + l.rejected() + "}";
        send(ex, 200, j);
    }

    static Map<String, String> query(URI u) {
        Map<String, String> m = new HashMap<>();
        if (u.getRawQuery() != null) for (String p : u.getRawQuery().split("&")) {
            String[] kv = p.split("=", 2); m.put(kv[0], kv.length > 1 ? kv[1] : "");
        }
        return m;
    }

    static void send(HttpExchange ex, int code, String body) throws IOException {
        byte[] b = body.getBytes(StandardCharsets.UTF_8);
        ex.getResponseHeaders().set("Content-Type", "application/json");
        ex.sendResponseHeaders(code, b.length);
        try (var os = ex.getResponseBody()) { os.write(b); }
    }

    static double ms(long a, long b) { return Math.round((b - a) / 1e4) / 100.0; }

    static String esc(String s) {
        StringBuilder sb = new StringBuilder(s.length());
        for (char c : s.toCharArray()) {
            if (c == '"' || c == '\\') sb.append('\\').append(c);
            else if (c < 0x20) sb.append(String.format("\\u%04x", (int) c));
            else sb.append(c);
        }
        return sb.toString();
    }
}
