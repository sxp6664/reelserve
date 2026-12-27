package dev.reelserve.frontend;

import java.nio.file.Path;

/** Settings from --key value arguments, then REELSERVE_KEY environment variables, then defaults. */
public final class Config {
    public final Path artifacts;
    public final int port, instances, chunk;
    public final String mode, engine;
    public final long deadlineMs;
    public final String limit;
    public final String llmUrl, llmModel;
    public final boolean llm;
    public final long llmDeadlineMs;
    public final String llmMode;
    public final int llmWorkers, llmQueue;
    public final String capture;        // file to record incoming requests to (empty = off)          // adaptive | off (client-side concurrency limit for remote mode)

    public Config(String[] args) {
        artifacts = Path.of(get(args, "artifacts", "../artifacts/v1"));
        port = Integer.parseInt(get(args, "port", "8080"));
        mode = get(args, "mode", "java");
        engine = get(args, "engine", "localhost:8001");
        instances = Integer.parseInt(get(args, "instances", "4"));
        chunk = Integer.parseInt(get(args, "chunk", "8000"));
        deadlineMs = Long.parseLong(get(args, "deadline-ms", "100"));
        limit = get(args, "limit", "adaptive");
        llm = !get(args, "llm", "on").equals("off");
        llmUrl = get(args, "llm-url", "http://localhost:11434/v1");
        llmModel = get(args, "llm-model", "llama3.2:3b");
        llmDeadlineMs = Long.parseLong(get(args, "llm-deadline-ms", "1500"));
        llmMode = get(args, "llm-mode", "async");
        llmWorkers = Integer.parseInt(get(args, "llm-workers", "1"));
        llmQueue = Integer.parseInt(get(args, "llm-queue", "64"));
        capture = get(args, "capture", "");
    }

    private static String get(String[] a, String key, String def) {
        for (int i = 0; i + 1 < a.length; i++) if (a[i].equals("--" + key)) return a[i + 1];
        String env = System.getenv("REELSERVE_" + key.toUpperCase().replace('-', '_'));
        return env != null ? env : def;
    }

    @Override public String toString() {
        return "mode=" + mode + " engine=" + engine + " instances=" + instances + " chunk=" + chunk + " deadline_ms=" + deadlineMs + " limit=" + limit + " llm=" + (llm ? llmModel + " " + llmMode + (llmMode.equals("sync") ? "@" + llmDeadlineMs + "ms" : " workers=" + llmWorkers + " queue=" + llmQueue) : "off") + " artifacts=" + artifacts;
    }
}
