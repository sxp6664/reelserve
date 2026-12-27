package dev.reelserve.frontend;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;
import java.util.concurrent.CompletableFuture;

/** Minimal client for an OpenAI-compatible chat API (Ollama, vLLM, ...). No JSON library: one request shape. */
public final class LlmClient {
    private final HttpClient http = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(2)).build();
    private final URI url;
    private final String model;
    private final int maxTokens;

    public LlmClient(String baseUrl, String model, int maxTokens) {
        this.url = URI.create(baseUrl.replaceAll("/+$", "") + "/chat/completions");
        this.model = model; this.maxTokens = maxTokens;
    }

    public String model() { return model; }

    /** Async chat call; completes with the assistant's text or exceptionally. */
    public CompletableFuture<String> chat(String system, String user, Duration timeout) {
        String body = "{\"model\":" + q(model) + ",\"temperature\":0.7,\"max_tokens\":" + maxTokens + ",\"stream\":false,"
                + "\"messages\":[{\"role\":\"system\",\"content\":" + q(system) + "},{\"role\":\"user\",\"content\":" + q(user) + "}]}";
        HttpRequest req = HttpRequest.newBuilder(url).timeout(timeout).header("Content-Type", "application/json")
                .POST(HttpRequest.BodyPublishers.ofString(body)).build();
        return http.sendAsync(req, HttpResponse.BodyHandlers.ofString()).thenApply(r -> {
            if (r.statusCode() != 200) throw new IllegalStateException("LLM HTTP " + r.statusCode());
            return content(r.body());
        });
    }

    /** JSON string literal. */
    static String q(String s) { return "\"" + Server.esc(s) + "\""; }

    /** Extract choices[0].message.content from an OpenAI-style response. */
    static String content(String json) {
        int k = json.indexOf("\"content\"");
        if (k < 0) throw new IllegalStateException("no content in LLM response");
        int i = json.indexOf('"', json.indexOf(':', k) + 1);
        StringBuilder sb = new StringBuilder();
        for (int j = i + 1; j < json.length(); j++) {
            char c = json.charAt(j);
            if (c == '"') return sb.toString();
            if (c == '\\' && j + 1 < json.length()) {
                char e = json.charAt(++j);
                switch (e) {
                    case 'n' -> sb.append('\n'); case 't' -> sb.append('\t'); case 'r' -> sb.append('\r');
                    case 'b' -> sb.append('\b'); case 'f' -> sb.append('\f');
                    case 'u' -> { sb.append((char) Integer.parseInt(json.substring(j + 1, j + 5), 16)); j += 4; }
                    default -> sb.append(e);
                }
            } else sb.append(c);
        }
        throw new IllegalStateException("unterminated content string");
    }
}
