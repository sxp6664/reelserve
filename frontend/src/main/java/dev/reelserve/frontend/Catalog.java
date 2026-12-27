package dev.reelserve.frontend;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;

/** Everything the workflow needs from the published artifact: embeddings, popularity, genres, titles. */
public final class Catalog {
    public final int dim, users, items, genres;
    final float[] userEmb, itemEmb, logpop, genresNorm, userProfile;
    final int[] itemIds;
    final String[] titles;

    public Catalog(Path artifactDir) throws IOException {
        Map<String, Npy> f = Npy.loadNpz(artifactDir.resolve("features.npz"));
        Npy u = f.get("user_emb"), i = f.get("item_emb"), g = f.get("genres_norm");
        users = u.rows(); dim = u.cols(); items = i.rows(); genres = g.cols();
        userEmb = u.data; itemEmb = i.data; logpop = f.get("logpop").data; genresNorm = g.data; userProfile = f.get("user_profile").data;
        List<String> lines = Files.readAllLines(artifactDir.resolve("items.tsv"), StandardCharsets.UTF_8);
        itemIds = new int[items]; titles = new String[items];
        for (int k = 0; k < items; k++) {
            String[] p = lines.get(k).split("\t", 2);
            itemIds[k] = Integer.parseInt(p[0]); titles[k] = p.length > 1 ? p[1] : "";
        }
    }

    public float[] user(int u) {
        float[] v = new float[dim]; System.arraycopy(userEmb, u * dim, v, 0, dim); return v;
    }

    /** Top-n items by dot product with the user's embedding (brute force; the catalog is small). */
    public int[] retrieve(int u, int n) {
        n = Math.min(n, items);
        float[] q = user(u);
        float[] s = new float[items];
        for (int i = 0; i < items; i++) {
            float acc = 0; int o = i * dim;
            for (int d = 0; d < dim; d++) acc += itemEmb[o + d] * q[d];
            s[i] = acc;
        }
        // partial selection: min-heap of size n
        java.util.PriorityQueue<Integer> heap = new java.util.PriorityQueue<>(n, (a, b) -> Float.compare(s[a], s[b]));
        for (int i = 0; i < items; i++) {
            if (heap.size() < n) heap.add(i);
            else if (s[i] > s[heap.peek()]) { heap.poll(); heap.add(i); }
        }
        int[] top = new int[heap.size()];
        for (int k = top.length - 1; k >= 0; k--) top[k] = heap.poll();
        return top;
    }

    /** Retrieval scores (user . item) for the given candidates: the fallback ranking when inference is unavailable. */
    public float[] retrievalScores(int u, int[] cand) {
        float[] q = user(u), s = new float[cand.length];
        for (int r = 0; r < cand.length; r++) {
            float a = 0; int o = cand[r] * dim;
            for (int d = 0; d < dim; d++) a += itemEmb[o + d] * q[d];
            s[r] = a;
        }
        return s;
    }

    /** Candidate features [n, dim+2]: item embedding, log popularity, genre cosine with the user (same as ml/model.py). */
    public float[] features(int u, int[] cand) {
        int w = dim + 2; float[] x = new float[cand.length * w];
        for (int r = 0; r < cand.length; r++) {
            int i = cand[r], o = r * w;
            System.arraycopy(itemEmb, i * dim, x, o, dim);
            x[o + dim] = logpop[i];
            float c = 0; int gi = i * genres, gu = u * genres;
            for (int g = 0; g < genres; g++) c += genresNorm[gi + g] * userProfile[gu + g];
            x[o + dim + 1] = c;
        }
        return x;
    }
}
