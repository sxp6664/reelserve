"""Two-stage recommender, numpy only:
  1. retrieval: implicit-feedback ALS (Hu, Koren & Volinsky 2008) -> user/item embeddings, top-K by dot product
  2. ranking:   small MLP over (user, candidate) features, exported to ONNX for the inference engine

Ranker contract (what the serving frontend sends, KServe V2 tensors):
  user       FP32 [1, D]       user embedding
  candidates FP32 [N, D+2]     per candidate: item embedding (D), log popularity, genre cosine(user, item)
  -> score   FP32 [N, 1]       relevance logit
Inside the model: x = standardise(concat(user * item_emb, candidates)) -> Dense(H) -> ReLU -> Dense(1)
"""
import numpy as np


# ------------------------------------------------------------------ retrieval
def als(train, n_users, n_items, d=32, reg=0.1, alpha=20.0, iters=10, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 0.01, (n_users, d)).astype(np.float32)
    Y = rng.normal(0, 0.01, (n_items, d)).astype(np.float32)
    by_u = [[] for _ in range(n_users)]; by_i = [[] for _ in range(n_items)]
    for u, i in train:
        by_u[u].append(i); by_i[i].append(u)
    by_u = [np.array(v, int) for v in by_u]; by_i = [np.array(v, int) for v in by_i]
    I = reg * np.eye(d, dtype=np.float32)

    def solve(A, B, rows):
        BtB = B.T @ B
        for r, idx in enumerate(rows):
            if len(idx) == 0:
                continue
            Bi = B[idx]
            M = BtB + alpha * (Bi.T @ Bi) + I                 # Yt Cu Y = YtY + Yt(Cu-I)Y with c = 1 + alpha
            A[r] = np.linalg.solve(M, (1 + alpha) * Bi.sum(0))
    for _ in range(iters):
        solve(X, Y, by_u); solve(Y, X, by_i)
    return X, Y


def fold_in_users(train, n_users, Y, reg=0.1, alpha=20.0):
    """One ALS half-step: user vectors for (possibly longer) histories against FIXED item embeddings Y,
    so items stay in the basis the ranker was trained on."""
    d = Y.shape[1]; X = np.zeros((n_users, d), np.float32)
    by_u = [[] for _ in range(n_users)]
    for u, i in train:
        by_u[u].append(i)
    YtY = Y.T @ Y; I = reg * np.eye(d, dtype=np.float32)
    for u, idx in enumerate(by_u):
        if idx:
            Yi = Y[np.array(idx)]
            X[u] = np.linalg.solve(YtY + alpha * (Yi.T @ Yi) + I, (1 + alpha) * Yi.sum(0))
    return X


def retrieve(X, Y, user, k, exclude=None):
    s = Y @ X[user]
    if exclude is not None and len(exclude):
        s[exclude] = -np.inf
    top = np.argpartition(-s, k)[:k]
    return top[np.argsort(-s[top])]


# ------------------------------------------------------------------ features
def user_genre_profile(train, n_users, G):
    P = np.zeros((n_users, G.shape[1]), np.float32)
    np.add.at(P, train[:, 0], G[train[:, 1]])
    return P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-9)


def candidate_features(Y, logpop, Gn, profile_u, items):
    """[N, D+2]: item embedding, log popularity, genre cosine with the user. The frontend computes this."""
    return np.hstack([Y[items], logpop[items, None], (Gn[items] @ profile_u)[:, None]]).astype(np.float32)


# ------------------------------------------------------------------ ranker
class Ranker:
    def __init__(self, d, hidden=64, seed=0):
        rng = np.random.default_rng(seed)
        f = 2 * d + 2
        self.d = d
        self.W1 = (rng.normal(0, 1, (f, hidden)) * np.sqrt(2 / f)).astype(np.float32); self.b1 = np.zeros(hidden, np.float32)
        self.W2 = (rng.normal(0, 1, (hidden, 1)) * np.sqrt(2 / hidden)).astype(np.float32); self.b2 = np.zeros(1, np.float32)
        self.mu = np.zeros(f, np.float32); self.sd = np.ones(f, np.float32)   # feature standardisation (fit on train)

    def _x(self, user, cand):
        return (np.hstack([cand[:, :self.d] * user, cand]) - self.mu) / self.sd

    def forward(self, user, cand):
        """user [1,D] or [N,D] (training), cand [N,D+2] -> logits [N,1]."""
        h = np.maximum(self._x(user, cand) @ self.W1 + self.b1, 0)
        return h @ self.W2 + self.b2

    def fit(self, users, cands, labels, epochs=30, batch=128, lr=2e-3, seed=0, verbose=True):
        rng = np.random.default_rng(seed)
        raw = np.hstack([cands[:, :self.d] * users, cands])
        self.mu = raw.mean(0).astype(np.float32); self.sd = (raw.std(0) + 1e-6).astype(np.float32)
        w_pos = (1 - labels.mean()) / max(labels.mean(), 1e-6)   # balance classes
        P = [self.W1, self.b1, self.W2, self.b2]
        m = [np.zeros_like(p) for p in P]; v = [np.zeros_like(p) for p in P]; t = 0
        for ep in range(epochs):
            order = rng.permutation(len(labels)); tot = 0.0
            for s in range(0, len(order), batch):
                b = order[s:s + batch]; u, c, y = users[b], cands[b], labels[b][:, None]
                x = self._x(u, c); z1 = x @ self.W1 + self.b1; h = np.maximum(z1, 0)
                logit = h @ self.W2 + self.b2; p = 1 / (1 + np.exp(-logit))
                tot += float(-(y * np.log(p + 1e-7) + (1 - y) * np.log(1 - p + 1e-7)).sum())
                wt = np.where(y > 0.5, w_pos, 1.0)
                g = wt * (p - y) / wt.sum()
                gW2 = h.T @ g; gb2 = g.sum(0); gh = (g @ self.W2.T) * (z1 > 0)
                gW1 = x.T @ gh; gb1 = gh.sum(0)
                t += 1
                for k, (p_, g_) in enumerate(zip(P, [gW1, gb1, gW2, gb2])):
                    m[k] = 0.9 * m[k] + 0.1 * g_; v[k] = 0.999 * v[k] + 0.001 * g_ * g_
                    p_ -= lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
            if verbose and (ep + 1) % 5 == 0:
                print(f"  ranker epoch {ep + 1}: log loss {tot / len(labels):.4f}")
        return self

    def save_npz(self, path):
        np.savez(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2, mu=self.mu, sd=self.sd, d=self.d)

    @classmethod
    def load_npz(cls, path):
        z = np.load(path); r = cls.__new__(cls)
        r.W1, r.b1, r.W2, r.b2, r.d = z["W1"], z["b1"], z["W2"], z["b2"], int(z["d"])
        r.mu, r.sd = z["mu"], z["sd"]
        return r

    def to_onnx(self, path):
        """Needs the `onnx` package (pip install onnx). Opset 17, dynamic N."""
        import onnx
        from onnx import TensorProto, helper, numpy_helper as nh
        d = self.d
        init = [nh.from_array(self.W1, "W1"), nh.from_array(self.b1, "b1"), nh.from_array(self.W2, "W2"),
                nh.from_array(self.b2, "b2"), nh.from_array(self.mu, "mu"), nh.from_array(self.sd, "sd_"), nh.from_array(np.array([0], np.int64), "s0"),
                nh.from_array(np.array([d], np.int64), "sd"), nh.from_array(np.array([1], np.int64), "ax1")]
        nodes = [helper.make_node("Slice", ["candidates", "s0", "sd", "ax1"], ["emb"]),
                 helper.make_node("Mul", ["emb", "user"], ["uv"]),
                 helper.make_node("Concat", ["uv", "candidates"], ["xr"], axis=1),
                 helper.make_node("Sub", ["xr", "mu"], ["xc"]),
                 helper.make_node("Div", ["xc", "sd_"], ["x"]),
                 helper.make_node("Gemm", ["x", "W1", "b1"], ["z1"]),
                 helper.make_node("Relu", ["z1"], ["h"]),
                 helper.make_node("Gemm", ["h", "W2", "b2"], ["score"])]
        g = helper.make_graph(nodes, "ranker",
                              [helper.make_tensor_value_info("user", TensorProto.FLOAT, [1, d]),
                               helper.make_tensor_value_info("candidates", TensorProto.FLOAT, ["N", d + 2])],
                              [helper.make_tensor_value_info("score", TensorProto.FLOAT, ["N", 1])], init)
        model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], producer_name="reelserve")
        model.ir_version = 8
        onnx.checker.check_model(model)
        onnx.save(model, path)
