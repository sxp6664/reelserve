#!/usr/bin/env python3
"""Train retrieval (ALS) + ranker (MLP), evaluate, and publish the two artifacts the serving stack loads:
   artifacts/<version>/ranker.onnx (+ ranker.npz)  -> inference engine
   artifacts/<version>/features.npz + items.json    -> workflow frontend (embeddings, popularity, genres, titles)

usage: python ml/train.py                    # MovieLens latest-small (downloads ~1 MB)
       python ml/train.py --dataset synthetic
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data, model


def recall_at(rank_fn, test, train_by_u, n_items, k=20, users=None):
    test_by_u = {}
    for u, i in test:
        test_by_u.setdefault(u, set()).add(i)
    us = [u for u in test_by_u if users is None or u in users]
    hits = tot = 0
    for u in us:
        top = rank_fn(u, train_by_u.get(u, np.array([], int)))[:k]
        hits += len(test_by_u[u] & set(top.tolist())); tot += min(len(test_by_u[u]), k)
    return hits / max(tot, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ml-latest-small", choices=["ml-latest-small", "ml-25m", "synthetic"])
    ap.add_argument("--dim", type=int, default=32)
    ap.add_argument("--retrieve", type=int, default=200, help="candidates passed from retrieval to the ranker")
    ap.add_argument("--version", default="v1")
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--regs", type=float, nargs="+", default=[1.0, 10.0, 50.0])
    ap.add_argument("--alphas", type=float, nargs="+", default=[5.0, 20.0])
    a = ap.parse_args()
    t0 = time.time()
    D = data.synthetic() if a.dataset == "synthetic" else data.load(a.dataset)
    tr, te, nU, nI, G = D["train"], D["test"], D["n_users"], D["n_items"], D["genres"]
    print(f"{a.dataset}: {nU} users, {nI} items, {len(tr)} train / {len(te)} test positives")

    pop = np.bincount(tr[:, 1], minlength=nI).astype(np.float32); logpop = np.log1p(pop)
    Gn = G / (np.linalg.norm(G, axis=1, keepdims=True) + 1e-9)
    prof = model.user_genre_profile(tr, nU, G)
    train_by_u = {}
    for u, i in tr:
        train_by_u.setdefault(u, []).append(i)
    train_by_u = {u: np.array(v) for u, v in train_by_u.items()}

    # validation split inside train: last 15% of each user's train positives (tr is time-ordered per user)
    order = np.arange(len(tr)); uu = tr[:, 0]
    first = np.r_[0, np.flatnonzero(np.diff(uu)) + 1]; sizes = np.diff(np.r_[first, len(tr)])
    pos_in_user = order - np.repeat(first, sizes)
    is_val = pos_in_user >= np.ceil(np.repeat(sizes, sizes) * 0.85)
    fit, val = tr[~is_val], tr[is_val]
    fit_by_u = {}
    for u, i in fit:
        fit_by_u.setdefault(u, []).append(i)
    fit_by_u = {u: np.array(v) for u, v in fit_by_u.items()}

    # 1) tune ALS on validation recall@20
    best = None
    for reg in a.regs:
        for alpha in a.alphas:
            Xv, Yv = model.als(fit, nU, nI, d=a.dim, reg=reg, alpha=alpha, seed=a.seed)
            r = recall_at(lambda u, s: model.retrieve(Xv, Yv, u, a.retrieve, s), val, fit_by_u, nI)
            print(f"  ALS reg={reg:<5} alpha={alpha:<4} val recall@20={r:.4f}")
            if best is None or r > best[0]:
                best = (r, reg, alpha, Xv, Yv)
    _, reg, alpha, Xv, Yv = best
    print(f"  chosen ALS reg={reg} alpha={alpha}")

    # 2) ranker trained on held-out (validation) positives, with features from the ALS model that never saw them;
    rng = np.random.default_rng(a.seed)
    #    examples come from the candidate set the ranker will actually reorder at serving time:
    #    positive = retrieved AND held out; negative = retrieved, not held out (up to 8 per positive)
    U, I, L = [], [], []
    val_by_u = {}
    for u, i in val:
        val_by_u.setdefault(u, set()).add(i)
    for u, pos in val_by_u.items():
        cands = model.retrieve(Xv, Yv, u, a.retrieve, fit_by_u.get(u, np.array([], int)))
        hit = [c for c in cands if c in pos]
        if not hit:
            continue
        miss = [c for c in cands if c not in pos]
        miss = rng.choice(miss, size=min(len(miss), 8 * len(hit)), replace=False)
        for i in hit: U.append(u); I.append(int(i)); L.append(1)
        for i in miss: U.append(u); I.append(int(i)); L.append(0)
    U, I, L = np.array(U), np.array(I), np.array(L, np.float32)
    popv = np.bincount(fit[:, 1], minlength=nI).astype(np.float32); logpopv = np.log1p(popv)
    profv = model.user_genre_profile(fit, nU, G)
    cand = np.hstack([Yv[I], logpopv[I, None], (Gn[I] * profv[U]).sum(1, keepdims=True)]).astype(np.float32)
    print(f"  ranker examples: {int(L.sum())} positives, {int((1 - L).sum())} negatives")
    rk = model.Ranker(a.dim, seed=a.seed).fit(Xv[U], cand, L, epochs=a.epochs, seed=a.seed)

    # 3) serving embeddings: keep the item basis the ranker learned (Yv), fold in users on their full train history
    Y = Yv; X = model.fold_in_users(tr, nU, Y, reg=reg, alpha=alpha)

    def by_pop(u, seen):
        s = pop.copy(); s[seen] = -np.inf; return np.argsort(-s)

    def by_als(u, seen):
        return model.retrieve(X, Y, u, a.retrieve, seen)

    def by_two_stage(u, seen):
        c = model.retrieve(X, Y, u, a.retrieve, seen)
        s = rk.forward(X[u][None], model.candidate_features(Y, logpop, Gn, prof[u], c)).ravel()
        return c[np.argsort(-s)]

    res = {name: round(recall_at(f, te, train_by_u, nI), 4)
           for name, f in [("popularity", by_pop), ("als_retrieval", by_als), ("als+ranker", by_two_stage)]}
    print("recall@20 on held-out last 20% of each user:", res)

    out = os.path.join(a.out, a.version); os.makedirs(out, exist_ok=True)
    rk.save_npz(os.path.join(out, "ranker.npz"))
    try:
        rk.to_onnx(os.path.join(out, "ranker.onnx")); onnx_ok = True
    except ImportError:
        onnx_ok = False; print("  (onnx not installed: skipped ranker.onnx; the engine will use ranker.npz)")
    np.savez(os.path.join(out, "features.npz"), user_emb=X, item_emb=Y, logpop=logpop, genres_norm=Gn, user_profile=prof)
    json.dump({"item_ids": [int(i) for i in D["item_ids"]], "titles": D["titles"], "genre_names": D["genre_names"]},
              open(os.path.join(out, "items.json"), "w"))
    with open(os.path.join(out, "items.tsv"), "w") as f:                    # simple format for the Java frontend
        for iid, t in zip(D["item_ids"], D["titles"]):
            f.write(f"{int(iid)}\t{str(t).replace(chr(9), ' ').replace(chr(10), ' ')}\n")
    # per-user taste summary, computed offline (keeps this work off the request path), for the LLM row titles
    Gc = G.astype(np.float32); names = D["genre_names"]; titles = D["titles"]
    with open(os.path.join(out, "taste.tsv"), "w") as f:
        for u in range(nU):
            items = train_by_u.get(u, np.array([], int))
            counts = Gc[items].sum(0) if len(items) else np.zeros(len(names))
            top = [names[g] for g in np.argsort(-counts)[:3] if counts[g] > 0]
            fav = [str(titles[i]) for i in items[-3:][::-1]]                     # most recent liked titles
            summary = (f"Loves {', '.join(top)}." if top else "New member.") + (f" Recently enjoyed: {'; '.join(fav)}." if fav else "")
            clean = lambda x: x.replace("\t", " ").replace("\n", " ")
            f.write(f"{u}\t{'|'.join(top)}\t{clean(summary)}\n")
    # golden vector: fixed inputs and the reference scores, so other languages can check they score identically
    g = np.random.default_rng(123)
    gu = X[0][None].astype(np.float32)
    gc = np.hstack([Y[:257], logpop[:257, None], g.random((257, 1))]).astype(np.float32)
    np.savez(os.path.join(out, "golden.npz"), user=gu, candidates=gc, score=rk.forward(gu, gc).astype(np.float32))
    manifest = {"model": "ranker", "version": a.version, "dataset": a.dataset, "dim": a.dim,
                "inputs": {"user": ["FP32", [1, a.dim]], "candidates": ["FP32", [-1, a.dim + 2]]},
                "outputs": {"score": ["FP32", [-1, 1]]}, "recall@20": res, "als": {"reg": reg, "alpha": alpha}, "onnx": onnx_ok,
                "trained_s": round(time.time() - t0, 1)}
    json.dump(manifest, open(os.path.join(out, "manifest.json"), "w"), indent=2)
    print(f"published {out}/ in {manifest['trained_s']} s")


if __name__ == "__main__":
    main()
