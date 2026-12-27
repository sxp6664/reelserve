"""MovieLens loading (real data on your Mac) and a synthetic generator (for tests)."""
import io, os, urllib.request, zipfile
import numpy as np
import pandas as pd

URLS = {
    "ml-latest-small": "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip",  # 100k ratings, 9.7k movies
    "ml-25m": "https://files.grouplens.org/datasets/movielens/ml-25m.zip",                    # 25M ratings, 62k movies
}


def download(name="ml-latest-small", root="data"):
    path = os.path.join(root, name)
    if not os.path.exists(os.path.join(path, "ratings.csv")):
        os.makedirs(root, exist_ok=True)
        print(f"downloading {name} ...")
        with urllib.request.urlopen(URLS[name]) as r:
            zipfile.ZipFile(io.BytesIO(r.read())).extractall(root)
    return path


def load(name="ml-latest-small", root="data", min_rating=4.0):
    """Implicit feedback: a rating >= min_rating counts as a positive interaction."""
    path = download(name, root)
    r = pd.read_csv(os.path.join(path, "ratings.csv"))
    m = pd.read_csv(os.path.join(path, "movies.csv"))
    r = r[r.rating >= min_rating]
    return _index(r[["userId", "movieId", "timestamp"]].rename(columns={"userId": "user", "movieId": "item"}), m)


def synthetic(n_users=300, n_items=1500, n_genres=12, per_user=40, seed=0):
    """Users like 2 genres; items have 1-3 genres; popularity is Zipf-like."""
    rng = np.random.default_rng(seed)
    item_genres = [rng.choice(n_genres, size=rng.integers(1, 4), replace=False) for _ in range(n_items)]
    pop = 1.0 / np.arange(1, n_items + 1) ** 0.8
    rows = []
    for u in range(n_users):
        likes = set(rng.choice(n_genres, 2, replace=False))
        w = pop * np.array([3.0 if likes & set(g) else 0.3 for g in item_genres])
        items = rng.choice(n_items, size=per_user, replace=False, p=w / w.sum())
        rows += [(u, i, t) for t, i in enumerate(items)]
    r = pd.DataFrame(rows, columns=["user", "item", "timestamp"])
    names = [f"g{g}" for g in range(n_genres)]
    m = pd.DataFrame({"movieId": np.arange(n_items), "title": [f"Item {i}" for i in range(n_items)],
                      "genres": ["|".join(names[g] for g in gs) for gs in item_genres]})
    return _index(r, m)


def _index(r, movies):
    """Dense ids, a per-user time split (last 20% of each user's positives = test), genre matrix."""
    users = np.sort(r.user.unique()); items = np.sort(r.item.unique())
    uix = {u: k for k, u in enumerate(users)}; iix = {i: k for k, i in enumerate(items)}
    r = r.assign(u=r.user.map(uix), i=r.item.map(iix)).sort_values(["u", "timestamp"])
    rank = r.groupby("u").cumcount(); size = r.groupby("u").u.transform("size")
    test = rank >= np.ceil(size * 0.8)
    mv = movies.set_index("movieId").reindex(items)
    genre_names = sorted({g for gs in mv.genres.fillna("") for g in gs.split("|") if g and g != "(no genres listed)"})
    gix = {g: k for k, g in enumerate(genre_names)}
    G = np.zeros((len(items), len(genre_names)), np.float32)
    for k, gs in enumerate(mv.genres.fillna("")):
        for g in gs.split("|"):
            if g in gix: G[k, gix[g]] = 1
    return {"train": r[~test][["u", "i"]].to_numpy(), "test": r[test][["u", "i"]].to_numpy(),
            "n_users": len(users), "n_items": len(items), "genres": G, "genre_names": genre_names,
            "item_ids": items, "titles": mv.title.fillna("").tolist()}
