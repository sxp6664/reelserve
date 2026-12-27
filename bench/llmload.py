#!/usr/bin/env python3
"""Load test for the LLM step (/page): how often the LLM title makes the deadline, how long the page waits,
and what the cache saves.

Pass 1 asks for each user once (cold cache); pass 2 asks for the same users again (warm cache).
usage: python bench/llmload.py --url http://localhost:8080 --users 60 --rps 2 --label "deadline 1000 ms" --out results/llm_1000.json
"""
import argparse, json, os, random, threading, time, urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor


def pct(v, q):
    v = sorted(v); return round(v[min(len(v) - 1, max(0, int(round(q * len(v))) - 1))], 1) if v else None


def run_pass(a, users):
    res, lock = [], threading.Lock()

    def one(u):
        try:
            d = json.loads(urllib.request.urlopen(f"{a.url}/page?user={u}&k={a.k}&n={a.n}", timeout=30).read())
            src = d["row"]["title_source"].split(":")[0]
            with lock:
                res.append((src, d["timing_ms"]["title"], d["timing_ms"]["page_total"], d["row"]["title"], d["row"]["title_source"]))
        except Exception as e:
            with lock:
                res.append(("error", None, None, str(e)[:60], "error"))
    start = time.perf_counter()
    with ThreadPoolExecutor(64) as pool:
        for i, u in enumerate(users):
            delay = start + i / a.rps - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            pool.submit(one, u)
    src = Counter(r[0] for r in res)
    llm_ms = [r[1] for r in res if r[0] == "llm"]
    page_ms = [r[2] for r in res if r[2] is not None]
    reasons = Counter(r[4] for r in res if r[0] == "fallback")
    return {"requests": len(res), "sources": dict(src), "llm_title_pct": round(100 * src.get("llm", 0) / max(len(res), 1), 1),
            "fallback_reasons": dict(reasons), "llm_title_ms": {"p50": pct(llm_ms, .5), "p95": pct(llm_ms, .95)},
            "page_ms": {"p50": pct(page_ms, .5), "p95": pct(page_ms, .95), "max": max(page_ms) if page_ms else None},
            "examples": [r[3] for r in res if r[0] == "llm"][:5]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--users", type=int, default=60)
    ap.add_argument("--rps", type=float, default=2)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drain-timeout", dest="drain_timeout", type=float, default=300)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    try:
        urllib.request.urlopen(f"{a.url}/page?user=-1", timeout=5)
    except urllib.error.HTTPError as e:
        n_users = int(json.loads(e.read())["error"].split("..")[-1]) + 1
    users = random.Random(a.seed).sample(range(n_users), min(a.users, n_users))
    cold = run_pass(a, users)
    # async mode: wait for the background queue to drain before the second visit
    t0 = time.perf_counter(); drain_s = 0.0
    while time.perf_counter() - t0 < a.drain_timeout:
        m = json.loads(urllib.request.urlopen(f"{a.url}/metrics", timeout=5).read())
        if m.get("llm_pending", 0) == 0:
            break
        time.sleep(0.5)
    drain_s = round(time.perf_counter() - t0, 1)
    out = {"label": a.label, "rps": a.rps, "users": len(users), "cold": cold, "queue_drain_s": drain_s,
           "warm": run_pass(a, users),
           "frontend_metrics": json.loads(urllib.request.urlopen(f"{a.url}/metrics", timeout=5).read())}
    print(json.dumps(out, indent=2))
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); json.dump(out, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
