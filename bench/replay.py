#!/usr/bin/env python3
"""Replay captured traffic, and compare two model versions on it (shadow comparison).

Replay: requests are re-sent with their recorded spacing, divided by --speed (speed 4 = four times the rate),
open loop. With --shadow, every request also goes to a second frontend (new model version); the tool reports
both sides' latency and how much their answers agree:
  top-1 agreement  share of requests where both put the same item first
  overlap@k        mean share of the top-k items the two lists have in common
  rank correlation mean Spearman correlation over the shared items (1 = same order)

usage: python bench/replay.py --capture results/x/capture.jsonl --primary http://localhost:8080 \
         [--shadow http://localhost:8081] --speed 1 --out results/x/replay_1x.json
"""
import argparse, json, os, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor


def pct(v, q):
    v = sorted(v); return round(v[min(len(v) - 1, max(0, int(round(q * len(v))) - 1))], 2) if v else None


def fetch(base, r, timeout):
    t0 = time.perf_counter()
    try:
        body = json.loads(urllib.request.urlopen(f"{base}{r['path']}?user={r['user']}&k={r['k']}&n={r['n']}", timeout=timeout).read())
        items = body["row"]["items"] if "row" in body else body["items"]
        fb = bool(body.get("fallback") or body.get("ranking_fallback"))
        return 1e3 * (time.perf_counter() - t0), [it["id"] for it in items], fb
    except Exception:
        return None, None, False


def spearman_shared(a, b):
    shared = [x for x in a if x in set(b)]
    if len(shared) < 3:
        return None
    ra = {x: i for i, x in enumerate([x for x in a if x in shared])}
    rb = {x: i for i, x in enumerate([x for x in b if x in shared])}
    n = len(shared); d2 = sum((ra[x] - rb[x]) ** 2 for x in shared)
    return 1 - 6 * d2 / (n * (n * n - 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", required=True)
    ap.add_argument("--primary", default="http://localhost:8080")
    ap.add_argument("--shadow", default="")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=0, help="replay only the first N requests")
    ap.add_argument("--timeout", type=float, default=10)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    reqs = [json.loads(l) for l in open(a.capture) if l.strip()]
    if a.limit:
        reqs = reqs[:a.limit]
    t_first = reqs[0]["t_ms"]
    span_s = (reqs[-1]["t_ms"] - t_first) / 1e3
    res, lock = [], threading.Lock()

    def one(r):
        p = fetch(a.primary, r, a.timeout)
        s = fetch(a.shadow, r, a.timeout) if a.shadow else (None, None, False)
        with lock:
            res.append((r, p, s))

    start = time.perf_counter()
    with ThreadPoolExecutor(256) as pool:
        for r in reqs:
            due = start + (r["t_ms"] - t_first) / 1e3 / a.speed
            d = due - time.perf_counter()
            if d > 0:
                time.sleep(d)
            pool.submit(one, r)
    wall = time.perf_counter() - start

    def side(i):
        lat = [x[i][0] for x in res if x[i][0] is not None]
        return {"ok": len(lat), "errors": sum(1 for x in res if x[i][0] is None),
                "fallbacks": sum(1 for x in res if x[i][2]),
                "latency_ms": {"p50": pct(lat, .5), "p90": pct(lat, .9), "p99": pct(lat, .99)}}
    out = {"label": a.label, "capture": os.path.basename(a.capture), "requests": len(reqs), "speed": a.speed,
           "recorded_span_s": round(span_s, 1), "replay_wall_s": round(wall, 1),
           "recorded_rps": round(len(reqs) / max(span_s, 1e-9), 1), "replayed_rps": round(len(reqs) / max(wall, 1e-9), 1),
           "primary": side(1)}
    if a.shadow:
        out["shadow"] = side(2)
        pairs = [(p[1], s[1]) for _, p, s in res if p[1] and s[1] and not p[2] and not s[2]]   # both answered by the model
        top1 = [x[0] == y[0] for x, y in pairs if x and y]
        ovl = [len(set(x) & set(y)) / max(len(x), 1) for x, y in pairs]
        rho = [r for r in (spearman_shared(x, y) for x, y in pairs) if r is not None]
        out["agreement"] = {"compared": len(pairs), "top1_agreement": round(sum(top1) / max(len(top1), 1), 3),
                            "overlap_at_k": round(sum(ovl) / max(len(ovl), 1), 3),
                            "rank_correlation": round(sum(rho) / max(len(rho), 1), 3) if rho else None}
    print(json.dumps(out, indent=2))
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); json.dump(out, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
