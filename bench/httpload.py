#!/usr/bin/env python3
"""Open-loop HTTP load generator for the Java frontend (standard library only).

Requests fire on a fixed schedule from a thread pool, so slow responses queue up and show in p99
instead of silently lowering the offered rate.

usage: python bench/httpload.py --url http://localhost:8080 --rps 50 --seconds 30 --n 5000 \
         --label "remote, 4 instances" --out results/remote_rps50.json
"""
import argparse, json, os, random, re, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--rps", type=float, default=20)
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--n", type=int, default=2000, help="candidates ranked per request")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--users", type=int, default=0, help="number of users (0 = read from a probe request error)")
    ap.add_argument("--timeout", type=float, default=10)
    ap.add_argument("--workers", type=int, default=256)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    users = a.users
    if not users:
        try:
            urllib.request.urlopen(f"{a.url}/recommend?user=-1", timeout=5)
        except urllib.error.HTTPError as e:
            users = int(json.loads(e.read())["error"].split("..")[-1]) + 1
    urllib.request.urlopen(f"{a.url}/metrics?reset=1", timeout=5).read()

    lat, stages, errs, fb, lock = [], [], [0], [0], threading.Lock()
    reasons = {}; fb_lat = []

    def one(u):
        t0 = time.perf_counter()
        try:
            body = json.loads(urllib.request.urlopen(f"{a.url}/recommend?user={u}&k={a.k}&n={a.n}", timeout=a.timeout).read())
            dt = 1e3 * (time.perf_counter() - t0)
            with lock:
                lat.append(dt); stages.append(body["timing_ms"]); fb[0] += bool(body.get("fallback"))
                if body.get("fallback"):
                    key = body.get("fallback_reason", "?").split(":")[0:2]
                    key = re.sub(r"\d+", "N", ":".join(k.strip() for k in key))[:60]
                    reasons[key] = reasons.get(key, 0) + 1
                    fb_lat.append(dt)
        except Exception:
            with lock:
                errs[0] += 1

    total = int(a.rps * a.seconds); rng = random.Random(0)
    start = time.perf_counter()
    with ThreadPoolExecutor(a.workers) as pool:
        for i in range(total):
            delay = start + i / a.rps - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            pool.submit(one, rng.randrange(users))
    wall = time.perf_counter() - start

    def pct(v, q):
        v = sorted(v); return round(v[min(len(v) - 1, max(0, int(round(q * len(v))) - 1))], 2) if v else None
    med = lambda key: pct([s[key] for s in stages if key in s], 0.5)
    res = {"url": a.url, "label": a.label, "offered_rps": a.rps, "achieved_rps": round(len(lat) / wall, 2),
           "requests": total, "errors": errs[0], "fallbacks": fb[0], "fallback_pct": round(100 * fb[0] / max(total, 1), 2),
           "fallback_reasons": reasons, "fallback_client_p50_ms": pct(fb_lat, .5),
           "candidates": a.n,
           "client_ms": {"p50": pct(lat, .5), "p90": pct(lat, .9), "p99": pct(lat, .99)},
           "server_stage_p50_ms": {k: med(k) for k in ("retrieve", "features", "inference", "rank", "total")},
           "frontend_metrics": json.loads(urllib.request.urlopen(f"{a.url}/metrics", timeout=5).read())}
    print(json.dumps(res, indent=2))
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
