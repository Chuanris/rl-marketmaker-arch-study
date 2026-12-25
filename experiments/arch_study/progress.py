"""Live training progress page. Only reads out/*.log. Usage: python progress.py [port] [group,...]  -> http://localhost:8765"""
import json, re, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
EVAL_S = 250        # final test after the last iteration writes nothing to the log
STALE_S = 600       # a running job normally writes every 2-3 minutes

GRU8 = ["GRU baseline", "GRU + direction prediction", "fixed penalty 0.05", "fixed penalty 0.15", "fixed penalty 0.4",
        "confidence-scaled 0.1", "confidence-scaled 0.3", "confidence-scaled 0.8"]
# id, title, log prefix, seeds, iterations, arm names in log order, arms drawn, slots of its batch, batch
GROUPS = [
    ("long10", "10x training", "long10_mix_s", range(12, 18), 2000, ["MLP", "GRU", "Temporal Transformer"], [0, 1, 2], 6, "D"),
    ("long1", "1x training (Transformer added for comparison)", "long1_mix_s", range(12, 18), 200, ["Temporal Transformer"], [0], 6, "D"),
    ("tricks", "Less noisy training (small experiment)", "tricks_mix_s", range(12, 18), 200,
     ["MLP current settings", "MLP lambda 0.8", "MLP larger batches", "MLP both", "GRU current settings", "GRU lambda 0.8", "GRU larger batches", "GRU both"], [4, 5, 6, 7], 6, "C"),
    ("rob", "Randomly varied whales", "rob_mix_s", range(0, 6), 200,
     ["MLP", "GRU", "Temporal Transformer", "GRU + fixed penalty", "GRU + confidence-scaled"], [0, 1, 2, 3, 4], 2, "B"),
    ("belT", "Direction prediction + penalty (Transformer, mixed market)", "belT_mix_s", range(6, 12), 200,
     ["Transformer baseline", "fixed penalty 0.15", "confidence-scaled 0.3"], [0, 1, 2], 6, "A"),
    ("belG", "Direction prediction + penalty (GRU, mixed market)", "bel_mix_s", range(6, 12), 200, GRU8, [0, 1, 3, 6], 6, "A"),
    ("belS", "Direction prediction + penalty (GRU, strategic)", "bel_strategic_s", range(6, 12), 160, GRU8, [0, 1, 3, 6], 6, "A"),
]
LINE = re.compile(r"^it (\d+) (\d+)s \(update [\d.]+s\) (.*)$")


def read_job(path, iters, now):
    """State of one training job, from its log."""
    if not path.exists():
        return dict(state="queued", frac=0.0, left=None, it=0, curve=[])
    text, age = path.read_text(errors="replace"), max(0.0, now - path.stat().st_mtime)
    text = text[max(0, text.rfind("Traceback")):] if text.rfind("continuing at round") < text.rfind("Traceback") else re.sub("Traceback", "", text)
    rows = [(int(m[1]), int(m[2]), [float(x.rsplit(":", 1)[1]) for x in m[3].split()])
            for m in map(LINE.match, text.splitlines()) if m]
    curve = sorted({i: v for i, _, v in rows}.items())
    done = re.search(r"^DONE \S+ (\d+)s", text, re.M)
    if done:
        return dict(state="done", frac=1.0, left=0, it=iters, curve=curve, total=int(done[1]))
    if "Traceback" in text:
        return dict(state="failed", frac=0.0, left=None, it=curve[-1][0] if curve else 0, curve=curve)
    if not rows:
        return dict(state="running", frac=0.0, left=None, it=0, curve=curve)
    it, sec, _ = rows[-1]
    pace = sec / (it + 1)
    total = pace * iters + EVAL_S
    spent = min(sec + age, total * .995)
    state = "stalled" if age > STALE_S else "testing" if it >= iters - 1 else "running"
    return dict(state=state, frac=spent / total, left=max(total - sec - age, 0), it=it, curve=curve, total=total)


def snapshot(now=None):
    now = now or time.time()
    groups, batches = [], {}
    for gid, title, prefix, seeds, iters, arms, draw, slots, batch in GROUPS:
        jobs = [dict(read_job(OUT / f"{prefix}{s}.log", iters, now), seed=s) for s in seeds]
        known = [j["total"] for j in jobs if j.get("total")]
        typical = sum(known) / len(known) if known else None
        points = {}
        for j in jobs:
            for it, v in j.pop("curve"):
                points.setdefault(it, []).append(v)
        curve = [dict(it=it, n=len(v), y=[sum(r[a] for r in v) / len(v) for a in range(len(arms))])
                 for it, v in sorted(points.items())]
        groups.append(dict(id=gid, title=title, arms=arms, draw=draw, jobs=jobs, curve=curve, iters=iters,
                           frac=sum(j["frac"] for j in jobs) / len(jobs), runs=len(jobs) * len(arms),
                           done=sum(j["state"] == "done" for j in jobs) * len(arms)))
        b = batches.setdefault(batch, dict(slots=slots, active=[], queue=[]))
        for j in jobs:
            left = j["left"] if j["left"] is not None else typical
            if j["state"] in ("running", "testing", "stalled"):
                b["active"].append(left)
            elif j["state"] == "queued":
                b["queue"].append(typical)
    eta = 0.0
    for b in batches.values():
        if None in b["active"] + b["queue"]:
            eta = None
            break
        ends = sorted(b["active"] + [0.0] * max(0, b["slots"] - len(b["active"])))
        for d in b["queue"]:
            ends[0] += d
            ends.sort()
        eta = max(eta, ends[-1])
    bad = any(j["state"] in ("stalled", "failed") for g in groups for j in g["jobs"])
    return dict(now=now, eta=eta, bad=bad, groups=groups,
                frac=sum(g["frac"] * g["runs"] for g in groups) / sum(g["runs"] for g in groups))


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/data":
            body, kind = json.dumps(snapshot()).encode(), "application/json"
        elif self.path == "/":
            body, kind = (HERE / "progress.html").read_bytes(), "text/html; charset=utf-8"
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    if len(sys.argv) > 2:
        GROUPS[:] = [g for g in GROUPS if g[0] in sys.argv[2].split(",")]
    print(f"http://localhost:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
