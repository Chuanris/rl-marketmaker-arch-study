"""Audit: can a three-parameter rule without learning match the networks?
Target inventory follows the price drift seen so far; quotes and market orders push inventory towards it.
Parameters are tuned on one set of random markets and scored on another."""
import os, sys, json, itertools, numpy as np, fastsim as F
HERE = os.path.dirname(os.path.abspath(__file__)); SH = os.path.join(HERE, '..', '..', 'initial_shape')
GRID = list(itertools.product((0, .15, .3, .6, 1.), (1, 2, 4), (0, .5, 1.)))       # drift -> target, skew, market orders

def play(env, P, n, seed, make=F.FastMM):
    """P: list of (kappa, skew, agg); n episodes each. Returns (len(P), n) returns."""
    k, s, m = (np.repeat(np.array(c, float), n) for c in zip(*P)); sim = make(len(P) * n, env, seed, 'fixed', shape_dir=SH); o = sim.reset()
    for _ in range(F.NSTEP):
        w = np.clip(k * o[:, 4] * 10, -1.2, 1.2) - sim.pos / 20.; act = []
        for sg in (1, -1):
            a = np.zeros((len(w), 7), np.float32); a[:, 0] = np.clip(m * (sg * w - .2), 0, 1); a[:, 1] = np.clip(1 + s * sg * w, 0, 1) * (1 - a[:, 0]) * .9999 + 1e-6
            a[:, 6] = np.maximum(0, 1 - a.sum(1)); act.append(a)
        o = sim.step(*act)[0]
    return sim.equity().reshape(len(P), n)

def met(r): q = np.quantile(r, .05); return dict(mean=round(float(r.mean()), 3), sd=round(float(r.std()), 3), cvar=round(float(r[r <= q].mean()), 3), win=round(float((r > 0).mean() * 100), 1))
if __name__ == '__main__':
    E = ('noise', 'flow', 'strategic'); tune = {e: play(e, GRID, 120, 31 + i) for i, e in enumerate(E)}; out = {}
    best = {e: int(tune[e].mean(1).argmax()) for e in E}; allb = int(np.mean([tune[e].mean(1) for e in E], 0).argmax())
    for i, e in enumerate(E):
        r = play(e, [GRID[best[e]], GRID[allb]], 2000, 9100 + i); out[e] = dict(own=dict(param=GRID[best[e]], **met(r[0])), shared=dict(param=GRID[allb], **met(r[1]))); print(e, out[e], flush=True)
        out.setdefault('_r', []).append(r[1])
    out['mixed'] = met(np.concatenate(out.pop('_r'))); print('one rule for all three markets', out['mixed']); json.dump(out, open(os.path.join(HERE, 'out', 'rule_trend.json'), 'w'), indent=1)
