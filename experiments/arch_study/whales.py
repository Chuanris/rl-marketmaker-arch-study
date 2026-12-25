"""Strategic market whose whale can differ from the standard one (every 3 time units, never reverses, never stops)."""
import numpy as np, fastsim as F

class Whale(F.FastMM):
    """every: time between trades. flips: times at which it reverses. stop: time after which it is silent."""
    every, flips, stop = 3., (), np.inf
    def draw(s): return np.full(s.n, float(s.every)), np.tile(np.array([*s.flips, np.inf], float), (s.n, 1)), np.full(s.n, float(s.stop))
    def reset(s): s._every, s._flips, s._stop = s.draw(); s._nflip = np.zeros(s.n, int); return super().reset()
    def _whale(s, e):
        k = e[s.ts[e] >= s._flips[e, s._nflip[e]]]; s.whale[k] *= -1; s._nflip[k] += 1
        quiet = s.ts[e] >= s._stop[e]; s.ts[e[quiet]] = np.inf; e = e[~quiet]
        if len(e): super()._whale(e); s.ts[e] += s._every[e] - 3

class RandomWhale(Whale):
    """Training distribution of DESIGN_robust.md; a new whale every episode."""
    def __init__(s, n, env, seed, *a, **k): s.par = np.random.default_rng([seed, 991]); super().__init__(n, env, seed, *a, **k)
    def draw(s):
        g = s.par; one = np.where(g.random(s.n) < .5, g.uniform(15, 120, s.n), np.inf)
        return np.exp(g.uniform(np.log(2), np.log(8), s.n)), np.stack([one, np.full(s.n, np.inf)], 1), np.full(s.n, np.inf)
