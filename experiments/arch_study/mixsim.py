"""The three markets of the mixed setting in one FastMM, so the per-event overhead is paid once instead of three times.
Every market keeps its own random generator and draws in the original order: results equal three separate simulators."""
import numpy as np
import fastsim as F
ENVS = ('noise', 'flow', 'strategic')


class MixMM(F.FastMM):
    """Episodes are ordered noise, flow, strategic (m each)."""
    def __init__(s, m, seeds, mode='fixed', shape_dir='.', obs='rich'):
        assert obs == 'rich', 'the project layout scales volumes per market, which is not implemented here'
        super().__init__(3 * m, 'mix', 0, mode, shape_dir=shape_dir, obs=obs)
        q = [F.FastMM(m, e, k, mode, shape_dir=shape_dir, obs=obs) for e, k in zip(ENVS, seeds)]
        s.m, s.rngs, s.rng = m, [x.rng for x in q], None
        s.kind = np.repeat(np.arange(3), m)
        s.lim, s.can, s.mkt, s.limsum, s.limcdf = (np.stack([getattr(x, k) for x in q]) for k in ('lim', 'can', 'mkt', 'limsum', 'limcdf'))
        s.init_shape = np.stack([x.init_shape for x in q])[s.kind]

    def draw(s, e, f):
        """f(generator, count) for every market's part of the sorted episode list e"""
        c = np.searchsorted(e, [s.m, 2 * s.m]); return np.concatenate([f(g, n) for g, n in zip(s.rngs, (c[0], c[1] - c[0], len(e) - c[1]))])

    def _noise(s, e):
        m, w = len(e), s.kind[e]; BID, ASK = F.BID, F.ASK
        bb, ba = s.best[e, BID], s.best[e, ASK]
        B = s.T[s.row(e, BID, ba - 1)[:, None] - s.kk]; A = s.T[s.row(e, ASK, bb + 1)[:, None] + s.kk]
        can, mkt, lim = s.can[w], s.mkt[w], s.limsum[w]; cb, ca = can * B, can * A
        wb, wa = B @ s.damp, A @ s.damp; imb = (wb - wa) / (wb + wa); calm = w == 0
        up, dn = np.where(calm, 1., 1 + 2 * np.maximum(0, imb)), np.where(calm, 1., 1 + 2 * np.maximum(0, -imb))
        cum = np.cumsum(np.stack([mkt * dn, mkt * up, lim * up, lim * dn, cb.sum(1) * dn, ca.sum(1) * up], 1), 1)
        z = s.draw(e, lambda g, n: np.stack([g.exponential(size=n), g.random(n), g.standard_normal(n)], 1))
        s.tn[e] += z[:, 0] / cum[:, -1]
        a = np.minimum((z[:, 1, None] * cum[:, -1:] > cum).sum(1), 5)
        vol = np.rint(np.clip(1 + np.abs(2 * z[:, 2]), 1, 20)).astype(np.int64); side = a % 2
        s.nev[e] += 1
        mk = a < 2
        if mk.any(): s.flow[e[mk], side[mk]] += vol[mk]; s.market(e[mk], side[mk], vol[mk])
        lm = (a == 2) | (a == 3)
        if lm.any():
            el, sl = e[lm], side[lm]
            u = s.draw(el, lambda g, n: g.random(n)); k = (s.limcdf[w[lm]] < u[:, None]).sum(1)      # = searchsorted(cdf, u)
            s.flow[el, 2 + sl] += vol[lm]; s.add(el, sl, np.where(sl == BID, ba[lm] - 1 - k, bb[lm] + 1 + k), vol[lm], F.NOISE)
        cn = a >= 4
        if cn.any():
            ec, sc = e[cn], side[cn]; cw = np.cumsum(np.where(sc[:, None] == BID, cb[cn], ca[cn]), 1)
            k = np.minimum((s.draw(ec, lambda g, n: g.random(n))[:, None] * cw[:, -1:] > cw).sum(1), F.K - 1)
            s.flow[ec, 4 + sc] += s.cancel(ec, sc, np.where(sc == BID, ba[cn] - 1 - k, bb[cn] + 1 + k), vol[cn], F.NOISE)

    def reset(s):
        n, P, Q, C = s.n, F.P, F.Q, F.C
        s.V, s.O = np.zeros((n * 2 * P, Q), np.int16), np.zeros((n * 2 * P, Q), np.int8)
        s.tail, s.T = np.zeros(n * 2 * P, np.int64), np.zeros(n * 2 * P, np.int64)
        s.best = np.empty((n, 2), np.int64); s.best[:, F.BID], s.best[:, F.ASK] = C, C + 1
        s.act, s.flow, s.merges = np.zeros((n, 2), np.int64), np.zeros((n, 6)), 0
        for a in ('pos', 'n_pass', 'n_aggr', 'nev'): setattr(s, a, np.zeros(n, np.int64))
        for a in ('cash', 'reb', 'fees', 'twi', 'edge'): setattr(s, a, np.zeros(n))
        s.done = np.zeros(n, bool); s.whale = np.concatenate([g.choice([-1, 1], s.m) for g in s.rngs]); e = np.arange(n)
        for i in range(30):
            v = s.init_shape[:, i]
            s.add(e, np.full(n, F.BID), np.full(n, C - i), v, F.INIT); s.add(e, np.full(n, F.ASK), np.full(n, C + 1 + i), v, F.INIT)
        s.tn = np.full(n, -15.0); s.ts = np.where(s.kind == 2, -15.0, np.inf); s.run_until(0.0); s.t = 0.0
        s.ref = s.best[:, F.BID] - C + 1000; s.mid0 = s.mid(); s.last_mid = s.mid0.copy(); s.prev = np.zeros(n)
        return s.observe()


class Mix:
    """Same interface and episode order as train_belief.Mix: each run's episodes are split evenly over the three markets."""
    ARR = ('pos', 'edge', 'fees', 'reb', 'n_pass', 'n_aggr', 'whale', 'start')
    def __init__(s, R, n, seed, mode='fixed', shape_dir='.', obs='rich'):
        E = n // R; m = E // 3; assert m * 3 * R == n
        s.s = MixMM(R * m, [seed + 17 * k for k in range(3)], mode, shape_dir, obs)
        s.out = np.arange(n).reshape(3, R, m).swapaxes(0, 1).ravel(); s.inn = np.argsort(s.out)
    def reset(s): return s.s.reset()[s.out]
    def step(s, a, b): return tuple(q[s.out] for q in s.s.step(a[s.inn], b[s.inn]))
    def equity(s): return s.s.equity()[s.out]
    def state(s): return [g.bit_generator.state for g in s.s.rngs]
    def load(s, st):
        for g, q in zip(s.s.rngs, st): g.bit_generator.state = q
    def __getattr__(s, k):
        if k in ('s', 'out', 'inn'): raise AttributeError(k)
        v = getattr(s.s, k); return np.broadcast_to(np.asarray(v), (s.s.n,))[s.out] if k in s.ARR else v
