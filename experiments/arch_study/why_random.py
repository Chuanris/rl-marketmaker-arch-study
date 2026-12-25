"""Post hoc: why does training with a random whale lose against steady whales? Scores ordinary and random-whale training
on the random-whale distribution itself, split by whale, and measures the inventory held in the whale's direction."""
import os, sys, numpy as np, whales, stress
from scipy import stats
from concurrent.futures import ProcessPoolExecutor
BASE = whales.Whale

def probe(cls):
    class P(cls):
        def reset(s): s.held = []; P.last = s; o = super().reset(); s.w0 = s.whale.copy(); return o
        def step(s, *a): r = super().step(*a); s.held.append(s.pos * s.whale); return r
    return P

def task(group, market, seed, n=250):
    cls = whales.RandomWhale if market == 'random' else BASE; P = probe(cls)
    L = stress.load(*stress.GROUPS[group]); keep, whales.Whale = whales.Whale, P
    try: r = stress.score(L, 'strategic (standard)', n, seed)
    finally: whales.Whale = keep
    s = P.last; f = lambda x: np.asarray(x, float).reshape(len(L), n)
    return [q[0] for q in L], r, f(s._every), f(s._flips[:, 0]), f(np.mean(s.held[2:-1], 0))

if __name__ == '__main__':
    J = [(g, m, 70 + 13 * k) for g in ('mixed', 'random') for m in ('random', 'standard') for k in range(2)]
    with ProcessPoolExecutor(8) as ex: X = dict(zip(J, ex.map(task, *zip(*J))))
    R = {}
    for g in ('mixed', 'random'):
        for m in ('random', 'standard'):
            a, b = (X[g, m, 70 + 13 * k] for k in range(2)); R[g, m] = (np.array(a[0]), *(np.concatenate([a[i], b[i]], 1) for i in range(1, 5)))
    for m in ('MLP', 'GRU', 'TempT'):
        print(f'\n{m}: mean return, ordinary mixed training -> random-whale training')
        for lab, mk, sel in (('random whales, all', 'random', lambda e, f: e > 0), ('  reverses once', 'random', lambda e, f: f < 1e9), ('  never reverses', 'random', lambda e, f: f > 1e9),
                             ('  never reverses, gap 2-4', 'random', lambda e, f: (f > 1e9) & (e < 4)), ('  never reverses, gap 4-8', 'random', lambda e, f: (f > 1e9) & (e >= 4)), ('standard whale', 'standard', lambda e, f: e > 0)):
            v, h = [], []
            for g in ('mixed', 'random'):
                nm, r, e, f, held = R[g, mk]; i = nm == m; k = sel(e[i], f[i]); v.append(np.array([x[y].mean() for x, y in zip(r[i], k)])); h.append(np.mean([x[y].mean() for x, y in zip(held[i], k)]))
            print(f'  {lab:28s}{v[0].mean():+6.2f} ->{v[1].mean():+6.2f}  p={stats.ttest_ind(v[0], v[1], equal_var=False).pvalue:.4f}   inventory with the whale {h[0]:+5.1f} ->{h[1]:+5.1f}')
