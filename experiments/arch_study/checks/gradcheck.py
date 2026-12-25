import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, models as M
from nn import T
rng = np.random.default_rng(0)
for k, C in M.MODELS.items():
    dims = (41,) if 'Level' in k else (41, 63)
    for od in dims:
        net = C(1, od, np.float64); x = rng.normal(size=(5, od)); w = rng.normal(size=(5, 12)); u = rng.normal(size=(5, 1))
        def loss():
            if net.seq:
                h = net.init(5); L = None
                for t in range(3):
                    (p, v), h = net.cell(x * (t + 1) * .5, h); l = ((p * w).sum() + (v * u).sum() + (v * v).sum()); L = l if L is None else L + l
                return L
            p, v = net(x); return (p * w).sum() + (v * u).sum() + (v * v).sum()
        L = loss(); L.backward(); err = 0; cnt = 0
        for p in net.ps:
            for _ in range(4):
                i = tuple(rng.integers(0, n) for n in p.d.shape); o = p.d[i]; h = 1e-5
                p.d[i] = o + h; a = float(loss().d); p.d[i] = o - h; b = float(loss().d); p.d[i] = o
                num, an = (a - b) / (2 * h), 0. if p.g is None else p.g[i]
                err = max(err, abs(num - an) / (1e-4 + abs(num) + abs(an))); cnt += 1
        print(f'{k:11s} obs={od} params={net.n():6d} grads checked={cnt} max relative error={err:.1e}')
