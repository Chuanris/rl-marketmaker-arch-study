"""Rule-based quoting in the fixed market: no learning involved."""
import sys, numpy as np, fastsim as F
import os; ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
env, sh, n = sys.argv[1], os.path.join(ROOT, 'initial_shape'), 2000
def quote(skew, near, far):
    def f(s):
        p = s.pos / 20.; out = []
        for sg in (1, -1):                        # +1 bid, -1 ask: quote less on the side that grows the inventory
            k = np.clip(1 - skew * sg * p, 0, 1)
            a = np.zeros((n, 7), np.float32); a[:, 1] = near * k + 1e-6; a[:, 2] = far * k + 1e-6; a[:, 6] = 1 - a.sum(1); out.append(a)
        return out
    return f
P = {'do nothing': quote(0, 0, 0), 'symmetric @best': quote(0, 1 - 1e-4, 0), 'symmetric @best+1': quote(0, 0, 1 - 1e-4), 'skewed @best': quote(2, 1 - 1e-4, 0), 'skewed @best+1': quote(2, 0, 1 - 1e-4)}
s = F.FastMM(n, env, 424242, 'fixed', shape_dir=sh)
for k, f in P.items():
    s.reset(); I = []
    for _ in range(10): s.step(*f(s)); I.append(abs(s.pos))
    r = s.equity(); q = np.quantile(r, .05)
    print(f'{env:9s} {k:18s} mean {r.mean():+.2f} sd {r.std():.2f} p05 {q:+.2f} CVaR5 {r[r<=q].mean():+.2f} win {100*(r>0).mean():.0f}% | edge {s.edge.mean()/20:+.2f} rebate {s.reb.mean()/20:+.2f} fee {-s.fees.mean()/20:+.2f} inventory {(r-(s.edge+s.reb-s.fees)/20).mean():+.2f} | avg|inv| {np.mean(I[:-1]):.1f} fills {s.n_pass.mean():.0f}')
