"""Pre-registered analysis of DESIGN_tricks.md (written before the results were seen)."""
import glob, os, numpy as np
from scipy import stats
import analyze as A
os.chdir(os.path.dirname(os.path.abspath(__file__)))
ARMS, NETS = ('now', 'lam', 'grow', 'both'), ('MLP', 'GRU')
def load():
    D = {}
    for f in sorted(glob.glob('out/tricks_mix_s*.npz')):
        if f.endswith(('_w.npz', '_ckpt.npz')): continue
        z = np.load(f)
        for i, r in enumerate(z['runs']): k, s = r.split('|'); D.setdefault(tuple(k.split(':')), {})[int(s)] = dict(ret=z['ret'][i], curve=z['curve'][:, i], inv=z['inv'][i])
    return D
def table(D, q, part=None):
    """-> {(net, arm): one number per seed}; part 0/1/2 = noise/flow/strategic episodes"""
    cut = lambda r: r if part is None else r.reshape(-1, 3, 83)[:, part].ravel()
    return {k: np.array([A.met(cut(v['ret']))[q] for _, v in sorted(d.items())]) for k, d in D.items()}
def paired(x, y):
    d = x - y; n = len(d); h = stats.t.ppf(.975, n - 1) * d.std(ddof=1) / n ** .5; return d.mean(), d.mean() - h, d.mean() + h, stats.ttest_rel(x, y).pvalue
def holm(p):
    o = np.argsort(p); a = np.empty(len(p)); run = 0
    for i, j in enumerate(o): run = max(run, min(1, (len(p) - i) * p[j])); a[j] = run
    return a
if __name__ == '__main__':
    D = load(); print('seeds', {':'.join(k): len(v) for k, v in D.items()}); assert all(len(v) == 6 for v in D.values()) and len(D) == 8
    m = table(D, 'mean'); pool = lambda t, a: np.mean([t[n, a] for n in NETS], 0)
    print('\nPRIMARY: mean return, MLP and GRU averaged per seed, paired with `now`'); R = {a: paired(pool(m, a), pool(m, 'now')) for a in ARMS[1:]}; adj = dict(zip(ARMS[1:], holm([R[a][3] for a in ARMS[1:]])))
    print(f"now   {pool(m, 'now').mean():.3f}")
    for a in ARMS[1:]: d, lo, hi, p = R[a]; print(f'{a:5s} {pool(m, a).mean():.3f}  diff {d:+.3f} [{lo:+.3f}, {hi:+.3f}]  p {p:.4f}  Holm {adj[a]:.4f}  seeds better {(pool(m, a) > pool(m, "now")).sum()}/6')
    ok = [a for a in ARMS[1:] if adj[a] < .05 and R[a][0] > 0]; print('PASS:', ok or 'none', '-> setting for the next step:', max(ok, key=lambda a: pool(m, a).mean()) if ok else 'now')
    print('\nSECONDARY (uncorrected)')
    for q in ('mean', 'cvar', 'win', 'sd'):
        t = table(D, q)
        for n in NETS: print(f'{q:5s}{n:4s}', ' | '.join(f'{a} {t[n, a].mean():.3f}' + ('' if a == 'now' else ' ({:+.3f}, p {:.3f})'.format(*[paired(t[n, a], t[n, 'now'])[i] for i in (0, 3)])) for a in ARMS))
    for i, e in enumerate(('noise', 'flow', 'strategic')):
        t = table(D, 'mean', i)
        for n in NETS: print(f'{e:10s}{n:4s}', ' | '.join(f'{a} {t[n, a].mean():.3f}' + ('' if a == 'now' else ' ({:+.3f}, p {:.3f})'.format(*[paired(t[n, a], t[n, 'now'])[j] for j in (0, 3)])) for a in ARMS))
    print('\nGRU - MLP by setting', {a: '{:+.3f} [{:+.3f}, {:+.3f}] p {:.3f}'.format(*paired(m['GRU', a], m['MLP', a])) for a in ARMS})
    print('training curve (return with exploration noise), rounds 40/80/120/160/200')
    for n in NETS:
        for a in ARMS: c = np.mean([v['curve'] for v in D[n, a].values()], 0); print(f'{n} {a:5s}', np.round([c[t - 20:t].mean() for t in (40, 80, 120, 160, 200)], 2))
