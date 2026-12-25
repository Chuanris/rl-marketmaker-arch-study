"""Pre-registered analysis for DESIGN_belief.md (written before the results were seen)."""
import glob, os, sys, numpy as np
from scipy import stats
import analyze as A
os.chdir(os.path.dirname(os.path.abspath(__file__)))

def load(pre):
    D = {}
    for f in sorted(glob.glob(f'out/{pre}_s*.npz')):
        if f.endswith(('_w.npz', '_ckpt.npz')): continue
        z = np.load(f)
        for i, r in enumerate(z['runs']):
            k, s = r.split('|'); D.setdefault(k, {})[int(s)] = {q: z[q][i] for q in ('ret', 'edge', 'fee', 'reb', 'inv', 'whale', 'pos', 'u', 'y')}
    return D
def pick(D, k, part, q='ret'):
    """per-seed arrays; part = None (all) or 0/1/2 for noise/flow/strategic episodes of the mixed set"""
    out = []
    for _, v in sorted(D[k].items()):
        x = v[q]; out.append(x if part is None else x.reshape((-1, 3, 83) + x.shape[1:])[:, part].reshape((-1,) + x.shape[1:]))
    return out
def M(D, k, part): return {q: np.array([A.met(r)[q] for r in pick(D, k, part)], float) for q in ('mean', 'sd', 'cvar', 'win', 'sharpe')}

def frontier_gap(D, fam, part, key='cvar', n=5000, seed=0):
    """Vertical gap between each adaptive arm and the fixed-penalty curve (aux = penalty 0) at the same mean return; seeds are resampled jointly."""
    fix = [f'{fam}:aux:0'] + sorted((k for k in D if k.startswith(f'{fam}:fix')), key=lambda k: float(k.split(':')[2])); ad = sorted((k for k in D if k.startswith(f'{fam}:adapt')), key=lambda k: float(k.split(':')[2]))
    V = {k: M(D, k, part) for k in fix + ad}; rng = np.random.default_rng(seed); out = {}
    def gap(idx):
        x = np.array([V[k]['mean'][idx[k]].mean() for k in fix]); y = np.array([V[k][key][idx[k]].mean() for k in fix]); o = np.argsort(x)
        return np.array([V[k][key][idx[k]].mean() - np.interp(V[k]['mean'][idx[k]].mean(), x[o], y[o]) for k in ad]), [x.min() <= V[k]['mean'].mean() <= x.max() for k in ad]
    N = {k: len(V[k]['mean']) for k in V}; g, inside = gap({k: np.arange(N[k]) for k in V}); B = np.array([gap({k: rng.integers(0, N[k], N[k]) for k in V})[0] for _ in range(n)])
    for i, k in enumerate(ad): out[k] = (g[i], *np.quantile(B[:, i], [.025, .975]), inside[i])
    out['average'] = (g.mean(), *np.quantile(B.mean(1), [.025, .975]), all(inside)); return out

def report(pre, fam, parts):
    D = load(pre); print(f'\n######## {pre}: seeds per arm', {k: len(v) for k, v in D.items()})
    for name, p in parts:
        print(f'\n== {name}'); b = M(D, f'{fam}:base:0', p)
        for k in D:
            m = M(D, k, p); t = lambda q: stats.ttest_ind(m[q], b[q], equal_var=False).pvalue if k != f'{fam}:base:0' else 1
            print(f"{k:16s} mean {m['mean'].mean():+.3f}+-{m['mean'].std(ddof=1):.3f} (p {t('mean'):.4f}) sd {m['sd'].mean():.2f} (p {t('sd'):.4f}) CVaR {m['cvar'].mean():+.3f} (p {t('cvar'):.4f}) win {m['win'].mean():.0f} mean/sd {m['sharpe'].mean():.2f} |inv| {np.mean([x.mean() for x in pick(D, k, p, 'inv')]):.1f}")
        if f'{fam}:aux:0' in D:
            for key in ('cvar', 'sd'): print(f'  {key} gap to the fixed-penalty curve at equal mean:', {k: f'{g:+.3f} [{lo:+.3f},{hi:+.3f}]' + ('' if ok else ' (outside curve)') for k, (g, lo, hi, ok) in frontier_gap(D, fam, p, key).items()})
    print('\n== quality of the prediction (correlation of u with the later move; share with |u| > 0.5), by decision 1..9')
    for k in D:
        if 'base' in k: continue
        for name, p in parts:
            u, y = np.stack(pick(D, k, p, 'u')), np.stack(pick(D, k, p, 'y'))
            print(f'{k:16s} {name:10s} corr', [round(float(np.corrcoef(u[..., t].ravel(), y[..., t].ravel())[0, 1]), 2) for t in range(8)], 'sure', [round(float((np.abs(u[..., t]) > .5).mean()), 2) for t in range(8)])
if __name__ == '__main__':
    mix = [('all', None), ('noise', 0), ('flow', 1), ('strategic', 2)]
    for pre, fam, parts in (('bel_mix', 'GRU', mix), ('bel_strategic', 'GRU', [('strategic', None)]), ('belT_mix', 'TempT', mix)):
        if glob.glob(f'out/{pre}_s*.npz') and (len(sys.argv) < 2 or sys.argv[1] == pre): report(pre, fam, parts)
