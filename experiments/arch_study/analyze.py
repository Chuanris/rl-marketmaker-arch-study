"""Seed-level comparison. The unit of evidence is a training seed, not an episode."""
import sys, glob, json, numpy as np
from scipy import stats
rng = np.random.default_rng(0)
def load(pre):
    D = {}
    for f in sorted(glob.glob(f'out/{pre}_*.npz')):
        if f.endswith(('_w.npz', '_ckpt.npz')): continue
        z = np.load(f); env = f.replace('\\', '/').split('/')[-1].split('_')[1].replace('.npz', '')
        for i, r in enumerate(z['runs']):
            m, s, p = r.split('|'); m = m if float(p) == 0 else f'{m}+pen{p}'
            D.setdefault((env, m), {})[int(s)] = dict(curve=z['curve'][:, i], np=int(z['nparam'][i]), **{k: z[k][i] for k in ('ret', 'edge', 'fee', 'reb', 'npass', 'naggr', 'inv', 'whale')})
    return D
def met(r):
    q = np.quantile(r, .05); return dict(mean=r.mean(), sd=r.std(), p05=q, cvar=r[r <= q].mean(), win=(r > 0).mean() * 100, sharpe=r.mean() / r.std())
def boot(a, b, n=20000):
    d = rng.choice(a, (n, len(a))).mean(1) - rng.choice(b, (n, len(b))).mean(1); return np.quantile(d, [.025, .975])
if __name__ == '__main__':
    pre, base = sys.argv[1], sys.argv[2]; D = load(pre); out = {}
    for env in ('noise', 'flow', 'strategic'):
        ms = [m for e, m in D if e == env]
        if not ms: continue
        print(f'\n===== {env}  (mean over seeds; +- is seed-to-seed sd)')
        M = {m: [dict(met(r['ret']), inv=r['inv'].mean(), edge=r['edge'].mean(), net=(r['reb'] - r['fee']).mean(), invp=(r['ret'] - r['edge'] - r['reb'] + r['fee']).mean(), late=r['curve'][-20:].mean() - r['curve'][-40:-20].mean()) for _, r in sorted(D[env, m].items())] for m in ms}
        for m in ms:
            g = lambda k: np.array([x[k] for x in M[m]])
            print(f"{m:14s} n={len(M[m])} par={D[env,m][min(D[env,m])]['np']:6d} mean {g('mean').mean():+.3f}+-{g('mean').std(ddof=1):.3f} sd {g('sd').mean():.2f} p05 {g('p05').mean():+.2f} CVaR {g('cvar').mean():+.2f} win {g('win').mean():.0f}% sharpe {g('sharpe').mean():.2f} | edge {g('edge').mean():+.2f} rebate-fee {g('net').mean():+.2f} inventory {g('invp').mean():+.2f} |inv| {g('inv').mean():.1f} | still improving {g('late').mean():+.3f}  seeds {np.round(g('mean'),2).tolist()}")
        for m in ms:
            if m == base: continue
            row = []
            for k in ('mean', 'sd', 'cvar'):
                a, b = np.array([x[k] for x in M[m]]), np.array([x[k] for x in M[base]]); lo, hi = boot(a, b)
                row.append(f"{k} {a.mean()-b.mean():+.3f} [{lo:+.3f},{hi:+.3f}] p={stats.ttest_ind(a,b,equal_var=False).pvalue:.4f}")
            print(f'   {m:12s} - {base}: ' + ' | '.join(row))
        out[env] = {m: M[m] for m in ms}
    json.dump(out, open(f'out/{pre}_summary.json', 'w'), default=float)
