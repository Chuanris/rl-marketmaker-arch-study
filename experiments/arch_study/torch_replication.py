"""Which differences from the MLP hold in both versions? The two versions drift apart after a few rounds, so the PyTorch run is close to an independent repeat.
Usage: python torch_replication.py [folder]      Welch t-tests over 6 seeds, not corrected; "together" averages each seed's two runs first."""
import sys
import numpy as np
from scipy import stats
import analyze as A, torch_compare as C
from analyze_tricks import holm


def values(d, version, key, part=None):
    """One number per seed; part = 0, 1, 2 selects the noise, flow or strategic episodes of the mixed market"""
    cut = lambda r: r if part is None else r.reshape(-1, 3, 83)[:, part].ravel()
    return np.array([A.met(cut(d[s][version]['ret']))[key] for s in sorted(d)], float)


def gap(x, y):
    t = stats.ttest_ind(x, y, equal_var=False); c = t.confidence_interval(); return f'{x.mean() - y.mean():+.3f} [{c.low:+.3f}, {c.high:+.3f}] p {t.pvalue:.4f}'


if __name__ == '__main__':
    D, _ = C.load(sys.argv[1] if len(sys.argv) > 1 else 'torch_results')
    print('PyTorch against NumPy, same network and market (paired over seeds)')
    for key in ('mean', 'cvar'):
        X = [(e, m, *(values(d, v, key) for v in (0, 1))) for e, M in D.items() for m, d in M.items()]; g = np.array([(b - a).mean() for *_, a, b in X])
        print(f'  {key}: {len(X)} comparisons, average gap {g.mean():+.3f}, average size {np.abs(g).mean():.3f}, largest {np.abs(g).max():.3f}, smallest Holm p {min(holm([stats.ttest_rel(b, a).pvalue for *_, a, b in X])):.3f}')
    x = np.concatenate([[values(d, v, 'mean') - values(d, v, 'mean').mean() for v in (0, 1)] for M in D.values() for d in M.values()], 1); print(f'  correlation of the seed effects between the versions: {np.corrcoef(x)[0, 1]:+.2f}')
    for key in ('mean', 'cvar'):
        print(f'\n{"mean return" if key == "mean" else "worst-5% mean"}: network minus MLP\n{"market":24s}{"network":12s}{"NumPy":>36s}{"PyTorch":>36s}{"together":>36s}')
        for e, part, lab in (('noise', None, 'noise'), ('flow', None, 'flow'), ('strategic', None, 'strategic'), ('mix', None, 'mixed'), ('mix', 0, 'mixed: noise part'), ('mix', 1, 'mixed: flow part'), ('mix', 2, 'mixed: strategic part')):
            for m, d in D.get(e, {}).items():
                if m == 'MLP': continue
                a, b = ([values(q, v, key, part) for v in (0, 1)] for q in (d, D[e]['MLP'])); print(f'{lab:24s}{m:12s}' + ''.join(f'{gap(*q):>36s}' for q in ((a[0], b[0]), (a[1], b[1]), (sum(a) / 2, sum(b) / 2))))
