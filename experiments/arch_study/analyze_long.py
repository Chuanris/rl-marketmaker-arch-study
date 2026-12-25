"""Pre-registered analysis of DESIGN_long.md (written before the results were seen)."""
import glob, os, sys, numpy as np
from scipy import stats
import analyze as A
from analyze_tricks import paired, holm
os.chdir(os.path.dirname(os.path.abspath(__file__)))
NETS, SEEDS = ('MLP', 'GRU', 'TempT'), range(12, 18)
def load():
    """-> {(net, 1 or 10): [run of seed 12, ...]}"""
    D = {}
    for pre, k in (('tricks', 1), ('long1', 1), ('long10', 10)):
        for s in SEEDS:
            with np.load(f'out/{pre}_mix_s{s}.npz') as z:
                d = {q: z[q] for q in ('runs', 'ret', 'curve', 'inv')}
            for i, r in enumerate(d['runs']):
                n, arm = r.split('|')[0].split(':')
                if pre != 'tricks' or arm == 'now': D.setdefault((n, k), []).append(dict(ret=d['ret'][i], curve=d['curve'][:, i], inv=d['inv'][i]))
    assert sorted(D) == sorted((n, k) for n in NETS for k in (1, 10)) and all(len(v) == 6 for v in D.values()); return D
def table(D, q, part=None):
    cut = lambda r: r if part is None else r.reshape(-1, 3, 83)[:, part].ravel()
    return {k: np.array([A.met(cut(v['ret']))[q] for v in d]) for k, d in D.items()}
def welch(x, y): t = stats.ttest_ind(x, y, equal_var=False); c = t.confidence_interval(); return x.mean() - y.mean(), c.low, c.high, t.pvalue
def amount(D):
    """Question 1 -> {net: (mean result, Holm p, tail result, passed)}"""
    m, c = table(D, 'mean'), table(D, 'cvar'); R = {n: paired(m[n, 10], m[n, 1]) for n in NETS}; H = dict(zip(NETS, holm([R[n][3] for n in NETS]))); out = {}
    for n in NETS: t = paired(c[n, 10], c[n, 1]); out[n] = R[n], H[n], t, bool(R[n][0] > 0 and H[n] < .05 and t[0] >= -.05 and not (t[0] < 0 and t[3] < .05))
    return out
PAIRS = (('GRU', 'MLP'), ('TempT', 'MLP'), ('TempT', 'GRU'))
def gaps(D, k):
    """Question 2 -> {pair: (difference, low, high, p, Holm p, verdict)}"""
    m = table(D, 'mean'); R = [welch(m[a, k], m[b, k]) for a, b in PAIRS]; H = holm([r[3] for r in R])
    return {p: (*r, h, 'different' if h < .05 else 'gap gone (within 1 point)' if r[1] > -.05 and r[2] < .05 else 'no conclusion') for p, r, h in zip(PAIRS, R, H)}
def slope(D, n, k=10):
    """Mean training return in the last tenth minus the tenth before it, per seed"""
    c = np.array([v['curve'] for v in D[n, k]]); w = c.shape[1] // 10; return c[:, -w:].mean(1) - c[:, -2 * w:-w].mean(1)
if __name__ == '__main__':
    D = load(); m, c = table(D, 'mean'), table(D, 'cvar'); f = '{:+.3f} [{:+.3f}, {:+.3f}] p {:.4f}'
    print('1. TEN TIMES THE TRAINING (paired)')
    for n, (r, h, t, ok) in amount(D).items(): print(f'{n:6s} mean {m[n, 1].mean():.3f} -> {m[n, 10].mean():.3f}  {f.format(*r)} Holm {h:.4f} | worst-5% {c[n, 1].mean():.3f} -> {c[n, 10].mean():.3f}  {f.format(*t)} | {"PASS" if ok else "FAIL"}')
    for k in (1, 10):
        print(f'\n2. GAPS BETWEEN MODELS at {k}x' + (' (primary)' if k == 10 else ' (for comparison)'))
        for (a, b), (d, lo, hi, p, h, v) in gaps(D, k).items(): print(f'{a} - {b}: {f.format(d, lo, hi, p)} Holm {h:.4f} -> {v}')
    print('\nSECONDARY (uncorrected)')
    for lab, q, part in (('sd', 'sd', None), ('win %', 'win', None), *((f'{e} {q}', q, i) for q in ('mean', 'cvar') for i, e in enumerate(('noise', 'flow', 'strategic')))):
        t = table(D, q, part); print(f'{lab:16s}', ' | '.join('{} {:.3f} -> {:.3f} (p {:.3f})'.format(n, t[n, 1].mean(), t[n, 10].mean(), paired(t[n, 10], t[n, 1])[3]) for n in NETS))
    for q in ('cvar',): print('10x gaps, worst-5%', {f'{a}-{b}': f.format(*welch(c[a, 10], c[b, 10])) for a, b in PAIRS})
    print('mean return per seed at 10x', {n: np.round(m[n, 10], 3).tolist() for n in NETS})
    print('training curve at 10x, rounds 200/400/800/1200/1600/2000')
    for n in NETS: v = np.mean([r['curve'] for r in D[n, 10]], 0); s = slope(D, n); print(f'{n:6s}', np.round([v[t - 100:t].mean() for t in (200, 400, 800, 1200, 1600, 2000)], 3), f'last tenth minus the one before {s.mean():+.3f} (p {stats.ttest_1samp(s, 0).pvalue:.3f})')
