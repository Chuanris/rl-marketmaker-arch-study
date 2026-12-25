"""Ten times the training (DESIGN_long.md): where the extra profit and risk come from, and changed whales. Exploratory, not part of the criteria.
Needs out/stress_{tricks,long1,long10}.npz (python stress.py tricks long1 long10). The figure is report_long.png (python make_figures.py long)."""
import numpy as np
import analyze_long as L, stress
from analyze_tricks import paired
NETS = L.NETS; PTS = 20

def split():
    """-> {(net, 1 or 10): {quantity: one value per seed}}, in points per episode. Return = edge + rebate - fee + price moves while holding"""
    D = {}
    for pre, k in (('tricks', 1), ('long1', 1), ('long10', 10)):
        for s in L.SEEDS:
            with np.load(f'out/{pre}_mix_s{s}.npz') as z: Z = {q: z[q] for q in ('runs', 'ret', 'edge', 'fee', 'reb', 'pos')}
            for i, r in enumerate(Z['runs']):
                n, arm = r.split('|')[0].split(':')
                if pre == 'tricks' and arm != 'now': continue
                x, e, f, b = (Z[q][i].reshape(-1, 3, 83) for q in ('ret', 'edge', 'fee', 'reb')); h = x - e + f - b; p = np.abs(Z['pos'][i])
                o = {'return': x, 'edge': e, 'rebate - fee': b - f, 'price moves, all': h, **{f'price moves, {m}': h[:, j] for j, m in enumerate(('noise', 'flow', 'strategic'))}}
                o = {q: PTS * v.mean() for q, v in o.items()} | {'mean |position|, lots': p.mean(), 'mean/sd': x.mean() / x.std()}
                for q, v in o.items(): D.setdefault((n, k), {}).setdefault(q, []).append(v)
    return {k: {q: np.array(v) for q, v in d.items()} for k, d in D.items()}

def whale():
    """-> {net: (stress results at 1x, at 10x)}, same seeds in the same order"""
    a, b, c = (stress.results(g) for g in ('long10', 'long1', 'tricks')); return {n: (b[n] if n == 'TempT' else c[f'{n} now'], a[n]) for n in NETS}

if __name__ == '__main__':
    D, W = split(), whale()
    for q in D['MLP', 1]: print(f'{q:26s}' + ' | '.join('{} {:+.2f} -> {:+.2f} (p {:.4f})'.format(n, D[n, 1][q].mean(), D[n, 10][q].mean(), paired(D[n, 10][q], D[n, 1][q])[3]) for n in NETS))
    for lab, f in (('mean', np.mean), ('worst-5%', stress.cvar)):
        for t, cs in (('three unseen', stress.UNSEEN), *((c, [c]) for c in stress.CASES)):
            v = {n: [stress.seeds(x, cs, f) for x in W[n]] for n in NETS}; print(f'{lab:9s}{t:24s}' + ' | '.join('{} {:+.2f} -> {:+.2f} (p {:.4f})'.format(n, a.mean(), b.mean(), paired(b, a)[3]) for n, (a, b) in v.items()))
