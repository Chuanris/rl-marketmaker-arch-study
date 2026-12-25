"""Ten times the training (DESIGN_long.md): where the extra profit and risk come from, changed whales, and the figure. Exploratory, not part of the criteria.
Needs out/stress_{tricks,long1,long10}.npz (python stress.py tricks long1 long10). Draws ../../figures/long_training_zh.png (the figure of the Traditional Chinese READMEs) if matplotlib is present."""
import os, numpy as np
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

def draw(path):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    ink, grid, blue, orange = '#33322e', '#e6e4dd', '#2a78d6', '#eb6834'
    plt.rcParams.update({'font.family': 'Microsoft JhengHei', 'axes.unicode_minus': False, 'font.size': 11, 'text.color': ink, 'axes.labelcolor': ink, 'xtick.color': ink, 'ytick.color': ink})
    D, W = L.load(), whale(); m, c = L.table(D, 'mean'), L.table(D, 'cvar'); rev = lambda n, i: stress.seeds(W[n][i], ['reverses at 75'], np.mean)
    P = [('平均每回合賺幾點', lambda n, i: m[n, (1, 10)[i]]), ('最差 5% 回合平均賺賠幾點', lambda n, i: c[n, (1, 10)[i]]), ('大戶中途反向時,平均賺賠幾點', rev)]
    f, ax = plt.subplots(1, 3, figsize=(12, 4.6), layout='constrained')
    for a, (t, g) in zip(ax, P):
        for j, n in enumerate(NETS):
            y = [PTS * g(n, i) for i in (0, 1)]
            for i, (col, lab) in enumerate(((blue, '現在的訓練量'), (orange, '10 倍'))):
                x = j + (i - .5) * .38; a.bar(x, y[i].mean(), .34, color=col, label=lab if j == 0 else None, zorder=2); a.scatter(x + np.linspace(-.1, .1, 6), y[i], s=12, color=ink, zorder=3, linewidth=0)
                up = y[i].mean() > 0; edge = y[i].max() if up else y[i].min(); a.annotate(f'{y[i].mean():.0f}', (x, edge), (0, 5 if up else -5), textcoords='offset points', ha='center', va='bottom' if up else 'top')
        a.set_title(t, fontsize=12); a.set_xticks(range(3), ['MLP', 'GRU', '看歷史的\nTransformer']); a.margins(y=.12); a.axhline(0, color=ink, lw=1); a.grid(axis='y', color=grid, zorder=0); a.spines[['top', 'right', 'bottom']].set_visible(False); a.tick_params(length=0)
    f.legend(*ax[0].get_legend_handles_labels(), loc='outside lower center', ncols=2, frameon=False); f.suptitle('練 10 倍:平均多賺,但風險變大(黑點 = 6 個 seed,各圖刻度不同)', fontsize=13); f.savefig(path, dpi=140); plt.close(f)

if __name__ == '__main__':
    D, W = split(), whale()
    for q in D['MLP', 1]: print(f'{q:26s}' + ' | '.join('{} {:+.2f} -> {:+.2f} (p {:.4f})'.format(n, D[n, 1][q].mean(), D[n, 10][q].mean(), paired(D[n, 10][q], D[n, 1][q])[3]) for n in NETS))
    for lab, f in (('mean', np.mean), ('worst-5%', stress.cvar)):
        for t, cs in (('three unseen', stress.UNSEEN), *((c, [c]) for c in stress.CASES)):
            v = {n: [stress.seeds(x, cs, f) for x in W[n]] for n in NETS}; print(f'{lab:9s}{t:24s}' + ' | '.join('{} {:+.2f} -> {:+.2f} (p {:.4f})'.format(n, a.mean(), b.mean(), paired(b, a)[3]) for n, (a, b) in v.items()))
    try: draw('../../figures/long_training_zh.png')
    except ModuleNotFoundError: print('no matplotlib: figure skipped')
