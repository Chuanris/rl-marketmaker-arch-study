"""Figures for the report and the README -> ../../figures/report_*.png. Every number is read from out/, reference/ and torch_results/.
Usage: python make_figures.py [markets|models|memory|penalty|long|stress ...]   (needs matplotlib)"""
import os, sys
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from scipy import stats
os.chdir(os.path.dirname(os.path.abspath(__file__)))
OUT, PTS = '../../figures/report_', 20
INK, INK2, GRID, GRAY, BLUE, ORANGE, GREEN = '#262522', '#5f5e58', '#e6e4dd', '#a9a79e', '#2a78d6', '#eb6834', '#1baf7a'
plt.rcParams.update({'font.family': ['Segoe UI', 'DejaVu Sans'], 'font.size': 10.5, 'text.color': INK, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.edgecolor': GRAY, 'axes.titlesize': 11.5, 'axes.titleweight': 'semibold', 'axes.titlelocation': 'left'})
NAME = dict(MLP='MLP', PoolT='Snapshot Transformer', GRU='GRU', TempT='Temporal Transformer')


def clean(ax, axis='y'):
    ax.grid(axis=axis, color=GRID, lw=.8); ax.set_axisbelow(True); ax.spines[['top', 'right', 'left', 'bottom']].set_visible(False); ax.tick_params(length=0)

def save(f, name): f.savefig(f'{OUT}{name}.png', dpi=170, facecolor='white'); plt.close(f); print('figure', name)


def markets(n=300, shown=14):
    """Mid-price in each market when the agent does nothing"""
    import fastsim
    t = np.arange(0, 151, 3); f, ax = plt.subplots(1, 3, figsize=(11, 3.5), sharey=True, layout='constrained')
    for a, (e, title) in zip(ax, (('noise', 'Noise: random traders'), ('flow', 'Flow: traders react to the book'), ('strategic', 'Strategic: flow plus one whale'))):
        sim = fastsim.FastMM(n, e, 11, shape_dir='../../initial_shape'); sim.reset(); start = sim.mid().copy(); y = [start * 0]
        for u in t[1:]: sim.run_until(float(u)); y.append(sim.mid() - start)
        y = np.array(y); w = sim.whale if e == 'strategic' else np.zeros(n)
        for i in range(shown): a.plot(t, y[:, i], color=GRAY if not w[i] else BLUE if w[i] > 0 else ORANGE, lw=.8, alpha=.55)
        if e == 'strategic':
            for s, c, lab in ((1, BLUE, 'whale buys'), (-1, ORANGE, 'whale sells')): m = y[:, w == s].mean(1); a.plot(t, m, color=c, lw=2.6); a.annotate(lab, (100, m[t == 99][0]), (0, 26 * s), textcoords='offset points', color=INK, ha='right', va='center')
        else: a.plot(t, y.mean(1), color=INK, lw=2.2); a.annotate('average', (150, y[-1].mean()), (0, 8), textcoords='offset points', ha='right')
        a.set_title(title); a.set_xlabel('time in the episode'); a.set_xticks([0, 50, 100, 150]); clean(a); print(e, 'mean |move|', np.abs(y[-1]).mean().round(2), 'whale-side move', (y[-1] * w).mean().round(2))
    ax[0].set_ylabel('mid-price change (ticks)'); save(f, 'markets')


def models():
    """What each network can see when it makes its fourth decision"""
    P = [('MLP', '24k parameters', 'now', 'Current state as one list of numbers'), ('Snapshot Transformer', '44k', 'levels', 'Attention across the 5 price levels, now only'),
         ('GRU', '58k', 'chain', 'A 64-number memory, updated at every decision'), ('Temporal Transformer', '81k', 'attend', 'Attention across all decisions so far')]
    f, ax = plt.subplots(1, 4, figsize=(12, 3.3), layout='constrained')
    for a, (n, size, kind, text) in zip(ax, P):
        a.set_xlim(0, 10); a.set_ylim(0, 8.2); a.axis('off'); a.text(0, 7.8, n, weight='semibold', fontsize=12, va='center'); a.text(0, 7.05, size, color=INK2, fontsize=9.5, va='center'); mem = kind in ('chain', 'attend')
        for k in range(4):
            x = .3 + 2.45 * k; on = k == 3 or mem; a.add_patch(FancyBboxPatch((x, 1.7), 1.7, 1.7, boxstyle='round,pad=0,rounding_size=.25', fc='#dbe8f8' if on else '#f4f3ef', ec=BLUE if on else '#cfcdc5', lw=1.3)); a.text(x + .85, 1.28 if kind == 'levels' and on else 2.55, f't{k - 3}' if k < 3 else 'now', ha='center', va='center', color=INK if on else GRAY, fontsize=9.5)
            if kind == 'levels' and k == 3:
                for j in range(1, 5): a.plot([x + .08, x + 1.62], [1.7 + .34 * j] * 2, color=BLUE, lw=1, zorder=4)
            if kind == 'attend': a.annotate('', (7.3 + .4 * k, 5.0), (x + .85, 3.45), arrowprops=dict(arrowstyle='-|>', color=BLUE, lw=1.3, shrinkA=0, shrinkB=1))
            if kind == 'chain' and k < 3: a.annotate('', (x + 2.45, 2.55), (x + 1.7, 2.55), arrowprops=dict(arrowstyle='-|>', color=BLUE, lw=1.6, shrinkA=0, shrinkB=0))
        if kind != 'attend': a.annotate('', (8.5, 5.0), (8.5, 3.45), arrowprops=dict(arrowstyle='-|>', color=BLUE, lw=1.6, shrinkA=0, shrinkB=2))
        a.add_patch(FancyBboxPatch((7.1, 5.0), 2.8, 1.15, boxstyle='round,pad=0,rounding_size=.25', fc=BLUE, ec='none')); a.text(8.5, 5.57, 'quotes', ha='center', va='center', color='white', fontsize=10); a.text(0, .35, text, color=INK2, fontsize=9.3, va='center')
    save(f, 'models')


def memory():
    """Profit difference from the MLP in both implementations"""
    import torch_compare as C, torch_replication as R
    D, _ = C.load('torch_results'); rows = (('noise', None, 'Noise'), ('flow', None, 'Flow'), ('strategic', None, 'Whale in every episode'), ('mix', 2, 'Mixed market:\nwhale episodes')); f, ax = plt.subplots(1, 4, figsize=(12, 3.5), sharex=True, layout='constrained'); N = ['TempT', 'GRU', 'PoolT']
    for a, (e, part, title) in zip(ax, rows):
        a.axvline(0, color=INK2, lw=1); a.set_title(title)
        for j, m in enumerate(N):
            if m not in D[e]: a.text(0, j, '  not run', color=INK2, va='center', fontsize=9.5); continue
            x, y = ([PTS * R.values(D[e][k], v, 'mean', part) for v in (0, 1)] for k in (m, 'MLP')); t = stats.ttest_ind(sum(x) / 2, sum(y) / 2, equal_var=False); c = t.confidence_interval(); d = (sum(x) / 2).mean() - (sum(y) / 2).mean()
            a.plot([c.low, c.high], [j, j], color=INK, lw=2.4, solid_capstyle='round', zorder=2); a.scatter(d, j, s=70, color=INK, zorder=4, edgecolor='white', lw=1.2)
            for v, col, dy in ((0, BLUE, .22), (1, ORANGE, -.22)): a.scatter(x[v].mean() - y[v].mean(), j + dy, s=38, color=col, marker='os'[v], zorder=3, edgecolor='white', lw=.8)
            right = d > 0 and c.high < 6.5; a.text(c.high + .4 if right else c.low - .4, j, f'{d:+.1f}', va='center', ha='left' if right else 'right', fontsize=10); print(e, part, m, round(d, 2), round(c.low, 2), round(c.high, 2), round(t.pvalue, 4))
        clean(a, 'x'); a.set_ylim(-.6, 2.6); a.set_yticks(range(3), [NAME[m] for m in N] if a is ax[0] else [''] * 3); a.tick_params(axis='y', labelcolor=INK, labelsize=10.5)
    f.supxlabel('Average profit per episode compared with the MLP (points)', fontsize=10.5, color=INK2)
    f.legend([Line2D([], [], marker='o', ls='-', color=INK, lw=2.4, ms=8, mec='white'), Line2D([], [], marker='o', ls='', color=BLUE, ms=6), Line2D([], [], marker='s', ls='', color=ORANGE, ms=6)], ['both together, 95% interval', 'NumPy run', 'PyTorch run'], loc='outside upper right', ncols=3, frameon=False); save(f, 'memory')


def penalty():
    """Average profit against the worst 5% for the GRU arms"""
    import analyze as A, analyze_belief as B
    D = B.load('bel_mix'); g = lambda a: [PTS * np.array([A.met(r)[k] for r in B.pick(D, f'GRU:{a}', None)]) for k in ('mean', 'cvar')]; f, ax = plt.subplots(figsize=(7.4, 4.3), layout='constrained')
    for arms, c, mk, lab in ((('aux:0', 'fix:0.05', 'fix:0.15', 'fix:0.4'), BLUE, 'o', 'prediction + fixed penalty'), (('aux:0', 'adapt:0.1', 'adapt:0.3', 'adapt:0.8'), ORANGE, 's', 'prediction + penalty scaled by confidence')):
        P = np.array([[q.mean() for q in g(a)] for a in arms]); ax.plot(P[:, 1], P[:, 0], color=c, lw=1.6, alpha=.6); ax.scatter(P[1:, 1], P[1:, 0], s=64, color=c, marker=mk, edgecolor='white', lw=1.2, zorder=3, label=lab)
        for a, p in zip(arms[1:], P[1:]): ax.annotate(a.split(':')[1], p[::-1], (0, 9 if c == BLUE and a != 'fix:0.4' else -17), textcoords='offset points', ha='center', fontsize=9.5, color=INK2)
    for a, lab, dx, ha in (('base:0', 'plain GRU', 9, 'left'), ('aux:0', 'prediction only', 0, 'center')): p = [q.mean() for q in g(a)]; ax.scatter(p[1], p[0], s=74, color=INK, marker='D', zorder=4, edgecolor='white', lw=1.2); ax.annotate(lab, (p[1], p[0]), (dx, 0 if dx else 11), textcoords='offset points', ha=ha, va='center' if dx else 'bottom')
    ax.set_xlabel('average result in the worst 5% of episodes (points, right is safer)'); ax.set_ylabel('average profit (points)'); clean(ax, 'both'); ax.margins(.1); ax.legend(frameon=False, loc='lower left'); save(f, 'penalty')


def long():
    """Ten times the training"""
    import analyze_long as L, stress, why_long as W
    D, H = L.load(), W.whale(); m, c = L.table(D, 'mean'), L.table(D, 'cvar'); f, ax = plt.subplots(1, 3, figsize=(12, 4), layout='constrained')
    for a, (t, g) in zip(ax, (('Average profit per episode', lambda n, i: m[n, (1, 10)[i]]), ('Average of the worst 5% of episodes', lambda n, i: c[n, (1, 10)[i]]), ('Average profit when the whale reverses', lambda n, i: stress.seeds(H[n][i], ['reverses at 75'], np.mean)))):
        for j, n in enumerate(L.NETS):
            for i, (col, lab) in enumerate(((BLUE, '25,800 training episodes'), (ORANGE, '258,000 training episodes'))):
                y = PTS * g(n, i); x = j + (i - .5) * .4; a.bar(x, y.mean(), .36, color=col, label=lab if j == 0 else None, zorder=2); a.scatter(x + np.linspace(-.1, .1, 6), y, s=11, color=INK, zorder=3, lw=0); up = y.mean() > 0
                a.annotate(f'{y.mean():.0f}', (x, y.max() if up else y.min()), (0, 5 if up else -5), textcoords='offset points', ha='center', va='bottom' if up else 'top')
        a.set_title(t); clean(a); a.axhline(0, color=INK2, lw=1); a.set_xticks(range(3), ['MLP', 'GRU', 'Temporal\nTransformer']); a.tick_params(axis='x', labelcolor=INK); a.margins(y=.12)
    ax[0].set_ylabel('points'); f.legend(*ax[0].get_legend_handles_labels(), loc='outside lower center', ncols=2, frameon=False); save(f, 'long')


def stress_():
    """Changed whales: three ways of training, three networks each"""
    import stress
    C = (('noise', 'no whale\n(noise)'), ('flow', 'no whale\n(flow)'), ('strategic (standard)', 'steady\nwhale'), ('stops at 75', 'stops\nhalfway'), ('reverses at 75', 'reverses\nhalfway'), ('reverses at 50 and 100', 'reverses\ntwice'), ('2.4x speed', '2.4x\nfaster')); f, ax = plt.subplots(figsize=(10, 4.2), layout='constrained')
    ax.axhline(0, color=INK2, lw=1)
    for k, (g, lab, c) in enumerate((('specialist', 'trained with a whale in every episode', GREEN), ('mixed', 'trained on the mixed market', BLUE), ('random', 'trained on the mixed market, unpredictable whale', ORANGE))):
        r = stress.results(g)
        for j, (q, _) in enumerate(C):
            for i, (n, mk) in enumerate((('MLP', 'o'), ('GRU', 's'), ('TempT', '^'))): ax.scatter(j + (k - 1) * .27 + (i - 1) * .07, PTS * stress.seeds(r[n], [q], np.mean).mean(), color=c, marker=mk, s=42, edgecolor='white', lw=.7, zorder=3)
    ax.set_xticks(range(7), [l for _, l in C]); ax.tick_params(axis='x', labelcolor=INK); ax.set_ylabel('average profit (points)'); clean(ax)
    for j in range(6): ax.axvline(j + .5, color=GRID, lw=.8)
    h = [Line2D([], [], marker='o', ls='', color=c, ms=7) for c in (GREEN, BLUE, ORANGE)] + [Line2D([], [], marker=m, ls='', color=INK2, ms=6) for m in 'os^']; f.legend(h, ['whale in every training episode', 'mixed market', 'mixed market, unpredictable whale', 'MLP', 'GRU', 'Temporal Transformer'], loc='outside upper center', ncols=6, frameon=False, fontsize=9.5, columnspacing=1.2, handletextpad=.2); save(f, 'stress')


ALL = dict(markets=markets, models=models, memory=memory, penalty=penalty, long=long, stress=stress_)
if __name__ == '__main__':
    for k in sys.argv[1:] or ALL: ALL[k]()
