"""PyTorch results next to the NumPy results that started from the same weights, markets and random numbers.
Usage: python torch_compare.py [folder] -> table on screen and <folder>/compare.png. Works with whatever jobs are finished.
The default folder is torch_out (your own run); torch_results holds the complete Colab run of 2026-12-25."""
import glob, os, sys
import numpy as np
from scipy import stats
import analyze as A
HERE = os.path.dirname(os.path.abspath(__file__)); NAMES = dict(mix='mixed markets', noise='noise', flow='flow', strategic='strategic')


def load(folder='torch_out'):
    """-> {env: {network: {seed: (numpy, torch)}}} with dicts of ret and curve, and the list of time records"""
    D, times = {}, []
    for p in sorted(glob.glob(f'{HERE}/{folder}/*.npz')):
        job = os.path.basename(p)[:-4]
        with np.load(p) as t, np.load(f'{HERE}/reference/{job}.npz') as n:
            assert t['runs'].tolist() == n['runs'].tolist() and t['ret'].shape == n['ret'].shape; times.append((job, float(t['seconds']), float(t['sim_seconds']), str(t['device'])))
            T, N = ({k: z[k] for k in ('ret', 'curve')} for z in (t, n)); env = str(n['env'])
            for i, r in enumerate(n['runs']): m, s = r.split('|')[:2]; D.setdefault(env, {}).setdefault(m, {})[int(s)] = tuple(dict(ret=z['ret'][i], curve=z['curve'][:, i]) for z in (N, T))
    return D, times


def rows(M):
    """per network: seeds and per-seed (numpy, torch) values of mean return and worst-5% mean"""
    return {m: (sorted(d), {q: np.array([[A.met(z['ret'])[q] for z in d[s]] for s in sorted(d)]) for q in ('mean', 'cvar')}) for m, d in M.items()}


def report(D, times):
    for env, M in D.items():
        R = rows(M); print(f'\n=== {NAMES[env]} (1 point = 0.05)\n{"network":11s}{"seeds":>5s} | {"mean return":^40s} | {"worst-5% mean":^24s}\n{"":17s}| {"NumPy":>8s}{"PyTorch":>9s}{"gap":>8s}{"p":>7s}{"seed sd":>8s} | {"NumPy":>8s}{"PyTorch":>9s}{"gap":>7s}')
        for m, (s, q) in R.items():
            a, c = q['mean'], q['cvar']; d = a[:, 1] - a[:, 0]; many = len(s) > 1; p = f'{stats.ttest_rel(a[:, 1], a[:, 0]).pvalue:7.2f}' if many and d.std() > 0 else f'{"-":>7s}'
            print(f'{m:11s}{len(s):5d} | {a[:, 0].mean():8.3f}{a[:, 1].mean():9.3f}{d.mean():+8.3f}{p}' + (f'{a[:, 0].std(ddof=1):8.3f}' if many else f'{"-":>8s}') + f' | {c[:, 0].mean():8.2f}{c[:, 1].mean():9.2f}{(c[:, 1] - c[:, 0]).mean():+7.2f}')
        if 'MLP' in R:
            print('advantage over the MLP in mean return, NumPy -> PyTorch:  ' + '  '.join(f'{m} {np.subtract(q["mean"], R["MLP"][1]["mean"]).mean(0)[0]:+.3f} -> {np.subtract(q["mean"], R["MLP"][1]["mean"]).mean(0)[1]:+.3f}' for m, (s, q) in R.items() if m != 'MLP' and s == R['MLP'][0]))
        g = np.array([np.abs(t['curve'] - n['curve']) for d in M.values() for n, t in d.values()]); same = (g < 1e-3).all(0); k = len(same) if same.all() else int(np.argmin(same))
        print(f'training scores of all networks agree to 0.001 for the first {k} of {len(same)} rounds')
    print('\ntime: ' + '; '.join(f'{j} {s / 60:.0f} min on {d}, {q / s:.0%} of it in the simulator' for j, s, q, d in times))


def draw(D, path):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    ink, grid, blue, orange = '#33322e', '#e6e4dd', '#2a78d6', '#eb6834'; plt.rcParams.update({'font.size': 10, 'text.color': ink, 'axes.labelcolor': ink, 'xtick.color': ink, 'ytick.color': ink})
    n = max(len(M) for M in D.values()); f, ax = plt.subplots(2 * len(D), n, figsize=(2.6 * n, 4.8 * len(D)), squeeze=False, layout='constrained')
    for e, (env, M) in enumerate(D.items()):
        R = rows(M); lo, hi = [], []
        for j in range(n):
            u, v = ax[2 * e, j], ax[2 * e + 1, j]
            if j >= len(M): u.axis('off'); v.axis('off'); continue
            m, d = list(M.items())[j]; w = 10
            for z, (lab, c, ls) in enumerate((('NumPy', blue, '-'), ('PyTorch', orange, '--'))):
                y = np.mean([p[z]['curve'] for p in d.values()], 0); y = np.convolve(y, np.ones(w) / w, 'valid'); u.plot(np.arange(len(y)) + w / 2, y, ls, color=c, lw=2, label=lab)
            u.set_title(f'{m}, {NAMES[env]}', fontsize=10); u.set_xlabel('training round'); lo.append(u.get_ylim()[0]); hi.append(u.get_ylim()[1]); q = R[m][1]['mean']
            for a, b in q: v.plot([0, 1], [a, b], color='#b9b7ae', lw=1, zorder=1)
            for z, c in ((0, blue), (1, orange)): v.scatter(np.full(len(q), z), q[:, z], s=42, color=c, zorder=2, edgecolor='white', linewidth=1.5)
            v.set_xticks([0, 1], ['NumPy', 'PyTorch']); v.set_xlim(-.4, 1.4)
            for x in (u, v): x.grid(axis='y', color=grid); x.set_axisbelow(True); x.spines[['top', 'right']].set_visible(False)
        ax[2 * e, 0].set_ylabel('return while training'); ax[2 * e + 1, 0].set_ylabel('final test return\n(one line = one seed)'); ax[2 * e, 0].legend(frameon=False, loc='lower right')
        a = np.concatenate([q['mean'].ravel() for _, q in R.values()]); pad = .15 * (np.ptp(a) + .05)
        for j in range(len(M)): ax[2 * e, j].set_ylim(min(lo), max(hi)); ax[2 * e + 1, j].set_ylim(a.min() - pad, a.max() + pad)
    f.savefig(path, dpi=130); plt.close(f)


if __name__ == '__main__':
    folder = sys.argv[1] if len(sys.argv) > 1 else 'torch_out'; D, times = load(folder)
    if not D: raise SystemExit('nothing finished yet: run torch_study.py first')
    report(D, times); draw(D, f'{HERE}/{folder}/compare.png'); print(f'figure: {folder}/compare.png')
