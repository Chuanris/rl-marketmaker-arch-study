"""Rebuild every table of the study from out/*.npz into RESULTS.md. One training seed = one observation."""
import glob, os, numpy as np
from scipy import stats
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import analyze as A
KEYS = ('mean', 'sd', 'cvar', 'win', 'sharpe'); L = []

def group(pre, env, m): return [v['ret'] for _, v in sorted(A.load(pre)[env, m].items())]
def vals(g, k): return np.array([A.met(r)[k] for r in g], float)
def table(title, G, pairs, note=''):
    L.extend([f'\n## {title}\n', note + '\n' if note else '', '| model | seeds | mean return | seed sd | sd of return | worst-5% mean | win % | mean/sd |', '|---|---|---|---|---|---|---|---|'])
    for m, g in G.items():
        v = {k: vals(g, k) for k in KEYS}
        L.append(f"| {m} | {len(g)} | {v['mean'].mean():.3f} | {v['mean'].std(ddof=1):.3f} | {v['sd'].mean():.2f} | {v['cvar'].mean():.2f} | {v['win'].mean():.0f} | {v['sharpe'].mean():.2f} |")
    if pairs: L.extend(['', '| difference | mean return [95% CI] | p | sd p | worst-5% mean | p |', '|---|---|---|---|---|---|'])
    for a, b in pairs:
        A.rng = np.random.default_rng(0); d = lambda k: vals(G[a], k).mean() - vals(G[b], k).mean(); p = lambda k: stats.ttest_ind(vals(G[a], k), vals(G[b], k), equal_var=False).pvalue
        lo, hi = A.boot(vals(G[a], 'mean'), vals(G[b], 'mean'))
        L.append(f"| {a} - {b} | {d('mean'):+.3f} [{lo:+.3f}, {hi:+.3f}] | {p('mean'):.4f} | {p('sd'):.4f} | {d('cvar'):+.2f} | {p('cvar'):.4f} |")

main = ['MLP', 'MLPBig', 'PoolT', 'LevelT', 'LevelNoAtt', 'GRU']
for e in ('noise', 'flow', 'strategic'):
    G = {m: group('main', e, m) for m in main}; G['TempT'] = group('mem', e, 'TempT')
    if e == 'strategic': G['MLPHist'] = group('mem', e, 'MLPHist')
    table(f'Corrected market: {e}', G, [(m, 'MLP') for m in G if m != 'MLP'] + [('LevelT', 'LevelNoAtt')])
for e in ('noise', 'flow', 'strategic'):
    table(f'Original project rules, with fees: {e}', {m: group('orig', e, m) for m in ('MLP', 'PoolT')}, [('PoolT', 'MLP')], 'Includes the hidden 20-lot starting position.')
s = 'strategic'
G = {f'{m} 2x training': group('long', s, m) for m in ('MLP', 'GRU', 'TempT')}; G['MLP told whale direction (1x training)'] = group('oracle', s, 'MLP')
table('Strategic, twice the training', G, [('GRU 2x training', 'MLP 2x training'), ('TempT 2x training', 'MLP 2x training'), ('TempT 2x training', 'GRU 2x training')])
G = {'MLP': group('main', s, 'MLP'), 'GRU': group('main', s, 'GRU'), **{f'{m} penalty {p}': group('pen', s, f'{m}+pen{p}') for m in ('MLP', 'GRU') for p in ('0.05', '0.15')}}
table('Strategic, inventory penalty', G, [(k, k.split()[0]) for k in G if 'penalty' in k])
G = {'MLP': G['MLP'], 'MLP no drift/flow inputs': group('nodrift', s, 'MLP'), 'GRU': G['GRU'], 'GRU no drift/flow inputs': group('nodrift', s, 'GRU')}
table('Strategic, without the price-drift and order-flow inputs', G, [('MLP no drift/flow inputs', 'MLP'), ('GRU no drift/flow inputs', 'GRU')])
X = {}
for f in sorted(glob.glob('out/mix_mix_s?.npz')):
    z = np.load(f)
    for i, r in enumerate(z['runs']): X.setdefault(r.split('|')[0], []).append(z['ret'][i].reshape(-1, 3, 83))
for k, e in enumerate(('all markets', 'noise episodes', 'flow episodes', 'strategic episodes')):
    G = {m: [x.ravel() if k == 0 else x[:, k - 1].ravel() for x in v] for m, v in X.items()}
    table(f'Mixed markets, type hidden from the agent: {e}', G, [(m, 'MLP') for m in G if m != 'MLP'])

# --- direction prediction and inventory penalty (DESIGN_belief.md)
import json, analyze_belief as B, stress
ARM = {'base:0': 'no prediction, no penalty', 'aux:0': 'prediction', **{f'fix:{p}': f'prediction + fixed penalty {p}' for p in ('0.05', '0.15', '0.4')}, **{f'adapt:{p}': f'prediction + confidence-scaled penalty {p}' for p in ('0.1', '0.3', '0.8')}}
MIX = (('all markets', None), ('noise episodes', 0), ('flow episodes', 1), ('strategic episodes', 2))
for pre, fam, lab, parts in (('bel_mix', 'GRU', 'mixed markets', MIX), ('bel_strategic', 'GRU', 'trained on strategic only', (('strategic', None),)), ('belT_mix', 'TempT', 'mixed markets', MIX)):
    D = B.load(pre)
    for name, part in parts:
        G = {ARM[k.split(':', 1)[1]]: B.pick(D, k, part) for k in D}; b = ARM['base:0']; pairs = [(m, b) for m in G if m != b]; f15, a3, ax = 'prediction + fixed penalty 0.15', 'prediction + confidence-scaled penalty 0.3', 'prediction'
        table(f'Prediction and penalty, {fam}, {lab}: {name}', G, pairs + ([(f15, ax)] if ax in G else []) + [(a3, f15)])
        if fam == 'GRU':
            L.extend(['', 'Confidence-scaled minus fixed penalty at equal mean return (pre-registered test; the primary one is mixed markets, all markets, worst-5% mean):', '', '| arm | worst-5% mean [95% CI] | sd [95% CI] | inside the fixed-penalty curve |', '|---|---|---|---|'])
            c, d = (B.frontier_gap(D, fam, part, key) for key in ('cvar', 'sd'))
            for k in c: L.append(f"| {k.replace(fam + ':adapt:', '')} | {c[k][0]:+.3f} [{c[k][1]:+.3f}, {c[k][2]:+.3f}] | {d[k][0]:+.3f} [{d[k][1]:+.3f}, {d[k][2]:+.3f}] | {'yes' if c[k][3] else 'no'} |")

# --- markets that differ from the training market (DESIGN_robust.md)
R = {g: stress.results(g) for g in stress.GROUPS if os.path.exists(f'out/stress_{g}.npz')}; rule = json.load(open('out/stress_rule.json')); C = list(stress.CASES)
WHERE = {'specialist': 'strategic only', 'mixed': 'mixed', 'random': 'mixed, random whale', 'belief': 'mixed, with prediction runs', 'tricks': 'mixed, less noisy updates', 'long1': 'mixed, seeds 12-17', 'long10': 'mixed, 10x training'}
for lab, key, f in (('mean return', 'mean', np.mean), ('worst-5% mean', 'cvar', stress.cvar)):
    L.extend([f'\n## Changed markets, no retraining: {lab}\n', 'Not seen by any training: ' + ', '.join(stress.UNSEEN) + '.\n', '| trained on | model | ' + ' | '.join(C) + ' |', '|---' * (len(C) + 2) + '|'])
    for m, r in rule.items(): L.append(f'| no learning | {m} | ' + ' | '.join(f'{r[c][key]:.2f}' for c in C) + ' |')
    for g, r in R.items():
        for m, x in r.items(): L.append(f'| {WHERE[g]} | {m} | ' + ' | '.join(f'{stress.seeds(x, [c], f).mean():.2f}' for c in C) + ' |')
if 'random' in R:
    L.extend(['\n## Effect of training with a random whale\n', 'Against the ordinary mixed training of the same architecture. The pre-registered primary outcome is the mean return over the three unseen markets.\n', '| model | markets | mean return, ordinary | random whale | difference [95% CI] | p | worst-5% mean difference | p |', '|---|---|---|---|---|---|---|---|'])
    for m, ref in (('MLP', 'MLP'), ('GRU', 'GRU'), ('TempT', 'TempT'), ('GRU fixed penalty', 'GRU'), ('GRU adaptive penalty', 'GRU')):
        for lab, cs in (('unseen (primary)', stress.UNSEEN), *((c, [c]) for c in C)):
            a, b = (stress.seeds(x, cs, np.mean) for x in (R['random'][m], R['mixed'][ref])); t = stats.ttest_ind(a, b, equal_var=False); ci = t.confidence_interval()
            u, v = (stress.seeds(x, cs, stress.cvar) for x in (R['random'][m], R['mixed'][ref]))
            L.append(f'| {m} | {lab} | {b.mean():.2f} | {a.mean():.2f} | {a.mean() - b.mean():+.2f} [{ci.low:+.2f}, {ci.high:+.2f}] | {t.pvalue:.4f} | {u.mean() - v.mean():+.2f} | {stats.ttest_ind(u, v, equal_var=False).pvalue:.4f} |')

# --- less noisy updates (DESIGN_tricks.md): same episodes, arms share seeds, so differences are paired
import analyze_tricks as K
if glob.glob('out/tricks_mix_s*.npz'):
    D = K.load(); NAME = dict(now='current setting', lam='GAE lambda 0.8', grow='growing batch', both='both')
    L.extend(['\n## Less noisy updates, mixed markets\n', 'Paired t-tests over 6 seeds. Primary outcome: mean return, MLP and GRU averaged, with Holm correction. The last two rows of each block were not part of the criterion.\n', '| outcome | model | ' + ' | '.join(NAME.values()) + ' |', '|---' * 6 + '|'])
    T0 = K.table(D, 'mean'); P = {a: np.mean([T0[n, a] for n in K.NETS], 0) for a in NAME}; ps = dict(zip(K.ARMS[1:], K.holm([K.paired(P[a], P['now'])[3] for a in K.ARMS[1:]])))
    L.append(f"| **mean return (primary)** | average | {P['now'].mean():.3f} | " + ' | '.join(f"{P[a].mean():.3f} ({(P[a] - P['now']).mean():+.3f}, Holm p {ps[a]:.4f})" for a in K.ARMS[1:]) + ' |')
    for lab, q, part in (('mean return', 'mean', None), ('worst-5% mean', 'cvar', None), ('strategic episodes, mean return', 'mean', 2), ('noise episodes, mean return', 'mean', 0)):
        t = K.table(D, q, part)
        for n in K.NETS: L.append(f"| {lab} | {n} | {t[n, 'now'].mean():.3f} | " + ' | '.join('{:.3f} ({:+.3f}, p {:.4f})'.format(t[n, a].mean(), *[K.paired(t[n, a], t[n, 'now'])[i] for i in (0, 3)]) for a in K.ARMS[1:]) + ' |')

# --- ten times the training (DESIGN_long.md)
import analyze_long as N
if glob.glob('out/long10_mix_s*.npz'):
    D = N.load(); m, c = N.table(D, 'mean'), N.table(D, 'cvar'); ci = '{:+.3f} [{:+.3f}, {:+.3f}]'
    L.extend(['\n## Ten times the training, mixed markets\n', 'Paired t-tests over 6 seeds, Holm correction over the three models. Passing needs a higher mean return and a worst-5% mean that is not worse.\n', '| model | mean return, 1x | 10x | difference [95% CI] | Holm p | worst-5% mean, 1x | 10x | difference [95% CI] | p | passed |', '|---' * 10 + '|'])
    for n, (r, h, t, ok) in N.amount(D).items(): L.append(f"| {n} | {m[n, 1].mean():.3f} | {m[n, 10].mean():.3f} | {ci.format(*r[:3])} | {h:.4f} | {c[n, 1].mean():.2f} | {c[n, 10].mean():.2f} | {ci.format(*t[:3])} | {t[3]:.4f} | {'yes' if ok else 'no'} |")
    L.extend(['', 'Gaps in mean return between models (Welch, Holm correction). "Gap gone" needs the whole interval within 0.05.\n', '| training | difference | mean return [95% CI] | Holm p | verdict |', '|---' * 5 + '|'])
    for k in (1, 10):
        for (a, b), (d, lo, hi, p, h, v) in N.gaps(D, k).items(): L.append(f'| {k}x | {a} - {b} | {ci.format(d, lo, hi)} | {h:.4f} | {v} |')

open('RESULTS.md', 'w', encoding='utf8', newline='\n').write('# Results\n\nGenerated by `compare.py`. p-values are Welch t-tests across training seeds, not corrected for the number of comparisons.\n' + '\n'.join(L) + '\n')
print('wrote RESULTS.md,', sum(l.startswith('## ') or l.startswith('\n## ') for l in L), 'tables')
