"""Every number used in the report, computed from the stored results. python report_numbers.py prints them."""
import json, os
import numpy as np
from scipy import stats
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import analyze as A, analyze_belief as B, analyze_long as L, analyze_tricks as K, stress, torch_compare as C, torch_replication as R, why_long as W
PTS = 20
NAME = dict(MLP='MLP', PoolT='Snapshot Transformer', GRU='GRU', TempT='Temporal Transformer')
one = lambda x: f'{x:.1f}'.replace('-0.0', '0.0'); sg = lambda x: f'{x:+.1f}'; pv = lambda p: 'p < 0.001' if p < .001 else f'p = {p:.3f}' if p < .01 else f'p = {p:.2f}'
row = lambda *c: '| ' + ' | '.join(c) + ' |'
head = lambda *c: row(*c) + '\n' + row(*['---'] * len(c))
met = lambda rs, k: np.array([A.met(r)[k] for r in rs], float) * (1 if k == 'win' else PTS)
losing = lambda rs: np.mean([(r < 0).mean() * 100 for r in rs])

def welch(x, y): t = stats.ttest_ind(x, y, equal_var=False); c = t.confidence_interval(); return x.mean() - y.mean(), c.low, c.high, t.pvalue

def numbers():
    N = {}; D, times = C.load('torch_results'); v = lambda e, m, i, k='mean', part=None: PTS * R.values(D[e][m], i, k, part); both = lambda *a, **k: (v(a[0], a[1], 0, **k) + v(a[0], a[1], 1, **k)) / 2
    # --- networks
    rule = json.load(open('out/rule_trend.json')); T = [head('Market', 'Method', 'Profit, NumPy', 'Profit, PyTorch', 'Worst 5%, NumPy', 'Worst 5%, PyTorch')]
    for e, lab in (('noise', 'Noise'), ('flow', 'Flow'), ('strategic', 'Strategic')):
        q = rule[e]['own']; T.append(row(lab, 'Tuned rule, no learning', one(PTS * q['mean']), '', one(PTS * q['cvar']), ''))
        for m in NAME: T.append(row('', NAME[m], *(f'{v(e, m, i).mean():.1f} ± {v(e, m, i).std(ddof=1):.1f}' for i in (0, 1)), *(one(v(e, m, i, 'cvar').mean()) for i in (0, 1))))
    N['TABLE_SINGLE'] = '\n'.join(T); T = [head('Method', 'All episodes, NumPy', 'PyTorch', 'Whale episodes, NumPy', 'PyTorch', 'Worst 5%, NumPy', 'PyTorch')]
    for m in ('MLP', 'GRU', 'TempT'): T.append(row(NAME[m], *(f'{v("mix", m, i).mean():.1f} ± {v("mix", m, i).std(ddof=1):.1f}' for i in (0, 1)), *(one(v('mix', m, i, 'mean', 2).mean()) for i in (0, 1)), *(one(v('mix', m, i, 'cvar').mean()) for i in (0, 1))))
    N['TABLE_MIXED'] = '\n'.join(T)
    for key, e, m, part in (('S_GRU', 'strategic', 'GRU', None), ('S_TT', 'strategic', 'TempT', None), ('S_HIST', 'strategic', 'MLPHist', None), ('S_SNAP', 'strategic', 'PoolT', None), ('S_LEVEL', 'strategic', 'LevelT', None), ('W_GRU', 'mix', 'GRU', 2), ('W_TT', 'mix', 'TempT', 2), ('M_GRU', 'mix', 'GRU', None), ('M_TT', 'mix', 'TempT', None), ('F_TT', 'flow', 'TempT', None), ('N_SNAP', 'noise', 'PoolT', None), ('F_SNAP', 'flow', 'PoolT', None)):
        d, lo, hi, p = welch(both(e, m, part=part), both(e, 'MLP', part=part)); N[key] = sg(d); N[key + '_CI'] = f'{lo:+.1f} to {hi:+.1f}'; N[key + '_P'] = pv(p)
        for i, q in enumerate('NT'): N[f'{key}_{q}'] = sg(v(e, m, i, part=part).mean() - v(e, 'MLP', i, part=part).mean())
    d, lo, hi, p = welch(both('mix', 'TempT', k='cvar'), both('mix', 'MLP', k='cvar')); N['M_TT_TAIL'], N['M_TT_TAIL_P'] = f'{-d:.1f}', pv(p)
    N['W_TT_PCT'] = f'{100 * (both("mix", "TempT", part=2).mean() / both("mix", "MLP", part=2).mean() - 1):.0f}%'; N['W_GRU_PCT'] = f'{100 * (both("mix", "GRU", part=2).mean() / both("mix", "MLP", part=2).mean() - 1):.0f}%'
    g = np.array([v(e, m, 1).mean() - v(e, m, 0).mean() for e in D for m in D[e]]); N.update(REP_N=str(len(g)), REP_AVG=f'{np.abs(g).mean():.1f}', REP_MAX=f'{np.abs(g).max():.1f}', REP_HOLM=f'{min(K.holm([stats.ttest_rel(v(e, m, 1), v(e, m, 0)).pvalue for e in D for m in D[e]])):.2f}', REP_HOURS=f'{sum(t[1] for t in times) / 3600:.1f}', REP_SEED=f'{np.sqrt(np.mean([v(e, m, i).var(ddof=1) for e in D for m in D[e] for i in (0, 1)])):.1f}')
    a = np.array([np.abs(t['curve'] - n['curve'])[0] for M in D.values() for d in M.values() for n, t in d.values()]); N['REP_FIRST'] = f'{a.max():.0e}'
    single = lambda pre, m: [r['ret'] for _, r in sorted(A.load(pre)['strategic', m].items())]; base = {m: met(single('main', m), 'mean').mean() for m in ('MLP', 'GRU')}
    for m in base: N[f'NODRIFT_{m}'] = f'{100 * (1 - met(single("nodrift", m), "mean").mean() / base[m]):.0f}%'
    o = single('oracle', 'MLP'); N.update(ORACLE_0=one(base['MLP']), ORACLE_1=one(met(o, 'mean').mean()), ORACLE_T0=one(met(single('main', 'MLP'), 'cvar').mean()), ORACLE_T1=one(met(o, 'cvar').mean()))
    # --- ten times the training
    D10 = L.load(); m, c = L.table(D10, 'mean'), L.table(D10, 'cvar'); am, ga, sp = L.amount(D10), L.gaps(D10, 10), W.split(); T = [head('Network', 'Profit, 1x', 'Profit, 10x', 'Holm p', 'Worst 5%, 1x', 'Worst 5%, 10x', 'p', 'Mean position, 1x → 10x')]
    for n in L.NETS: T.append(row(NAME[n], one(PTS * m[n, 1].mean()), one(PTS * m[n, 10].mean()), pv(am[n][1])[2:].lstrip('= '), one(PTS * c[n, 1].mean()), one(PTS * c[n, 10].mean()), pv(am[n][2][3])[2:].lstrip('= '), f'{sp[n, 1]["mean |position|, lots"].mean():.1f} → {sp[n, 10]["mean |position|, lots"].mean():.1f} lots'))
    N['TABLE_LONG'] = '\n'.join(T); gain = [100 * (m[n, 10].mean() / m[n, 1].mean() - 1) for n in L.NETS]; tail = [100 * (c[n, 10].mean() / c[n, 1].mean() - 1) for n in L.NETS]; N.update(L_GAIN=f'{min(gain):.0f}% to {max(gain):.0f}%', L_TAIL=f'{min(tail):.0f}% to {max(tail):.0f}%')
    for key, pair in (('L_GM', ('GRU', 'MLP')), ('L_TM', ('TempT', 'MLP')), ('L_TG', ('TempT', 'GRU'))): N[key], N[key + '_P'] = sg(PTS * ga[pair][0]), pv(ga[pair][4])
    H = W.whale()
    for n in L.NETS:
        for i, k in enumerate((1, 10)): N[f'REV_{n}_{k}'] = f'{PTS * stress.seeds(H[n][i], ["reverses at 75"], np.mean).mean():.0f}'; N[f'MOVE_{n}_{k}'] = f'{sp[n, k]["price moves, strategic"].mean():.0f}'
        N[f'RATIO_{n}'] = f'{sp[n, 1]["mean/sd"].mean():.2f} to {sp[n, 10]["mean/sd"].mean():.2f}'
    # --- prediction and penalty
    DB = B.load('bel_mix'); arm = lambda a: B.pick(DB, f'GRU:{a}', None); T = [head('GRU trained with', 'Average profit', 'Losing episodes per 100', 'Worst 5%')]
    for a, lab in (('base:0', 'profit only'), ('aux:0', 'direction prediction'), ('fix:0.05', 'prediction, fixed penalty 0.05'), ('fix:0.15', '**prediction, fixed penalty 0.15**'), ('fix:0.4', 'prediction, fixed penalty 0.4'), ('adapt:0.1', 'prediction, scaled penalty 0.1'), ('adapt:0.3', 'prediction, scaled penalty 0.3'), ('adapt:0.8', 'prediction, scaled penalty 0.8')): r = arm(a); T.append(row(lab, f'{met(r, "mean").mean():.1f} ± {met(r, "mean").std(ddof=1):.1f}', one(losing(r)), one(met(r, 'cvar').mean())))
    N['TABLE_PENALTY'] = '\n'.join(T); b, f, x = arm('base:0'), arm('fix:0.15'), arm('aux:0'); tb, tf = met(b, 'cvar'), met(f, 'cvar')
    N.update(PEN_CUT=f'{100 * (1 - tf.mean() / tb.mean()):.0f}%', PEN_CUT_P=pv(welch(tf, tb)[3]), PEN_MEAN=sg(met(f, 'mean').mean() - met(b, 'mean').mean()), PEN_MEAN_P=pv(welch(met(f, 'mean'), met(b, 'mean'))[3]), PRED=f'{100 * (met(x, "mean").mean() / met(b, "mean").mean() - 1):.0f}%', PRED_P=pv(welch(met(x, 'mean'), met(b, 'mean'))[3]), PEN_T0=one(tb.mean()), PEN_T1=one(tf.mean()), PEN_L0=one(losing(b)), PEN_L1=one(losing(f)))
    fg = B.frontier_gap(DB, 'GRU', None, 'cvar'); k = 'average'; N['SCALED'], N['SCALED_LO'], N['SCALED_HI'] = (sg(PTS * x) for x in fg[k][:3])
    # --- changed whales
    ST = {g: stress.results(g) for g in ('specialist', 'mixed', 'random')}; sr = json.load(open('out/stress_rule.json')); Q = (('noise', 'Noise'), ('flow', 'Flow'), ('strategic (standard)', 'Steady whale'), ('stops at 75', 'Stops halfway'), ('reverses at 75', 'Reverses halfway'), ('reverses at 50 and 100', 'Reverses twice'), ('2.4x speed', '2.4x faster')); z = lambda q: f'{q:.0f}'.replace('-0', '0') if abs(q) < .5 else f'{q:.0f}'
    T = [head('Trained on', 'Network', *(l for _, l in Q)), row('nothing', 'Inventory rule', *(z(PTS * sr['inventory skew'][q]['mean']) for q, _ in Q))]
    for g, lab in (('specialist', 'strategic only'), ('mixed', 'mixed'), ('random', 'mixed, unpredictable whale')):
        for n in ('MLP', 'GRU', 'TempT'): T.append(row(lab, NAME[n], *(z(PTS * stress.seeds(ST[g][n], [q], np.mean).mean()) for q, _ in Q)))
    N['TABLE_STRESS'] = '\n'.join(T); u = [PTS * welch(*(stress.seeds(ST[g][n], stress.UNSEEN, np.mean) for g in ('random', 'mixed')))[0] for n in ('MLP', 'GRU', 'TempT')]; N['RANDOM'] = f'{min(-q for q in u):.0f} to {max(-q for q in u):.0f}'; N['SPEC_REV'] = f'{-PTS * max(stress.seeds(ST["specialist"][n], ["reverses at 75"], np.mean).mean() for n in ("MLP", "GRU", "TempT")):.0f}'
    for key, n in (('X_TT', 'TempT'), ('X_GRU', 'GRU')):
        for c, q in (('STEADY', 'strategic (standard)'), ('REV', 'reverses at 75')): d, _, _, p = welch(*(PTS * stress.seeds(ST['mixed'][k], [q], np.mean) for k in (n, 'MLP'))); N[f'{key}_{c}'], N[f'{key}_{c}_P'] = sg(d), pv(p)
    q = [welch(*(PTS * stress.seeds(ST[g][n], [e], np.mean) for g in ('random', 'mixed'))) for n in ('MLP', 'GRU', 'TempT') for e in ('noise', 'flow')]; N['RANDOM_CALM'] = f'{min(x[0] for x in q):.0f} to {max(x[0] for x in q):.0f}'; N['RANDOM_P'] = pv(max(welch(*(stress.seeds(ST[g][n], stress.UNSEEN, np.mean) for g in ('random', 'mixed')))[3] for n in ('MLP', 'GRU', 'TempT')))
    N['SPEC_CALM'] = f'{-PTS * max(stress.seeds(ST["specialist"][n], [e], np.mean).mean() for n in ("MLP", "GRU", "TempT") for e in ("noise", "flow")):.0f}'
    d = [np.mean([r.mean() for r in single(pre, m)]) for pre in ('main', 'long') for m in ('MLP', 'GRU')]; N.update(DBL_MLP0=one(PTS * d[0]), DBL_MLP1=one(PTS * d[2]), DBL_GAP0=one(PTS * (d[1] - d[0])), DBL_GAP1=one(PTS * (d[3] - d[2])))
    # --- tricks
    DK = K.load(); T0, T1 = K.table(DK, 'mean'), K.table(DK, 'cvar'); P = {a: PTS * np.mean([T0[n, a] for n in K.NETS], 0) for a in ('now', 'lam', 'grow', 'both')}; hp = dict(zip(K.ARMS[1:], K.holm([K.paired(P[a], P['now'])[3] for a in K.ARMS[1:]])))
    for a in ('lam', 'grow'): N[f'TR_{a}'], N[f'TR_{a}_P'] = sg((P[a] - P['now']).mean()), pv(hp[a])
    for n in ('MLP', 'GRU'):
        for a in ('now', 'lam'): N[f'TR_TAIL_{n}_{a}'] = f'{PTS * T1[n, a].mean():.0f}'
    return N

if __name__ == '__main__':
    for k, x in numbers().items(): print(f'[{k}] {x}' if '\n' not in x else f'[{k}]\n{x}')
