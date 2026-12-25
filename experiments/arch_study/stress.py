"""Score saved policies, without retraining, in markets that differ from the training one (see DESIGN_robust.md).
stress.py                      score every group in every market -> out/stress_<group>.npz (one group: stress.py <group>)
stress.py report               tables and the pre-registered test"""
import glob, os, sys, numpy as np, fastsim as F, models as M, whales
from nn import T
HERE = os.path.dirname(os.path.abspath(__file__)); SH = os.path.join(HERE, '..', '..', 'initial_shape')
CASES = {'noise': ('noise', {}), 'flow': ('flow', {}), 'strategic (standard)': ('strategic', {}),
         'half speed': ('strategic', dict(every=6.)), '1.5x speed': ('strategic', dict(every=2.)), 'reverses at 75': ('strategic', dict(flips=(75.,))),
         'stops at 75': ('strategic', dict(stop=75.)), 'reverses at 50 and 100': ('strategic', dict(flips=(50., 100.))), '2.4x speed': ('strategic', dict(every=1.25))}
UNSEEN = ('stops at 75', 'reverses at 50 and 100', '2.4x speed')            # in neither training distribution
S6 = [f's{i}' for i in range(6)]
GROUPS = {'specialist': ('long_strategic', 'abc', {'MLP': 'MLP', 'GRU': 'GRU', 'TempT': 'TempT'}),        # strategic only, 2x training
          'mixed': ('mix_mix', S6, {'MLP': 'MLP', 'GRU': 'GRU', 'TempT': 'TempT'}),
          'random': ('rob_mix', S6, {'MLP:base:0': 'MLP', 'GRU:base:0': 'GRU', 'TempT:base:0': 'TempT', 'GRU:fix:0.15': 'GRU fixed penalty', 'GRU:adapt:0.3': 'GRU adaptive penalty'}),
          'tricks': ('tricks_mix', [f's{i}' for i in range(12, 18)], {f'{m}:{k}': f'{m} {k}' for m in ('MLP', 'GRU') for k in ('now', 'lam', 'grow', 'both')}),   # DESIGN_tricks.md
          **{g: (f'{g}_mix', [f's{i}' for i in range(12, 18)], {f'{m}:{t}': m for m in N}) for g, t, N in (('long1', 'x1', ('TempT',)), ('long10', 'x10', ('MLP', 'GRU', 'TempT')))},   # DESIGN_long.md
          'belief': ('bel_mix', [f's{i}' for i in range(6, 12)], {'GRU:base:0': 'GRU', 'GRU:fix:0.15': 'GRU fixed penalty', 'GRU:adapt:0.3': 'GRU adaptive penalty'})}

def load(pre, parts, names):
    """-> [(name, seed, net)]; the prediction head of belief arms is not needed to act"""
    L = []
    for f in parts:
        z, w = np.load(f'{HERE}/out/{pre}_{f}.npz'), np.load(f'{HERE}/out/{pre}_{f}_w.npz')
        for i, r in enumerate(z['runs']):
            tag, s = r.split('|')[:2]
            if tag not in names: continue
            net = M.MODELS[tag.split(':')[0]](0, 41)
            for j, p in enumerate(net.ps): assert p.d.shape == w[f'{i}_{j}'].shape; p.d = w[f'{i}_{j}']
            L.append((names[tag], int(s), net))
    return L

def score(L, case, n, seed):
    env, kw = CASES[case]; sim = whales.Whale(len(L) * n, env, seed, 'fixed', shape_dir=SH)
    for k, v in kw.items(): setattr(sim, k, v)
    o = sim.reset(); hs = [q[2].init(n) if q[2].seq else None for q in L]
    for _ in range(F.NSTEP):
        a = np.empty((len(o), 12), np.float32)
        for i, (_, _, net) in enumerate(L):
            sl = slice(i * n, (i + 1) * n)
            if net.seq: (p, _), h = net.cell(o[sl], hs[i]); hs[i] = T(h.d)
            else: p, _ = net(o[sl])
            a[sl] = p.d
        z = np.concatenate([a.reshape(-1, 2, 6), np.zeros((len(a), 2, 1), a.dtype)], 2); z = np.exp(z - z.max(2, keepdims=True)); z /= z.sum(2, keepdims=True); o = sim.step(z[:, 0], z[:, 1])[0]
    return sim.equity().reshape(len(L), n)

def _task(group, case, n, seed): return score(load(*GROUPS[group]), case, n, seed).astype(np.float32)

def run(group, n=500, chunk=250):
    """Every (market, chunk) has its own seed, so the numbers do not depend on how many processes (JOBS) share the work"""
    from concurrent.futures import ProcessPoolExecutor
    L = load(*GROUPS[group]); K = range(n // chunk)
    with ProcessPoolExecutor(int(os.environ.get('JOBS', 6))) as ex:
        fut = {(c, k): ex.submit(_task, group, c, chunk, 5150 + 101 * k) for c in CASES for k in K}
        out = {c: np.concatenate([fut[c, k].result() for k in K], 1) for c in CASES}
    np.savez(f'{HERE}/out/stress_{group}.npz', runs=np.array([f'{q[0]}|{q[1]}' for q in L]), **out); print(group, len(L), 'policies', flush=True)

def results(group):
    """-> {model: {case: (seeds, episodes)}}"""
    z = np.load(f'{HERE}/out/stress_{group}.npz'); name = np.array([r.split('|')[0] for r in z['runs']]); return {m: {c: z[c][name == m] for c in CASES} for m in dict.fromkeys(name)}
def seeds(r, cases, f): return np.mean([[f(x) for x in r[c]] for c in cases], 0)            # one number per seed
def cvar(x): return x[x <= np.quantile(x, .05)].mean()

def report():
    from scipy import stats
    R = {g: results(g) for g in GROUPS if os.path.exists(f'{HERE}/out/stress_{g}.npz')}
    for lab, f in (('mean return', np.mean), ('worst-5% mean', cvar)):
        print(f'\n== {lab}'); print(' ' * 34 + ''.join(f'{c[:13]:>14s}' for c in CASES))
        for g, r in R.items():
            for m, x in r.items(): print(f'{g:11s}{m:23s}' + ''.join(f'{seeds(x, [c], f).mean():14.2f}' for c in CASES))
    print('\n== change against the ordinary mixed training (same architecture; 95% interval over seeds)')
    for m, ref in (('MLP', 'MLP'), ('GRU', 'GRU'), ('TempT', 'TempT'), ('GRU fixed penalty', 'GRU'), ('GRU adaptive penalty', 'GRU')):
        if 'random' not in R: break
        for lab, cs in (('PRIMARY unseen markets', UNSEEN), ('noise', ['noise']), ('flow', ['flow']), ('standard whale', ['strategic (standard)']), ('reverses at 75', ['reverses at 75'])):
            for k, f in (('mean', np.mean), ('cvar', cvar)):
                a, b = seeds(R['random'][m], cs, f), seeds(R['mixed'][ref], cs, f); t = stats.ttest_ind(a, b, equal_var=False); ci = t.confidence_interval()
                print(f'{m:21s}{lab:24s}{k:5s}{b.mean():+7.2f} ->{a.mean():+7.2f}  diff {a.mean() - b.mean():+.2f} [{ci.low:+.2f},{ci.high:+.2f}] p={t.pvalue:.4f}')

if __name__ == '__main__':
    a = sys.argv[1:]
    if a == ['report']: report()
    else: [run(g) for g in (a or GROUPS)]
