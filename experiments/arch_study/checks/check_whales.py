"""The whale variants trade when they should; the unchanged variant equals the standard market."""
import os, sys; H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, H)
import numpy as np, fastsim as F, whales as W
SH = os.path.join(H, '..', '..', 'initial_shape'); N = 40
def run(C, **k):
    log = []; sim = C(N, 'strategic', 3, 'fixed', shape_dir=SH); [setattr(sim, a, b) for a, b in k.items()]
    if isinstance(sim, W.Whale):
        base = F.FastMM._whale
        def spy(s, e): log.extend(zip(e.tolist(), s.ts[e].tolist(), s.whale[e].tolist())); base(s, e)
        F.FastMM._whale = spy
    sim.reset(); a = np.zeros((N, 7), np.float32); a[:, 1] = a[:, 6] = .5
    for _ in range(F.NSTEP): sim.step(a, a)
    if isinstance(sim, W.Whale): F.FastMM._whale = base
    return sim, [sorted((t, w) for e, t, w in log if e == i) for i in range(N)]
s0, _ = run(F.FastMM); s1, L = run(W.Whale)
assert np.array_equal(s0.equity(), s1.equity()) and all(len(x) == 55 for x in L); print('default = standard market, 55 trades per episode')
_, L = run(W.Whale, every=6.); assert all(len(x) == 28 for x in L); print('every 6 -> 28 trades')
_, L = run(W.Whale, flips=(50., 100.))
for x in L: d = np.array([w for _, w in x]); t = np.array([t for t, _ in x]); assert len(set(d[t < 50])) == 1 and np.all(d[(t >= 50) & (t < 100)] == -d[0]) and np.all(d[t >= 100] == d[0])
print('reverses at 50 and back at 100')
_, L = run(W.Whale, stop=75.); assert all(max(t for t, _ in x) < 75 for x in L); print('silent after 75')
s, L = run(W.RandomWhale); gap = np.array([x[1][0] - x[0][0] for x in L]); turns = np.array([np.sum(np.diff([w for _, w in x]) != 0) for x in L])
assert gap.min() >= 2 and gap.max() <= 8 and set(turns) == {0, 1}; print('random whale: gap', gap.min().round(2), 'to', gap.max().round(2), '| share that reverses', turns.mean())
