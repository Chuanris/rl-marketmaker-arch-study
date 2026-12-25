"""Belief head: gradient against finite differences, label timing, and penalty weights."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.argv = ['x', '--env', 'mix', '--seeds', '0', '--arms', 'GRU:base:0,GRU:adapt:0.3', '--eps', '6']
import numpy as np, train_belief as B
from nn import T
rng = np.random.default_rng(0)
q = rng.normal(size=(7, 1)); y = rng.uniform(-1, 1, 7); t = T(q.copy()); B.bce(t, y).backward(); e = 0
for i in range(7):
    f = lambda d: (np.logaddexp(0, q[:, 0] + d * (np.arange(7) == i)) - .5 * (1 + y) * (q[:, 0] + d * (np.arange(7) == i))).mean()
    e = max(e, abs((f(1e-5) - f(-1e-5)) / 2e-5 - t.g[i, 0]))
assert e < 1e-7; print('gradient ok', e)
b = B.nets[0]; n = B.nets[1]
assert all(np.array_equal(p.d, r.d) for p, r in zip(b.ps, n.ps)) and len(n.ps) == len(b.ps) + 2; print('same starting weights as base, plus one output')
sim = B.market(12, 5); buf, _, u, y = B.rollout(sim, 6, np.float32(1))
x = np.stack(buf[1]['x']); want = np.clip((x[-1, :, 4] - x[:, :, 4]) * 10 / 3, -1, 1)
assert np.allclose(want, buf[1]['y'], atol=1e-5) and np.all(buf[1]['y'][-1] == 0); print('label = later mid minus current mid')
assert np.all(u[:, :6] == 0) and np.any(u[:, 6:] != 0) and np.abs(u).max() < 1; print('prediction only in the belief arm, |u| <', np.abs(u).max().round(3))
tot = np.stack(buf[0]['r']).sum(0); assert np.allclose(tot, sim.equity()[:6], atol=1e-4); pen = sim.equity()[6:] - np.stack(buf[1]['r']).sum(0); assert (pen >= -1e-4).all() and pen.max() > 0; print('base reward = true PnL; adaptive penalty >= 0, mean', pen.mean().round(3))
