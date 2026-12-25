"""Checks for train_tricks.py: schedule, GAE, pooled batches, and that `now` reproduces train_belief.py exactly. About a minute."""
import os, subprocess, sys, tempfile, numpy as np
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); sys.path.insert(0, H)
from train_tricks import block
def read(p):
    with np.load(p) as z: return {k: z[k] for k in z.files}
seen = []; it = 0
while it < 200: f, n = block(it, 200, True); assert f == it and all(block(j, 200, True) == (f, n) for j in range(f, f + n)); seen.append(n); it += n
assert it == 200 and [seen.count(k) for k in (1, 2, 5)] == [100, 25, 10] and len(seen) == 135; assert all(block(i, 200, False) == (i, 1) for i in range(200)); print('schedule ok')
sys.argv = ['x', '--env', 'mix', '--seeds', '0', '--arms', 'MLP:base:0', '--out', 'x', '--eps', '6']; import train_belief as TB
g = np.random.default_rng(0); r, v = g.normal(size=(10, 7)), g.normal(size=(10, 7)); nx = np.vstack([v[1:], np.zeros((1, 7))]); d = r + nx - v
brute = np.array([[sum(.8 ** (k - t) * d[k, e] for k in range(t, 10)) for e in range(7)] for t in range(10)]); assert np.allclose(TB.gae(r, v, .8), brute)
assert np.allclose(TB.gae(r, v, 1.), np.cumsum(r[::-1], 0)[::-1] - v); assert np.allclose(TB.gae(r, v, 0.), d); print('gae ok')
with tempfile.TemporaryDirectory() as t:
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1'); com = ['--iters', '8', '--eps', '12', '--eval', '249']
    P = [subprocess.Popen([sys.executable, *c, *com], cwd=H, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for c in (
        ['train_belief.py', '--env', 'mix', '--seeds', '3', '--arms', 'MLP:base:0,GRU:base:0', '--out', f'{t}/a'], ['train_tricks.py', '--seed', '3', '--arms', 'MLP:now,GRU:now', '--out', f'{t}/b'],
        ['train_tricks.py', '--seed', '3', '--arms', 'MLP:lam,GRU:lam', '--out', f'{t}/c'], ['train_tricks.py', '--seed', '3', '--arms', 'MLP:grow,GRU:grow', '--out', f'{t}/d'])]
    for p in P: o = p.communicate()[0]; assert p.returncode == 0, o
    L = lambda n: [read(f'{t}/{n}{e}.npz') for e in ('', '_w')]; same = lambda x, y: all(np.array_equal(x[1][k], y[1][k]) for k in x[1]) and np.array_equal(x[0]['ret'], y[0]['ret'])
    a, b, c, d = map(L, 'abcd'); assert same(a, b); assert not same(b, c) and not same(b, d); assert list(b[0]['runs']) == ['MLP:now|3', 'GRU:now|3']
    assert np.array_equal(b[0]['curve'][:5], d[0]['curve'][:5]) and not np.array_equal(b[0]['curve'][5:], d[0]['curve'][5:]); print('`now` is identical to train_belief.py; `lam` and `grow` differ; `grow` only from the first pooled batch on')
