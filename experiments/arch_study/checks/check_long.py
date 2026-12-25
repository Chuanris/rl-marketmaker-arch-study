"""Checks for mixsim.py and train_long.py: same results as the three separate simulators, and an interrupted run ends exactly like an uninterrupted one."""
import os, subprocess, sys, tempfile, time, numpy as np
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); sys.path.insert(0, H)
def sim():
    sys.argv = ['x', '--env', 'mix', '--seeds', '0,1,2', '--arms', 'MLP:base:0', '--out', 'x', '--eps', '129']; import train_belief as TB, mixsim
    n = 3 * 129; A, B = TB.Mix(n, 'mix', 5, 'fixed', TB.a.shape, 'rich'), mixsim.Mix(3, n, 5, 'fixed', TB.a.shape); g = np.random.default_rng(1); tA = tB = 0; N = 0
    for ep in range(6):
        t = time.perf_counter(); a = A.reset(); u = time.perf_counter(); b = B.reset(); tA += u - t; tB += time.perf_counter() - u; assert np.array_equal(a, b), 'reset'
        for k in range(10):
            x = g.dirichlet(np.full(7, (.2, .7, 3.)[ep % 3]), (2, n)).astype(np.float32); t = time.perf_counter(); a = A.step(x[0], x[1]); u = time.perf_counter(); b = B.step(x[0], x[1]); tA += u - t; tB += time.perf_counter() - u
            for i, (p, q) in enumerate(zip(a, b)): assert np.array_equal(p, q), (ep, k, i, np.abs(np.asarray(p, float) - q).max()); N += p.size
        assert np.array_equal(A.equity(), B.equity()) and all(np.array_equal(getattr(A, k), getattr(B, k)) for k in B.ARR) and A.merges == B.merges
    print(f'simulator: {N:,} numbers identical over {6 * n} episodes; {tA:.1f}s -> {tB:.1f}s')
def read(p):
    with np.load(p) as z: return {k: z[k] for k in z.files}
def train(which):
    com = ['--iters', '8', '--eps', '12', '--eval', '249']; run = lambda *c: subprocess.run([sys.executable, *c, *com], cwd=H, check=True, capture_output=True, text=True).stdout
    with tempfile.TemporaryDirectory() as t:
        L = lambda n: (read(f'{t}/{n}.npz'), read(f'{t}/{n}_w.npz')); same = lambda x, y: all(np.array_equal(x[i][k], y[i][k]) for i in (0, 1) for k in x[i] if k != 'runs')
        c = ['train_long.py', '--arms', 'MLP,GRU,TempT', '--seed', '3', '--save', '3', '--out']; run(*c, f'{t}/b'); b = L('b')
        if which == 'old': run('train_belief.py', '--env', 'mix', '--seeds', '3', '--arms', 'MLP:base:0,GRU:base:0,TempT:base:0', '--out', f'{t}/a'); assert same(L('a'), b); print('train_long.py gives exactly the weights and test results of train_belief.py')
        else: run(*c, f'{t}/c', '--stop', '5'); o = run(*c, f'{t}/c'); assert 'continuing at round 3' in o; assert same(L('c'), b); print('interrupted and continued run is identical')
if __name__ == '__main__': dict(sim=sim, old=lambda: train('old'), resume=lambda: train('resume'))[sys.argv[1]]() if len(sys.argv) > 1 else [sim(), train('old'), train('resume')]
