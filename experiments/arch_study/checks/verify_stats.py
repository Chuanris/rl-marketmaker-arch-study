"""Original vs fast simulator with independent randomness: same distribution?"""
import sys, time, numpy as np
from unittest.mock import MagicMock
sys.modules['torch'] = MagicMock(); import os; HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..')); sys.path[:0] = [ROOT, os.path.dirname(HERE)]
from simulation.market_gym import Market
import fastsim as F
env, secs, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
a = np.array([0, .4, .3, 0, 0, 0, .3], np.float32)     # quotes 4 lots at best, 3 one tick away, both sides
m = Market({'market_env': env, 'execution_agent': 'rl_agent', 'volume': 20, 'seed': seed, 'terminal_time': 150, 'time_delta': 15, 'drop_feature': 'drift', 'maker_rebate': 2e-4, 'taker_fee': 3e-4})
X = []; t0 = time.time()
while time.time() - t0 < secs:
    m.reset(); d = False
    while not d: _, _, d, _, i = m.step((a, a))
    g = m.agents['rl_agent']
    X.append([i['reward'], i['drift'], abs(i['drift']), i['n_events'], g.limit_buys + g.limit_sells])
X = np.array(X, float); so = len(X) * 10 / (time.time() - t0)
s = F.FastMM(400, env, seed + 1, 'orig', shape_dir=ROOT + '/initial_shape', obs='orig'); Y = []; t0 = time.time(); mg = 0
A = np.tile(a, (400, 1))
for _ in range(8):
    s.reset(); 
    for _ in range(10): _, _, _, d = s.step(A, A)
    dr = s.mid() - 1000.5; mg += s.merges
    Y.append(np.stack([s.equity(), dr, abs(dr), s.nev, s.n_pass], 1))
Y = np.concatenate(Y); sf = len(Y) * 10 / (time.time() - t0)
print(f'{env:9s} orig n={len(X)} ({so:.0f} steps/s) fast n={len(Y)} ({sf:.0f} steps/s) queue merges={mg}')
for j, k in enumerate(['return', 'price drift', '|drift|', 'noise events', 'passive fills']):
    z = (X[:, j].mean() - Y[:, j].mean()) / np.sqrt(X[:, j].var() / len(X) + Y[:, j].var() / len(Y))
    print(f'   {k:14s} orig {X[:,j].mean():8.2f} (sd {X[:,j].std():6.2f})  fast {Y[:,j].mean():8.2f} (sd {Y[:,j].std():6.2f})  z={z:+.1f}')
