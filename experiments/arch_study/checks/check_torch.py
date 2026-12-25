"""Does the PyTorch version compute the same thing as the NumPy version? Same weights, same data, one full PPO update (16 steps), all ten networks."""
import os, sys, numpy as np
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); sys.path.insert(0, H)
sys.argv = ['x', '--env', 'mix', '--models', 'MLP', '--seeds', '0', '--out', 'x', '--eps', '129']
import train_mix as N, torch_study as P, models, nn, torch_models
def main():
    print(f'{"network":11s}{"parameters":>11s}{"output gap":>13s}{"update gap":>13s}   (update gap: distance between the updated weights / size of the update)'); bad = []; sd = np.float32(.7)
    for m in models.MODELS:
        nets, opts, rngs = P.make([(m, 0)], 'cpu'); t = nets[0]; a = models.MODELS[m](1000, 41); start = [p.d.copy() for p in a.ps]
        B = P.rollout(nets, rngs, P.market('mix', 1, 129, 5), 129, sd, 'cpu')[0]; x = B['x']; h = a.init(129) if a.seq else None; gap = 0.
        for k in range(10):
            p, v, h = N.fwd(a, x[k], h); gap = max(gap, np.abs(v.d[:, 0] - B['v'][k]).max())
        P.ppo(t, opts[0], np.random.default_rng(1), B, sd, 'cpu'); N.ppo(a, nn.Adam(a.ps, 5e-4), np.random.default_rng(1), B, sd)
        size = lambda q: np.sqrt(sum(float((z * z).sum()) for z in q)); u = size([p.d - q for p, q in zip(a.ps, t.arrays())]) / size([p.d - q for p, q in zip(a.ps, start)])
        n = sum(p.numel() for p in t.parameters()); assert n == a.n() == sum(q.size for q in t.arrays()); print(f'{m:11s}{n:11,d}{gap:13.1e}{u:13.1e}'); bad += [m] if gap > 1e-4 or u > .02 else []
    assert not bad, bad; print('SAME: every network gives the same outputs and the same update, up to rounding')
if __name__ == '__main__': main()
