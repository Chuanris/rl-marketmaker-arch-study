"""Two ways to make updates less noisy at the same number of episodes (see DESIGN_tricks.md). Arms: MODEL:now|lam|grow|both.
Usage: train_tricks.py --arms MLP:now,GRU:both --seed 12 --out out/tricks_mix_s12 [--iters 200 --eps 129 --eval 3984]"""
import argparse, sys, time, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('--arms'); ap.add_argument('--seed', type=int); ap.add_argument('--out')
ap.add_argument('--iters', type=int, default=200); ap.add_argument('--eps', type=int, default=129); ap.add_argument('--eval', type=int, default=3984)

def block(it, iters, grow):
    """-> (first, length): the rounds whose episodes are pooled into the update that round `it` belongs to"""
    if not grow or it < iters // 2: return it, 1
    mid = iters * 3 // 4; a, n, end = (iters // 2, 2, mid) if it < mid else (mid, 5, iters)
    f = a + (it - a) // n * n; return f, min(n, end - f)

def main(a):
    arms = [q.split(':') for q in a.arms.split(',')]; assert all(k in ('now', 'lam', 'grow', 'both') for _, k in arms)
    sys.argv = ['train_belief.py', '--env', 'mix', '--seeds', str(a.seed), '--arms', ','.join(f'{m}:base:0' for m, _ in arms), '--out', a.out,
                '--iters', str(a.iters), '--eps', str(a.eps), '--eval', str(a.eval)]
    import train_belief as TB
    R, E = TB.R, TB.E; sim = TB.market(R * E, 77_000 + TB.salt); t0 = time.time(); curve = []; pool = [[] for _ in arms]; updates = [0] * R
    std = lambda it: np.float32(1 + (.32 - 1) * it / max(1, a.iters - 1))
    for it in range(a.iters):
        bl = [block(it, a.iters, k in ('grow', 'both')) for _, k in arms]; sd = [std(f) for f, _ in bl]      # noise level is constant inside a pooled batch
        buf = TB.rollout(sim, E, sd)[0]; curve.append(sim.equity().reshape(R, E).mean(1)); t1 = time.time()
        for i, (f, n) in enumerate(bl):
            pool[i].append(buf[i])
            if it < f + n - 1: continue
            B = pool[i][0] if n == 1 else {k: (np.concatenate([b[k] for b in pool[i]], 1) if k == 'y' else [np.concatenate(q) for q in zip(*(b[k] for b in pool[i]))]) for k in buf[i]}
            assert B['x'][0].shape[0] == n * E
            TB.ppo(TB.nets[i], TB.opts[i], TB.rngs[i], B, sd[i], lam=.8 if arms[i][1] in ('lam', 'both') else 1.); pool[i] = []; updates[i] += 1
        if it % 10 == 0 or it == a.iters - 1: print(f'it {it} {time.time() - t0:.0f}s (update {time.time() - t1:.1f}s) ' + ' '.join(f'{m}-{k}:{curve[-1][i]:+.2f}' for i, (m, k) in enumerate(arms)), flush=True)
        assert all(np.isfinite(p.d).all() for n in TB.nets for p in n.ps)
    print('updates', updates, flush=True); TB.evaluate(curve, t0, [f'{m}:{k}|{a.seed}' for m, k in arms], sim.merges)

if __name__ == '__main__': main(ap.parse_args())
