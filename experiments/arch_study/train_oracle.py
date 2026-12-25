"""PPO for many independent (model, seed) runs that share one vectorised simulator (not one market)."""
import sys, time, json, argparse, numpy as np
import fastsim as F, models as M
from nn import T, Adam, clipmin, clamp

import os; ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
ap = argparse.ArgumentParser()
ap.add_argument('--env'); ap.add_argument('--models'); ap.add_argument('--seeds'); ap.add_argument('--out'); ap.add_argument('--shape', default=os.path.join(ROOT, 'initial_shape'))
ap.add_argument('--mode', default='fixed'); ap.add_argument('--obs', default='rich'); ap.add_argument('--iters', type=int, default=200)
ap.add_argument('--eps', type=int, default=160); ap.add_argument('--eval', type=int, default=2000); ap.add_argument('--pen', default='0')
a = ap.parse_args()
LR, CLIP, ENT, VF, EPOCHS, MB = 5e-4, .2, .01, .5, 4, 4
if os.name == 'nt': import ctypes; ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)  # below normal
runs = [(m, int(s), float(p)) for m in a.models.split(',') for p in a.pen.split(',') for s in a.seeds.split(',')]
od = 42   # upper bound: the true whale direction is appended to the observation
nets = [M.MODELS[m](1000 + s, od) for m, s, _ in runs]
opts = [Adam(n.ps, LR) for n in nets]
rngs = [np.random.default_rng(5000 + s) for _, s, _ in runs]
R, E, S = len(runs), a.eps, F.NSTEP
salt = {'noise': 1, 'flow': 2, 'strategic': 3}[a.env] * 1000 + min(r[1] for r in runs)

def simplex(b):                       # (n,12) logits -> two (n,7) simplex actions, inactive is the reference
    z = np.concatenate([b.reshape(-1, 2, 6), np.zeros((len(b), 2, 1), b.dtype)], 2)
    z = np.exp(z - z.max(2, keepdims=True)); z /= z.sum(2, keepdims=True)
    return z[:, 0], z[:, 1]

def fwd(net, x, h):
    if net.seq: (p, v), h = net.cell(x, h); return p, v, h
    p, v = net(x); return p, v, None

def rollout(sim, eps, sd, greedy=False):
    """All runs act in their own slice of the simulator."""
    see = lambda o: np.concatenate([o, sim.whale[:, None].astype(np.float32)], 1)
    obs = see(sim.reset()); buf = [dict(x=[], b=[], lp=[], v=[], r=[], a=[]) for _ in nets]
    hs = [n.init(eps) if n.seq else None for n in nets]; inv = []
    for t in range(S):
        acts = np.empty((len(nets) * eps, 12), np.float32)
        for i, n in enumerate(nets):
            sl = slice(i * eps, (i + 1) * eps); p, v, h = fwd(n, obs[sl], hs[i])
            if h is not None: hs[i] = T(h.d)
            if greedy: acts[sl] = p.d; continue
            e = rngs[i].standard_normal(p.d.shape, np.float32); b = p.d + sd * e; acts[sl] = b
            B = buf[i]; B['x'].append(obs[sl]); B['b'].append(b); B['v'].append(v.d[:, 0]); B['lp'].append(-.5 * (e * e).sum(1))
        obs, r, alive, done = sim.step(*simplex(acts)); obs = see(obs)
        if greedy: inv.append(np.abs(sim.pos + sim.start)); continue
        for i in range(len(nets)):
            sl = slice(i * eps, (i + 1) * eps)
            rr = r[sl] - runs[i][2] * (sim.pos[sl] / F.LOTS) ** 2 * alive[sl]
            buf[i]['r'].append(rr); buf[i]['a'].append(alive[sl])
    return buf, inv

def ppo(net, opt, rng, B, sd):
    x, b, lp, v, r, al = (np.stack(B[k]) for k in ('x', 'b', 'lp', 'v', 'r', 'a'))      # (S, E, ...)
    ret = np.cumsum((r * al)[::-1], 0)[::-1].astype(np.float32); adv = ret - v
    if net.seq:                                       # recurrent: minibatches of whole episodes
        for _ in range(EPOCHS):
            for idx in np.array_split(rng.permutation(E), MB):
                h, L = net.init(len(idx)), None
                w = al[:, idx].astype(np.float32); A = adv[:, idx]; A = (A - A[w > 0].mean()) / (A[w > 0].std() + 1e-8)
                for t in range(S):
                    (p, val), h = net.cell(x[t, idx], h); l = loss(p, val, b[t, idx], lp[t, idx], A[t], ret[t, idx], w[t], sd, w.sum()); L = l if L is None else L + l
                L.backward(); opt.step()
        return
    k = al.ravel(); f = lambda q: q.reshape((-1,) + q.shape[2:])[k]
    x, b, lp, ret, adv = f(x), f(b), f(lp), f(ret), f(adv); one = np.ones(1, np.float32)
    for _ in range(EPOCHS):
        for idx in np.array_split(rng.permutation(len(x)), MB):
            A = adv[idx]; A = (A - A.mean()) / (A.std() + 1e-8); p, val = net(x[idx])
            loss(p, val, b[idx], lp[idx], A, ret[idx], np.ones(len(idx), np.float32), sd, len(idx)).backward(); opt.step()

def loss(p, val, b, lp0, A, ret, w, sd, n):
    """Clipped PPO + value loss. Entropy is constant because the std is scheduled, as in the project."""
    z = (p - b) * (1 / sd); ratio = ((z * z).sum(1) * -.5 - lp0).exp(); c = (w / n).astype(np.float32); A = A.astype(np.float32)
    obj = clipmin(ratio * A, clamp(ratio, 1 - CLIP, 1 + CLIP) * A); e = val.reshape(len(b)) - ret
    return ((obj * -1.0 + (e * e) * (.5 * VF)) * c).sum()

if __name__ == '__main__':
    sim = F.FastMM(R * E, a.env, 77_000 + salt, a.mode, shape_dir=a.shape, obs=a.obs); t0 = time.time(); curve = []
    for it in range(a.iters):
        sd = np.float32(1 + (.32 - 1) * it / max(1, a.iters - 1)); buf, _ = rollout(sim, E, sd); curve.append(sim.equity().reshape(R, E).mean(1)); t1 = time.time()
        for n, o, g, B in zip(nets, opts, rngs, buf): ppo(n, o, g, B, sd)
        if it % 10 == 0 or it == a.iters - 1:
            s = ' '.join(f'{m}:{np.mean([curve[-1][i] for i in range(R) if runs[i][0] == m]):+.2f}' for m in dict.fromkeys(r[0] for r in runs))
            print(f'it {it} {time.time() - t0:.0f}s (update {time.time() - t1:.1f}s) {s}', flush=True)
        assert all(np.isfinite(p.d).all() for n in nets for p in n.ps)
        if it % 50 == 49: np.savez(a.out + '_ckpt.npz', curve=np.array(curve))
    # evaluation: mean action, fresh random markets never used in training
    out = {k: [] for k in ('ret', 'edge', 'fee', 'reb', 'npass', 'naggr', 'inv', 'whale')}
    per = 250; ev = F.FastMM(R * per, a.env, 990_000 + salt, a.mode, shape_dir=a.shape, obs=a.obs)
    for _ in range(a.eval // per):
        _, inv = rollout(ev, per, 0, True); g = lambda q: np.asarray(q, float).reshape(R, per)
        for k, q in dict(ret=ev.equity(), edge=ev.edge / F.LOTS, fee=ev.fees / F.LOTS, reb=ev.reb / F.LOTS, npass=ev.n_pass, naggr=ev.n_aggr, inv=np.mean(inv[:-1], 0), whale=ev.whale).items(): out[k].append(g(q))
    out = {k: np.concatenate(v, 1).astype(np.float32) for k, v in out.items()}
    np.savez(a.out + '.npz', runs=np.array([f'{m}|{s}|{p}' for m, s, p in runs]), nparam=[n.n() for n in nets], curve=np.array(curve), **out)
    np.savez(a.out + '_w.npz', **{f'{i}_{j}': p.d for i, n in enumerate(nets) for j, p in enumerate(n.ps)})
    print('DONE', a.out, f'{time.time() - t0:.0f}s merges={sim.merges}', flush=True)
