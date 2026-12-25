"""Direction prediction + belief-scaled inventory penalty (see DESIGN_belief.md). Same PPO as train_mix.py."""
import sys, time, json, argparse, numpy as np
import fastsim as F, models as M
from nn import T, Adam, clipmin, clamp

import os; ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
ap = argparse.ArgumentParser()
ap.add_argument('--env'); ap.add_argument('--seeds'); ap.add_argument('--out'); ap.add_argument('--shape', default=os.path.join(ROOT, 'initial_shape'))
ap.add_argument('--mode', default='fixed'); ap.add_argument('--obs', default='rich'); ap.add_argument('--iters', type=int, default=200)
ap.add_argument('--eps', type=int, default=160); ap.add_argument('--eval', type=int, default=2000); ap.add_argument('--arms', default='GRU:base:0')
a = ap.parse_args()
LR, CLIP, ENT, VF, EPOCHS, MB = 5e-4, .2, .01, .5, 4, 4
if os.name == 'nt': import ctypes; ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)  # below normal
runs = [(m, int(s), float(p), k) for m, k, p in (q.split(':') for q in a.arms.split(',')) for s in a.seeds.split(',')]
od = 41 if a.obs == 'rich' else 63
AUX, TICKS = .5, 3.

def with_belief(C):
    class Belief(C):
        """Adds one output u in (-1, 1): expected mid move until the last decision, in units of 3 ticks."""
        def build(s):
            super().build(); h, w = s.h, s.lin(128, 1, .01)
            def f(z): s.q = w(z); return h(z)
            s.h = f
    return Belief
nets = [(M.MODELS[m] if k == 'base' else with_belief(M.MODELS[m]))(1000 + s, od) for m, s, _, k in runs]
opts = [Adam(n.ps, LR) for n in nets]
rngs = [np.random.default_rng(5000 + r[1]) for r in runs]
R, E, S = len(runs), a.eps, F.NSTEP
salt = {'mix': 4, 'noise': 1, 'flow': 2, 'strategic': 3}[a.env] * 1000 + min(r[1] for r in runs)

class Mix:
    """Each run's episodes are split evenly over the three markets; the agent is never told which one it is in."""
    def __init__(s, n, env, seed, mode, shape_dir, obs):
        s.E = n // R; s.m = s.E // 3; assert s.m * 3 == s.E
        s.s = [F.FastMM(R * s.m, e, seed + 17 * k, mode, shape_dir=shape_dir, obs=obs) for k, e in enumerate(('noise', 'flow', 'strategic'))]
    def join(s, xs): return np.stack([x.reshape((R, s.m) + x.shape[1:]) for x in xs], 1).reshape((R * s.E,) + xs[0].shape[1:])
    def split(s, x): x = x.reshape((R, 3, s.m) + x.shape[1:]); return [x[:, k].reshape((R * s.m,) + x.shape[3:]) for k in range(3)]
    def reset(s): return s.join([q.reset() for q in s.s])
    def step(s, a, b): return tuple(s.join(list(z)) for z in zip(*[q.step(i, j) for q, i, j in zip(s.s, s.split(a), s.split(b))]))
    def equity(s): return s.join([q.equity() for q in s.s])
    def __getattr__(s, k):
        v = [getattr(q, k) for q in s.s]
        return s.join([np.broadcast_to(np.asarray(x), (R * s.m,)) for x in v]) if k in ('pos', 'edge', 'fees', 'reb', 'n_pass', 'n_aggr', 'whale', 'start') else sum(v)

def market(n, seed): return Mix(n, a.env, seed, a.mode, a.shape, a.obs) if a.env == 'mix' else F.FastMM(n, a.env, seed, a.mode, shape_dir=a.shape, obs=a.obs)

def simplex(b):                       # (n,12) logits -> two (n,7) simplex actions, inactive is the reference
    z = np.concatenate([b.reshape(-1, 2, 6), np.zeros((len(b), 2, 1), b.dtype)], 2)
    z = np.exp(z - z.max(2, keepdims=True)); z /= z.sum(2, keepdims=True)
    return z[:, 0], z[:, 1]

def fwd(net, x, h):
    if net.seq: (p, v), h = net.cell(x, h); return p, v, h
    p, v = net(x); return p, v, None

def rollout(sim, eps, sd, greedy=False):
    """All runs act in their own slice of the simulator. sd: one value, or one per run."""
    obs = sim.reset(); buf = [dict(x=[], b=[], lp=[], v=[], r=[], a=[]) for _ in nets]
    hs = [n.init(eps) if n.seq else None for n in nets]; inv = []; us = []; mids = []
    for t in range(S):
        acts = np.empty((len(nets) * eps, 12), np.float32); u = np.zeros(len(nets) * eps, np.float32); mids.append(obs[:, 4] * 10)
        for i, n in enumerate(nets):
            sl = slice(i * eps, (i + 1) * eps); p, v, h = fwd(n, obs[sl], hs[i])
            if h is not None: hs[i] = T(h.d)
            if runs[i][3] != 'base': u[sl] = np.tanh(n.q.d[:, 0] / 2)          # = 2 * sigmoid - 1
            if greedy: acts[sl] = p.d; continue
            e = rngs[i].standard_normal(p.d.shape, np.float32); b = p.d + (sd[i] if np.ndim(sd) else sd) * e; acts[sl] = b
            B = buf[i]; B['x'].append(obs[sl]); B['b'].append(b); B['v'].append(v.d[:, 0]); B['lp'].append(-.5 * (e * e).sum(1))
        obs, r, alive, done = sim.step(*simplex(acts))
        us.append(u)
        if greedy: inv.append(np.asarray(sim.pos + sim.start, np.float32).copy()); continue
        for i in range(len(nets)):
            sl = slice(i * eps, (i + 1) * eps)
            q = sim.pos[sl] / F.LOTS; w = 1 - u[sl] * np.sign(q) if runs[i][3] == 'adapt' else 1.
            rr = r[sl] - runs[i][2] * w * q ** 2 * alive[sl]
            buf[i]['r'].append(rr); buf[i]['a'].append(alive[sl])
    mids = np.stack(mids); y = np.clip((mids[-1] - mids) / TICKS, -1, 1).astype(np.float32)      # label: later mid minus mid now
    for i, B in enumerate(buf): B['y'] = y[:, i * eps:(i + 1) * eps]
    return buf, inv, np.stack(us), y

def bce(q, y):
    """Cross-entropy of logit q against the soft label (1 + y) / 2, written with a stable gradient."""
    z = q.reshape(len(y)); p = .5 * (1 + y); s = 1 / (1 + np.exp(-z.d)); n = len(y)
    return T(np.asarray((np.logaddexp(0, z.d) - p * z.d).mean(), np.float32), (z,), lambda g: z._acc((g * (s - p) / n).astype(np.float32)))

def gae(r, v, lam):
    """Advantages for gamma = 1 in episodes that all end after the last step."""
    A = np.zeros_like(v); last = 0
    for t in range(len(r))[::-1]: last = r[t] + (v[t + 1] if t < len(r) - 1 else 0) - v[t] + lam * last; A[t] = last
    return A

def ppo(net, opt, rng, B, sd, aux=False, lam=1.):
    x, b, lp, v, r, al = (np.stack(B[k]) for k in ('x', 'b', 'lp', 'v', 'r', 'a')); y = B['y']      # (S, E, ...)
    ret = np.cumsum((r * al)[::-1], 0)[::-1].astype(np.float32); adv = ret - v
    if lam < 1: adv = gae(r * al, v, lam).astype(np.float32); ret = adv + v
    if net.seq:                                       # recurrent: minibatches of whole episodes
        for _ in range(EPOCHS):
            for idx in np.array_split(rng.permutation(x.shape[1]), MB):
                h, L = net.init(len(idx)), None
                w = al[:, idx].astype(np.float32); A = adv[:, idx]; A = (A - A[w > 0].mean()) / (A[w > 0].std() + 1e-8)
                for t in range(S):
                    (p, val), h = net.cell(x[t, idx], h); l = loss(p, val, b[t, idx], lp[t, idx], A[t], ret[t, idx], w[t], sd, w.sum())
                    if aux and t < S - 1: l = l + bce(net.q, y[t, idx]) * (AUX / (S - 1))
                    L = l if L is None else L + l
                L.backward(); opt.step()
        return
    assert not aux, 'belief arms need a model with memory'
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

def evaluate(curve, t0, names, merges):
    # evaluation: mean action, fresh random markets never used in training
    out = {k: [] for k in ('ret', 'edge', 'fee', 'reb', 'npass', 'naggr', 'inv', 'whale', 'pos', 'u', 'y')}
    per = 249; ev = market(R * per, 990_000 + salt)
    for _ in range(a.eval // per):
        _, inv, us, y = rollout(ev, per, 0, True); inv = np.stack(inv); g = lambda q: np.asarray(q, float).reshape(R, per)
        for k, q in dict(ret=ev.equity(), edge=ev.edge / F.LOTS, fee=ev.fees / F.LOTS, reb=ev.reb / F.LOTS, npass=ev.n_pass, naggr=ev.n_aggr, inv=np.abs(inv[:-1]).mean(0), whale=ev.whale).items(): out[k].append(g(q))
        for k, q in dict(pos=inv, u=us, y=y).items(): out[k].append(q.T.reshape(R, per, S))
    out = {k: np.concatenate(v, 1).astype(np.float32) for k, v in out.items()}
    np.savez(a.out + '.npz', runs=np.array(names), nparam=[n.n() for n in nets], curve=np.array(curve), **out)
    np.savez(a.out + '_w.npz', **{f'{i}_{j}': p.d for i, n in enumerate(nets) for j, p in enumerate(n.ps)})
    print('DONE', a.out, f'{time.time() - t0:.0f}s merges={merges}', flush=True)

if __name__ == '__main__':
    sim = market(R * E, 77_000 + salt); t0 = time.time(); curve = []
    for it in range(a.iters):
        sd = np.float32(1 + (.32 - 1) * it / max(1, a.iters - 1)); buf = rollout(sim, E, sd)[0]; curve.append(sim.equity().reshape(R, E).mean(1)); t1 = time.time()
        for n, o, g, B, q in zip(nets, opts, rngs, buf, runs): ppo(n, o, g, B, sd, q[3] != 'base')
        if it % 10 == 0 or it == a.iters - 1:
            s = ' '.join(f'{r[3]}{r[2]:g}:{curve[-1][i]:+.2f}' for i, r in enumerate(runs))
            print(f'it {it} {time.time() - t0:.0f}s (update {time.time() - t1:.1f}s) {s}', flush=True)
        assert all(np.isfinite(p.d).all() for n in nets for p in n.ps)
        if it % 50 == 49: np.savez(a.out + '_ckpt.npz', curve=np.array(curve))
    evaluate(curve, t0, [f'{m}:{k}:{p:g}|{s}' for m, s, p, k in runs], sim.merges)
