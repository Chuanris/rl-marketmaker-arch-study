"""PyTorch version of the study. Networks, PPO and optimiser run in PyTorch; the market is the same simulator as before.
Every job starts from the same weights, markets and random numbers as the NumPy run in reference/, so differences come from PyTorch alone.

Usage: python torch_study.py mixed_s0 [mixed_s1 ...] [--device cpu|cuda] [--rounds N]      (python torch_study.py list: all jobs)
Finished jobs are skipped. Results: torch_out/<job>.npz; compare them with torch_compare.py."""
import argparse, glob, os, sys, time
import numpy as np
import torch
import fastsim, mixsim, models, torch_models
HERE = os.path.dirname(os.path.abspath(__file__)); SHAPE = os.path.join(HERE, '..', '..', 'initial_shape'); S = fastsim.NSTEP
LR, CLIP, VF, EPOCHS, MB, MAX_NORM = 5e-4, .2, .5, 4, 4, .5
CODE = dict(noise=1, flow=2, strategic=3, mix=4)


def tensor(a, device): return torch.from_numpy(np.array(a, np.float32)).to(device)

def market(env, runs, eps, seed):
    return mixsim.Mix(runs, runs * eps, seed, shape_dir=SHAPE) if env == 'mix' else fastsim.FastMM(runs * eps, env, seed, shape_dir=SHAPE)

def simplex(b):
    """(n, 12) logits -> two (n, 7) order-size shares; inactive is the reference"""
    z = np.concatenate([b.reshape(-1, 2, 6), np.zeros((len(b), 2, 1), b.dtype)], 2)
    z = np.exp(z - z.max(2, keepdims=True)); z /= z.sum(2, keepdims=True)
    return z[:, 0], z[:, 1]


class Clock:
    """Seconds spent in the market simulator"""
    sim = 0.


@torch.no_grad()
def rollout(nets, rngs, sim, eps, sd, device, greedy=False):
    """One episode in every market; each network acts in its own slice of the simulator."""
    t0 = time.perf_counter(); obs = sim.reset(); Clock.sim += time.perf_counter() - t0
    buf = [dict(x=[], b=[], lp=[], v=[], r=[], a=[]) for _ in nets]; state = [n.init(eps, device) if n.seq else None for n in nets]
    for _ in range(S):
        acts = np.empty((len(nets) * eps, 12), np.float32)
        for i, n in enumerate(nets):
            sl = slice(i * eps, (i + 1) * eps); x = tensor(obs[sl], device)
            if n.seq: (p, v), state[i] = n.cell(x, state[i])
            else: p, v = n(x)
            p, v = p.cpu().numpy(), v.cpu().numpy()[:, 0]
            if greedy: acts[sl] = p; continue
            e = rngs[i].standard_normal(p.shape, np.float32); acts[sl] = b = p + sd * e
            for k, q in dict(x=obs[sl], b=b, v=v, lp=-.5 * (e * e).sum(1)).items(): buf[i][k].append(q)
        t0 = time.perf_counter(); obs, r, alive, _ = sim.step(*simplex(acts)); Clock.sim += time.perf_counter() - t0
        for i in range(len(nets)): sl = slice(i * eps, (i + 1) * eps); buf[i]['r'].append(r[sl]); buf[i]['a'].append(alive[sl])
    return buf


def loss(p, val, b, lp0, adv, ret, w, sd):
    """Clipped PPO objective plus value loss. The exploration noise is scheduled, so there is no entropy term."""
    z = (p - b) / float(sd); ratio = ((z * z).sum(1) * -.5 - lp0).exp()
    gain = torch.minimum(ratio * adv, ratio.clamp(1 - CLIP, 1 + CLIP) * adv); err = val[:, 0] - ret
    return ((err * err * (.5 * VF) - gain) * w).sum()


def update(net, opt, total):
    opt.zero_grad(); total.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), MAX_NORM); opt.step()


def ppo(net, opt, rng, B, sd, device):
    x, b, lp, v, r, al = (np.stack(B[k]) for k in ('x', 'b', 'lp', 'v', 'r', 'a')); f = lambda a: tensor(a, device)
    ret = np.cumsum((r * al)[::-1], 0)[::-1].astype(np.float32); adv = ret - v
    if net.seq:                                       # memory: minibatches of whole episodes
        for _ in range(EPOCHS):
            for idx in np.array_split(rng.permutation(x.shape[1]), MB):
                w = al[:, idx].astype(np.float32); A = adv[:, idx]; A = (A - A[w > 0].mean()) / (A[w > 0].std() + 1e-8)
                X, Bt, L0, At, Rt, W = (f(q) for q in (x[:, idx], b[:, idx], lp[:, idx], A, ret[:, idx], w / w.sum())); h, total = net.init(len(idx), device), 0.
                for t in range(S): (p, val), h = net.cell(X[t], h); total = total + loss(p, val, Bt[t], L0[t], At[t], Rt[t], W[t], sd)
                update(net, opt, total)
        return
    k = al.ravel(); x, b, lp, ret, adv = (q.reshape((-1,) + q.shape[2:])[k] for q in (x, b, lp, ret, adv))
    for _ in range(EPOCHS):
        for idx in np.array_split(rng.permutation(len(x)), MB):
            A = adv[idx]; A = (A - A.mean()) / (A.std() + 1e-8); p, val = net(f(x[idx]))
            update(net, opt, loss(p, val, f(b[idx]), f(lp[idx]), f(A), f(ret[idx]), f(np.full(len(idx), 1 / len(idx))), sd))


def make(runs, device):
    """Networks with the NumPy starting weights, their optimisers and random generators"""
    nets = [torch_models.MODELS[m]().load([p.d for p in models.MODELS[m](1000 + s, 41).ps]).to(device) for m, s in runs]
    return nets, [torch.optim.Adam(n.parameters(), lr=LR, eps=1e-5) for n in nets], [np.random.default_rng(5000 + s) for _, s in runs]


def reference(job):
    with np.load(f'{HERE}/reference/{job}.npz') as z: return {k: z[k] for k in z.files}

def jobs(): return sorted((os.path.basename(p)[:-4] for p in glob.glob(f'{HERE}/reference/*.npz')), key=lambda j: (not j.startswith('mixed'), j))


def run(job, device='cpu', rounds=None):
    ref = reference(job); env = str(ref['env']); runs = [(r.split('|')[0], int(r.split('|')[1])) for r in ref['runs']]; R = len(runs)
    total = len(ref['curve']); eps, per = (129, 249) if env == 'mix' else (128, 250); salt = CODE[env] * 1000 + min(s for _, s in runs)
    nets, opts, rngs = make(runs, device); sim = market(env, R, eps, 77_000 + salt); curve = []; t0 = time.time(); Clock.sim = 0.; stop = min(rounds or total, total)
    print(f'{job}: market {env}, {R} networks, {stop} of {total} rounds, {device}', flush=True)
    for it in range(stop):
        sd = np.float32(1 + (.32 - 1) * it / (total - 1)); buf = rollout(nets, rngs, sim, eps, sd, device); curve.append(sim.equity().reshape(R, eps).mean(1))
        for n, o, g, B in zip(nets, opts, rngs, buf): ppo(n, o, g, B, sd, device)
        if it % 10 == 0 or it == stop - 1:
            s = time.time() - t0; names = dict.fromkeys(m for m, _ in runs)
            print(f'  round {it + 1:3d}  {s / 60:5.1f} min, about {s / (it + 1) * (stop - it - 1) / 60:.0f} min left  ' + '  '.join(f'{m} {np.mean([c for c, (k, _) in zip(curve[-1], runs) if k == m]):+.2f}' for m in names), flush=True)
    curve = np.array(curve); train_s = time.time() - t0; sim_s = Clock.sim
    assert all(np.isfinite(a).all() for n in nets for a in n.arrays())
    print(f'  time: simulator {sim_s / train_s:.0%}, PyTorch and the rest {1 - sim_s / train_s:.0%}', flush=True)
    gap = np.abs(curve - ref['curve'][:stop]).max(1); k = stop if (gap < 1e-3).all() else int(np.argmax(gap >= 1e-3))
    print(f'  same training scores as NumPy (to 0.001) for the first {k} rounds; largest gap in round 1: {gap[0]:.1e}', flush=True)
    if stop < total: return curve, ref                # shortened run: nothing to save
    ev = market(env, R, per, 990_000 + salt); ret = []
    for _ in range(ref['ret'].shape[1] // per): rollout(nets, rngs, ev, per, 0, device, True); ret.append(ev.equity().reshape(R, per))
    os.makedirs(f'{HERE}/torch_out', exist_ok=True)
    np.savez(f'{HERE}/torch_out/{job}.npz', runs=ref['runs'], env=env, curve=curve, ret=np.concatenate(ret, 1).astype(np.float32), seconds=train_s, sim_seconds=sim_s, device=device)
    print(f'  finished {job}', flush=True); return curve, ref


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('jobs', nargs='+'); ap.add_argument('--device', default='cpu'); ap.add_argument('--rounds', type=int); a = ap.parse_args()
    if a.jobs == ['list']: sys.exit(print('\n'.join(jobs())))
    for j in a.jobs:
        if not a.rounds and os.path.exists(f'{HERE}/torch_out/{j}.npz'): print(f'{j}: already finished'); continue
        run(j, a.device, a.rounds)
