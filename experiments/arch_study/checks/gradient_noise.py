"""How noisy is one training batch, and which advantage estimate is best? No training, no files written.
usage: gradient_noise.py MODEL SEED trained|start [episodes per market]
Splits fresh episodes into two halves and reports the cosine between policy gradients of independent batches.
'aim' = cosine between a batch that uses the variant and the plain gradient of the OTHER half: it rises only if the
variant removes noise without pointing somewhere else, so a biased variant cannot look good."""
import os, sys, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, '..')); import fastsim as F, models as M
from nn import T
name, seed, stage = sys.argv[1], int(sys.argv[2]), sys.argv[3]; m = int(sys.argv[4]) if len(sys.argv) > 4 else 860
S, N, B0 = F.NSTEP, 3 * m, 43; rng = np.random.default_rng(seed); net = M.MODELS[name](1000 + seed, 41); sd = np.float32(1.)
if stage == 'trained':
    z, w = (np.load(f'{H}/../out/mix_mix_s{seed}{e}.npz') for e in ('', '_w')); i = [r.split('|')[0] for r in z['runs']].index(name); sd = np.float32(.5)
    for j, p in enumerate(net.ps): p.d = w[f'{i}_{j}']
sims = [F.FastMM(m, e, 9000 + 7 * k + 100 * seed, 'fixed', shape_dir=f'{H}/../../../initial_shape') for k, e in enumerate(('noise', 'flow', 'strategic'))]
def simplex(b):
    q = np.concatenate([b.reshape(-1, 2, 6), np.zeros((len(b), 2, 1), b.dtype)], 2); q = np.exp(q - q.max(2, keepdims=True)); q /= q.sum(2, keepdims=True); return q[:, 0], q[:, 1]
obs = np.concatenate([s.reset() for s in sims]); h = net.init(N) if net.seq else None; X, B, V, R, Q, P = [], [], [], [], [], []
for t in range(S):
    if net.seq: (p, v), h = net.cell(obs, h); h = T(h.d)
    else: p, v = net(obs)
    b = p.d + sd * rng.standard_normal(p.d.shape, np.float32); a = simplex(b); X.append(obs); B.append(b); V.append(v.d[:, 0]); Q.append(obs[:, 1].copy()); P.append(np.concatenate([s.mid() for s in sims]))
    y = [s.step(a[0][k * m:(k + 1) * m], a[1][k * m:(k + 1) * m]) for k, s in enumerate(sims)]; obs = np.concatenate([q[0] for q in y]); R.append(np.concatenate([q[1] for q in y]))
P.append(np.concatenate([s.mid() for s in sims])); X, B, V, R, Q, P = map(np.stack, (X, B, V, R, Q, P)); G = np.cumsum(R[::-1], 0)[::-1]
half = np.concatenate([rng.permutation(m) % 2 for _ in range(3)])
if stage == 'start':                                        # an untrained critic says nothing: use a per-step linear fit made on the other half
    for t in range(S):
        f = np.concatenate([X[t], np.ones((N, 1))], 1).astype(float)
        for k in (0, 1): V[t, half == k] = f[half == k] @ np.linalg.lstsq(f[half != k].T @ f[half != k] + 10 * np.eye(42), f[half != k].T @ G[t, half != k], rcond=None)[0]
def gae(lam):
    A = np.zeros((S, N)); last = 0
    for t in reversed(range(S)): last = R[t] + (V[t + 1] if t < S - 1 else 0) - V[t] + lam * last; A[t] = last
    return A
full = gae(1.); hind = full.copy()
for t in range(S):                                          # hindsight baseline: inventory held before the action x later price move
    c = Q[t] * (P[-1] - P[t])
    for k in (0, 1): o = half != k; hind[t, ~o] -= (c[o] @ full[t, o]) / (c[o] @ c[o] + 1e-9) * c[~o]
VAR = {'plain (now)': full, 'lambda .95': gae(.95), 'lambda .8': gae(.8), 'lambda .5': gae(.5), 'hindsight price': hind}
def grad(A, ix):
    for p in net.ps: p.g = None
    n = len(ix) * S; L = None; h = net.init(len(ix)) if net.seq else None
    if net.seq:
        for t in range(S):
            (p, v), h = net.cell(X[t, ix], h); q = (p - B[t, ix]) * (1 / sd); l = (((q * q).sum(1) * .5) * (A[t, ix] / n)).sum(); L = l if L is None else L + l
    else: p, v = net(X[:, ix].reshape(-1, 41)); q = (p - B[:, ix].reshape(-1, 12)) * (1 / sd); L = (((q * q).sum(1) * .5) * (A[:, ix].ravel() / n)).sum()
    L.backward(); return np.concatenate([(np.zeros_like(p.d) if p.g is None else p.g).ravel() for p in net.ps]).astype(float)
C = lambda a, b: a @ b / np.linalg.norm(a) / np.linalg.norm(b); J = m // 2 // B0
idx = [[np.concatenate([k * m + np.nonzero(half[k * m:(k + 1) * m] == g)[0][j * B0:(j + 1) * B0] for k in range(3)]) for j in range(J)] for g in (0, 1)]
g = {v: [np.stack([grad(((A - A.mean()) / A.std()).astype(np.float32), i) for i in idx[k]]) for k in (0, 1)] for v, A in VAR.items()}; pl = [q.mean(0) for q in g['plain (now)']]
for v, (a, b) in g.items():
    small = np.mean([C(x, pl[1]) for x in a] + [C(x, pl[0]) for x in b]); big = (C(a.mean(0), pl[1]) + C(b.mean(0), pl[0])) / 2
    print(f'{name},{seed},{stage},{v},{small:.4f},{big:.4f},{VAR[v].var() / full.var():.3f},{J * 3 * B0},{1 - full.var() / G.var():.3f}', flush=True)
