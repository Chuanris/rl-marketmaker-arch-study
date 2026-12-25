"""Actor-critic networks. All share inputs, action distribution, critic form, and optimiser.

rich obs (41): 11 scalars | per side (bid, ask): market vol x5, own vol x5, queue-ahead x5
orig obs (63): project layout, volumes at 4:9 (bid) and 9:14 (ask)
"""
import numpy as np
from nn import T, cat

F32 = np.float32
A = 6      # free logits per side: market, 5 levels (inactive is the reference)


class Net:
    seq = False
    def __init__(s, seed, obs_dim, dtype=F32):
        s.rng, s.ps, s.dtype, s.obs_dim = np.random.default_rng(seed), [], dtype, obs_dim
        s.build()
    def lin(s, i, o, gain=2**.5):
        w = s.rng.standard_normal((max(i, o), min(i, o))); q, r = np.linalg.qr(w); q = q * np.sign(np.diag(r))
        W = T((gain * (q if i >= o else q.T)).astype(s.dtype)); b = T(np.zeros(o, s.dtype)); s.ps += [W, b]
        return lambda x: x @ W + b
    def ln(s, d):
        g, b = T(np.ones(d, s.dtype)), T(np.zeros(d, s.dtype)); s.ps += [g, b]
        return lambda x: x.norm() * g + b
    def par(s, *sh, sd=.02):
        p = T((sd * s.rng.standard_normal(sh)).astype(s.dtype)); s.ps.append(p); return p
    def trunk(s, i, h=128):
        a, n1, b, n2 = s.lin(i, h), s.ln(h), s.lin(h, h), s.ln(h)
        return lambda x: n2(b(n1(a(x)).tanh())).tanh()
    def heads(s, h=128):
        pi, v = s.lin(h, 2 * A, .01), s.lin(h, 1, 1.)
        return lambda z: (pi(z), v(z))
    def attn(s, d, h):
        q, k, v, o = s.lin(d, d, 1.), s.lin(d, d, 1.), s.lin(d, d, 1.), s.lin(d, d, 1.)
        def f(x, mask=None):
            n, t, _ = x.d.shape
            sp = lambda y: y.reshape(n, t, h, d // h).swap(1, 2)
            w = ((sp(q(x)) @ sp(k(x)).swap(2, 3)) * (1 / np.sqrt(d // h))).softmax(mask)
            s.last = w.d
            return o((w @ sp(v(x))).swap(1, 2).reshape(n, t, d))
        return f
    def block(s, d, h=2, ff=64):
        n1, at, n2, a, b = s.ln(d), s.attn(d, h), s.ln(d), s.lin(d, ff), s.lin(ff, d, 1.)
        def f(x, mask=None):
            x = x + at(n1(x), mask); return x + b(a(n2(x)).gelu())
        return f
    def n(s): return sum(p.d.size for p in s.ps)


def levels(x, rich):
    """-> market volume tokens (n,5,2) as raw arrays"""
    return np.stack([x[:, 11:16], x[:, 26:31]], 2) if rich else np.stack([x[:, 4:9], x[:, 9:14]], 2)

def rest(x, rich):
    return np.concatenate([x[:, :11], x[:, 16:26], x[:, 31:41]], 1) if rich else np.concatenate([x[:, :4], x[:, 14:]], 1)


class MLP(Net):
    """Project baseline: everything flattened, 128-128."""
    H = 128
    def build(s): s.t, s.h = s.trunk(s.obs_dim, s.H), s.heads(s.H)
    def __call__(s, x): return s.h(s.t(T(x)))

class MLPBig(MLP):
    """Same idea with as many parameters as LevelT: controls for 'it is just bigger'."""
    H = 180

class PoolT(Net):
    """Project Transformer: 5 price-level tokens, 2 layers, pooled to one vector, then the same trunk."""
    ATT = True
    def build(s):
        d = 32; s.rich = s.obs_dim == 41
        s.e, s.pe = s.lin(2, d), s.par(1, 5, d)
        s.bl = [s.block(d), s.block(d)] if s.ATT else [s.lin(d, 64), s.lin(64, d, 1.)]
        s.q = s.par(d, 1)
        s.t, s.h = s.trunk(s.obs_dim - 10 + d), s.heads()
    def __call__(s, x):
        z = s.e(T(levels(x, s.rich))) + s.pe
        if s.ATT:
            for b in s.bl: z = b(z)
            w = (z @ s.q).swap(1, 2).softmax()
            g = (w @ z).reshape(len(x), -1)
        else:
            z = z + s.bl[1](s.bl[0](z).gelu()); g = z.mean(1)
        return s.h(s.t(cat([T(rest(x, s.rich)), g])))

class DeepSet(PoolT):
    """PoolT without attention: levels are embedded separately, then averaged."""
    ATT = False

class LevelT(Net):
    """Proposed: 10 tokens (side x level) that also carry own volume and queue place, plus one
    state token (inventory, time, flow). Order size at each price is read out from that price's token."""
    ATT = True
    def build(s):
        d = 48; s.d = d
        s.e, s.es = s.lin(3, d), s.lin(11, d)
        s.pe, s.pt = s.par(1, 10, d), s.par(1, 1, d)
        s.bl = [s.block(d, 4, 96) for _ in range(2)] if s.ATT else [s.block0(d), s.block0(d)]
        s.nf = s.ln(d)
        s.lo, s.mo, s.v1, s.v2 = s.lin(2 * d, 1, .01), s.lin(d, 2, .01), s.lin(d, 64), s.lin(64, 1, 1.)
    def block0(s, d):
        n2, a, b = s.ln(d), s.lin(d, 96), s.lin(96, d, 1.)
        return lambda x, mask=None: x + b(a(n2(x)).gelu())
    def __call__(s, x):
        n = len(x)
        tok = np.stack([np.concatenate([x[:, 11 + i * 5:16 + i * 5], x[:, 26 + i * 5:31 + i * 5]], 1) for i in range(3)], 2)
        st = s.es(T(x[:, :11])).reshape(n, 1, s.d) + s.pt
        z = cat([st, s.e(T(tok)) + s.pe], 1)
        for b in s.bl: z = b(z)
        z = s.nf(z); g = z[:, :1]; lv = z[:, 1:]
        l = s.lo(cat([lv, g + T(np.zeros((n, 10, s.d), s.dtype))])).reshape(n, 2, 5)
        m = s.mo(g).reshape(n, 2, 1)
        return cat([m, l], 2).reshape(n, 2 * A), s.v2(s.v1(g.reshape(n, s.d)).tanh())

class LevelNoAtt(LevelT):
    """LevelT with attention removed: per-price readout stays, prices cannot look at each other."""
    ATT = False

class GRU(Net):
    """MLP encoder + recurrent memory over the episode (can remember which way the flow has been going)."""
    seq = True
    def build(s):
        h = s.hd = 64
        s.e, s.n1 = s.lin(s.obs_dim, 96), s.ln(96)
        s.z, s.r, s.c = s.lin(96 + h, h, 1.), s.lin(96 + h, h, 1.), s.lin(96 + h, h, 1.)
        s.t1, s.t2, s.h = s.lin(96 + h, 128), s.ln(128), s.heads()
    def init(s, n): return T(np.zeros((n, s.hd), s.dtype))
    def cell(s, x, h):
        e = s.n1(s.e(T(x))).tanh(); i = cat([e, h]); z = s.z(i).sigmoid()
        c = s.c(cat([e, s.r(i).sigmoid() * h])).tanh(); h = z * h + (T(np.ones_like(z.d)) - z) * c
        return s.h(s.t2(s.t1(cat([e, h]))).tanh()), h

class TempT(Net):
    """Transformer over time: attends causally to every earlier step of the episode."""
    seq = True
    def build(s):
        d = s.hd = 64
        s.e, s.n1, s.pt = s.lin(s.obs_dim, d), s.ln(d), s.par(1, 10, d)
        s.bl = [s.block(d, 4, 96) for _ in range(2)]; s.nf = s.ln(d)
        s.t1, s.t2, s.h = s.lin(2 * d, 128), s.ln(128), s.heads()
    def init(s, n): return T(np.zeros((n, 0, s.hd), s.dtype))
    def cell(s, x, h):
        n, t = len(x), h.d.shape[1]; e = s.n1(s.e(T(x))).tanh()
        h = cat([h, e.reshape(n, 1, s.hd) + s.pt[:, t:t + 1]], 1); z = h; m = np.tril(np.ones((t + 1, t + 1), bool))
        for b in s.bl: z = b(z, m)
        return s.h(s.t2(s.t1(cat([e, s.nf(z)[:, t]]))).tanh()), h

class MLPHist(Net):
    """Plain MLP that is simply handed all earlier observations: memory without attention or recurrence."""
    seq = True
    def build(s): s.t, s.h = s.trunk(10 * s.obs_dim), s.heads()
    def init(s, n): return T(np.zeros((n, 10, s.obs_dim), s.dtype))
    def cell(s, x, h):
        h = T(np.concatenate([h.d[:, 1:], x[:, None]], 1)); return s.h(s.t(T(h.d.reshape(len(x), -1)))), h

class EMA(Net):
    """MLP plus 64 learnable leaky averages of the encoded past (the idea of the Hawkes-structured network)."""
    seq = True
    def build(s):
        d = s.hd = 64
        s.e, s.n1, s.p = s.lin(s.obs_dim, 96), s.ln(96), s.lin(s.obs_dim, d, 1.)
        s.a = T(np.linspace(-2, 2.5, d).astype(s.dtype)); s.ps.append(s.a)
        s.t1, s.t2, s.h = s.lin(96 + d, 128), s.ln(128), s.heads()
    def init(s, n): return T(np.zeros((n, s.hd), s.dtype))
    def cell(s, x, h):
        a = s.a.sigmoid(); u = s.p(T(x)).tanh(); h = a * h + (T(np.ones(s.hd, s.dtype)) - a) * u
        return s.h(s.t2(s.t1(cat([s.n1(s.e(T(x))).tanh(), h]))).tanh()), h

MODELS = dict(MLP=MLP, MLPBig=MLPBig, DeepSet=DeepSet, PoolT=PoolT, LevelT=LevelT, LevelNoAtt=LevelNoAtt, GRU=GRU, TempT=TempT, MLPHist=MLPHist, EMA=EMA)
