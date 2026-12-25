"""Tiny reverse-mode autodiff on numpy (float32) + Adam."""
import numpy as np

class T:
    __slots__ = ('d', 'g', 'p', 'b')
    def __init__(s, d, p=(), b=None): s.d, s.g, s.p, s.b = d, None, p, b
    def _acc(s, g):
        if g.shape != s.d.shape:
            while g.ndim > s.d.ndim: g = g.sum(0)
            ax = tuple(i for i, (x, y) in enumerate(zip(g.shape, s.d.shape)) if x != y)
            if ax: g = g.sum(ax, keepdims=True)
        s.g = g if s.g is None else s.g + g
    def __add__(a, b):
        b = b if isinstance(b, T) else T(np.asarray(b, a.d.dtype))
        return T(a.d + b.d, (a, b), lambda g: (a._acc(g), b._acc(g)))
    def __mul__(a, b):
        b = b if isinstance(b, T) else T(np.asarray(b, a.d.dtype))
        return T(a.d * b.d, (a, b), lambda g: (a._acc(g * b.d), b._acc(g * a.d)))
    def __neg__(a): return a * -1.0
    def __sub__(a, b): return a + (b * -1.0 if isinstance(b, T) else -np.asarray(b))
    def __matmul__(a, b):
        def back(g):
            if b.d.ndim == 2 and a.d.ndim > 2:
                a._acc((g.reshape(-1, g.shape[-1]) @ b.d.T).reshape(a.d.shape)); b._acc(a.d.reshape(-1, a.d.shape[-1]).T @ g.reshape(-1, g.shape[-1]))
            else:
                a._acc(g @ b.d.swapaxes(-1, -2)); b._acc(a.d.swapaxes(-1, -2) @ g)
        y = (a.d.reshape(-1, a.d.shape[-1]) @ b.d).reshape(a.d.shape[:-1] + b.d.shape[-1:]) if b.d.ndim == 2 and a.d.ndim > 2 else a.d @ b.d
        return T(y, (a, b), back)
    def tanh(a):
        y = np.tanh(a.d); return T(y, (a,), lambda g: a._acc(g * (1 - y * y)))
    def sigmoid(a):
        y = 1 / (1 + np.exp(-a.d)); return T(y, (a,), lambda g: a._acc(g * y * (1 - y)))
    def gelu(a):                                   # tanh approximation
        c = np.asarray(np.sqrt(2 / np.pi), a.d.dtype); q = a.d * a.d; u = c * a.d * (1 + 0.044715 * q); t = np.tanh(u)
        return T(0.5 * a.d * (1 + t), (a,), lambda g: a._acc(g * (0.5 * (1 + t) + 0.5 * a.d * (1 - t * t) * c * (1 + 0.134145 * q))))
    def exp(a):
        y = np.exp(a.d); return T(y, (a,), lambda g: a._acc(g * y))
    def sum(a, ax=None):
        def back(g): a._acc(np.broadcast_to(g if ax is None else np.expand_dims(g, ax), a.d.shape))
        return T(np.asarray(a.d.sum(ax)), (a,), back)
    def mean(a, ax=None):
        n = a.d.size if ax is None else a.d.shape[ax]; return a.sum(ax) * (1.0 / n)
    def reshape(a, *s): return T(a.d.reshape(*s), (a,), lambda g: a._acc(g.reshape(a.d.shape)))
    def swap(a, i, j): return T(a.d.swapaxes(i, j), (a,), lambda g: a._acc(g.swapaxes(i, j)))
    def __getitem__(a, k):
        def back(g):
            z = np.zeros_like(a.d); z[k] = g; a._acc(z)
        return T(a.d[k], (a,), back)
    def softmax(a, mask=None):
        x = a.d if mask is None else np.where(mask, a.d, -1e9)
        x = np.exp(x - x.max(-1, keepdims=True)); y = (x / x.sum(-1, keepdims=True)).astype(a.d.dtype)
        return T(y, (a,), lambda g: a._acc(y * (g - (g * y).sum(-1, keepdims=True))))
    def norm(a, eps=1e-5):                         # LayerNorm without affine part
        m = a.d.mean(-1, keepdims=True); s = np.sqrt(((a.d - m)**2).mean(-1, keepdims=True) + eps); y = (a.d - m) / s
        return T(y, (a,), lambda g: a._acc((g - g.mean(-1, keepdims=True) - y * (g * y).mean(-1, keepdims=True)) / s))
    def backward(s):
        order, seen, st = [], set(), [(s, 0)]
        while st:
            n, i = st.pop()
            if i == 0:
                if id(n) in seen: continue
                seen.add(id(n))
            if i < len(n.p): st.append((n, i + 1)); st.append((n.p[i], 0))
            else: order.append(n)
        s.g = np.ones_like(s.d)
        for n in reversed(order):
            if n.b is not None and n.g is not None: n.b(n.g)

def cat(xs, ax=-1):
    k = np.cumsum([x.d.shape[ax] for x in xs])[:-1]
    def back(g):
        for x, h in zip(xs, np.split(g, k, ax)): x._acc(h)
    return T(np.concatenate([x.d for x in xs], ax), tuple(xs), back)

def clipmin(a, b):                                 # elementwise minimum of two tensors
    m = a.d <= b.d
    return T(np.where(m, a.d, b.d), (a, b), lambda g: (a._acc(g * m), b._acc(g * ~m)))

def clamp(a, lo, hi):
    m = (a.d >= lo) & (a.d <= hi); return T(np.clip(a.d, lo, hi), (a,), lambda g: a._acc(g * m))

class Adam:
    def __init__(s, ps, lr, eps=1e-5): s.ps, s.lr, s.eps, s.t = ps, lr, eps, 0; s.m = [np.zeros_like(p.d) for p in ps]; s.v = [np.zeros_like(p.d) for p in ps]
    def step(s, clip=0.5):
        gs = [np.zeros_like(p.d) if p.g is None else p.g for p in s.ps]
        n = np.sqrt(sum(float((g * g).sum()) for g in gs)); c = min(1.0, clip / (n + 1e-6)); s.t += 1
        for p, g, m, v in zip(s.ps, gs, s.m, s.v):
            g = g * c; m *= .9; m += .1 * g; v *= .999; v += .001 * g * g
            p.d -= (s.lr * (m / (1 - .9**s.t)) / (np.sqrt(v / (1 - .999**s.t)) + s.eps)).astype(p.d.dtype); p.g = None
        return n
