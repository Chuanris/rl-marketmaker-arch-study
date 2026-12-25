"""PyTorch versions of every network in models.py. `load` copies the starting weights of the NumPy network, so both begin identically.

rich obs (41): 11 scalars | per side (bid, ask): market vol x5, own vol x5, queue-ahead x5
"""
import torch
from torch import nn
import torch.nn.functional as F

A = 6      # free logits per side: market order, 5 price levels (inactive is the reference)


class Net(nn.Module):
    """Layers are created in the same order as in models.py; `order` remembers it for copying weights."""
    seq = False          # True: has memory, call cell(x, state) once per decision

    def __init__(self, obs_dim=41):
        super().__init__()
        self.obs_dim, self.order = obs_dim, []
        self.build()

    def lin(self, i, o):
        m = nn.Linear(i, o); self.order.append(m); return m

    def ln(self, d):
        m = nn.LayerNorm(d); self.order.append(m); return m

    def par(self, *shape):
        p = nn.Parameter(torch.zeros(*shape)); self.order.append(p); return p

    def load(self, arrays):
        """arrays: parameters of the NumPy network in creation order"""
        arrays = list(arrays)
        with torch.no_grad():
            for m in self.order:
                if isinstance(m, nn.Linear):
                    m.weight.copy_(torch.from_numpy(arrays.pop(0).T.copy())); m.bias.copy_(torch.from_numpy(arrays.pop(0).copy()))
                elif isinstance(m, nn.LayerNorm):
                    m.weight.copy_(torch.from_numpy(arrays.pop(0).copy())); m.bias.copy_(torch.from_numpy(arrays.pop(0).copy()))
                else:
                    m.copy_(torch.from_numpy(arrays.pop(0).copy()))
        assert not arrays, 'the two networks have different layers'
        return self

    def arrays(self):
        """Parameters in the layout and order of the NumPy network"""
        out = []
        for m in self.order:
            if isinstance(m, nn.Linear): out += [m.weight.detach().cpu().numpy().T, m.bias.detach().cpu().numpy()]
            elif isinstance(m, nn.LayerNorm): out += [m.weight.detach().cpu().numpy(), m.bias.detach().cpu().numpy()]
            else: out.append(m.detach().cpu().numpy())
        return out


class Trunk(nn.Module):
    def __init__(self, net, i, h=128):
        super().__init__()
        self.a, self.n1, self.b, self.n2 = net.lin(i, h), net.ln(h), net.lin(h, h), net.ln(h)

    def forward(self, x):
        return torch.tanh(self.n2(self.b(torch.tanh(self.n1(self.a(x))))))


class Heads(nn.Module):
    """Policy logits for both sides, and the value"""
    def __init__(self, net, h=128):
        super().__init__()
        self.pi, self.v = net.lin(h, 2 * A), net.lin(h, 1)

    def forward(self, z):
        return self.pi(z), self.v(z)


class Attention(nn.Module):
    def __init__(self, net, d, heads):
        super().__init__()
        self.h = heads
        self.q, self.k, self.v, self.o = net.lin(d, d), net.lin(d, d), net.lin(d, d), net.lin(d, d)

    def forward(self, x, mask=None):
        n, t, d = x.shape
        split = lambda y: y.reshape(n, t, self.h, d // self.h).transpose(1, 2)
        w = split(self.q(x)) @ split(self.k(x)).transpose(2, 3) / (d // self.h) ** .5
        if mask is not None: w = w.masked_fill(~mask, -1e9)
        return self.o((w.softmax(-1) @ split(self.v(x))).transpose(1, 2).reshape(n, t, d))


class Block(nn.Module):
    """Pre-norm Transformer layer"""
    def __init__(self, net, d, heads=2, ff=64):
        super().__init__()
        self.n1, self.att, self.n2, self.a, self.b = net.ln(d), Attention(net, d, heads), net.ln(d), net.lin(d, ff), net.lin(ff, d)

    def forward(self, x, mask=None):
        x = x + self.att(self.n1(x), mask)
        return x + self.b(F.gelu(self.a(self.n2(x)), approximate='tanh'))


class FeedForward(nn.Module):
    """Block without the attention part"""
    def __init__(self, net, d, ff=96):
        super().__init__()
        self.n2, self.a, self.b = net.ln(d), net.lin(d, ff), net.lin(ff, d)

    def forward(self, x, mask=None):
        return x + self.b(F.gelu(self.a(self.n2(x)), approximate='tanh'))


# ---------------------------------------------------------------- networks that only see the current book
class MLP(Net):
    H = 128
    def build(self): self.t, self.h = Trunk(self, self.obs_dim, self.H), Heads(self, self.H)
    def forward(self, x): return self.h(self.t(x))


class MLPBig(MLP):
    H = 180


class PoolT(Net):
    """Project Transformer: 5 price-level tokens, 2 layers, pooled to one vector, then the same trunk as the MLP."""
    ATT = True

    def build(self):
        d = 32
        self.e, self.pe = self.lin(2, d), self.par(1, 5, d)
        self.bl = nn.ModuleList([Block(self, d), Block(self, d)] if self.ATT else [self.lin(d, 64), self.lin(64, d)])
        self.q = self.par(d, 1)
        self.t, self.h = Trunk(self, self.obs_dim - 10 + d), Heads(self)

    def forward(self, x):
        z = self.e(torch.stack([x[:, 11:16], x[:, 26:31]], 2)) + self.pe
        if self.ATT:
            for b in self.bl: z = b(z)
            g = ((z @ self.q).transpose(1, 2).softmax(-1) @ z).reshape(len(x), -1)
        else:
            g = (z + self.bl[1](F.gelu(self.bl[0](z), approximate='tanh'))).mean(1)
        return self.h(self.t(torch.cat([x[:, :11], x[:, 16:26], x[:, 31:41], g], 1)))


class DeepSet(PoolT):
    ATT = False


class LevelT(Net):
    """10 price tokens (side x level) with own volume and queue place, plus one state token; order size is read out per price."""
    ATT = True

    def build(self):
        d = self.d = 48
        self.e, self.es = self.lin(3, d), self.lin(11, d)
        self.pe, self.pt = self.par(1, 10, d), self.par(1, 1, d)
        self.bl = nn.ModuleList([Block(self, d, 4, 96) if self.ATT else FeedForward(self, d) for _ in range(2)])
        self.nf = self.ln(d)
        self.lo, self.mo, self.v1, self.v2 = self.lin(2 * d, 1), self.lin(d, 2), self.lin(d, 64), self.lin(64, 1)

    def forward(self, x):
        n = len(x)
        tok = torch.stack([torch.cat([x[:, 11 + i * 5:16 + i * 5], x[:, 26 + i * 5:31 + i * 5]], 1) for i in range(3)], 2)
        z = torch.cat([self.es(x[:, :11]).reshape(n, 1, self.d) + self.pt, self.e(tok) + self.pe], 1)
        for b in self.bl: z = b(z)
        z = self.nf(z); g, lv = z[:, :1], z[:, 1:]
        level = self.lo(torch.cat([lv, g.expand(n, 10, self.d)], 2)).reshape(n, 2, 5)
        return torch.cat([self.mo(g).reshape(n, 2, 1), level], 2).reshape(n, 2 * A), self.v2(torch.tanh(self.v1(g.reshape(n, self.d))))


class LevelNoAtt(LevelT):
    ATT = False


# ---------------------------------------------------------------- networks with memory
class GRU(Net):
    seq = True

    def build(self):
        h = self.hd = 64
        self.e, self.n1 = self.lin(self.obs_dim, 96), self.ln(96)
        self.z, self.r, self.c = self.lin(96 + h, h), self.lin(96 + h, h), self.lin(96 + h, h)
        self.t1, self.t2, self.h = self.lin(96 + h, 128), self.ln(128), Heads(self)

    def init(self, n, device): return torch.zeros(n, self.hd, device=device)

    def cell(self, x, h):
        e = torch.tanh(self.n1(self.e(x))); i = torch.cat([e, h], 1); z = torch.sigmoid(self.z(i))
        c = torch.tanh(self.c(torch.cat([e, torch.sigmoid(self.r(i)) * h], 1))); h = z * h + (1 - z) * c
        return self.h(torch.tanh(self.t2(self.t1(torch.cat([e, h], 1))))), h


class TempT(Net):
    """Transformer over time: attends to every earlier decision of the episode."""
    seq = True

    def build(self):
        d = self.hd = 64
        self.e, self.n1, self.pt = self.lin(self.obs_dim, d), self.ln(d), self.par(1, 10, d)
        self.bl = nn.ModuleList([Block(self, d, 4, 96) for _ in range(2)]); self.nf = self.ln(d)
        self.t1, self.t2, self.h = self.lin(2 * d, 128), self.ln(128), Heads(self)

    def init(self, n, device): return torch.zeros(n, 0, self.hd, device=device)

    def cell(self, x, h):
        n, t = len(x), h.shape[1]; e = torch.tanh(self.n1(self.e(x)))
        h = torch.cat([h, e.reshape(n, 1, self.hd) + self.pt[:, t:t + 1]], 1)
        z = h; mask = torch.ones(t + 1, t + 1, dtype=torch.bool, device=x.device).tril()
        for b in self.bl: z = b(z, mask)
        return self.h(torch.tanh(self.t2(self.t1(torch.cat([e, self.nf(z)[:, t]], 1))))), h


class MLPHist(Net):
    """Plain MLP that is handed all earlier observations"""
    seq = True
    def build(self): self.t, self.h = Trunk(self, 10 * self.obs_dim), Heads(self)
    def init(self, n, device): return torch.zeros(n, 10, self.obs_dim, device=device)

    def cell(self, x, h):
        h = torch.cat([h[:, 1:], x.reshape(len(x), 1, self.obs_dim)], 1)
        return self.h(self.t(h.reshape(len(x), -1))), h


class EMA(Net):
    """MLP plus 64 learnable leaky averages of the encoded past"""
    seq = True

    def build(self):
        d = self.hd = 64
        self.e, self.n1, self.p, self.a = self.lin(self.obs_dim, 96), self.ln(96), self.lin(self.obs_dim, d), self.par(d)
        self.t1, self.t2, self.h = self.lin(96 + d, 128), self.ln(128), Heads(self)

    def init(self, n, device): return torch.zeros(n, self.hd, device=device)

    def cell(self, x, h):
        a = torch.sigmoid(self.a); h = a * h + (1 - a) * torch.tanh(self.p(x))
        return self.h(torch.tanh(self.t2(self.t1(torch.cat([torch.tanh(self.n1(self.e(x))), h], 1))))), h


MODELS = dict(MLP=MLP, MLPBig=MLPBig, DeepSet=DeepSet, PoolT=PoolT, LevelT=LevelT, LevelNoAtt=LevelNoAtt, GRU=GRU, TempT=TempT, MLPHist=MLPHist, EMA=EMA)
