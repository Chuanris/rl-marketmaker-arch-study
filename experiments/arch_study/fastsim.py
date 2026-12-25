"""Vectorised re-implementation of simulation/market_gym.py (bilateral RL agent).

Runs N markets at once with exact FIFO queues. Two modes:
  mode='orig'  : same rules as the project, including the hidden 20-lot start position
  mode='fixed' : starts flat, resting orders keep their queue place, book is flattened at close
"""
import numpy as np

LIM = np.array([0.2842, 0.5255, 0.2971, 0.2307, 0.0826, 0.0682, 0.0631, 0.0481, 0.0462, 0.0321, 0.0178, 0.0015, 0.0001])
MKT = 0.1237
CAN = 0.1 * np.array([0.8636, 0.4635, 0.1487, 0.1096, 0.0402, 0.0341, 0.0311, 0.0237, 0.0233, 0.0178, 0.0127, 0.0012, 0.0001])
K = 16                      # levels looked at by the noise trader (damping beyond is < 1e-4)
P, C, Q = 160, 80, 40       # price grid size, index of price 1000, queue slots per level
INIT, NOISE, WHALE, RL = 0, 1, 2, 3
BID, ASK = 0, 1
T_END, DT, NSTEP = 150.0, 15.0, 10
LV = 5                      # levels the agent can quote / observe
LOTS = 20


class FastMM:
    def __init__(self, n, env, seed, mode='fixed', rebate=2e-4, fee=3e-4, shape_dir='.', obs='rich'):
        self.n, self.env, self.mode, self.rebate, self.fee, self.obs_kind = n, env, mode, rebate, fee, obs
        self.rng = np.random.default_rng(seed)
        z = np.load(f"{shape_dir}/{'noise_65' if env == 'noise' else 'noise_flow_65'}.npz")
        self.shape = (z['bidv'] + z['askv']) / 2
        self.init_shape = np.clip(np.rint(self.shape), 1, None)[:30].astype(np.int32)
        sc = 1.0 if env == 'noise' else 0.85
        self.lim = np.pad(LIM, (0, K - 13)) * sc
        self.can = np.pad(CAN, (0, K - 13)) * sc
        self.mkt = MKT * sc
        self.limsum = self.lim.sum()
        self.limcdf = np.cumsum(self.lim) / self.limsum
        self.damp = np.exp(-0.65 * np.arange(K))
        self.react = env != 'noise'
        self.start = LOTS if mode == 'orig' else 0
        self.kk = np.arange(K)
        self.obs_dim = 41 if obs == 'rich' else 63

    # ---------------------------------------------------------------- book
    def row(self, e, s, p):
        return (e * 2 + s) * P + p

    def _compact(self, r):
        o = np.argsort(self.V[r] == 0, axis=1, kind='stable')
        self.V[r] = np.take_along_axis(self.V[r], o, 1)
        self.O[r] = np.take_along_axis(self.O[r], o, 1)
        self.tail[r] = (self.V[r] > 0).sum(1)
        bad = self.tail[r] >= Q            # queue really full: merge the two last orders (counted)
        if bad.any():
            rb = r[bad]
            self.merges += len(rb)
            self.V[rb, Q - 2] += self.V[rb, Q - 1]
            self.V[rb, Q - 1] = 0
            self.tail[rb] = Q - 1

    def add(self, e, s, p, v, owner):
        r = self.row(e, s, p)
        full = self.tail[r] >= Q
        if full.any():
            self._compact(r[full])
        t = self.tail[r]
        self.V[r, t] = v
        self.O[r, t] = owner
        self.tail[r] = t + 1
        self.T[r] += v
        self.best[e, s] = np.where(s == BID, np.maximum(self.best[e, s], p), np.minimum(self.best[e, s], p))
        if owner == RL:
            self.act[e, s] += v

    def _fix_best(self, e, s):
        r = self.row(e, s, self.best[e, s])
        m = self.T[r] == 0
        while m.any():
            e, s = e[m], s[m]
            self.best[e, s] += np.where(s == BID, -1, 1)
            m = self.T[self.row(e, s, self.best[e, s])] == 0

    def cancel(self, e, s, p, q, owner):
        """Remove q lots of `owner` at price p, from the back of the queue."""
        r = self.row(e, s, p)
        k = max(1, int(self.tail[r].max()))
        v = self.V[r, :k]
        m = v * (self.O[r, :k] == owner)
        c = np.cumsum(m, 1, dtype=np.int32)
        f = np.minimum(np.maximum(q[:, None].astype(np.int32) - (c[:, -1:] - c), 0), m)
        self.V[r, :k] = v - f
        d = f.sum(1)
        self.T[r] -= d
        if owner == RL:
            self.act[e, s] -= d
        self._fix_best(e, s)
        return d

    def market(self, e, s, q, by_rl=False):
        """Hit book side s with q lots."""
        q = q.astype(np.int64).copy()
        mid = self.best[e].mean(1) - C + 1000
        while len(e):
            p = self.best[e, s]
            r = self.row(e, s, p)
            k = max(1, int(self.tail[r].max()))
            v = self.V[r, :k]
            before = np.cumsum(v, 1, dtype=np.int32) - v
            f = np.minimum(np.maximum(q[:, None].astype(np.int32) - before, 0), v)
            self.V[r, :k] = v - f
            d = f.sum(1)
            self.T[r] -= d
            q -= d
            price = p - C + 1000
            sg = np.where(s == BID, 1, -1)      # resting bid filled -> passive owner buys
            own = (f * (self.O[r, :k] == RL)).sum(1)
            h = own > 0
            if h.any():
                eh, qh, ph = e[h], own[h], price[h]
                self.act[eh, s[h]] -= qh
                self.pos[eh] += sg[h] * qh
                self.cash[eh] -= sg[h] * qh * ph
                self.reb[eh] += self.rebate * qh * ph
                self.n_pass[eh] += qh
                self.edge[eh] += sg[h] * qh * (mid[h] - ph)
            if by_rl:
                self.pos[e] -= sg * d
                self.cash[e] += sg * d * price
                self.fees[e] += self.fee * d * price
                self.n_aggr[e] += d
                self.edge[e] -= sg * d * (mid - price)
            self._fix_best(e, s)
            m = q > 0
            e, s, q, mid = e[m], s[m], q[m], mid[m]

    # ---------------------------------------------------------------- other traders
    def _noise(self, e):
        rng, m = self.rng, len(e)
        bb, ba = self.best[e, BID], self.best[e, ASK]
        B = self.T[self.row(e, BID, ba - 1)[:, None] - self.kk]
        A = self.T[self.row(e, ASK, bb + 1)[:, None] + self.kk]
        cb, ca = self.can * B, self.can * A
        if self.react:
            wb, wa = B @ self.damp, A @ self.damp
            imb = (wb - wa) / (wb + wa)
            up, dn = 1 + 2 * np.maximum(0, imb), 1 + 2 * np.maximum(0, -imb)
        else:
            up = dn = np.ones(m)
        rate = np.stack([self.mkt * dn, self.mkt * up, self.limsum * up, self.limsum * dn, cb.sum(1) * dn, ca.sum(1) * up], 1)
        cum = np.cumsum(rate, 1)
        self.tn[e] += rng.exponential(size=m) / cum[:, -1]
        a = (rng.random(m)[:, None] * cum[:, -1:] > cum).sum(1)
        a = np.minimum(a, 5)
        vol = np.rint(np.clip(1 + np.abs(2 * rng.standard_normal(m)), 1, 20)).astype(np.int64)
        side = a % 2
        self.nev[e] += 1
        mk = a < 2
        if mk.any():
            self.flow[e[mk], side[mk]] += vol[mk]
            self.market(e[mk], side[mk], vol[mk])
        lm = (a == 2) | (a == 3)
        if lm.any():
            el, sl = e[lm], side[lm]
            k = np.searchsorted(self.limcdf, rng.random(len(el)))
            p = np.where(sl == BID, ba[lm] - 1 - k, bb[lm] + 1 + k)
            self.flow[el, 2 + sl] += vol[lm]
            self.add(el, sl, p, vol[lm], NOISE)
        cn = a >= 4
        if cn.any():
            ec, sc = e[cn], side[cn]
            w = np.where(sc[:, None] == BID, cb[cn], ca[cn])
            cw = np.cumsum(w, 1)
            k = np.minimum((rng.random(len(ec))[:, None] * cw[:, -1:] > cw).sum(1), K - 1)
            p = np.where(sc == BID, ba[cn] - 1 - k, bb[cn] + 1 + k)
            self.flow[ec, 4 + sc] += self.cancel(ec, sc, p, vol[cn], NOISE)

    def _whale(self, e):
        buy = self.whale[e] > 0
        p = np.where(buy, self.best[e, ASK] - 1, self.best[e, BID] + 1)
        hit = np.where(buy, ASK, BID)
        one = np.ones(len(e), np.int64)
        self.flow[e, hit] += 1
        self.flow[e, 2 + 1 - hit] += 2
        self.market(e, hit, one)
        self.add(e, 1 - hit, p, 2 * one, WHALE)
        self.ts[e] += 3

    def _check_done(self, e):
        if self.mode == 'orig':            # original rule: episode stops when hidden position hits 0
            self.done[e] |= (self.pos[e] == -LOTS)

    def run_until(self, t):
        idx = np.nonzero(~self.done & (np.minimum(self.tn, self.ts) < t))[0]
        while len(idx):
            w = self.ts[idx] < self.tn[idx]
            if w.any():
                self._whale(idx[w])
            if not w.all():
                self._noise(idx[~w])
            self._check_done(idx)
            idx = idx[~self.done[idx] & (np.minimum(self.tn[idx], self.ts[idx]) < t)]

    # ---------------------------------------------------------------- agent
    def reset(self):
        n = self.n
        self.V = np.zeros((n * 2 * P, Q), np.int16)
        self.O = np.zeros((n * 2 * P, Q), np.int8)
        self.tail = np.zeros(n * 2 * P, np.int64)
        self.T = np.zeros(n * 2 * P, np.int64)
        self.best = np.empty((n, 2), np.int64)
        self.best[:, BID], self.best[:, ASK] = C, C + 1
        self.act = np.zeros((n, 2), np.int64)
        self.flow = np.zeros((n, 6))
        self.merges = 0
        for a in ('pos', 'n_pass', 'n_aggr', 'nev'):
            setattr(self, a, np.zeros(n, np.int64))
        for a in ('cash', 'reb', 'fees', 'twi', 'edge'):
            setattr(self, a, np.zeros(n))
        self.done = np.zeros(n, bool)
        self.whale = self.rng.choice([-1, 1], n)
        e = np.arange(n)
        for i in range(30):
            v = np.full(n, self.init_shape[i])
            self.add(e, np.full(n, BID), np.full(n, C - i), v, INIT)
            self.add(e, np.full(n, ASK), np.full(n, C + 1 + i), v, INIT)
        self.tn = np.full(n, -15.0)
        self.ts = np.full(n, -15.0 if self.env == 'strategic' else np.inf)
        self.run_until(0.0)
        self.t = 0.0
        self.ref = self.best[:, BID] - C + 1000
        self.mid0 = self.mid()
        self.last_mid = self.mid0.copy()
        self.prev = np.zeros(n)
        return self.observe()

    def mid(self):
        return self.best.mean(1) - C + 1000

    def equity(self):
        """Cumulative reward, same formula as ExecutionAgent.update_position."""
        return (self.cash + self.pos * self.ref + self.reb - self.fees) / LOTS

    def own_levels(self, e, s, nl=LV):
        """own volume and queue-ahead (of the first own order) on the agent's quoting levels"""
        sg = -1 if s == BID else 1
        r = self.row(e, s, self.best[e, s])[:, None] + sg * np.arange(nl)
        k = max(1, int(self.tail[r].max()))
        v = self.V[r, :k]
        own = v * (self.O[r, :k] == RL)
        ahead = np.cumsum(v, 2) - v
        return own, ahead

    def act_orders(self, e, bid_a, ask_a):
        half = LOTS // 2
        px = [self.best[e, BID].copy(), self.best[e, ASK].copy()]
        tgt, cur = [], []
        for s, a in ((BID, bid_a), (ASK, ask_a)):
            c = self.own_levels(e, s)[0].sum(2)
            bud = half - c.sum(1) if self.mode == 'orig' else np.full(len(e), half)
            bud = np.maximum(bud, 0)
            rem, t = bud.copy(), np.zeros((len(e), LV + 1), np.int64)
            for l in range(LV + 1):
                t[:, l] = np.minimum((a[:, l] * bud).astype(np.int64), rem)
                rem -= t[:, l]
            tgt.append(t)
            cur.append(c)
        if self.mode == 'fixed':               # pull orders that drifted out of the quoting range
            for s in (BID, ASK):
                far = self.act[e, s] > cur[s].sum(1)
                if far.any():
                    self._pull(e[far], s, px[s][far])
        for s in (BID, ASK):
            sg = -1 if s == BID else 1
            for l in range(LV):
                d = tgt[s][:, l + 1] - cur[s][:, l]
                m = d < 0
                if m.any():
                    self.cancel(e[m], np.full(m.sum(), s), px[s][m] + sg * l, -d[m], RL)
        for s in (BID, ASK):
            sg = -1 if s == BID else 1
            for l in range(LV):
                d = tgt[s][:, l + 1] - cur[s][:, l]
                m = d > 0
                if m.any():
                    self.add(e[m], np.full(m.sum(), s), px[s][m] + sg * l, d[m], RL)
            m = tgt[s][:, 0] > 0
            if m.any():
                self.market(e[m], np.full(m.sum(), 1 - s), tgt[s][m, 0], by_rl=True)

    def _pull(self, e, s, bp=None):
        """Cancel own orders on side s; only those outside the quoting range if bp is given."""
        r = self.row(e, s, 0)[:, None] + np.arange(P)
        own = self.V[r] * (self.O[r] == RL)
        if bp is not None:
            p = np.arange(P)[None]
            near = (p <= bp[:, None]) & (p > bp[:, None] - LV) if s == BID else (p >= bp[:, None]) & (p < bp[:, None] + LV)
            own = own * ~near[:, :, None]
        self.V[r] -= own.astype(np.int16)
        d = own.sum(2)
        self.T[r] -= d
        self.act[e, s] -= d.sum(1)
        self._fix_best(e, np.full(len(e), s))

    def step(self, bid_a, ask_a):
        """Actions: (n,7) simplex each. Returns obs, reward, alive-before mask, done."""
        alive = ~self.done
        e = np.nonzero(alive)[0]
        self.flow[:] = 0
        self.last_mid = self.mid()
        self.act_orders(e, bid_a[e], ask_a[e])
        self._check_done(e)
        self.run_until(self.t + DT)
        self.t += DT
        self.twi += np.abs(self.pos) * DT * alive
        if self.t >= T_END:
            e = np.nonzero(~self.done)[0]
            if len(e):
                self._pull(e, BID)
                self._pull(e, ASK)
                left = self.pos + self.start
                m = left[e] > 0
                if m.any():
                    self.market(e[m], np.full(m.sum(), BID), left[e[m]], by_rl=True)
                if self.mode == 'fixed':
                    m = left[e] < 0
                    if m.any():
                        self.market(e[m], np.full(m.sum(), ASK), -left[e[m]], by_rl=True)
            self.done[:] = True
        # fixed mode marks the book to mid each step: same episode total (flat at both ends), less noise
        eq = self.equity() if self.mode == 'orig' else (self.cash + self.pos * self.mid() + self.reb - self.fees) / LOTS
        rew = eq - self.prev
        self.prev = eq
        return self.observe(), rew, alive, self.done.copy()

    def observe(self):
        n, e = self.n, np.arange(self.n)
        bb, ba = self.best[:, BID], self.best[:, ASK]
        kk = np.arange(LV)
        B = self.T[self.row(e, BID, ba - 1)[:, None] - kk].astype(np.float64)
        A = self.T[self.row(e, ASK, bb + 1)[:, None] + kk].astype(np.float64)
        imb = (B.sum(1) - A.sum(1)) / (B.sum(1) + A.sum(1) + 1e-8)
        Bn, An = B / self.shape[:LV], A / self.shape[:LV]
        spread = (ba - bb) / 10
        vol = self.pos + self.start
        inv = np.clip(self.pos / LOTS, -1, 1)
        twi = np.clip(self.twi / (self.t + 1e-8), 0, 1)
        ob, ab = self.own_levels(e, BID, LV + 1)
        oa, aa = self.own_levels(e, ASK, LV + 1)
        if self.obs_kind == 'rich':
            f = self.flow
            r = lambda x, y: (x - y) / (x + y + 1e-8)
            md = self.mid()
            sc = np.stack([np.full(n, self.t / T_END), vol / LOTS, spread, imb, (md - self.mid0) / 10, (md - self.last_mid) / 10,
                           r(f[:, 1], f[:, 0]), r(f[:, 2], f[:, 3]), r(f[:, 5], f[:, 4]), twi / LOTS, self.act.sum(1) / LOTS], 1)
            out = [sc]
            for s, (o, a) in enumerate(((ob, ab), (oa, aa))):
                o, a = o[:, :LV], a[:, :LV]
                r0 = self.row(e, s, self.best[e, s])[:, None] + (-1 if s == BID else 1) * kk
                have = o > 0
                qa = np.where(have.any(2), np.where(have, a, 10**6).min(2), 0)
                # market volume at the exact prices the agent quotes, own volume, queue ahead
                out += [self.T[r0] / 20.0, o.sum(2) / 10.0, np.minimum(qa / 40.0, 1)]
            return np.concatenate(out, 1).astype(np.float32)
        lots, qs = np.full((n, LOTS), LV + 1.0), np.zeros((n, LOTS))
        ent = []
        for s, o, a in ((BID, ob, ab), (ASK, oa, aa)):
            i, l, k = np.nonzero(o)
            ent.append(np.stack([i, l if s == ASK else -l, np.minimum(a[i, l, k] / 40.0, 1), o[i, l, k]], 1))
        ent = np.concatenate(ent)
        if len(ent):
            ent = ent[np.argsort(ent[:, 0], kind='stable')]
            x = np.repeat(ent, ent[:, 3].astype(int), 0)
            i = x[:, 0].astype(int)
            first = np.searchsorted(i, i)
            j = np.arange(len(i)) - first
            ok = j < LOTS
            lots[i[ok], j[ok]], qs[i[ok], j[ok]] = x[ok, 1], x[ok, 2]
        own_ask = oa[:, :LV].sum(2)
        tot = self.act.sum(1)
        dist = np.concatenate([own_ask, (tot - own_ask.sum(1))[:, None], (vol - tot)[:, None]], 1) / LOTS
        return np.concatenate([np.stack([np.full(n, self.t / T_END), vol / LOTS, spread, imb], 1), Bn, An, dist,
                               lots / (LV + 1), qs, np.stack([inv, twi], 1)], 1).astype(np.float32)
