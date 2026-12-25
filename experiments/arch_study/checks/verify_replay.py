"""Replay the project simulator's orders through the fast engine, one market at a time, and compare.
Usage: verify_replay.py <env> <episodes> <seed> [orig|fixed]; fixed = the project's market_making rules."""
import sys, numpy as np
from unittest.mock import MagicMock
sys.modules['torch'] = MagicMock()
import os; HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..')); sys.path[:0] = [ROOT, os.path.dirname(HERE)]
from simulation.market_gym import Market
import fastsim as F
env, N, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); mode = sys.argv[4] if len(sys.argv) > 4 else 'orig'
SH = ROOT + '/initial_shape'
m = Market({'market_env': env, 'execution_agent': 'rl_agent', 'volume': 20, 'seed': seed, 'terminal_time': 150, 'time_delta': 15, 'drop_feature': 'drift', 'maker_rebate': 2e-4, 'taker_fee': 3e-4, 'market_making': mode == 'fixed'})
rng = np.random.default_rng(seed)
worst_r = worst_o = 0.; steps = books = 0
for ep in range(N):
    log = []
    s = F.FastMM(1, env, 0, mode, shape_dir=SH, obs='orig')
    s.run_until = lambda t: None                       # book is driven by the replay instead
    def hook():
        orig = m.lob.process_order_list
        def f(ol):
            if ol and ol[0].time < 150: log.append((ol[0].agent_id, [(o.type, getattr(o, 'side', None), getattr(o, 'price', None), o.volume if hasattr(o, 'volume') else None) for o in ol]))
            return orig(ol)
        m.lob.process_order_list = f
    import simulation.market_gym as G
    LO = G.LimitOrderBook
    def mk(*a, **k):
        b = LO(*a, **k); m.lob = b; hook(); return b
    G.LimitOrderBook = mk
    o, _ = m.reset(); G.LimitOrderBook = LO
    s.reset()
    E = np.zeros(1, np.int64)
    def feed():
        for ag, ol in log:
            if ag in ('initial_agent', 'rl_agent'): continue
            own = F.NOISE if ag == 'noise_agent' else F.WHALE
            for typ, side, price, vol in ol:
                sd = np.array([0 if side == 'bid' else 1]); v = np.array([int(vol)])
                if typ == 'market': s.market(E, sd, v)
                elif typ == 'limit': s.add(E, sd, np.array([int(price) - 1000 + F.C]), v, own)
                else: s.cancel(E, sd, np.array([int(price) - 1000 + F.C]), v, own)
            s._check_done(E)
        log.clear()
    feed()
    s.ref = s.best[:, 0] - F.C + 1000
    s.run_until = lambda t: feed()
    done = False
    def cmp(o):
        global worst_o
        a = s.observe()[0].copy(); b = o.copy()
        for x in (a, b):                               # per-lot blocks have arbitrary order in the original
            q = np.stack([x[21:41], x[41:61]], 1); q[np.abs(q[:, 0] - 1) < 1e-6, 1] = 0
            x[21:61] = q[np.lexsort((q[:, 1], q[:, 0]))].ravel()
        a[62] = b[62]                                  # time-weighted inventory is integrated on a coarser grid
        worst_o = max(worst_o, np.abs(a - b).max())
    cmp(o)
    while not done:
        z = rng.normal(0, 1.5, (2, 7)); z = np.exp(z); z = (z / z.sum(1, keepdims=True)).astype(np.float32)
        o, r, done, _, info = m.step((z[0], z[1]))
        _, _, _, d = s.step(z[:1], z[1:])
        steps += 1
        if not done:
            cmp(o)
            for side, sd in (('bid', 0), ('ask', 1)):
                T = s.T.reshape(1, 2, F.P)[0, sd]
                pv = {int(p) - 1000 + F.C: int(v) for p, v in m.lob.price_volume_map[side].items()}
                assert pv == {int(i): int(T[i]) for i in np.nonzero(T)[0]}, 'book mismatch'
                books += 1
    worst_r = max(worst_r, abs(info['reward'] - s.equity()[0]))
print(f'{mode:5s} {env:9s} episodes={N} steps={steps} full-book comparisons={books} all equal | max reward diff={worst_r:.2e} | max obs diff={worst_o:.2e}')
