"""Long training in the mixed market with the settings of `now` (see DESIGN_long.md). Continues from its last checkpoint if there is one.
Usage: train_long.py --arms MLP,GRU,TempT --seed 12 --out out/long_mix_s12 [--iters 2000 --eps 129 --eval 3984 --save 50 --stop N]"""
import argparse, json, os, sys, time, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('--arms'); ap.add_argument('--seed', type=int); ap.add_argument('--out')
ap.add_argument('--iters', type=int, default=2000); ap.add_argument('--eps', type=int, default=129); ap.add_argument('--eval', type=int, default=3984)
ap.add_argument('--save', type=int, default=50); ap.add_argument('--stop', type=int, default=0, help='for tests: exit after this round, as if interrupted')

def main(a):
    arms = a.arms.split(',')
    sys.argv = ['train_belief.py', '--env', 'mix', '--seeds', str(a.seed), '--arms', ','.join(f'{m}:base:0' for m in arms), '--out', a.out, '--iters', str(a.iters), '--eps', str(a.eps), '--eval', str(a.eval)]
    import train_belief as TB, mixsim
    TB.market = lambda n, seed: mixsim.Mix(TB.R, n, seed, TB.a.mode, TB.a.shape, TB.a.obs)
    R, E = TB.R, TB.E; sim = TB.market(R * E, 77_000 + TB.salt); curve = []; it0 = 0; t0 = time.time(); ck = a.out + '_state.npz'
    P = [[*n.ps] for n in TB.nets]; conf = json.dumps([arms, a.seed, a.iters, a.eps])
    if os.path.exists(ck):
        with np.load(ck) as z:
            m = json.loads(str(z['meta'])); assert m['conf'] == conf, 'checkpoint belongs to another run'
            for i, o in enumerate(TB.opts):
                o.t = m['t'][i]; TB.rngs[i].bit_generator.state = m['rng'][i]
                for j, p in enumerate(P[i]): p.d[...] = z[f'p{i}_{j}']; o.m[j][...] = z[f'm{i}_{j}']; o.v[j][...] = z[f'v{i}_{j}']
            sim.load(m['sim']); curve = list(z['curve']); it0 = m['it']; t0 -= m['sec']; print(f'continuing at round {it0}', flush=True)
    for it in range(it0, a.iters):
        sd = np.float32(1 + (.32 - 1) * it / max(1, a.iters - 1)); buf = TB.rollout(sim, E, sd)[0]; curve.append(sim.equity().reshape(R, E).mean(1)); t1 = time.time()
        for n, o, g, B in zip(TB.nets, TB.opts, TB.rngs, buf): TB.ppo(n, o, g, B, sd)
        assert all(np.isfinite(p.d).all() for q in P for p in q)
        if it % 10 == 0 or it == a.iters - 1: print(f'it {it} {time.time() - t0:.0f}s (update {time.time() - t1:.1f}s) ' + ' '.join(f'{m}:{curve[-1][i]:+.2f}' for i, m in enumerate(arms)), flush=True)
        if (it + 1) % a.save == 0:
            meta = json.dumps(dict(conf=conf, it=it + 1, sec=time.time() - t0, t=[o.t for o in TB.opts], rng=[g.bit_generator.state for g in TB.rngs], sim=sim.state()))
            d = {f'{k}{i}_{j}': x for i, o in enumerate(TB.opts) for k, xs in (('p', [p.d for p in P[i]]), ('m', o.m), ('v', o.v)) for j, x in enumerate(xs)}
            np.savez(a.out + '_tmp.npz', meta=np.array(meta), curve=np.array(curve), **d)
            for k in range(20):                     # another program may hold the file for a moment on Windows
                try: os.replace(a.out + '_tmp.npz', ck); break
                except PermissionError: time.sleep(.5)
        if a.stop and it + 1 >= a.stop: return
    TB.evaluate(curve, t0, [f'{m}:x{a.iters // 200 or 1}|{a.seed}' for m in arms], sim.merges)

if __name__ == '__main__': main(ap.parse_args())
