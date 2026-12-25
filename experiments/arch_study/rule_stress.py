"""Simple rules without learning in the nine stress markets of stress.py -> out/stress_rule.json"""
import json, os, numpy as np, whales, stress
from rule_trend import play, met
RULES = {'inventory skew': (0, 1, 0), 'one tuned rule (trend + skew)': (.15, 2, .5)}      # best for noise and flow; best single rule for all three markets
out = {m: {} for m in RULES}
for i, (c, (env, kw)) in enumerate(stress.CASES.items()):
    def make(n, e, seed, mode, shape_dir):
        s = whales.Whale(n, e, seed, mode, shape_dir=shape_dir)
        for k, v in kw.items(): setattr(s, k, v)
        return s
    for m, r in zip(RULES, play(env, list(RULES.values()), 3000, 8800 + i, make)): out[m][c] = met(r)
json.dump(out, open(os.path.join(stress.HERE, 'out', 'stress_rule.json'), 'w'), indent=1)
for m in out: print(f'{m:32s}', {c: (v['mean'], v['cvar']) for c, v in out[m].items()})
