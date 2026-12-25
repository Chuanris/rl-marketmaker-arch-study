"""train_belief.py with a different whale every episode (see DESIGN_robust.md). Same arguments."""
import os, runpy, fastsim as F, whales
Base = F.FastMM
F.FastMM = lambda n, env, seed, *a, **k: (whales.RandomWhale if env == 'strategic' else Base)(n, env, seed, *a, **k)
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'train_belief.py'), run_name='__main__')
