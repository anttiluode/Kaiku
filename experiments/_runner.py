import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from experiments.exp2_parity_ladder import run_arm, SEEDS
PART = os.path.join(os.path.dirname(__file__), '..', 'results', 'exp2_partial.json')
out = json.load(open(PART)) if os.path.exists(PART) else {'xor': {}, 'parity3': {}}
jobs = [(t, a) for t, arms in
        [('xor', ['raw-linear','mlp','linear','entropic','intensity']),
         ('parity3', ['raw-linear','mlp','linear','entropic','intensity','entropic-noref'])]
        for a in arms if a not in out[t]]
budget = float(sys.argv[1]); t0 = time.time()
for t, a in jobs:
    if time.time() - t0 > budget: break
    L = 2 if t == 'xor' else 3
    out[t][a] = [run_arm(a, L, s) for s in SEEDS]
    print(f"{t:8s} {a:15s} {[f'{v:.3f}' for v in out[t][a]]} ({time.time()-t0:.0f}s)")
    json.dump(out, open(PART, 'w'), indent=1)
print("REMAINING:", [(t,a) for t,a in jobs if a not in out[t]])
