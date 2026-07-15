"""
EXP3 -- the knee as activation: parity-3 capability vs drive amplitude.
=======================================================================
Same protocol as EXP2 parity-3, sweeping packet amplitude A. The medium's
nonlinearity scales with the field it is fed, so the ability to form the
triple product should TURN ON with amplitude -- the alpha knee acting as a
physical activation function on a capability, not on a number.

Config: ntr=300, nte=150, seeds [1,2]; entropic at A in {0.2,0.5,0.8,1.2,2.0};
linear control at A in {0.2,0.8,2.0} (flat is the prediction; three points
suffice to show flat).

=== REGISTERED (before running) ===
S1  entropic accuracy at A=0.2 <= 0.65 (mixing negligible below the knee).
    KILL: >= 0.80 (then the turn-on story is false and something else
    computes the parity).
S2  entropic accuracy rises monotonically in A up to noise (each step
    >= previous - 0.05) and reaches >= 0.90 by A=1.5's neighbor A=1.2.
    KILL: non-monotone by > 0.10 anywhere, or < 0.80 at A=2.0.
S3  linear control within +-0.10 of 0.50 at every tested A: amplitude
    alone buys nothing without a nonlinearity to spend it on.

Do not hype. Do not lie. Just show.
"""
import numpy as np, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from kaiku.medium import wdm_features
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

JIT, NTR, NTE, SEEDS = 0.15, 300, 150, [1, 2]
AMPS_E = [0.2, 0.5, 0.8, 1.2, 2.0]
AMPS_L = [0.2, 0.8, 2.0]
PART = os.path.join(os.path.dirname(__file__), '..', 'results', 'exp3_partial.json')


def make_task(n, rng, A):
    bits = rng.integers(0, 2, size=(n, 3))
    y = bits.sum(1) % 2
    amps = A + JIT * rng.standard_normal((n, 3))
    signed = amps * np.where(bits == 1, -1.0, 1.0)
    ref = A + JIT * rng.standard_normal((n, 1))
    return np.concatenate([ref, signed], 1), y


def acc(mode, A, seed):
    rng = np.random.default_rng(seed)
    Xtr, ytr = make_task(NTR, rng, A)
    Xte, yte = make_task(NTE, rng, A)
    Ftr, Fte = wdm_features(Xtr, mode), wdm_features(Xte, mode)
    sc = StandardScaler().fit(Ftr)
    clf = LogisticRegression(max_iter=3000).fit(sc.transform(Ftr), ytr)
    return float(clf.score(sc.transform(Fte), yte))


if __name__ == '__main__':
    budget = float(sys.argv[1]) if len(sys.argv) > 1 else 1e9
    out = json.load(open(PART)) if os.path.exists(PART) else {'entropic': {}, 'linear': {}}
    jobs = [('entropic', a) for a in AMPS_E if str(a) not in out['entropic']] + \
           [('linear', a) for a in AMPS_L if str(a) not in out['linear']]
    t0 = time.time()
    for mode, a in jobs:
        if time.time() - t0 > budget:
            break
        out[mode][str(a)] = [acc(mode, a, s) for s in SEEDS]
        print(f"{mode:9s} A={a} {[f'{v:.3f}' for v in out[mode][str(a)]]} ({time.time()-t0:.0f}s)")
        json.dump(out, open(PART, 'w'), indent=1)
    remaining = [(m, a) for m, a in jobs if str(a) not in out[m]]
    print("REMAINING:", remaining)
    if not remaining:
        mE = {a: float(np.mean(v)) for a, v in out['entropic'].items()}
        mL = {a: float(np.mean(v)) for a, v in out['linear'].items()}
        seq = [mE[str(a)] for a in AMPS_E]
        mono = all(seq[i + 1] >= seq[i] - 0.05 for i in range(len(seq) - 1))
        verdict = dict(
            S1=bool(mE['0.2'] <= 0.65), S1_kill=bool(mE['0.2'] >= 0.80),
            S2=bool(mono and mE['1.2'] >= 0.90),
            S2_kill=bool(any(seq[i + 1] < seq[i] - 0.10 for i in range(len(seq) - 1))
                         or mE['2.0'] < 0.80),
            S3=bool(all(abs(v - 0.5) <= 0.10 for v in mL.values())))
        res = dict(entropic=out['entropic'], linear=out['linear'],
                   means=dict(entropic=mE, linear=mL), verdict=verdict,
                   config=dict(ntr=NTR, nte=NTE, seeds=SEEDS, jitter=JIT,
                               alpha=5.0, steps=2000, N=768))
        json.dump(res, open(os.path.join(os.path.dirname(__file__), '..',
                  'results', 'exp3_knee_turnon.json'), 'w'), indent=1)
        print(json.dumps(dict(means=res['means'], verdict=verdict), indent=1))
