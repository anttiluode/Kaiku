"""
EXP2 -- the parity ladder: what order of multiplication does the medium buy?
============================================================================
Tasks (nuisance-jittered so memorization is impossible):
  XOR      y = b1 ^ b2            requires PAIRWISE products
  parity-3 y = b1 ^ b2 ^ b3       requires the TRIPLE product

Encoding: bits as carrier PHASES (+A / -A) on WDM channels k1..k3 under one
right-moving envelope, plus a fixed-phase homodyne reference on k_ref with
k1+k2-k3 = k_ref. Amplitudes jittered 15%. Readout: logistic regression on
the fixed medium's probe/chirality features. Nothing inside the medium is
trained, ever.

Arms:
  raw-linear   logistic on the signed amplitudes themselves
  mlp          small MLP on signed amplitudes ("standard AI" reference)
  linear       linear medium  (interference only; energy detection = quadratic)
  entropic     kiraali gradient knee, alpha = 5
  intensity    Kerr-type intensity knee, kappa = 5
  entropic-noref   parity-3 WITHOUT the reference carrier (theorem control)

DISCLOSED: encoding geometry and (A=1.5, alpha=5, steps=2000, width=60) were
found in pilots. Two pilot designs FAILED at chance first: (i) counter-
propagating crossings -- mixing too weak; (ii) pure phase encoding without a
reference -- provably unlearnable, see theorem below. Predictions here were
registered before the seeded runs in this file; no number below was known
for these seeds (1,2,3) before running.

THEOREM (the autopsy of pilot 2, promoted to a control): the dynamics and
all |field|^2 readouts are invariant under a global phase flip psi -> -psi.
Flipping all L data signs is a global flip, and for odd L it flips parity.
Hence every odd-L parity label pair (b, NOT b) produces IDENTICAL features:
no phase-invariant detector can beat chance on parity-3 without a phase
reference. Homodyne detection is not a trick; it is the repair the symmetry
demands.

=== REGISTERED (before the seeded runs) ===
R1  raw-linear <= 0.60 on both tasks (parity is not linearly separable).
R2  linear medium >= 0.90 on XOR: interference IS multiplication.
    KILL: < 0.75.
R3  linear medium <= 0.60 on parity-3: a linear field + quadratic detector
    yields only pairwise products; the cubic is unreachable. KILL: >= 0.75.
R4  entropic >= 0.90 on parity-3: accumulated four-wave mixing generates
    the triple product and the reference reads it out. KILL: < 0.75.
R5  HONEST NULL: intensity >= 0.90 on parity-3 too. The claim is
    "nonlinear mixing computes parity", not "the entropic knee does".
    If R5 fails while R4 passes, that is MORE interesting: autopsy owed.
R6  entropic-noref <= 0.60 on parity-3 (the theorem, measured).
R7  mlp >= 0.90 on both (sanity: the task is solvable from the inputs).

Do not hype. Do not lie. Just show.
"""
import numpy as np, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from kaiku.medium import wdm_features
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

A, JIT, NTR, NTE, SEEDS = 1.5, 0.15, 500, 250, [1, 2, 3]


def make_task(L, n, rng, ref=True):
    bits = rng.integers(0, 2, size=(n, L))
    y = bits.sum(1) % 2
    amps = A + JIT * rng.standard_normal((n, L))
    signed = amps * np.where(bits == 1, -1.0, 1.0)
    if ref:
        r = A + JIT * rng.standard_normal((n, 1))
        signed = np.concatenate([r, signed], 1)
    return signed, y


def fit_score(Ftr, ytr, Fte, yte, clf=None):
    sc = StandardScaler().fit(Ftr)
    clf = clf or LogisticRegression(max_iter=3000)
    return float(clf.fit(sc.transform(Ftr), ytr).score(sc.transform(Fte), yte))


def run_arm(arm, L, seed):
    rng = np.random.default_rng(seed)
    ref = (arm != 'entropic-noref')
    Xtr, ytr = make_task(L, NTR, rng, ref)
    Xte, yte = make_task(L, NTE, rng, ref)
    if arm == 'raw-linear':
        return fit_score(Xtr, ytr, Xte, yte)
    if arm == 'mlp':
        return fit_score(Xtr, ytr, Xte, yte,
                         MLPClassifier((16,), max_iter=4000, random_state=seed))
    mode = 'entropic' if arm == 'entropic-noref' else arm
    return fit_score(wdm_features(Xtr, mode), ytr, wdm_features(Xte, mode), yte)


if __name__ == '__main__':
    t0 = time.time()
    arms_xor = ['raw-linear', 'mlp', 'linear', 'entropic', 'intensity']
    arms_p3 = arms_xor + ['entropic-noref']
    out = {'xor': {}, 'parity3': {}}
    for arm in arms_xor:
        out['xor'][arm] = [run_arm(arm, 2, s) for s in SEEDS]
        print(f"xor      {arm:15s} {out['xor'][arm]}  ({time.time()-t0:.0f}s)")
    for arm in arms_p3:
        out['parity3'][arm] = [run_arm(arm, 3, s) for s in SEEDS]
        print(f"parity3  {arm:15s} {out['parity3'][arm]}  ({time.time()-t0:.0f}s)")

    m = {t: {a: float(np.mean(v)) for a, v in d.items()} for t, d in out.items()}
    verdict = dict(
        R1=bool(m['xor']['raw-linear'] <= 0.6 and m['parity3']['raw-linear'] <= 0.6),
        R2=bool(m['xor']['linear'] >= 0.9),
        R2_kill=bool(m['xor']['linear'] < 0.75),
        R3=bool(m['parity3']['linear'] <= 0.6),
        R3_kill=bool(m['parity3']['linear'] >= 0.75),
        R4=bool(m['parity3']['entropic'] >= 0.9),
        R4_kill=bool(m['parity3']['entropic'] < 0.75),
        R5=bool(m['parity3']['intensity'] >= 0.9),
        R6=bool(m['parity3']['entropic-noref'] <= 0.6),
        R7=bool(m['xor']['mlp'] >= 0.9 and m['parity3']['mlp'] >= 0.9))
    print(json.dumps(verdict, indent=2))
    res = dict(accuracies=out, means=m, verdict=verdict,
               config=dict(A=A, jitter=JIT, ntr=NTR, nte=NTE, seeds=SEEDS,
                           alpha=5.0, kappa=5.0, steps=2000, N=768))
    json.dump(res, open(os.path.join(os.path.dirname(__file__), '..',
              'results', 'exp2_parity_ladder.json'), 'w'), indent=1)
