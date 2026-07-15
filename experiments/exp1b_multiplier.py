"""
EXP1b -- the multiplier gauge, v2 (after EXP1's T2 instrument was impeached).
=============================================================================
EXP1's FWM gauge (fraction of spectral power in a narrow window at k_ref)
FIRED its registered monotonicity claim -- and the autopsy impeached the
instrument, not the physics: the window fraction counts GENERIC broadband
cascade (the entropic medium redistributes ~37% of carrier power even at
A=0.2 over 2000 steps), so it conflates turbulence with coherent mixing.
Autopsy also recorded, as physics: at A=1.5 the entropic arm concentrates
the field to max|psi| ~ 127 from an initial ~3.4 -- the reservoir operates
in the caustic-forming regime (cf. Babichev 2016, generic caustics in
k-essence; Eromitta's gradient-arm defect result).

The repaired instrument is the phase-sensitive homodyne observable the
task actually uses: with the reference channel EMPTY, can the triple
product x1*x2*x3 be decoded from the complex amplitude of the k_ref
spectral bin ALONE? Batch of random sign patterns at fixed A; features
[Re z, Im z] with z = sum of FFT(psi_final) over the k_ref window;
logistic readout; test accuracy = coherent conversion, phase included.

=== REGISTERED (v2, before running) ===
U1  linear arm: decode accuracy <= 0.60 at every A (no mixing, no product
    on that channel -- window content is leakage with product-independent
    phase).
U2  entropic arm: decode accuracy >= 0.90 at A=1.5. KILL: < 0.75.
U3  honest null: intensity arm also >= 0.90 at A=1.5.
No monotonicity claim this time: if strong-drive caustics scramble the
phase coherence, accuracy may fall at large A; the curve is reported
either way.

Do not hype. Do not lie. Just show.
"""
import numpy as np, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from kaiku.medium import make_wdm, propagate, KS
from sklearn.linear_model import LogisticRegression

N, STEPS, NS = 768, 2000, 144
AMPS = [0.2, 0.5, 1.0, 1.5, 2.0, 3.0]


def decode_acc(mode, A, seed=0):
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(NS, 3))
    y = (signs.prod(axis=1) > 0).astype(int)
    amps = A + 0.15 * rng.standard_normal((NS, 3))
    signed = np.concatenate([np.zeros((NS, 1)), signs * amps], axis=1)
    psi, psid = make_wdm(signed, N)
    f = propagate(psi, psid, mode, steps=STEPS)
    spec = np.fft.fft(f, axis=1)
    k = 2 * np.pi * np.fft.fftfreq(N)
    win = np.abs(k - KS[0]) < 0.02
    z = spec[:, win].sum(axis=1)
    X = np.stack([z.real, z.imag], axis=1)
    X = (X - X[:96].mean(0)) / (X[:96].std(0) + 1e-12)
    clf = LogisticRegression(max_iter=2000).fit(X[:96], y[:96])
    return float(clf.score(X[96:], y[96:]))


if __name__ == '__main__':
    t0 = time.time()
    out = {}
    for m in ['linear', 'entropic', 'intensity']:
        out[m] = {str(A): decode_acc(m, A) for A in AMPS}
        print(m, {a: f"{v:.3f}" for a, v in out[m].items()}, f"({time.time()-t0:.0f}s)")
    verdict = dict(
        U1=bool(max(out['linear'].values()) <= 0.60),
        U2=bool(out['entropic']['1.5'] >= 0.90),
        U2_kill=bool(out['entropic']['1.5'] < 0.75),
        U3=bool(out['intensity']['1.5'] >= 0.90))
    print(json.dumps(verdict, indent=1))
    json.dump(dict(decode_accuracy=out, verdict=verdict, amps=AMPS,
                   n_samples=NS, note="reference channel empty; decode from k_ref bin only"),
              open(os.path.join(os.path.dirname(__file__), '..', 'results', 'exp1b_multiplier.json'), 'w'), indent=1)
