"""
EXP1 -- the physical activation functions of the medium.
========================================================
Two instruments, both cheap, both per-arm (linear / entropic / intensity):

(a) BACKSCATTER B(A): kiraali's original geometry -- one right-moving
    packet, chirality decomposition at the end, B = E_L/(E_L+E_R).
    This is the routing nonlinearity the pitch was excited about.
(b) FWM CONVERSION F(A): the WDM geometry with the reference channel
    EMPTY -- three data carriers only. F = spectral power appearing in
    a window around k_ref at the end, normalized by total power. This
    is the multiplier nonlinearity that exp2 shows actually does the work.

=== REGISTERED (before running) ===
T1  linear arm: B and F flat in A at numerical floor (<1e-3 variation).
T2  entropic and intensity arms: B and F increase monotonically in A
    over A in [0.2, 3.0] (allow 5% wiggle).
T3  the two nonlinear arms differ in WHERE they turn on (kiraali showed
    intensity turns on earlier in A); no numeric threshold registered,
    shape claim only.

Do not hype. Do not lie. Just show.
"""
import numpy as np, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from kaiku.medium import make_wdm, evolve, dx, C, DT, KS

N, STEPS = 768, 2000
AMPS = [0.2, 0.5, 1.0, 1.5, 2.0, 3.0]


def backscatter(mode, A, alpha=5.0):
    x = np.arange(N)[None, :]
    env = A * np.exp(-(x - 0.3 * N) ** 2 / (2 * 30.0 ** 2))
    psi = env * np.exp(1j * 0.35 * x)
    psid = -C * dx(psi)
    old = psi - DT * psid
    for _ in range(1400):
        g = dx(psi)
        if mode == 'linear':
            a = np.roll(psi, -1, -1) + np.roll(psi, 1, -1) - 2 * psi
        elif mode == 'entropic':
            a = dx(1.0 / (1.0 + alpha * np.abs(g) ** 2) * g)
        else:
            a = (np.roll(psi, -1, -1) + np.roll(psi, 1, -1) - 2 * psi) / (1.0 + alpha * np.abs(psi) ** 2)
        old, psi = psi, 2 * psi - old + DT ** 2 * a
    pt = (psi - old) / DT
    px = dx(psi)
    eL = float((np.abs(pt + C * px) ** 2).sum())
    eR = float((np.abs(pt - C * px) ** 2).sum())
    return eL / (eL + eR)


def fwm_conversion(mode, A, alpha=5.0):
    signed = np.array([[0.0, A, A, A]])          # reference channel EMPTY
    psi, psid = make_wdm(signed, N)
    feats = evolve(psi.copy(), psid.copy(), mode, alpha=alpha, kappa=alpha, steps=STEPS)
    # need final field, redo evolution keeping psi (evolve returns feats only)
    old = psi - DT * psid
    for _ in range(STEPS):
        g = dx(psi)
        if mode == 'linear':
            a = np.roll(psi, -1, -1) + np.roll(psi, 1, -1) - 2 * psi
        elif mode == 'entropic':
            a = dx(1.0 / (1.0 + alpha * np.abs(g) ** 2) * g)
        else:
            a = (np.roll(psi, -1, -1) + np.roll(psi, 1, -1) - 2 * psi) / (1.0 + alpha * np.abs(psi) ** 2)
        old, psi = psi, 2 * psi - old + DT ** 2 * a
    spec = np.abs(np.fft.fft(psi[0])) ** 2
    k = 2 * np.pi * np.fft.fftfreq(N)
    win = np.abs(k - KS[0]) < 0.02
    return float(spec[win].sum() / spec.sum())


if __name__ == '__main__':
    out = {m: {'backscatter': {}, 'fwm': {}} for m in ['linear', 'entropic', 'intensity']}
    for m in out:
        for A in AMPS:
            out[m]['backscatter'][str(A)] = backscatter(m, A)
            out[m]['fwm'][str(A)] = fwm_conversion(m, A)
        print(m, {a: f"{v:.2e}" for a, v in out[m]['fwm'].items()})

    def mono(d):
        v = [d[str(a)] for a in AMPS]
        return all(v[i + 1] >= v[i] * 0.95 for i in range(len(v) - 1))
    verdict = dict(
        T1=bool(max(out['linear']['fwm'].values()) - min(out['linear']['fwm'].values()) < 1e-3
                and max(out['linear']['backscatter'].values()) - min(out['linear']['backscatter'].values()) < 1e-3),
        T2=bool(all(mono(out[m][c]) for m in ['entropic', 'intensity'] for c in ['backscatter', 'fwm'])))
    print(json.dumps(verdict, indent=1))
    json.dump(dict(curves=out, verdict=verdict, amps=AMPS),
              open(os.path.join(os.path.dirname(__file__), '..', 'results', 'exp1_activation.json'), 'w'), indent=1)
