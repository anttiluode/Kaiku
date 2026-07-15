"""
kaiku.medium -- batched 1D kiraali medium as a fixed (untrained) reservoir.
===========================================================================
Tokens are wave packets. Even-indexed tokens are fired as right-movers,
odd-indexed as left-movers, so they COLLIDE. Bits are encoded in the
packet PHASE (bit b -> e^{i*pi*b}); interference of crossing packets is
therefore sign-sensitive: energy detection |psi|^2 of a superposition
contains the cross term 2*Re(psi_i psi_j*) -- a PHYSICAL MULTIPLIER of
the encoded signs. The medium's nonlinearity (the alpha knee) is what
can raise the order beyond pairwise products.

Three arms, exactly kiraali's:
  linear     acc = laplacian(psi)                       scale-free
  entropic   acc = dx( h * dx(psi) ),  h = 1/(1+alpha|dx psi|^2)
  intensity  acc = laplacian(psi) / (1+kappa|psi|^2)

Readout features (all quadratic-or-higher in the field, linear in nothing):
  - time-integrated intensity at fixed probes (captures crossing events)
  - final-time chirality energies |wL|^2, |wR|^2 binned along x
    (wR = psi_t - c psi_x, wL = psi_t + c psi_x  -- kiraali's variables)

No parameter in this file is ever trained. The only trained object in
the whole repo is a linear readout on these features.
"""
import numpy as np

C = 1.0
DT = 0.2


def dx(f):
    return 0.5 * (np.roll(f, -1, axis=-1) - np.roll(f, 1, axis=-1))


def lap(f):
    return np.roll(f, -1, axis=-1) + np.roll(f, 1, axis=-1) - 2.0 * f


def token_positions(L, N, margin=0.18):
    """Spread L token launch sites across the middle of the lattice."""
    lo, hi = margin * N, (1 - margin) * N
    if L == 1:
        return np.array([N / 2.0])
    return np.linspace(lo, hi, L)


def make_packets(signed_amps, N, k=0.35, width=22.0):
    """signed_amps: (B, L) real; sign = phase bit, magnitude = amplitude.
    Even token index -> right-mover, odd -> left-mover.
    Returns psi, psid of shape (B, N), complex."""
    B, L = signed_amps.shape
    x = np.arange(N)[None, :]
    pos = token_positions(L, N)
    psi = np.zeros((B, N), dtype=np.complex128)
    psid = np.zeros((B, N), dtype=np.complex128)
    for j in range(L):
        direction = +1 if j % 2 == 0 else -1
        env = np.exp(-(x - pos[j]) ** 2 / (2 * width ** 2))
        comp = signed_amps[:, j:j + 1] * env * np.exp(1j * direction * k * x)
        psi += comp
        psid += -direction * C * dx(comp)
    return psi, psid


def evolve(psi, psid, mode, alpha=5.0, kappa=5.0, steps=1200,
           n_probes=48, probe_every=6, record_spacetime=False):
    """Leapfrog evolution; returns feature matrix (B, F) and optionally a
    downsampled spacetime intensity diagram of sample 0."""
    B, N = psi.shape
    old = psi - DT * psid
    probes = np.linspace(0, N - 1, n_probes).astype(int)
    acc_probe = np.zeros((B, n_probes))
    frames = []
    for t in range(steps):
        g = dx(psi)
        if mode == 'linear':
            a = lap(psi)
        elif mode == 'entropic':
            h = 1.0 / (1.0 + alpha * np.abs(g) ** 2)
            a = dx(h * g)
        elif mode == 'intensity':
            a = lap(psi) / (1.0 + kappa * np.abs(psi) ** 2)
        else:
            raise ValueError(mode)
        old, psi = psi, 2 * psi - old + DT ** 2 * a
        if t % probe_every == 0:
            acc_probe += np.abs(psi[:, probes]) ** 2
        if record_spacetime and t % 8 == 0:
            frames.append(np.abs(psi[0, ::4]) ** 2)
    pt = (psi - old) / DT
    px = dx(psi)
    wR = np.abs(pt - C * px) ** 2
    wL = np.abs(pt + C * px) ** 2
    nb = 24
    edges = np.linspace(0, N, nb + 1).astype(int)
    binL = np.stack([wL[:, a:b].sum(axis=1) for a, b in zip(edges, edges[1:])], axis=1)
    binR = np.stack([wR[:, a:b].sum(axis=1) for a, b in zip(edges, edges[1:])], axis=1)
    feats = np.concatenate([acc_probe, binL, binR], axis=1)
    if record_spacetime:
        return feats, np.array(frames)
    return feats


def reservoir_features(signed_amps, mode, N=768, steps=1200, **kw):
    psi, psid = make_packets(signed_amps, N)
    return evolve(psi, psid, mode, steps=steps, **kw)


# ---------------- WDM (co-propagating carrier) encoding ----------------
# Tokens as frequency-multiplexed carriers under one envelope, all
# right-moving: nonlinear mixing then accumulates over the whole run
# (the optical-fiber regime), instead of one brief crossing.
# Carrier choice: k1+k2-k3 == k_ref, so the four-wave-mixing product
# carrying phase(x1)+phase(x2)-phase(x3) lands exactly on the reference
# channel and homodynes itself into the intensity. No other low-order
# combination is degenerate with k_ref.
KS = [0.23, 0.29, 0.37, 0.43]     # [reference, k1, k2, k3]


def make_wdm(signed_amps, N, width=60.0, center_frac=0.35):
    """signed_amps: (B, M) with column 0 the homodyne reference.
    Returns right-moving multiplexed packet psi, psid."""
    B, M = signed_amps.shape
    if M > len(KS):
        raise ValueError("more tokens than defined carriers")
    x = np.arange(N)[None, :]
    env = np.exp(-(x - N * center_frac) ** 2 / (2 * width ** 2))
    psi = np.zeros((B, N), dtype=np.complex128)
    for j in range(M):
        psi += signed_amps[:, j:j + 1] * env * np.exp(1j * KS[j] * x)
    psid = -C * dx(psi)
    return psi, psid


def wdm_features(signed_amps, mode, N=768, steps=2000, alpha=5.0, kappa=5.0,
                 record_spacetime=False):
    psi, psid = make_wdm(signed_amps, N)
    return evolve(psi, psid, mode, alpha=alpha, kappa=kappa, steps=steps,
                  record_spacetime=record_spacetime)


def propagate(psi, psid, mode, alpha=5.0, kappa=5.0, steps=2000,
              record_every=None):
    """Evolve and return the FINAL FIELD (batched). Optionally record
    downsampled |psi|^2 frames of sample 0 for spacetime plots."""
    old = psi - DT * psid
    frames = []
    for t in range(steps):
        g = dx(psi)
        if mode == 'linear':
            a = lap(psi)
        elif mode == 'entropic':
            a = dx(1.0 / (1.0 + alpha * np.abs(g) ** 2) * g)
        elif mode == 'intensity':
            a = lap(psi) / (1.0 + kappa * np.abs(psi) ** 2)
        else:
            raise ValueError(mode)
        old, psi = psi, 2 * psi - old + DT ** 2 * a
        if record_every and t % record_every == 0:
            frames.append(np.abs(psi[0, ::4]) ** 2)
    if record_every:
        return psi, np.array(frames)
    return psi
