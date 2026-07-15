# Kaiku

*(Finnish: **echo** — an Echo State Network made of actual echoes.)*

Tokens are wave packets. Bits are carrier phases. A fixed nonlinear 1D wave
medium — the **kiraali gradient knee**, `h = 1/(1+α|∂x ψ|²)`, the same
screening Bianconi's entropic action derives — is the only computer here.
The sole trained object in the repository is a frozen linear readout.

The measured claim, in one sentence: **interference computes pairwise
products (XOR: 1.000 where a linear readout sits at chance), and the knee's
four-wave mixing computes the triple product (parity-3: 1.000 where the
linear *medium* provably cannot leave 0.500)** — a physical ladder of
orders of multiplication, with each rung's impossibility measured on the
rung below.

Live demo: fire three bits through the medium and watch the linear medium
fail while the entropic one answers. HuggingFace Space runs `app.py`.

## Provenance — what is NOT new here

This is **physical reservoir computing** (Jaeger's echo state networks;
Tanaka et al. 2019 review) and specifically **computing with nonlinear
waves** (Marcucci, Pierangeli & Conti, PRL 2020). The optics is older
still: WDM channels, four-wave mixing, and homodyne detection are how
fibers and interferometers have worked for decades. XOR-as-perceptron-killer
is Minsky–Papert 1969; "parity-3 needs degree 3" is elementary
Fourier–Walsh analysis. What this repo adds is small and specific: the
kiraali/entropic knee as the mixing nonlinearity, the parity ladder as an
**order-of-nonlinearity meter** for wave media, and registered verdicts
with two instrument impeachments on the record.

The original pitch (an AI's) claimed this mechanic could "replace static
mathematical routing." Audited: **it cannot and does not.** A matmul is
linear mixing with learned weights; the medium is a fixed nonlinear feature
map. One forward pass here costs O(N·steps) wave updates to process three
bits — a matmul does more useful mixing in a nanosecond. What survives of
the pitch is the interesting part: the medium's nonlinearity is a physical
activation function, and its *order* is measurable by which Boolean task
turns on.

## The design

All carriers co-propagate under one envelope (the optical-fiber geometry —
mixing accumulates over the whole run, not one crossing). Carriers
`k_ref=0.23, k1=0.29, k2=0.37, k3=0.43` are chosen so `k1+k2−k3 = k_ref`
and no other low-order combination is degenerate: the four-wave-mixing
product carrying phase θ1+θ2−θ3 — the **triple product of the bits** —
lands exactly on the reference channel and homodynes itself into every
intensity feature. Bits enter as phases (±), amplitudes are jittered 15%
so nothing can be memorized. Readout: logistic regression on time-integrated
probe intensities plus final chirality-binned energies. Nothing inside the
medium is ever trained.

## The theorem (found by failing)

Two pilot designs died at chance first, and the second death was a proof:
the dynamics and every `|field|²` readout are invariant under a global
phase flip ψ→−ψ. Flipping all data signs is a global flip, and for odd L it
flips parity. So every odd-L parity label pair produces **identical**
features: parity-3 with pure phase encoding is unlearnable by *any*
phase-invariant physical detector, in any medium, forever. Homodyne
detection — a reference carrier of fixed phase — is not a trick; it is the
repair the symmetry demands. The theorem runs as a control
(`entropic-noref`): measured **0.509**.

## Results (means over registered seeds; JSONs in `results/`)

| arm | XOR | parity-3 |
|---|---|---|
| raw-linear (logistic on inputs) | 0.543 | 0.449 |
| MLP on inputs (reference) | 1.000 | 1.000 |
| **linear medium** | **1.000** | **0.500** |
| **entropic medium (the knee)** | **1.000** | **1.000** |
| intensity medium (Kerr, honest null) | 1.000 | 0.999 |
| entropic, no reference (theorem) | — | 0.509 |

**EXP2 — the parity ladder** (`experiments/exp2_parity_ladder.py`): all
seven registered predictions verified, no kills fired. The honest null R5
held: the intensity knee also computes parity — the claim is *nonlinear
mixing computes the triple product*, not *entropy does*.

**EXP3 — the knee as activation** (`exp3_knee_turnon.py`): parity-3
capability turns on with drive: 0.62 → 0.91 → 0.96 → 0.98 → 1.00 for A =
0.2 → 2.0 (S1, S2 verified). **S3 fired**: the linear control read 0.63,
not 0.50. Autopsy: parity-3 has zero Fourier–Walsh mass at degree ≤ 2, so
the linear medium's exactly-quadratic features carry *zero* correlation
with the label; the population optimum is chance and EXP2's n=500 run
measured exactly 0.500. The 0.63 at n=300 is a small-sample artifact
(disentangled: same at every amplitude and regularization, gone at n=500),
bounded by the best degree-2 polynomial-threshold agreement with parity
(5/8 = 0.625). The physical claim survives; the registered band was
statistically naive.

**EXP1 — activation curves** (`exp1_activation.py`): backscatter B(A)
reproduces kiraali (linear arm flat at 7.7e-05 to the last digit — T1
verified). **T2 fired and impeached its own instrument**: "spectral power
in a window at k_ref" counts generic broadband cascade, not coherent
mixing — the entropic medium redistributes ~37% of carrier power even at
A=0.2 over 2000 steps. Recorded as physics in the autopsy: at A=1.5 the
entropic arm concentrates the field to max|ψ| ≈ 127 from an initial ≈ 3.4.
**The working reservoir operates in the caustic-forming regime** —
Babichev's generic k-essence caustics (2016) and Eromitta's gradient-arm
defect result, running inside a classifier.

**EXP1b — the multiplier gauge, v2** (`exp1b_multiplier.py`): the repaired,
phase-sensitive instrument — decode the triple product from the complex
amplitude of the k_ref bin alone, reference off. All three registered
thresholds fired *as written* across two runs, and all three decode into
calibration lessons, not physics reversals: (U1) the linear arm's 0.56–0.61
tracks the test-set majority-class fraction exactly (0.562 = 0.562) — the
channel is empty and the bar ignored class imbalance; (U2) coherent
conversion turns on later than registered, reaching 1.000 at A=2.0 in both
runs; (U3) the intensity arm missed its bar by 0.007 at the registered
point while hitting 1.000 elsewhere, with a reproducible non-monotone dip
at A≈1.5–2 (open seam — dephasing under strong drive?).

**The mechanism refinement EXP1b bought:** at moderate drive (A=0.5) the
full feature set already decodes parity at 0.91 while the k_ref channel
alone is at chance — the parity information is *distributed* across the
broadband mixing products, and only concentrates onto the designed FWM
channel at strong drive. The textbook homodyne-FWM story is the high-drive
limit of what the reservoir actually does.

## Honest limits

A fixed medium is a reservoir, not a learned model; token capacity is
bounded by carrier spacing within the envelope bandwidth (four channels
here); everything is 1D, classical, and slow. Nothing here helps train a
transformer. The transferable object is the **meter**: any proposed
wave/physical computing substrate can be fed the parity ladder and told, in
one afternoon, what order of multiplication it actually implements — with
the theorem control catching detectors that were never able to see the
answer at all.

## The morgue

- Counter-propagating packet crossings (pilot 1): mixing too weak in a
  single transit; parity-3 at chance at every amplitude, width, and knee
  tested.
- Pure phase encoding without a reference (pilot 2): provably unlearnable
  (the theorem above); at chance, as it must be.
- The narrow-window FWM gauge (EXP1 T2): impeached — conflates cascade
  with coherent conversion.

## Files

```
kaiku/medium.py                 the physics: media, WDM encoding, features
experiments/exp2_parity_ladder.py   main result, 7 registered predictions
experiments/exp3_knee_turnon.py     capability vs amplitude + S3 autopsy
experiments/exp1_activation.py      backscatter curves + impeached gauge
experiments/exp1b_multiplier.py     phase-sensitive multiplier gauge, v2
experiments/_runner.py              resumable chunked runner for exp2
results/*.json                      every number, every verdict, autopsies
app.py                              the HuggingFace Space
```

Run: `pip install -r requirements.txt && python app.py`

Encoding geometry and hyperparameters (A=1.5, α=5, steps=2000, width=60)
were found in disclosed pilots; all predictions were registered before the
seeded runs that produced the numbers above.

Do not hype. Do not lie. Just show.
