"""
Kaiku -- a wave-physical computer you can watch fail and succeed.
Gradio app for the HuggingFace Space. All physics lives in kaiku/medium.py;
all trained objects are frozen linear readouts in results/app_readout.json.
"""
import json
import os

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from kaiku.medium import KS, make_wdm, propagate, wdm_features

HERE = os.path.dirname(os.path.abspath(__file__))
RES = lambda name: json.load(open(os.path.join(HERE, "results", name)))
READOUT = RES("app_readout.json")
A_DEMO = READOUT["config"]["A"]

MEDIUM_INFO = {
    "linear": "scale-free d'Alembert -- interference only, no mixing",
    "entropic": "kiraali gradient knee  h = 1/(1+5|dx psi|^2)  (Bianconi's screening)",
    "intensity": "Kerr-type knee  1/(1+5|psi|^2)",
}


def run_parity(b1, b2, b3, medium, amplitude, jitter_seed):
    bits = np.array([int(b1), int(b2), int(b3)])
    true_parity = int(bits.sum() % 2)
    rng = np.random.default_rng(int(jitter_seed))
    amps = amplitude + 0.15 * rng.standard_normal(3)
    signed = np.concatenate([[amplitude + 0.15 * rng.standard_normal()],
                             amps * np.where(bits == 1, -1.0, 1.0)])[None, :]
    psi, psid = make_wdm(signed, 768)
    spec0 = np.abs(np.fft.fft(psi[0])) ** 2
    final, frames = propagate(psi.copy(), psid.copy(), medium, steps=2000,
                              record_every=16)
    spec1 = np.abs(np.fft.fft(final[0])) ** 2
    k = 2 * np.pi * np.fft.fftfreq(768)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].imshow(frames, aspect="auto", origin="lower", cmap="magma",
                   extent=[0, 768, 0, 2000 * 0.2])
    axes[0].set(xlabel="x", ylabel="time", title=f"|psi|^2 spacetime ({medium})")
    order = np.argsort(k)
    for ax_spec, s, lab in [(axes[1], spec0, "t=0"), (axes[1], spec1, "final")]:
        ax_spec.semilogy(k[order], s[order] + 1e-12, lw=1, label=lab)
    for i, kc in enumerate(KS):
        axes[1].axvline(kc, color="g" if i == 0 else "gray", ls="--", lw=0.8)
    axes[1].set(xlim=(-0.2, 0.8), xlabel="k", ylabel="spectral power",
                title="carriers (gray) and reference channel (green)")
    axes[1].legend()
    fig.tight_layout()

    # frozen readout prediction (trained at A=1.5 only)
    verdict_lines = [f"true parity: **{true_parity}**"]
    if abs(amplitude - A_DEMO) < 1e-9:
        feats = wdm_features(signed, medium)
        r = READOUT["readouts"][medium]
        x = (feats[0] - np.array(r["mean"])) / np.array(r["scale"])
        p = 1 / (1 + np.exp(-(x @ np.array(r["coef"]) + r["intercept"])))
        pred = int(p > 0.5)
        ok = "CORRECT" if pred == true_parity else "WRONG"
        verdict_lines.append(
            f"{medium} medium + frozen linear readout predicts: **{pred}** "
            f"(p={p:.2f}) -- {ok}")
        verdict_lines.append(
            f"(this readout's registered test accuracy: "
            f"{READOUT['readouts'][medium]['test_acc']:.3f}; the linear medium "
            f"is *supposed* to be at chance -- that is the point)")
    else:
        verdict_lines.append(
            f"readouts are frozen at A={A_DEMO}; at A={amplitude:.2f} you are "
            f"looking at the physics only")
    return fig, "\n\n".join(verdict_lines)


def curves_figure():
    e1 = RES("exp1_activation.json")
    e1b = RES("exp1b_multiplier.json")["powerfix"]["decode_accuracy"]
    amps = [float(a) for a in e1["amps"]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for m, c in [("linear", "gray"), ("entropic", "crimson"), ("intensity", "steelblue")]:
        axes[0].semilogy(amps, [e1["curves"][m]["backscatter"][str(a)] for a in amps],
                         "o-", color=c, label=m)
        axes[1].plot(amps, [e1b[m][str(a)] for a in amps], "o-", color=c, label=m)
    axes[0].set(xlabel="packet amplitude A", ylabel="backscatter fraction B",
                title="routing nonlinearity: kiraali backscatter B(A)")
    axes[1].axhline(0.5, color="k", lw=0.6, ls=":")
    axes[1].set(xlabel="drive amplitude A", ylabel="triple-product decode accuracy",
                title="multiplier nonlinearity: parity from the k_ref bin alone",
                ylim=(0.4, 1.05))
    for ax in axes:
        ax.legend()
    fig.tight_layout()
    return fig


def turnon_figure():
    e3 = RES("exp3_knee_turnon.json")
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for m, c in [("entropic", "crimson"), ("linear", "gray")]:
        xs = sorted(float(a) for a in e3["means"][m])
        ax.plot(xs, [e3["means"][m][str(a)] for a in xs], "o-", color=c, label=m)
    ax.axhline(0.5, color="k", lw=0.6, ls=":")
    ax.set(xlabel="drive amplitude A", ylabel="parity-3 test accuracy",
           title="the knee as activation: capability turn-on", ylim=(0.4, 1.05))
    ax.legend()
    fig.tight_layout()
    return fig


def ledger_markdown():
    e2 = RES("exp2_parity_ladder.json")
    e3 = RES("exp3_knee_turnon.json")
    e1b = RES("exp1b_multiplier.json")
    m = e2["means"]
    rows = "\n".join(
        f"| {a} | {m['xor'].get(a, float('nan')):.3f} | {m['parity3'].get(a, float('nan')):.3f} |"
        for a in ["raw-linear", "mlp", "linear", "entropic", "intensity", "entropic-noref"]
        if a in m["xor"] or a in m["parity3"])
    v2 = ", ".join(f"{k}:{'V' if v else 'X'}" for k, v in e2["verdict"].items())
    v3 = ", ".join(f"{k}:{'V' if v else 'X'}" for k, v in e3["verdict"].items())
    v1b = ", ".join(f"{k}:{'V' if v else 'X'}" for k, v in e1b["powerfix"]["verdict"].items())
    return f"""## The ledger (means over seeds; full JSONs in `results/`)

| arm | XOR | parity-3 |
|---|---|---|
{rows}

**EXP2 verdicts** (registered before seeded runs): {v2} -- all seven predictions
verified, no kills fired.

**EXP3 verdicts**: {v3}. S3 FIRED and was autopsied: the linear medium's
apparent 0.63 skill at n=300 is a small-sample artifact (parity-3 has zero
Fourier-Walsh mass at degree <= 2, so the quadratic features carry zero
correlation; at n=500 accuracy is 0.50).

**EXP1b (power-fix run) verdicts**: {v1b}. All three fired as written and all
three decode into calibration lessons, not physics reversals -- see README.
The confirmed physics: coherent triple-product conversion onto the reference
channel turns on and saturates at accuracy 1.000 by A=2.0 (entropic arm),
while the linear medium's channel tracks the majority-class prior exactly.

**The theorem** (from a failed pilot, promoted to control): dynamics and all
|field|^2 readouts are invariant under a global phase flip; for odd L this
flip inverts parity; therefore odd-L parity with pure phase encoding is
unlearnable by ANY phase-invariant physical detector. Measured: 0.509.
Homodyne reference: measured 1.000.
"""


with gr.Blocks(title="Kaiku -- wave-physical parity computer") as demo:
    gr.Markdown(
        "# Kaiku\n"
        "*(Finnish: echo -- an Echo State Network made of actual echoes)*\n\n"
        "Tokens are carrier waves under one packet. Bits live in carrier phases. "
        "A fixed nonlinear wave medium -- **kiraali's gradient knee** -- does the only "
        "computation; the sole trained object is a frozen linear readout. "
        "XOR is computed by interference (a linear medium suffices); parity-3 "
        "requires the medium to physically multiply three waves (four-wave mixing), "
        "which the linear medium provably cannot do. Switch media and watch.")
    with gr.Tab("Compute parity"):
        with gr.Row():
            b1 = gr.Checkbox(label="bit 1", value=True)
            b2 = gr.Checkbox(label="bit 2", value=True)
            b3 = gr.Checkbox(label="bit 3", value=True)
        medium = gr.Radio(list(MEDIUM_INFO), value="entropic",
                          label="medium", info="; ".join(f"{k}: {v}" for k, v in MEDIUM_INFO.items()))
        amplitude = gr.Slider(0.2, 3.0, value=1.5, step=0.05,
                              label="drive amplitude A (readout frozen at 1.5)")
        seed = gr.Number(value=0, precision=0, label="jitter seed")
        btn = gr.Button("Fire the packet")
        plot = gr.Plot()
        verdict = gr.Markdown()
        btn.click(run_parity, [b1, b2, b3, medium, amplitude, seed], [plot, verdict])
    with gr.Tab("Activation curves"):
        gr.Markdown("Left: the routing nonlinearity (kiraali backscatter). "
                    "Right: the multiplier nonlinearity (phase-sensitive decode of the "
                    "triple product from the reference channel alone, reference off).")
        gr.Plot(value=curves_figure())
        gr.Plot(value=turnon_figure())
    with gr.Tab("Ledger"):
        gr.Markdown(ledger_markdown())

if __name__ == "__main__":
    demo.launch()
