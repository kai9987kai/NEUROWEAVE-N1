# Research Protocol — NEUROWEAVE-N1

## Central Research Question

Can the custom 4-dendrite, 6-soma-channel NEUROWEAVE/Sonapse neuron architecture be expressed as physically plausible, low-voltage (3.3 V) analogue/hybrid circuit designs without losing its compartmental and closed-loop computational functions?

## Preregistered Hypotheses

- **H1 (Waveform Fidelity):** A non-ideal RC/op-amp behavioural circuit (`VirtualN1Circuit` with +/-1% R, +/-5% C, 0.15 mV RMS thermal noise, 6.5 V/us slew limit, and 8-bit quantised combiner weights) reproduces the abstract `NeuroweaveN1Neuron` membrane trajectory within `RMSE < 0.15 V`, `r > 0.80`, and `|spike_diff| <= 1` on deterministic test waveforms.
- **H2 (Channel Independence):** Zeroing one soma channel weight (`S1_fast`) preserves observable dynamics in `S2..S6` (`max |delta V| < 0.05 V`).
- **H3 (Hybrid Weight Storage):** 8-bit DAC/switched-resistor weight storage (`hybrid_8bit_dac`) achieves closed-loop rover performance indistinguishable from `software_float64`, whereas coarse `4-bit` resistive ladder + `Q8.8` state quantisation degrades firing stability.
- **H4 (Baseline Comparison):** Under matched 16-neuron recurrent micro-connectomes and paired seeds (`n=8`), `N1` maintains lower collision rates or comparable foraging reward to `Simple_MC` and `LIF_Reference` while exposing richer compartmental state.

## Compute & Resource Budgets

- **Hardware Environment:** Windows, Python 3.12.10, 8 logical CPUs, 16 GB RAM, CPU-only execution.
- **Stage Budgets:**
  - `smoke`: `n=2` seeds, `100` closed-loop steps (< 15 s).
  - `pilot`: `n=5` seeds, `300` closed-loop steps (< 45 s).
  - `primary`: `n=8` seeds (`201..208`), `500` closed-loop steps (< 180 s).
- **Statistical Plan:** Paired seeds across all 6 experimental conditions; report mean, 95% CI (`1.96 * std / sqrt(n)`), and Cohen's `d` relative to `n1_full__hybrid_8bit_dac__float64`.
