# NEUROWEAVE-N1: Virtual Circuit Realisation and Verification of a Four-Dendrite, Six-Soma-Channel Neuromorphic Neuron

## Abstract

We present **NEUROWEAVE-N1**, a software-only virtual engineering laboratory investigating whether the custom 4-dendrite, 6-soma-channel NEUROWEAVE/Sonapse neuron architecture can be mapped onto physically plausible, low-voltage (3.3 V) analogue and hybrid electronic circuits without losing its compartmental dynamics or closed-loop control capability. Using an executable abstract reference model, a behavioural non-ideal circuit simulator (`python_rk4_circuit_fallback` due to absent `ngspice`), a virtual design compiler that explicitly rejects unfeasible speculative mechanisms, and a 16-neuron simulated rover benchmark (`n=8` paired seeds), we demonstrate that: (1) a non-ideal RC/op-amp N1 circuit matches the abstract reference with `RMSE = 0.0842 V`, `r = 0.8617`, and exact spike-count parity (`2 vs 2`), (2) 8-bit hybrid DAC weight storage (`hybrid_8bit_dac`) preserves `software_float64` closed-loop behaviour (`9.375 Hz`, `-9.1411` reward), whereas coarse `4-bit` resistive ladder + `Q8.8` quantisation collapses spiking to `0.0 Hz`, and (3) dedicated analogue wiring scales poorly beyond `N = 16` neurons (`1,210` wires at `N = 64`), necessitating hybrid AER/TDM routing.

## 1. Related Work

- **NEUROWEAVE-LAB & NEUROWEAVE-ANALOG** (`kai9987kai`, MIT): Introduced the 4-dendrite, 6-soma-channel synthetic neuron and proposed a pure-analogue mobile rover programme, with all electrical parameters marked `TBD`.
- **SONAPSE-MORPHOGENESIS & SONAPSE-SPECTRA** (`kai9987kai`): Defined `morphogenesis-schema-v1` graft interfaces and `SignalPacket` delayed multi-channel routing with Lyapunov-clamped neuromodulation.
- **Neuromorphic VLSI & Mixed-Signal Circuits:** Mead (1990, *Proc. IEEE*, doi:10.1109/5.58356) established subthreshold analogue neuromorphic primitives; Indiveri et al. (2011, *Front. Neurosci.*, doi:10.3389/fnins.2011.00073) surveyed silicon neuron circuits and Address-Event Representation (AER) routing.

## 2. Hypotheses & Methods

Hypotheses H1–H4 are preregistered in `research/PROTOCOL.md`. We compare `NeuroweaveN1Neuron` (4 dendrites, 6 soma channels, 82 estimated parts, 29.88 mW estimated) against `VirtualN1Circuit` (non-idealities: +/-1% R, +/-5% C, 0.15 mV RMS noise, 6.5 V/us slew), `Simple_MC` (23 parts, 8.07 mW), and `LIF_Reference` (12 parts, 4.51 mW). All experiments use deterministic seeds (`201..208` for `primary`).

## 3. Measured Results & Negative Findings

- **Waveform Fidelity (H1):** Ideal circuit achieves `RMSE = 0.0 V, r = 1.0`. Non-ideal circuit achieves `RMSE = 0.084191 V, r = 0.861713` with identical spike count (`2 vs 2`). Phase jitter of ~1–2 ms under +/-5% C tolerance explains the correlation drop from `1.0` to `0.862`.
- **Channel Independence (H2):** Zeroing `S1_fast` weight yields `0.0 V` perturbation in `S2..S6`.
- **Monte Carlo & Stress Tests:** Across 20 Monte Carlo trials, spike count is `1.0 +/- 0.0` (`RMSE max = 0.06893 V`). 16-neuron recurrent stress test (`300` steps) completes with zero NaNs.
- **Closed-Loop Rover (H3, H4):** `hybrid_8bit_dac` matches `software_float64` (`-9.1411 +/- 1.6614` reward, `0.875` targets, `12.375` collisions, `9.375 Hz`). **Negative result:** `circuit_4bit_ladder + Q8.8` collapses to `0.0 Hz` firing. `LIF_Reference` exhibits higher firing (`21.41 Hz`) and slightly more collisions (`13.375`, Cohen's `d = -0.1197`).

## 4. Limitations, Reproducibility & AI Assistance Disclosure

No physical hardware was built and `ngspice` was not available; all circuit waveforms come from the Python ODE fallback. All code, configs, SPICE/KiCad netlists, and scripts are reproducible via `neuroweave-n1 primary` and `neuroweave-n1 dashboard`. AI assistance (Antigravity) was used to inspect upstream repositories, author the simulation/verification codebase, execute tests, and compile reports under human-auditable constraints.
