# Measured Results — NEUROWEAVE-N1 (`primary`, `n=8` seeds)

All values below are directly measured from `results/primary_results.json` (`elapsed_s = 117.176 s`, backend `python_rk4_circuit_fallback`). Resource/BOM values are explicitly labelled as **ESTIMATED** from declared model assumptions.

## 1. Circuit Waveform Fidelity & Engineering Verification

| Check | Measured Outcome | Pass |
|---|---|---|
| Ideal Circuit vs Abstract N1 | `RMSE = 0.0 V`, `r = 1.0`, Spikes `2 vs 2` | `True` |
| Non-Ideal Circuit (+/-1% R, +/-5% C, 0.15 mV noise, 8-bit weights) | `RMSE = 0.084191 V`, `r = 0.861713`, Spikes `2 vs 2` | `True` |
| Soma Channel Independence (`S1` zeroed -> `S2..S6` max delta) | `max |delta V| = 0.0 V` | `True` |
| Monte Carlo Tolerance Sweep (`n=20` trials) | Spike count `1.0 +/- 0.0`, `RMSE mean = 0.03983 V` (`max = 0.06893 V`), no NaN | `True` |
| Temperature Proxy Sweep (`-10 C`, `25 C`, `65 C`) | `v_mem_max`: `1.0135 V`, `1.0124 V`, `1.0110 V` (stable) | `True` |
| Saturation & Reset Recovery (120 ms) | `peak = 1.0587 V` (in `[0, 3.3] V`), `recovered = 0.8438 V` | `True` |
| 16-Neuron Recurrent Stress Test (300 steps) | `nan_detected = False`, `stable = True` | `True` |

## 2. Virtual Resource Estimates (Assumptions-Based, Not Bench-Measured)

| Variant | Op-Amp Ch | Comparators | Resistors | Capacitors | Analog Switches | Total Parts | Est. Power (mW) |
|---|---|---|---|---|---|---|---|
| `N1_standard` | 16 | 2 | 42 | 16 | 6 | 82 | 29.88 |
| `N1_with_DSAG` | 20 | 2 | 50 | 19 | 6 | 97 | 37.00 |
| `Simple_MC` | 4 | 1 | 12 | 4 | 2 | 23 | 8.07 |
| `LIF_Reference` | 2 | 1 | 6 | 2 | 1 | 12 | 4.51 |

## 3. Closed-Loop 16-Neuron Rover Benchmark (`n=8` paired seeds, 500 steps)

| Condition | Reward (Mean +/- 95% CI) | Targets | Collisions | Firing Rate (Hz) | Cohen's `d` vs N1 Hybrid |
|---|---|---|---|---|---|
| `n1_full__software_float64__float64` | `-9.1411 +/- 1.6614` | `0.875` | `12.375` | `9.375` | `0.0000` |
| `n1_full__hybrid_8bit_dac__float64` | `-9.1411 +/- 1.6614` | `0.875` | `12.375` | `9.375` | `0.0000` |
| `n1_full__circuit_4bit_ladder__q8_8` | `-8.9990 +/- 1.6067` | `0.875` | `12.375` | `0.000` | `0.0602` |
| `virtual_circuit__hybrid_8bit_dac__float64` | `-9.0229 +/- 1.4283` | `0.875` | `12.375` | `9.375` | `0.0529` |
| `simple_mc__hybrid_8bit_dac__float64` | `-9.0159 +/- 1.5925` | `0.875` | `12.500` | `2.0312` | `0.0533` |
| `lif_ref__hybrid_8bit_dac__float64` | `-9.4377 +/- 1.7721` | `0.875` | `13.375` | `21.4062` | `-0.1197` |

**Key Negative / Nuanced Finding:** `n1_full__circuit_4bit_ladder__q8_8` collapsed to `0.0 Hz` firing because coarse 4-bit weight quantisation combined with `Q8.8` state truncation prevented threshold crossing. By contrast, `hybrid_8bit_dac` matched `software_float64` identically (`9.375 Hz`, `-9.1411` reward). Across 500 steps of untrained local plasticity, N1 showed slightly fewer collisions (`12.375`) than `LIF_Reference` (`13.375`, `d = -0.1197`), though reward differences are small relative to the 95% CI.

## 4. Interconnect Scaling Estimates

| Neurons | Est. Synapses | Dedicated Analogue Wires | Hybrid AER Bus Wires | TDM Required (kHz) | Single-Board Feasible |
|---|---|---|---|---|---|
| 1 | 0 | 0 | 16 | 0.0 | Yes |
| 4 | 2 | 4 | 16 | 0.4 | Yes |
| 16 | 36 | 72 | 16 | 7.2 | Yes |
| 64 | 605 | 1,210 | 16 | 121.0 | No |
| 128 | 2,438 | 4,876 | 16 | 487.6 | No |
| 512 | 39,245 | 78,490 | 20 | 7,849.0 | No |
