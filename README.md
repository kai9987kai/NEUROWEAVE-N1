# NEUROWEAVE-N1: Virtual Engineering Laboratory for Analogue & Hybrid Neural Hardware

**Version:** `0.1.0` | **Licence:** MIT | **Status:** Software-Only Virtual Engineering Laboratory (No Physical Hardware Built)

`NEUROWEAVE-N1` translates the custom **4-dendrite, 6-soma-channel** NEUROWEAVE/Sonapse neuron architecture into parameterised 3.3 V virtual analogue/hybrid circuits, SPICE/KiCad netlists, a virtual design compiler, a 16-neuron micro-connectome, and an interactive closed-loop rover benchmark.

## Architecture

```mermaid
flowchart LR
  S["Synthetic Sensors (10 ch)"] --> D["4 Dendrites (D1-D4)"]
  D --> SC["6 Soma Channels (S1-S6)"]
  SC --> C["Weighted Combiner + S6 Gate"]
  C --> M["Membrane / AIS + Adaptive Threshold"]
  M --> A["Axon A/B + SignalPacket Delay"]
  A --> P["Local STDP + Eligibility (8-bit DAC)"]
  P --> R["Simulated Rover Actuators"]
```

## Quick Start

```bash
cd C:\Users\kai99\Downloads\NEUROWEAVE-N1
python -m pip install -e . --no-deps
python -m pytest -v
neuroweave-n1 smoke
neuroweave-n1 pilot
neuroweave-n1 primary
neuroweave-n1 dashboard
```

## Outputs & Reports

- **Interactive Observatory:** `dashboard/index.html`
- **Measured Plots:** `results/plots/` (`waveform_fidelity.png`, `monte_carlo_sweep.png`, `closed_loop_comparison.png`, `routing_scaling.png`)
- **Generated Netlists & BOMs:** `results/netlists/*.cir`, `results/kicad/*.net`, `results/kicad/*_bom.csv`
- **Research Documentation:** `research/PROTOCOL.md`, `research/PROVENANCE.md`, `research/LEDGER.md`, `research/RESULTS.md`, `research/LIMITATIONS.md`, `research/PAPER.md`

## Completion Checklist

- [x] Upstream repo audit (`NEUROWEAVE-ANALOG`, `NEUROWEAVE-LAB`, `Sonapse-LAB`, `SONAPSE-MORPHOGENESIS`, `SONAPSE-SPECTRA`)
- [x] Executable 4-dendrite / 6-soma-channel reference + `Simple_MC` + `LIF_Reference` + bounded `GraftInterface`
- [x] Virtual circuit simulator + parameterised `.cir` netlists (`python_rk4_circuit_fallback` used; `ngspice` not installed)
- [x] Virtual design compiler with explicit rejection of speculative mechanisms
- [x] `pytest` suite (`6/6` passed)
- [x] `smoke`, `pilot`, `primary` (`n=8` seeds), and `dashboard` executed with real measured outputs
- [ ] Physical PCB fabrication & bench oscilloscope testing (deferred; requires hardware resources)
