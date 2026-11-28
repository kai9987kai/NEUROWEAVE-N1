# Provenance & Upstream Compatibility Audit

**Project:** NEUROWEAVE-N1 (`v0.1.0`, MIT)  
**Audit Date:** 2026-11-28  

## Upstream Repositories Inspected (Read-Only)

All upstream repositories were cloned read-only into an external reference directory and were **not** modified.

| Repository | URL | Commit Hash (HEAD) | Licence | Verified Features & Discrepancies |
|---|---|---|---|---|
| `NEUROWEAVE-ANALOG` | https://github.com/kai9987kai/NEUROWEAVE-ANALOG | `2882133116cddbd6e03025d15833988a78e1d616` | MIT | Verified 4 dendritic compartments (`D1..D4`), 6 soma channels (`S1..S6`), DSAG pathway, and N1->16->64->128->512 target roadmap. All electrical parameters (`rails`, `tau`, `bias`) were marked `TBD` upstream; `NEUROWEAVE-N1` assigns concrete 3.3 V single-supply virtual parameters. |
| `NEUROWEAVE-LAB` | https://github.com/kai9987kai/NEUROWEAVE-LAB | `65291a02245bd5c1b411232645d20c12cdd6738b` | MIT | Verified browser-based 4-dendrite / 6-soma-channel synthetic neuron, 31 switchable mechanisms, and 16 sensory channels. No physical circuit netlists exist upstream. |
| `Sonapse-LAB` | https://github.com/kai9987kai/Sonapse-LAB | `363681de1942d3fd86bfe1d6bc4d35144b8a3a83` | Repo `LICENSE` | Verified CPU-first multi-compartment/multi-soma research workbench (`synapse/`). |
| `SONAPSE-MORPHOGENESIS` | https://github.com/kai9987kai/SONAPSE-MORPHOGENESIS | `3c1975baac0b2dc44a40d5be3e561885cb518bf2` | Repo `LICENSE` | Verified `morphogenesis-schema-v1` and 24 synthetic graft neuron concepts (`README_MORPHOGENESIS.md`). `NEUROWEAVE-N1` exposes a bounded `GraftInterface` for physically plausible grafts (`delayed_axonal_feedback`, `adaptive_gain_modulator`, `eligibility_trace_bridge`, `dsag_secondary_soma`) and explicitly rejects speculative organelles. |
| `SONAPSE-SPECTRA` | https://github.com/kai9987kai/SONAPSE-SPECTRA | `e8ff99a7609a09672b93a8bbe21266356b53cb35` | Apache-2.0 (`README.md`) | Verified `SignalPacket` protocol, `PacketScheduler` delays, and `NeuromodulatoryPulseGate` Lyapunov norm clamp. Adapted into `neuroweave_n1.connectome`. |

## Preservation Statement

- No original repository or trained model was modified.
- All proposed hardware designs in `NEUROWEAVE-N1` are **virtual designs** until independently fabricated and bench-measured.
