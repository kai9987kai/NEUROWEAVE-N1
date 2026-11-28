# Limitations, Threats to Validity & Hardware Verification Roadmap

## 1. Simulation & Tooling Limitations

- **No `ngspice` or `kicad-cli` Installed:** Circuit transient verification used `python_rk4_circuit_fallback` (lumped RC + behavioural op-amp slew/rail/noise/tolerance equations). Parasitic PCB capacitance, op-amp input bias currents, common-mode phase reversal, and comparator propagation delay jitter are not modelled at transistor level.
- **No Physical Hardware Built:** All schematics, `.cir` netlists, KiCad `.net` files, and BOMs are **virtual designs**. No components were ordered, no PCB was fabricated, and no bench oscilloscope measurements exist.
- **No Component Pricing:** BOMs intentionally omit pricing rather than inventing vendor quotes.

## 2. Mechanisms That Remain Impractical in Pure Analogue

- **Infinite-Precision Memristors & Unbounded Analogue Memory:** Explicitly rejected by `compiler.py`. Pure analogue capacitive storage suffers droop (`sah_droop_v_per_s`), making long-term weight retention impractical without hybrid digital/DAC state (`hybrid_8bit_dac`).
- **4-Bit Resistive Ladder + Q8.8 State:** Measured firing collapse (`0.0 Hz` in closed-loop rover) shows that aggressive quantisation breaks N1 threshold dynamics without re-tuning.
- **Dedicated Analogue Interconnect Beyond 16 Neurons:** At `N = 64` (1,210 wires) and `N = 512` (78,490 wires), point-to-point analogue wiring is physically impractical; hybrid AER/TDM digital routing is required.
- **Speculative Biological Organelles:** Quantum or exact ion-channel organelles from `SONAPSE-MORPHOGENESIS` are rejected at compile time.

## 3. Threats to Validity

- **Closed-Loop Task Horizon:** 500 steps (`50 ms` simulated neural time per episode with fixed reactive steering bias) yields small effect sizes (`|d| <= 0.12`) across neuron variants; longer multi-episode learning tasks are needed to separate plasticity regimes.
- **Temperature Proxy:** Thermal drift is modelled as a linear `120 ppm/C` RC shift rather than full semiconductor SPICE temperature models.

## 4. Roadmap for Independent Physical Verification (When Resources Permit)

1. Run the generated `results/netlists/N1_standard.cir` in `ngspice` with vendor SPICE macros (e.g., TLV9064, TLV3201) to check phase margin and transient stability.
2. Capture KiCad schematic + 4-layer PCB layout with isolated analogue/digital ground planes and test points `TP1..TP10`.
3. Assemble a single N1 board and test on a current-limited (`<= 50 mA`) 3.3 V bench supply using the verification checklist in `verification.py`.
