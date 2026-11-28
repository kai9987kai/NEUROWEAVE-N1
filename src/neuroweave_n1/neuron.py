"""Abstract executable reference neuron models for NEUROWEAVE-N1.

Defines physical units (Volts, Seconds, Farads, Ohms), operating ranges
(single-supply 0.0-3.3 V analogue rail abstraction), acceptance thresholds,
the 4-dendrite / 6-soma-channel NEUROWEAVE-N1 neuron, simpler multi-compartment
and conventional LIF baselines, and a bounded Morphogenesis graft interface.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple
import numpy as np

DENDRITE_NAMES: Tuple[str, ...] = (
    "D1_proximal",
    "D2_distal",
    "D3_apical",
    "D4_basal",
)

SOMA_CHANNEL_NAMES: Tuple[str, ...] = (
    "S1_fast",
    "S2_slow",
    "S3_context",
    "S4_integrator",
    "S5_burst",
    "S6_gating",
)

SUPPORTED_GRAFT_TYPES = frozenset({
    "delayed_axonal_feedback",
    "adaptive_gain_modulator",
    "eligibility_trace_bridge",
    "dsag_secondary_soma",
})

UNSUPPORTED_SPECULATIVE_MECHANISMS = frozenset({
    "quantum_entanglement_synapse",
    "infinite_precision_memristor",
    "mitochondrial_atp_oracle",
    "biological_ion_channel_exact",
    "unbounded_analog_memory",
})


@dataclass(frozen=True)
class OperatingSpec:
    """Electrical and numerical operating bounds for virtual N1 hardware."""

    v_dd: float = 3.3            # Supply rail (V)
    v_gnd: float = 0.0           # Ground rail (V)
    v_rest: float = 0.8          # Resting membrane potential (V)
    v_exc_rev: float = 2.8       # Excitatory reversal potential (V)
    v_inh_rev: float = 0.2       # Inhibitory reversal potential (V)
    v_thresh_base: float = 1.15  # Baseline spike threshold (V)
    v_spike_peak: float = 3.0    # Spike pulse amplitude (V)
    v_reset: float = 0.6         # Post-spike reset potential (V)
    dt_s: float = 1e-4           # Simulation timestep: 0.1 ms
    refractory_s: float = 2e-3   # Refractory period: 2.0 ms
    spike_width_s: float = 1e-3  # Monostable spike pulse width: 1.0 ms
    precision: Literal["float64", "float32", "q8_8"] = "float64"


@dataclass
class GraftInterface:
    """Interoperable subset of Morphogenesis graft specs; rejects unfeasible organelles."""

    graft_id: str
    graft_type: str
    gain: float = 0.25
    delay_steps: int = 5
    enabled: bool = True

    def __post_init__(self) -> None:
        if self.graft_type in UNSUPPORTED_SPECULATIVE_MECHANISMS:
            raise ValueError(
                f"Unsupported speculative mechanism '{self.graft_type}' rejected: "
                "not physically realizable in low-voltage analogue/hybrid CMOS/op-amp hardware."
            )
        if self.graft_type not in SUPPORTED_GRAFT_TYPES:
            raise ValueError(
                f"Unknown or unsupported graft_type '{self.graft_type}'. "
                f"Supported types: {sorted(SUPPORTED_GRAFT_TYPES)}"
            )
        self.gain = float(np.clip(self.gain, -1.0, 1.0))
        self.delay_steps = int(max(1, min(100, self.delay_steps)))


@dataclass
class NeuronSpec:
    """Configuration specification for a NEUROWEAVE-N1 or baseline neuron."""

    name: str = "N1_standard"
    variant: Literal["n1_full", "simple_mc", "lif_ref"] = "n1_full"
    operating: OperatingSpec = field(default_factory=OperatingSpec)
    # Dendritic time constants (s): D1 fast, D2 distal slow, D3 apical, D4 basal
    dendrite_taus_s: Tuple[float, float, float, float] = (0.005, 0.020, 0.035, 0.012)
    # Soma channel time constants (s): S1..S6
    soma_taus_s: Tuple[float, float, float, float, float, float] = (
        0.003,  # S1_fast
        0.030,  # S2_slow
        0.025,  # S3_context
        0.050,  # S4_integrator
        0.015,  # S5_burst
        0.010,  # S6_gating
    )
    # Soma combiner weights (bounded [-2.0, 2.0])
    soma_weights: Tuple[float, float, float, float, float, float] = (
        0.50, 0.40, 0.25, 0.35, 0.25, 0.30
    )
    tau_mem_s: float = 0.015
    tau_ca_s: float = 0.150
    tau_thresh_s: float = 0.080
    thresh_adapt_step: float = 0.18
    axon_delay_a_steps: int = 3
    axon_delay_b_steps: int = 7
    dsag_enabled: bool = False
    grafts: List[GraftInterface] = field(default_factory=list)
    requested_mechanisms: List[str] = field(default_factory=list)

    def validate(self) -> None:
        for mech in self.requested_mechanisms:
            if mech in UNSUPPORTED_SPECULATIVE_MECHANISMS:
                raise ValueError(
                    f"Mechanism '{mech}' is explicitly rejected by NEUROWEAVE-N1: "
                    "no physically plausible low-voltage circuit realization."
                )
        if len(self.dendrite_taus_s) != 4:
            raise ValueError("N1 requires exactly 4 dendritic time constants.")
        if len(self.soma_taus_s) != 6 or len(self.soma_weights) != 6:
            raise ValueError("N1 requires exactly 6 soma channel time constants and weights.")


def quantize_value(val: float, precision: str, v_dd: float = 3.3) -> float:
    """Apply optional Q8.8 or float32 quantisation to model hardware DAC/ADC limits."""
    if precision == "float64":
        return float(val)
    if precision == "float32":
        return float(np.float32(val))
    if precision == "q8_8":
        scale = 256.0
        q = np.round(np.clip(val, 0.0, v_dd) * scale) / scale
        return float(q)
    raise ValueError(f"Unknown precision mode: {precision}")


class NeuroweaveN1Neuron:
    """Executable abstract reference model of the 4-dendrite, 6-soma-channel N1 neuron."""

    def __init__(self, spec: Optional[NeuronSpec] = None) -> None:
        self.spec = spec or NeuronSpec()
        self.spec.validate()
        self.op = self.spec.operating
        self.reset()

    def reset(self) -> None:
        v_r = self.op.v_rest
        self.v_dend = np.full(4, v_r, dtype=np.float64)
        self.v_soma_ch = np.full(6, v_r, dtype=np.float64)
        self.v_mem = float(v_r)
        self.v_thresh = float(self.op.v_thresh_base)
        self.ca_state = 0.0
        self.adapt_state = 0.0
        self.eligibility = 0.0
        self.spike = 0.0
        self.refractory_timer = 0.0
        self.spike_pulse_timer = 0.0
        self.axon_queue_a = [0.0] * max(1, self.spec.axon_delay_a_steps)
        self.axon_queue_b = [0.0] * max(1, self.spec.axon_delay_b_steps)
        self.axon_out_a = 0.0
        self.axon_out_b = 0.0
        self.v_soma_b = float(v_r)  # Optional DSAG secondary soma
        self.graft_queues: Dict[str, List[float]] = {
            g.graft_id: [0.0] * g.delay_steps for g in self.spec.grafts
        }
        self.neuromod = {"DA": 0.5, "5HT": 0.5, "OA": 0.5, "ACh": 0.5}
        self.step_count = 0

    def step(
        self,
        exc_inputs: Sequence[float] = (0.0, 0.0, 0.0, 0.0),
        inh_inputs: Sequence[float] = (0.0, 0.0, 0.0, 0.0),
        context_input: float = 0.0,
        sensory_input: float = 0.0,
        neuromod: Optional[Dict[str, float]] = None,
        recurrent_fb: float = 0.0,
    ) -> Dict[str, Any]:
        """Advance neuron state by one timestep dt_s."""
        dt = self.op.dt_s
        v_r = self.op.v_rest
        if neuromod is not None:
            for k in self.neuromod:
                if k in neuromod:
                    self.neuromod[k] = float(np.clip(neuromod[k], 0.0, 1.0))

        exc = np.clip(np.asarray(exc_inputs, dtype=np.float64), 0.0, 2.0)
        inh = np.clip(np.asarray(inh_inputs, dtype=np.float64), 0.0, 2.0)

        # 1. Four independent dendritic compartments (leaky conductance-based)
        # D4_basal also receives local sensory_input; D3_apical receives context_input * ACh
        d_exc = exc.copy()
        d_exc[2] += max(0.0, context_input) * (0.5 + self.neuromod["ACh"])
        d_exc[3] += max(0.0, sensory_input)
        d_inh = inh.copy()
        d_inh[2] += max(0.0, -context_input)
        d_inh[3] += max(0.0, -sensory_input)

        for i in range(4):
            tau_d = self.spec.dendrite_taus_s[i]
            i_syn = d_exc[i] * (self.op.v_exc_rev - self.v_dend[i]) + d_inh[i] * (
                self.op.v_inh_rev - self.v_dend[i]
            )
            i_leak = -(self.v_dend[i] - v_r)
            dv = (dt / tau_d) * (i_syn + i_leak)
            self.v_dend[i] = float(np.clip(self.v_dend[i] + dv, self.op.v_gnd, self.op.v_dd))

        # 2. Six soma channels (S1..S6)
        d_mean = float(np.mean(self.v_dend))
        # S1_fast: driven by D1_proximal + D4_basal
        s_drives = [
            0.6 * self.v_dend[0] + 0.4 * self.v_dend[3],
            # S2_slow: driven by D2_distal
            self.v_dend[1],
            # S3_context: driven by D3_apical + context_input
            0.7 * self.v_dend[2] + 0.3 * (v_r + context_input),
            # S4_integrator: accumulates across all 4 dendrites + recurrent_fb
            d_mean + 0.25 * recurrent_fb,
            # S5_burst: suprathreshold / calcium-coupled boost
            d_mean + 0.4 * self.ca_state,
            # S6_gating: modulated by OA/DA around resting bias
            v_r + (self.v_dend[2] - v_r) * (0.5 + self.neuromod["OA"]),
        ]
        for j in range(6):
            tau_s = self.spec.soma_taus_s[j]
            dv_s = (dt / tau_s) * (s_drives[j] - self.v_soma_ch[j])
            self.v_soma_ch[j] = float(
                np.clip(self.v_soma_ch[j] + dv_s, self.op.v_gnd, self.op.v_dd)
            )

        # 3. Measurable soma combining network (with S6 gating modulation)
        gate_factor = float(np.clip(0.8 + (self.v_soma_ch[5] - v_r), 0.2, 1.8))
        w = np.asarray(self.spec.soma_weights, dtype=np.float64)
        soma_drive = v_r + gate_factor * float(np.dot(w, self.v_soma_ch - v_r))

        # Apply Morphogenesis-compatible grafts
        graft_term = 0.0
        for g in self.spec.grafts:
            if not g.enabled:
                continue
            q = self.graft_queues[g.graft_id]
            delayed_sig = q.pop(0)
            if g.graft_type == "delayed_axonal_feedback":
                q.append(self.spike * self.op.v_spike_peak)
                graft_term += g.gain * (delayed_sig / self.op.v_spike_peak)
            elif g.graft_type == "adaptive_gain_modulator":
                q.append(self.ca_state)
                graft_term += g.gain * delayed_sig
            elif g.graft_type == "eligibility_trace_bridge":
                q.append(self.eligibility)
                graft_term += g.gain * delayed_sig
            elif g.graft_type == "dsag_secondary_soma":
                self.v_soma_b = float(
                    np.clip(
                        self.v_soma_b + (dt / 0.025) * (self.v_dend[2] - self.v_soma_b),
                        self.op.v_gnd,
                        self.op.v_dd,
                    )
                )
                q.append(self.v_soma_b - v_r)
                graft_term += g.gain * delayed_sig

        if self.spec.dsag_enabled and not any(
            g.graft_type == "dsag_secondary_soma" for g in self.spec.grafts
        ):
            self.v_soma_b = float(
                np.clip(
                    self.v_soma_b + (dt / 0.025) * (self.v_dend[2] - self.v_soma_b),
                    self.op.v_gnd,
                    self.op.v_dd,
                )
            )
            graft_term += 0.20 * (self.v_soma_b - v_r)

        # 4. Membrane / AIS integrator, adaptive threshold & refractory
        if self.refractory_timer > 0.0:
            self.refractory_timer = max(0.0, self.refractory_timer - dt)
            self.v_mem = float(self.op.v_reset)
        else:
            dv_m = (dt / self.spec.tau_mem_s) * (
                (soma_drive + graft_term - 0.35 * self.adapt_state) - self.v_mem
            )
            self.v_mem = float(np.clip(self.v_mem + dv_m, self.op.v_gnd, self.op.v_dd))

        # Threshold adaptation
        self.v_thresh += (dt / self.spec.tau_thresh_s) * (self.op.v_thresh_base - self.v_thresh)

        fired = False
        if self.refractory_timer <= 0.0 and self.v_mem >= self.v_thresh:
            fired = True
            self.spike = 1.0
            self.spike_pulse_timer = self.op.spike_width_s
            self.refractory_timer = self.op.refractory_s
            self.v_mem = float(self.op.v_reset)
            self.v_thresh = float(min(self.op.v_dd - 0.2, self.v_thresh + self.spec.thresh_adapt_step))
            self.ca_state = float(min(1.0, self.ca_state + 0.25))
            self.adapt_state = float(min(1.0, self.adapt_state + 0.20))
            self.eligibility = float(min(1.5, self.eligibility + 0.30))
        else:
            if self.spike_pulse_timer > 0.0:
                self.spike_pulse_timer = max(0.0, self.spike_pulse_timer - dt)
                self.spike = 1.0 if self.spike_pulse_timer > 0.0 else 0.0
            else:
                self.spike = 0.0

        # Slow calcium, adaptation, and eligibility decays
        self.ca_state *= float(np.exp(-dt / self.spec.tau_ca_s))
        self.adapt_state *= float(np.exp(-dt / 0.060))
        self.eligibility *= float(np.exp(-dt / 0.120))

        # 5. Axonal branches A and B with propagation delays
        self.axon_queue_a.append(1.0 if fired else 0.0)
        self.axon_out_a = self.axon_queue_a.pop(0)
        self.axon_queue_b.append(1.0 if fired else 0.0)
        self.axon_out_b = self.axon_queue_b.pop(0)

        # Apply configured numerical precision
        self.v_mem = quantize_value(self.v_mem, self.op.precision, self.op.v_dd)
        self.step_count += 1

        return {
            "v_mem": self.v_mem,
            "v_thresh": self.v_thresh,
            "v_dend": self.v_dend.copy(),
            "v_soma_ch": self.v_soma_ch.copy(),
            "spike": self.spike,
            "fired": fired,
            "ca_state": self.ca_state,
            "eligibility": self.eligibility,
            "axon_a": self.axon_out_a,
            "axon_b": self.axon_out_b,
            "v_axon_pulse": self.op.v_spike_peak if self.spike > 0.5 else self.op.v_gnd,
        }


class SimpleMultiCompartmentNeuron:
    """Ablation baseline: 2 dendrites, 1 soma channel, no neuromodulation/DSAG."""

    def __init__(self, spec: Optional[NeuronSpec] = None) -> None:
        self.spec = spec or NeuronSpec(name="simple_mc", variant="simple_mc")
        self.op = self.spec.operating
        self.reset()

    def reset(self) -> None:
        v_r = self.op.v_rest
        self.v_dend = np.full(2, v_r, dtype=np.float64)
        self.v_mem = float(v_r)
        self.refractory_timer = 0.0
        self.spike = 0.0
        self.eligibility = 0.0

    def step(
        self,
        exc_inputs: Sequence[float] = (0.0, 0.0, 0.0, 0.0),
        inh_inputs: Sequence[float] = (0.0, 0.0, 0.0, 0.0),
        context_input: float = 0.0,
        sensory_input: float = 0.0,
        neuromod: Optional[Dict[str, float]] = None,
        recurrent_fb: float = 0.0,
    ) -> Dict[str, Any]:
        dt = self.op.dt_s
        v_r = self.op.v_rest
        e0 = float(exc_inputs[0] + exc_inputs[1]) * 0.5
        e1 = float(exc_inputs[2] + exc_inputs[3] + max(0.0, sensory_input)) * 0.5
        i0 = float(inh_inputs[0] + inh_inputs[1]) * 0.5
        i1 = float(inh_inputs[2] + inh_inputs[3] + max(0.0, -sensory_input)) * 0.5

        for idx, (e, inh, tau) in enumerate(((e0, i0, 0.008), (e1, i1, 0.020))):
            dv = (dt / tau) * (
                e * (self.op.v_exc_rev - self.v_dend[idx])
                + inh * (self.op.v_inh_rev - self.v_dend[idx])
                - (self.v_dend[idx] - v_r)
            )
            self.v_dend[idx] = float(np.clip(self.v_dend[idx] + dv, self.op.v_gnd, self.op.v_dd))

        drive = float(np.mean(self.v_dend)) + 0.15 * recurrent_fb
        if self.refractory_timer > 0.0:
            self.refractory_timer = max(0.0, self.refractory_timer - dt)
            self.v_mem = float(self.op.v_reset)
            fired = False
        else:
            dv_m = (dt / self.spec.tau_mem_s) * (drive - self.v_mem)
            self.v_mem = float(np.clip(self.v_mem + dv_m, self.op.v_gnd, self.op.v_dd))
            fired = self.v_mem >= self.op.v_thresh_base
            if fired:
                self.v_mem = float(self.op.v_reset)
                self.refractory_timer = self.op.refractory_s
                self.eligibility = min(1.5, self.eligibility + 0.3)

        self.spike = 1.0 if fired else 0.0
        self.eligibility *= float(np.exp(-dt / 0.120))
        return {
            "v_mem": self.v_mem,
            "v_thresh": self.op.v_thresh_base,
            "spike": self.spike,
            "fired": fired,
            "eligibility": self.eligibility,
            "axon_a": self.spike,
            "axon_b": self.spike,
            "v_axon_pulse": self.op.v_spike_peak if fired else self.op.v_gnd,
        }


class LIFReferenceNeuron:
    """Conventional single-compartment Leaky Integrate-and-Fire baseline."""

    def __init__(self, spec: Optional[NeuronSpec] = None) -> None:
        self.spec = spec or NeuronSpec(name="lif_ref", variant="lif_ref")
        self.op = self.spec.operating
        self.reset()

    def reset(self) -> None:
        self.v_mem = float(self.op.v_rest)
        self.refractory_timer = 0.0
        self.spike = 0.0
        self.eligibility = 0.0

    def step(
        self,
        exc_inputs: Sequence[float] = (0.0, 0.0, 0.0, 0.0),
        inh_inputs: Sequence[float] = (0.0, 0.0, 0.0, 0.0),
        context_input: float = 0.0,
        sensory_input: float = 0.0,
        neuromod: Optional[Dict[str, float]] = None,
        recurrent_fb: float = 0.0,
    ) -> Dict[str, Any]:
        dt = self.op.dt_s
        v_r = self.op.v_rest
        total_exc = float(np.sum(exc_inputs)) * 0.25 + max(0.0, sensory_input) * 0.25 + max(0.0, context_input) * 0.15
        total_inh = float(np.sum(inh_inputs)) * 0.25 + max(0.0, -sensory_input) * 0.25

        if self.refractory_timer > 0.0:
            self.refractory_timer = max(0.0, self.refractory_timer - dt)
            self.v_mem = float(self.op.v_reset)
            fired = False
        else:
            i_syn = (
                total_exc * (self.op.v_exc_rev - self.v_mem)
                + total_inh * (self.op.v_inh_rev - self.v_mem)
                + 0.15 * recurrent_fb
            )
            dv = (dt / self.spec.tau_mem_s) * (i_syn - (self.v_mem - v_r))
            self.v_mem = float(np.clip(self.v_mem + dv, self.op.v_gnd, self.op.v_dd))
            fired = self.v_mem >= self.op.v_thresh_base
            if fired:
                self.v_mem = float(self.op.v_reset)
                self.refractory_timer = self.op.refractory_s
                self.eligibility = min(1.5, self.eligibility + 0.3)

        self.spike = 1.0 if fired else 0.0
        self.eligibility *= float(np.exp(-dt / 0.120))
        return {
            "v_mem": self.v_mem,
            "v_thresh": self.op.v_thresh_base,
            "spike": self.spike,
            "fired": fired,
            "eligibility": self.eligibility,
            "axon_a": self.spike,
            "axon_b": self.spike,
            "v_axon_pulse": self.op.v_spike_peak if fired else self.op.v_gnd,
        }


def generate_test_waveforms(n_steps: int = 1000, dt_s: float = 1e-4) -> Dict[str, np.ndarray]:
    """Generate deterministic step, impulse, ramp, and E/I pulse-train test waveforms."""
    t = np.arange(n_steps, dtype=np.float64) * dt_s
    step_wave = np.where((t >= 0.01) & (t < 0.06), 0.9, 0.0)
    impulse_wave = np.where((t >= 0.01) & (t < 0.012), 1.8, 0.0)
    ramp_wave = np.clip((t - 0.01) / 0.06, 0.0, 1.0) * 1.2
    ei_exc = np.where(((np.arange(n_steps) % 80) < 20) & (t >= 0.005), 1.0, 0.0)
    ei_inh = np.where(((np.arange(n_steps) % 80) >= 40) & ((np.arange(n_steps) % 80) < 55), 0.8, 0.0)
    return {
        "t_s": t,
        "step": step_wave,
        "impulse": impulse_wave,
        "ramp": ramp_wave,
        "ei_exc": ei_exc,
        "ei_inh": ei_inh,
    }
