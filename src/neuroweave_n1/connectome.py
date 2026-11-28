"""Virtual micro-connectome (1 -> 4 -> 16 neurons), Spectra-compatible packets, and scaling study.

Preserves synaptic sign (Dale's law), direction, conduction delay, and provenance.
Includes multi-channel neuromodulatory broadcast with Lyapunov-bounded norm clamp
and a scaling model comparing dedicated analogue wiring vs hybrid TDM/AER routing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional
import numpy as np

from neuroweave_n1.circuits import CircuitAssumptions, VirtualN1Circuit
from neuroweave_n1.learning import LocalPlasticityEngine, PlasticityConfig, StorageMode
from neuroweave_n1.neuron import (
    LIFReferenceNeuron,
    NeuroweaveN1Neuron,
    NeuronSpec,
    SimpleMultiCompartmentNeuron,
)


@dataclass
class SignalPacket:
    """Spectra-compatible multi-channel neural signal packet."""

    src_id: int
    dst_id: int
    channel: int          # Dendritic target 0..3
    amplitude: float
    sign: float           # +1.0 exc or -1.0 inh (Dale's law)
    delay_steps: int
    provenance: str = "micro_connectome_v1"


class MicroConnectome:
    """Recurrent sensory-to-motor micro-connectome supporting N1, simple_mc, lif_ref, or circuit."""

    def __init__(
        self,
        n_neurons: int = 16,
        variant: Literal["n1_full", "simple_mc", "lif_ref", "virtual_circuit"] = "n1_full",
        seed: int = 42,
        storage_mode: StorageMode = "hybrid_8bit_dac",
        precision: Literal["float64", "float32", "q8_8"] = "float64",
    ) -> None:
        self.n = n_neurons
        self.variant = variant
        self.rng = np.random.default_rng(seed)

        self.neurons: List[Any] = []
        for i in range(n_neurons):
            spec = NeuronSpec(name=f"{variant}_{i}", variant="n1_full" if variant == "virtual_circuit" else variant)  # type: ignore[arg-type]
            spec.operating = type(spec.operating)(precision=precision)
            if variant == "n1_full":
                self.neurons.append(NeuroweaveN1Neuron(spec))
            elif variant == "simple_mc":
                self.neurons.append(SimpleMultiCompartmentNeuron(spec))
            elif variant == "lif_ref":
                self.neurons.append(LIFReferenceNeuron(spec))
            elif variant == "virtual_circuit":
                self.neurons.append(VirtualN1Circuit(spec, CircuitAssumptions(), seed=seed + i))
            else:
                raise ValueError(f"Unknown variant: {variant}")

        # Dale's law: 75% excitatory, 25% inhibitory
        n_exc = max(1, int(round(0.75 * n_neurons)))
        neuron_signs = np.array([1.0 if i < n_exc else -1.0 for i in range(n_neurons)], dtype=np.float64)

        # Sparse directed adjacency mask (density ~0.30, no self-loops)
        mask = (self.rng.random((n_neurons, n_neurons)) < 0.30).astype(np.float64)
        np.fill_diagonal(mask, 0.0)
        # Ensure feedforward sensory -> motor path exists for small networks
        if n_neurons >= 4:
            for i in range(n_neurons - 1):
                mask[i + 1, i] = 1.0
        self.mask = mask

        # Source-column signs (Dale's law)
        signs_mat = np.broadcast_to(neuron_signs[None, :], (n_neurons, n_neurons)).copy()
        init_w = self.rng.uniform(0.25, 0.85, size=(n_neurons, n_neurons)) * mask
        self.signs_mat = signs_mat
        self.plasticity = LocalPlasticityEngine(
            n_neurons,
            signs_mat * init_w,
            signs_mat,
            PlasticityConfig(storage_mode=storage_mode),
        )
        self.delays = self.rng.integers(1, 4, size=(n_neurons, n_neurons))
        self.target_dendrites = self.rng.integers(0, 4, size=(n_neurons, n_neurons))
        self.in_flight: List[SignalPacket] = []
        self.neuromod_broadcast = {"DA": 0.5, "5HT": 0.5, "OA": 0.5, "ACh": 0.5}
        self.last_spikes = np.zeros(n_neurons, dtype=np.float64)

    def broadcast_neuromod(self, da: float, sht: float, oa: float, ach: float) -> None:
        """Lyapunov-bounded neuromodulatory broadcast clamp."""
        vec = np.array([da, sht, oa, ach], dtype=np.float64)
        norm = float(np.linalg.norm(vec))
        if norm > 1.8:
            vec = vec * (1.8 / norm)
        vec = np.clip(vec, 0.0, 1.0)
        self.neuromod_broadcast = {
            "DA": float(vec[0]),
            "5HT": float(vec[1]),
            "OA": float(vec[2]),
            "ACh": float(vec[3]),
        }

    def step(
        self,
        sensory_drive: np.ndarray,
        context_drive: float = 0.0,
        reward_signal: float = 0.0,
    ) -> Dict[str, Any]:
        """Advance all neurons and deliver delayed SignalPackets."""
        exc_in = np.zeros((self.n, 4), dtype=np.float64)
        inh_in = np.zeros((self.n, 4), dtype=np.float64)

        # Deliver packets whose delay has expired
        remaining: List[SignalPacket] = []
        for pkt in self.in_flight:
            pkt.delay_steps -= 1
            if pkt.delay_steps <= 0:
                if pkt.sign >= 0:
                    exc_in[pkt.dst_id, pkt.channel] += abs(pkt.amplitude)
                else:
                    inh_in[pkt.dst_id, pkt.channel] += abs(pkt.amplitude)
            else:
                remaining.append(pkt)
        self.in_flight = remaining

        # Inject external sensory drive into first min(len(sensory_drive), n) neurons
        for i in range(min(len(sensory_drive), self.n)):
            val = float(sensory_drive[i])
            if val >= 0:
                exc_in[i, 3] += val
            else:
                inh_in[i, 3] += abs(val)

        spikes = np.zeros(self.n, dtype=np.float64)
        v_mems = np.zeros(self.n, dtype=np.float64)
        for i, neuron in enumerate(self.neurons):
            out = neuron.step(
                exc_inputs=exc_in[i],
                inh_inputs=inh_in[i],
                context_input=context_drive,
                sensory_input=float(sensory_drive[i]) if i < len(sensory_drive) else 0.0,
                neuromod=self.neuromod_broadcast,
                recurrent_fb=float(np.mean(self.last_spikes)),
            )
            spikes[i] = 1.0 if out["fired"] else 0.0
            v_mems[i] = out["v_mem"]

        # Enqueue new packets for firing neurons
        w = self.plasticity.weights
        firing_indices = np.where(spikes > 0.5)[0]
        for src in firing_indices:
            dst_indices = np.where(self.mask[:, src] > 0.5)[0]
            for dst in dst_indices:
                self.in_flight.append(
                    SignalPacket(
                        src_id=int(src),
                        dst_id=int(dst),
                        channel=int(self.target_dendrites[dst, src]),
                        amplitude=float(abs(w[dst, src])),
                        sign=float(self.signs_mat[dst, src]),
                        delay_steps=int(self.delays[dst, src]),
                    )
                )

        self.plasticity.step(
            spikes=spikes,
            dt_s=1e-4,
            reward_signal=reward_signal,
            dopamine=self.neuromod_broadcast["DA"],
            mask=self.mask,
        )
        self.last_spikes = spikes
        return {
            "spikes": spikes,
            "v_mems": v_mems,
            "in_flight_packets": len(self.in_flight),
            "mean_abs_weight": float(np.mean(np.abs(w[self.mask > 0.5]))) if np.any(self.mask > 0.5) else 0.0,
        }


def estimate_routing_scaling(
    neuron_counts: tuple[int, ...] = (1, 4, 16, 64, 128, 512),
    density: float = 0.15,
) -> List[Dict[str, Any]]:
    """Compare dedicated analogue point-to-point wires vs hybrid AER/TDM digital routing."""
    rows: List[Dict[str, Any]] = []
    for n in neuron_counts:
        synapses = int(round(n * max(0, n - 1) * density))
        dedicated_wires = synapses * 2  # differential or signal + return
        aer_bus_wires = 16 if n <= 256 else 20  # Address-Event Representation bus
        tdm_bandwidth_khz = round(synapses * 0.2, 2)  # assuming 200 Hz max mean spike rate
        rows.append({
            "neurons": n,
            "estimated_synapses": synapses,
            "dedicated_analog_wires": dedicated_wires,
            "hybrid_aer_bus_wires": aer_bus_wires,
            "tdm_required_khz": tdm_bandwidth_khz,
            "feasible_single_board": n <= 16,
            "notes": "Virtual scaling estimate; full fly brain assembly NOT claimed.",
        })
    return rows
