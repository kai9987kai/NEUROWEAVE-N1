"""Local synaptic plasticity, eligibility traces, neuromodulation, and weight storage models.

Compares software-updated float64 weights, hybrid 8-bit DAC/digital-state weights,
and coarse 4-bit circuit-level resistive ladder approximations. Preserves Dale's law
(excitatory/inhibitory source sign) and enforces explicit plasticity bounds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import numpy as np

StorageMode = Literal["software_float64", "hybrid_8bit_dac", "circuit_4bit_ladder"]


@dataclass
class PlasticityConfig:
    """Configuration for local STDP and reward-gated eligibility updates."""

    lr: float = 0.02
    tau_pre_s: float = 0.020
    tau_post_s: float = 0.020
    tau_elig_s: float = 0.150
    w_min: float = 0.05
    w_max: float = 2.0
    storage_mode: StorageMode = "hybrid_8bit_dac"
    droop_per_s: float = 0.01  # Applied only in circuit_4bit_ladder mode


def quantise_weight_storage(
    weights: np.ndarray,
    signs: np.ndarray,
    mode: StorageMode,
    w_min: float = 0.05,
    w_max: float = 2.0,
) -> np.ndarray:
    """Quantise synaptic weights according to physical storage mode while preserving sign."""
    mag = np.clip(np.abs(weights), w_min, w_max)
    if mode == "software_float64":
        return signs * mag
    if mode == "hybrid_8bit_dac":
        levels = 255.0
        q_mag = np.round((mag - w_min) / (w_max - w_min) * levels) / levels * (w_max - w_min) + w_min
        return signs * q_mag
    if mode == "circuit_4bit_ladder":
        levels = 15.0
        q_mag = np.round((mag - w_min) / (w_max - w_min) * levels) / levels * (w_max - w_min) + w_min
        return signs * q_mag
    raise ValueError(f"Unsupported storage_mode: {mode}")


class LocalPlasticityEngine:
    """Maintains pre/post spike traces, eligibility traces, and bounded signed updates."""

    def __init__(
        self,
        n_neurons: int,
        weights: np.ndarray,
        signs: np.ndarray,
        cfg: PlasticityConfig | None = None,
    ) -> None:
        self.n = n_neurons
        self.cfg = cfg or PlasticityConfig()
        self.signs = np.sign(signs).astype(np.float64)
        self.weights = quantise_weight_storage(
            weights, self.signs, self.cfg.storage_mode, self.cfg.w_min, self.cfg.w_max
        )
        self.pre_trace = np.zeros(n_neurons, dtype=np.float64)
        self.post_trace = np.zeros(n_neurons, dtype=np.float64)
        self.eligibility = np.zeros((n_neurons, n_neurons), dtype=np.float64)

    def step(
        self,
        spikes: np.ndarray,
        dt_s: float,
        reward_signal: float = 0.0,
        dopamine: float = 0.5,
        mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Update traces and apply neuromodulated bounded local plasticity."""
        c = self.cfg
        self.pre_trace *= float(np.exp(-dt_s / c.tau_pre_s))
        self.post_trace *= float(np.exp(-dt_s / c.tau_post_s))
        self.eligibility *= float(np.exp(-dt_s / c.tau_elig_s))

        sp = (spikes > 0.5).astype(np.float64)
        self.pre_trace = np.minimum(1.5, self.pre_trace + sp)
        self.post_trace = np.minimum(1.5, self.post_trace + sp)

        # Pair-based STDP eligibility: post-after-pre potentiates, pre-after-post depresses
        pot = np.outer(sp, self.pre_trace)
        dep = np.outer(self.post_trace, sp)
        stdp_delta = 0.6 * pot - 0.4 * dep
        if mask is not None:
            stdp_delta *= mask
        self.eligibility = np.clip(self.eligibility + stdp_delta * 0.25, -1.5, 1.5)

        # Neuromodulatory gating (dopamine + reward)
        mod_gate = float(np.clip(reward_signal * (0.5 + dopamine), -1.0, 1.0))
        if abs(mod_gate) > 1e-6:
            mag = np.abs(self.weights) + c.lr * mod_gate * self.eligibility
            if c.storage_mode == "circuit_4bit_ladder":
                mag -= c.droop_per_s * dt_s
            self.weights = quantise_weight_storage(
                self.signs * mag, self.signs, c.storage_mode, c.w_min, c.w_max
            )
            if mask is not None:
                self.weights *= mask
        return self.weights
