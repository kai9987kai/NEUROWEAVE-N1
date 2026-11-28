"""Reproducible smoke, pilot, and primary experiment runners for NEUROWEAVE-N1.

Implements paired-seed comparisons across neuron variants (n1_full, simple_mc, lif_ref,
virtual_circuit), weight storage modes (software_float64, hybrid_8bit_dac, circuit_4bit_ladder),
and numerical precisions (float64, q8_8), with 95% confidence intervals and effect sizes.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
import pandas as pd

from neuroweave_n1.agent import run_closed_loop_episode
from neuroweave_n1.compiler import compile_neuron_design
from neuroweave_n1.connectome import estimate_routing_scaling
from neuroweave_n1.neuron import GraftInterface, NeuronSpec
from neuroweave_n1.verification import run_full_verification_suite


def _summary_stats(values: List[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    ci95 = float(1.96 * std / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
    return {"mean": round(mean, 4), "std": round(std, 4), "ci95": round(ci95, 4), "n": len(arr)}


def _cohens_d(a: List[float], b: List[float]) -> float:
    aa, bb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if len(aa) < 2 or len(bb) < 2:
        return 0.0
    pooled = np.sqrt(((len(aa) - 1) * np.var(aa, ddof=1) + (len(bb) - 1) * np.var(bb, ddof=1)) / (len(aa) + len(bb) - 2))
    if pooled < 1e-9:
        return 0.0
    return round(float((np.mean(aa) - np.mean(bb)) / pooled), 4)


def run_stage(
    stage: str,
    seeds: List[int],
    episode_steps: int,
    output_dir: Path,
) -> Dict[str, Any]:
    """Run smoke, pilot, or primary experimental suite and persist artifacts."""
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "netlists").mkdir(parents=True, exist_ok=True)
    (output_dir / "kicad").mkdir(parents=True, exist_ok=True)

    # 1. Compile neuron designs (N1, simple_mc, lif_ref, N1+DSAG)
    specs = [
        NeuronSpec(name="N1_standard", variant="n1_full"),
        NeuronSpec(
            name="N1_with_DSAG",
            variant="n1_full",
            dsag_enabled=True,
            grafts=[GraftInterface(graft_id="g_fb", graft_type="delayed_axonal_feedback", gain=0.25, delay_steps=4)],
        ),
        NeuronSpec(name="Simple_MC", variant="simple_mc"),
        NeuronSpec(name="LIF_Reference", variant="lif_ref"),
    ]
    compiled = {}
    for sp in specs:
        c = compile_neuron_design(sp)
        compiled[sp.name] = c
        (output_dir / "netlists" / f"{sp.name}.cir").write_text(c["spice_netlist"], encoding="utf-8")
        (output_dir / "kicad" / f"{sp.name}.net").write_text(c["kicad_netlist"], encoding="utf-8")
        (output_dir / "kicad" / f"{sp.name}_bom.csv").write_text(c["bom_csv"], encoding="utf-8")

    # 2. Engineering verification suite
    verification = run_full_verification_suite()

    # 3. Closed-loop rover paired-seed comparisons
    conditions = [
        ("n1_full", "software_float64", "float64"),
        ("n1_full", "hybrid_8bit_dac", "float64"),
        ("n1_full", "circuit_4bit_ladder", "q8_8"),
        ("virtual_circuit", "hybrid_8bit_dac", "float64"),
        ("simple_mc", "hybrid_8bit_dac", "float64"),
        ("lif_ref", "hybrid_8bit_dac", "float64"),
    ]
    raw_episodes: List[Dict[str, Any]] = []
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for variant, storage, prec in conditions:
        cond_key = f"{variant}__{storage}__{prec}"
        grouped[cond_key] = []
        for s in seeds:
            ep = run_closed_loop_episode(
                variant=variant,  # type: ignore[arg-type]
                seed=s,
                steps=episode_steps,
                storage_mode=storage,  # type: ignore[arg-type]
                precision=prec,  # type: ignore[arg-type]
            )
            ep["condition"] = cond_key
            raw_episodes.append(ep)
            grouped[cond_key].append(ep)

    summary_rows: List[Dict[str, Any]] = []
    n1_rewards = [e["total_reward"] for e in grouped["n1_full__hybrid_8bit_dac__float64"]]
    for cond_key, eps in grouped.items():
        rew_stats = _summary_stats([e["total_reward"] for e in eps])
        tgt_stats = _summary_stats([float(e["targets_collected"]) for e in eps])
        col_stats = _summary_stats([float(e["collisions"]) for e in eps])
        hz_stats = _summary_stats([e["mean_firing_rate_hz"] for e in eps])
        summary_rows.append({
            "condition": cond_key,
            "reward_mean": rew_stats["mean"],
            "reward_ci95": rew_stats["ci95"],
            "targets_mean": tgt_stats["mean"],
            "collisions_mean": col_stats["mean"],
            "firing_hz_mean": hz_stats["mean"],
            "cohens_d_vs_n1_hybrid": _cohens_d([e["total_reward"] for e in eps], n1_rewards),
            "n_seeds": len(eps),
        })

    # 4. Scaling study
    scaling = estimate_routing_scaling()

    elapsed_s = round(time.perf_counter() - t0, 3)
    report = {
        "stage": stage,
        "seeds": seeds,
        "episode_steps": episode_steps,
        "elapsed_s": elapsed_s,
        "compiled_estimates": {k: v["estimates"] for k, v in compiled.items()},
        "verification": verification,
        "closed_loop_summary": summary_rows,
        "closed_loop_raw": raw_episodes,
        "routing_scaling": scaling,
    }

    (output_dir / f"{stage}_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.DataFrame(summary_rows).to_csv(output_dir / f"{stage}_closed_loop_summary.csv", index=False)
    pd.DataFrame(scaling).to_csv(output_dir / f"{stage}_routing_scaling.csv", index=False)
    return report
