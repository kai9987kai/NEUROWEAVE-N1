"""Generate reproducible matplotlib plots and interactive HTML5 observatory from measured JSON."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def generate_plots(results: Dict[str, Any], plots_dir: Path) -> None:
    """Create publication-grade PNG figures strictly from measured JSON results."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    ver = results["verification"]

    # 1. Waveform fidelity & 4 dendrites
    fid = ver["fidelity_nonideal"]
    t_ms = np.asarray(fid["t_s"]) * 1e3
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(t_ms, fid["ref_v_mem"], label="Abstract N1 Reference (V)", lw=1.6)
    axes[0].plot(t_ms, fid["cir_v_mem"], label="Virtual Circuit (non-ideal, V)", lw=1.2, alpha=0.85)
    axes[0].set_ylabel("Membrane V (V)")
    axes[0].set_title(
        f"N1 Waveform Fidelity (RMSE={fid['rmse_v']} V, r={fid['pearson_r']}, "
        f"Spikes: {fid['ref_spike_count']} vs {fid['cir_spike_count']})"
    )
    axes[0].legend(loc="upper right")
    axes[0].grid(alpha=0.25)

    for idx, label in enumerate(("D1 Proximal", "D2 Distal", "D3 Apical", "D4 Basal")):
        axes[1].plot(t_ms, fid[f"v_dend_{idx}"], label=label, lw=1.2)
    axes[1].set_xlabel("Time (ms)")
    axes[1].set_ylabel("Dendrite V (V)")
    axes[1].legend(loc="upper right", ncol=2)
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(plots_dir / "waveform_fidelity.png", dpi=150)
    plt.close(fig)

    # 2. Monte Carlo tolerance sweep
    mc = ver["monte_carlo"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(mc["spike_counts"], bins=min(10, max(3, len(set(mc["spike_counts"])))), color="#2563eb", edgecolor="white")
    ax.set_xlabel("Spike Count across 60 ms Test Waveform")
    ax.set_ylabel("Monte Carlo Trials")
    ax.set_title(f"Monte Carlo (+/-1% R, +/-5% C, noise): mean={mc['spike_count_mean']} +/- {mc['spike_count_std']}")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(plots_dir / "monte_carlo_sweep.png", dpi=150)
    plt.close(fig)

    # 3. Closed-loop rover comparison
    summary = results["closed_loop_summary"]
    labels = [r["condition"].replace("__", "\n") for r in summary]
    means = [r["reward_mean"] for r in summary]
    cis = [r["reward_ci95"] for r in summary]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(labels))
    ax.bar(x, means, yerr=cis, capsize=4, color="#0ea5e9", edgecolor="#0f172a")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Total Episode Reward (mean +/- 95% CI)")
    ax.set_title(f"Closed-Loop 16-Neuron Rover Task ({results['stage']}, n={summary[0]['n_seeds']} seeds)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(plots_dir / "closed_loop_comparison.png", dpi=150)
    plt.close(fig)

    # 4. Routing scaling
    sc = results["routing_scaling"]
    ns = [r["neurons"] for r in sc]
    ded = [r["dedicated_analog_wires"] for r in sc]
    aer = [r["hybrid_aer_bus_wires"] for r in sc]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ns, ded, marker="o", label="Dedicated Analogue Wires")
    ax.plot(ns, aer, marker="s", label="Hybrid AER Digital Bus Wires")
    ax.set_yscale("log")
    ax.set_xlabel("Neuron Count (N)")
    ax.set_ylabel("Interconnect Wire Count (log scale)")
    ax.set_title("Connectome Interconnect Scaling: Dedicated Analogue vs Hybrid AER")
    ax.legend()
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(plots_dir / "routing_scaling.png", dpi=150)
    plt.close(fig)


def build_html_dashboard(results_json_path: Path, out_html_path: Path) -> None:
    """Build self-contained HTML5 observatory strictly from measured JSON artifacts."""
    data = json.loads(results_json_path.read_text(encoding="utf-8"))
    out_html_path.parent.mkdir(parents=True, exist_ok=True)
    embedded = json.dumps({
        "stage": data["stage"],
        "seeds": data["seeds"],
        "compiled_estimates": data["compiled_estimates"],
        "fidelity_nonideal": {
            k: data["verification"]["fidelity_nonideal"][k]
            for k in ("backend", "rmse_v", "pearson_r", "ref_spike_count", "cir_spike_count", "t_s", "ref_v_mem", "cir_v_mem", "v_dend_0", "v_dend_1", "v_dend_2", "v_dend_3")
        },
        "monte_carlo": data["verification"]["monte_carlo"],
        "temperature_sweep": data["verification"]["temperature_sweep"],
        "closed_loop_summary": data["closed_loop_summary"],
        "routing_scaling": data["routing_scaling"],
        "sample_trajectory": data["closed_loop_raw"][0]["trajectory"] if data["closed_loop_raw"] else [],
    })

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>NEUROWEAVE-N1 Virtual Circuit Laboratory</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 24px; }}
  h1, h2 {{ color: #38bdf8; margin-top: 0; }}
  .badge {{ display: inline-block; background: #1e293b; border: 1px solid #334155; padding: 4px 10px; border-radius: 999px; font-size: 12px; color: #94a3b8; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(380px, 1fr)); gap: 18px; margin-top: 18px; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 16px; }}
  canvas {{ width: 100%; height: 220px; background: #0b1120; border-radius: 6px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ border-bottom: 1px solid #334155; padding: 6px 8px; text-align: left; }}
  th {{ color: #7dd3fc; }}
</style>
</head>
<body>
  <h1>NEUROWEAVE-N1 Virtual Engineering Laboratory</h1>
  <span class="badge">Software-Only Virtual Simulation (No Hardware Built)</span>
  <span class="badge" id="stage-badge"></span>
  <span class="badge" id="backend-badge"></span>

  <div class="grid">
    <div class="card">
      <h2>Waveform Fidelity (Ref vs Virtual Circuit)</h2>
      <canvas id="waveCanvas" width="600" height="220"></canvas>
      <p id="fidMetrics" style="font-size:13px;color:#cbd5e1;"></p>
    </div>
    <div class="card">
      <h2>4 Dendritic Compartments (D1-D4)</h2>
      <canvas id="dendCanvas" width="600" height="220"></canvas>
    </div>
    <div class="card">
      <h2>Closed-Loop Rover Benchmark (16 Neurons)</h2>
      <table id="benchTable"><thead><tr><th>Condition</th><th>Reward</th><th>Targets</th><th>Collisions</th><th>Cohen d</th></tr></thead><tbody></tbody></table>
    </div>
    <div class="card">
      <h2>Sample Rover Trajectory (12m x 12m Arena)</h2>
      <canvas id="trajCanvas" width="600" height="220"></canvas>
    </div>
    <div class="card">
      <h2>Virtual Resource Estimates (Assumptions-Based)</h2>
      <table id="compTable"><thead><tr><th>Variant</th><th>Op-Amps</th><th>R</th><th>C</th><th>Est. Power (mW)</th></tr></thead><tbody></tbody></table>
    </div>
    <div class="card">
      <h2>Routing Scaling (Dedicated vs Hybrid AER)</h2>
      <table id="scaleTable"><thead><tr><th>N</th><th>Synapses</th><th>Dedicated Wires</th><th>AER Bus</th><th>TDM kHz</th></tr></thead><tbody></tbody></table>
    </div>
  </div>

<script>
const D = {embedded};
document.getElementById("stage-badge").textContent = "Stage: " + D.stage + " (n=" + D.seeds.length + " seeds)";
document.getElementById("backend-badge").textContent = "Backend: " + D.fidelity_nonideal.backend;
document.getElementById("fidMetrics").textContent =
  `RMSE: ${{D.fidelity_nonideal.rmse_v}} V | Pearson r: ${{D.fidelity_nonideal.pearson_r}} | ` +
  `Spikes (Ref vs Cir): ${{D.fidelity_nonideal.ref_spike_count}} vs ${{D.fidelity_nonideal.cir_spike_count}}`;

function drawSeries(canvasId, seriesList, yMin, yMax) {{
  const c = document.getElementById(canvasId);
  const ctx = c.getContext("2d");
  ctx.clearRect(0, 0, c.width, c.height);
  seriesList.forEach(([arr, color]) => {{
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    arr.forEach((v, i) => {{
      const x = (i / (arr.length - 1)) * c.width;
      const y = c.height - ((v - yMin) / (yMax - yMin)) * c.height;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }});
    ctx.stroke();
  }});
}}

drawSeries("waveCanvas", [
  [D.fidelity_nonideal.ref_v_mem, "#38bdf8"],
  [D.fidelity_nonideal.cir_v_mem, "#f97316"]
], 0, 3.3);

drawSeries("dendCanvas", [
  [D.fidelity_nonideal.v_dend_0, "#38bdf8"],
  [D.fidelity_nonideal.v_dend_1, "#22c55e"],
  [D.fidelity_nonideal.v_dend_2, "#eab308"],
  [D.fidelity_nonideal.v_dend_3, "#ec4899"]
], 0, 3.3);

const bt = document.querySelector("#benchTable tbody");
D.closed_loop_summary.forEach(r => {{
  bt.innerHTML += `<tr><td>${{r.condition}}</td><td>${{r.reward_mean}} +/- ${{r.reward_ci95}}</td><td>${{r.targets_mean}}</td><td>${{r.collisions_mean}}</td><td>${{r.cohens_d_vs_n1_hybrid}}</td></tr>`;
}});

const ct = document.querySelector("#compTable tbody");
Object.entries(D.compiled_estimates).forEach(([k, v]) => {{
  ct.innerHTML += `<tr><td>${{k}}</td><td>${{v.opamp_channels}}</td><td>${{v.resistors}}</td><td>${{v.capacitors}}</td><td>${{v.estimated_power_mw}}</td></tr>`;
}});

const st = document.querySelector("#scaleTable tbody");
D.routing_scaling.forEach(r => {{
  st.innerHTML += `<tr><td>${{r.neurons}}</td><td>${{r.estimated_synapses}}</td><td>${{r.dedicated_analog_wires}}</td><td>${{r.hybrid_aer_bus_wires}}</td><td>${{r.tdm_required_khz}}</td></tr>`;
}});

const tc = document.getElementById("trajCanvas").getContext("2d");
tc.strokeStyle = "#22c55e";
tc.lineWidth = 2;
tc.beginPath();
D.sample_trajectory.forEach(([px, py], i) => {{
  const x = (px / 12.0) * 600;
  const y = 220 - (py / 12.0) * 220;
  if (i === 0) tc.moveTo(x, y); else tc.lineTo(x, y);
}});
tc.stroke();
</script>
</body>
</html>
"""
    out_html_path.write_text(html, encoding="utf-8")
