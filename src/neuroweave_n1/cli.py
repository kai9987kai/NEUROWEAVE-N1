"""Command-line interface for the NEUROWEAVE-N1 virtual engineering laboratory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from neuroweave_n1.dashboard import build_html_dashboard, generate_plots
from neuroweave_n1.experiments import run_stage


def main() -> None:
    parser = argparse.ArgumentParser(description="NEUROWEAVE-N1 Virtual Engineering Laboratory")
    sub = parser.add_subparsers(dest="cmd", required=True)

    for stage_name in ("smoke", "pilot", "primary"):
        p = sub.add_parser(stage_name, help=f"Run {stage_name} experiment stage")
        p.add_argument("--config", type=Path, default=Path(f"configs/{stage_name}.json"))
        p.add_argument("--out", type=Path, default=Path("results"))

    p_dash = sub.add_parser("dashboard", help="Build plots and HTML dashboard from measured results")
    p_dash.add_argument("--results", type=Path, default=Path("results/primary_results.json"))
    p_dash.add_argument("--plots-dir", type=Path, default=Path("results/plots"))
    p_dash.add_argument("--html", type=Path, default=Path("dashboard/index.html"))

    args = parser.parse_args()
    if args.cmd in ("smoke", "pilot", "primary"):
        cfg = json.loads(args.config.read_text(encoding="utf-8"))
        res = run_stage(
            stage=args.cmd,
            seeds=cfg["seeds"],
            episode_steps=cfg["episode_steps"],
            output_dir=args.out,
        )
        print(
            f"[{args.cmd}] completed in {res['elapsed_s']}s | "
            f"backend={res['verification']['fidelity_nonideal']['backend']} | "
            f"fidelity_pass={res['verification']['fidelity_nonideal']['pass_fidelity']}"
        )
    elif args.cmd == "dashboard":
        data = json.loads(args.results.read_text(encoding="utf-8"))
        generate_plots(data, args.plots_dir)
        build_html_dashboard(args.results, args.html)
        print(f"[dashboard] wrote plots to {args.plots_dir} and HTML to {args.html}")


if __name__ == "__main__":
    main()
