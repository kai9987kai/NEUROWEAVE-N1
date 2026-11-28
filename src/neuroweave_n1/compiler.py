"""Virtual design compiler for NEUROWEAVE-N1 and baseline neuron specifications.

Converts a validated NeuronSpec into:
1. Circuit block graph and pin/interface definitions
2. Parameterised ngspice-compatible .cir netlist
3. KiCad-compatible netlist (.net) and conceptual BOM (.csv, no invented pricing)
4. Resource estimates (op-amps, comparators, R, C, power mW, latency) labelled ESTIMATED

Explicitly rejects unsupported speculative mechanisms rather than silently dropping them.
"""

from __future__ import annotations

import csv
import io
from typing import Any, Dict, List

from neuroweave_n1.circuits import CircuitAssumptions, generate_n1_spice_netlist
from neuroweave_n1.neuron import DENDRITE_NAMES, SOMA_CHANNEL_NAMES, NeuronSpec


def compile_neuron_design(
    spec: NeuronSpec,
    assumptions: CircuitAssumptions | None = None,
) -> Dict[str, Any]:
    """Compile a NeuronSpec into virtual circuit blocks, netlists, BOM, and resource estimates."""
    spec.validate()
    assumptions = assumptions or CircuitAssumptions()

    if spec.variant == "lif_ref":
        blocks = [
            {"id": "U_MEM", "type": "LeakyIntegratorRC", "count": 1},
            {"id": "U_COMP", "type": "ComparatorWithHysteresis", "count": 1},
            {"id": "U_PULSE", "type": "MonostablePulse", "count": 1},
        ]
        opamp_channels = 2
        comparators = 1
        resistors = 6
        capacitors = 2
        analog_switches = 1
    elif spec.variant == "simple_mc":
        blocks = [
            {"id": "U_DEND", "type": "LeakyIntegratorRC", "count": 2},
            {"id": "U_SUM", "type": "SummingAmplifier", "count": 1},
            {"id": "U_MEM", "type": "LeakyIntegratorRC", "count": 1},
            {"id": "U_COMP", "type": "ComparatorWithHysteresis", "count": 1},
        ]
        opamp_channels = 4
        comparators = 1
        resistors = 12
        capacitors = 4
        analog_switches = 2
    else:
        blocks = [
            {"id": f"U_{d}", "type": "GatedDendriticRC", "count": 1} for d in DENDRITE_NAMES
        ] + [
            {"id": f"U_{s}", "type": "SomaChannelRC", "count": 1} for s in SOMA_CHANNEL_NAMES
        ] + [
            {"id": "U_COMB", "type": "WeightedSummingAmplifier", "count": 1},
            {"id": "U_MEM_AIS", "type": "MembraneAndAdaptiveThreshold", "count": 1},
            {"id": "U_CA_ADAPT", "type": "SlowCalciumAdaptationRC", "count": 1},
            {"id": "U_AXON_AB", "type": "DualAxonDelayAndPulse", "count": 1},
        ]
        if spec.dsag_enabled:
            blocks.append({"id": "U_DSAG_B", "type": "SecondarySomaGraft", "count": 1})
        opamp_channels = 16 + (4 if spec.dsag_enabled else 0)
        comparators = 2
        resistors = 42 + (8 if spec.dsag_enabled else 0)
        capacitors = 16 + (3 if spec.dsag_enabled else 0)
        analog_switches = 6

    # Conceptual power estimate: TLV9064 ~538 uA/ch @ 3.3V => ~1.78 mW/ch
    est_opamp_power_mw = opamp_channels * 1.78
    est_comp_power_mw = comparators * 0.45
    est_total_power_mw = round(est_opamp_power_mw + est_comp_power_mw + 0.50, 3)

    bom_rows = [
        {"ref": "U1-U4", "part": "TLV9064-class Quad Op-Amp (virtual)", "qty": (opamp_channels + 3) // 4, "notes": "3.3V RRIO; datasheet check required before build"},
        {"ref": "U_CMP", "part": "TLV3201-class Comparator (virtual)", "qty": comparators, "notes": "Push-pull 3.3V spike comparator"},
        {"ref": "U_SW", "part": "TMUX1208-class Analog Switch (virtual)", "qty": (analog_switches + 3) // 4, "notes": "Reset and dendritic gating"},
        {"ref": "R*", "part": "1% E96 Metal Film Resistors (virtual)", "qty": resistors, "notes": "Values derived from target tau"},
        {"ref": "C*", "part": "5% C0G/NP0 Ceramic Capacitors (virtual)", "qty": capacitors, "notes": "47nF - 220nF low-leakage"},
    ]

    bom_buf = io.StringIO()
    writer = csv.DictWriter(bom_buf, fieldnames=["ref", "part", "qty", "notes"])
    writer.writeheader()
    writer.writerows(bom_rows)

    spice_netlist = generate_n1_spice_netlist(spec, assumptions)
    kicad_net = _generate_kicad_netlist(spec, blocks)

    return {
        "spec_name": spec.name,
        "variant": spec.variant,
        "status": "VIRTUAL_DESIGN_UNVALIDATED_IN_HARDWARE",
        "blocks": blocks,
        "estimates": {
            "label": "ESTIMATED_FROM_ASSUMPTIONS",
            "opamp_channels": opamp_channels,
            "comparators": comparators,
            "resistors": resistors,
            "capacitors": capacitors,
            "analog_switches": analog_switches,
            "total_components": opamp_channels + comparators + resistors + capacitors + analog_switches,
            "estimated_power_mw": est_total_power_mw,
            "estimated_analog_latency_us": 15.0 if spec.variant == "n1_full" else 5.0,
        },
        "spice_netlist": spice_netlist,
        "kicad_netlist": kicad_net,
        "bom_csv": bom_buf.getvalue(),
        "pin_interface": [
            {"pin": "J1.1", "signal": "VDD_3V3", "dir": "POWER", "range": "3.3V +/- 5%"},
            {"pin": "J1.2", "signal": "GND", "dir": "POWER", "range": "0.0V"},
            {"pin": "J1.3-J1.6", "signal": "D1..D4_EXC_IN", "dir": "IN", "range": "0.0-3.3V"},
            {"pin": "J1.7-J1.10", "signal": "D1..D4_INH_IN", "dir": "IN", "range": "0.0-3.3V"},
            {"pin": "J1.11", "signal": "MOD_DA_OA", "dir": "IN", "range": "0.0-3.3V"},
            {"pin": "J2.1", "signal": "AXON_A_OUT", "dir": "OUT", "range": "0.0/3.0V pulse"},
            {"pin": "J2.2", "signal": "AXON_B_OUT", "dir": "OUT", "range": "0.0/3.0V pulse"},
            {"pin": "TP1-TP10", "signal": "D1..D4 & S1..S6_PROBE", "dir": "TEST", "range": "0.0-3.3V"},
        ],
    }


def _generate_kicad_netlist(spec: NeuronSpec, blocks: List[Dict[str, Any]]) -> str:
    """Emit a conceptual KiCad S-expression netlist for board-planning reference."""
    comps = "\n".join(
        f'    (comp (ref "{b["id"]}") (value "{b["type"]}") (footprint "Virtual:Block"))'
        for b in blocks
    )
    return (
        '(export (version "E")\n'
        f'  (design (source "{spec.name}") (tool "NEUROWEAVE-N1 Virtual Compiler"))\n'
        "  (components\n"
        f"{comps}\n"
        "  )\n"
        ")\n"
    )
