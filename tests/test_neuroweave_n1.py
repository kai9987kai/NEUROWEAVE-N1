"""Unit, integration, determinism, numerical stability, and regression tests for NEUROWEAVE-N1."""

import json
import numpy as np
import pytest

from neuroweave_n1.agent import run_closed_loop_episode
from neuroweave_n1.circuits import CircuitAssumptions, CircuitSimulator, generate_n1_spice_netlist
from neuroweave_n1.compiler import compile_neuron_design
from neuroweave_n1.connectome import MicroConnectome
from neuroweave_n1.neuron import (
    GraftInterface,
    LIFReferenceNeuron,
    NeuroweaveN1Neuron,
    NeuronSpec,
    SimpleMultiCompartmentNeuron,
    generate_test_waveforms,
)
from neuroweave_n1.verification import (
    run_channel_independence_test,
    run_recurrent_stress_test,
    run_saturation_and_reset_test,
    run_waveform_fidelity_test,
)


def test_neuron_four_dendrites_six_soma_channels_and_baselines():
    n1 = NeuroweaveN1Neuron()
    smc = SimpleMultiCompartmentNeuron()
    lif = LIFReferenceNeuron()
    for _ in range(100):
        o1 = n1.step(exc_inputs=(0.9, 0.7, 0.5, 0.8), context_input=0.3, sensory_input=0.4)
        o2 = smc.step(exc_inputs=(0.9, 0.7, 0.5, 0.8), context_input=0.3, sensory_input=0.4)
        o3 = lif.step(exc_inputs=(0.9, 0.7, 0.5, 0.8), context_input=0.3, sensory_input=0.4)
    assert o1["v_dend"].shape == (4,)
    assert o1["v_soma_ch"].shape == (6,)
    assert 0.0 <= o1["v_mem"] <= 3.3
    assert 0.0 <= o2["v_mem"] <= 3.3
    assert 0.0 <= o3["v_mem"] <= 3.3


def test_compiler_explicitly_rejects_unsupported_mechanisms():
    with pytest.raises(ValueError, match="rejected"):
        GraftInterface(graft_id="bad", graft_type="quantum_entanglement_synapse")

    bad_spec = NeuronSpec(
        name="bad_memristor",
        requested_mechanisms=["infinite_precision_memristor"],
    )
    with pytest.raises(ValueError, match="explicitly rejected"):
        compile_neuron_design(bad_spec)


def test_compiler_produces_netlist_bom_and_estimates():
    compiled = compile_neuron_design(NeuronSpec(name="N1_test", dsag_enabled=True))
    assert "TLV9064-class" in compiled["bom_csv"]
    assert ".tran" in compiled["spice_netlist"]
    assert "N1_test" in compiled["kicad_netlist"]
    assert compiled["estimates"]["label"] == "ESTIMATED_FROM_ASSUMPTIONS"
    assert compiled["estimates"]["opamp_channels"] == 20


def test_circuit_waveform_fidelity_and_channel_independence():
    fid_ideal = run_waveform_fidelity_test(ideal_circuit=True)
    fid_nonideal = run_waveform_fidelity_test(ideal_circuit=False)
    assert fid_ideal["pass_fidelity"] is True
    assert fid_nonideal["pass_fidelity"] is True
    ind = run_channel_independence_test()
    assert ind["pass_independence"] is True


def test_saturation_recovery_and_recurrent_stability():
    sat = run_saturation_and_reset_test()
    assert sat["within_rails"] is True
    assert sat["recovered_near_rest"] is True
    stress = run_recurrent_stress_test(n_neurons=16, steps=150)
    assert stress["stable"] is True
    assert stress["nan_detected"] is False


def test_determinism_closed_loop_and_dale_law():
    ep1 = run_closed_loop_episode(variant="n1_full", seed=77, steps=80)
    ep2 = run_closed_loop_episode(variant="n1_full", seed=77, steps=80)
    assert ep1["total_reward"] == ep2["total_reward"]
    assert ep1["total_spikes"] == ep2["total_spikes"]

    net = MicroConnectome(n_neurons=16, variant="n1_full", seed=77)
    # Dale's law: each source column keeps its original sign after plasticity
    init_signs = np.sign(net.signs_mat)
    for _ in range(30):
        net.step(sensory_drive=np.ones(16) * 0.8, reward_signal=0.5)
    nz = net.mask > 0.5
    assert np.all(np.sign(net.plasticity.weights[nz]) == init_signs[nz])
