"""NEUROWEAVE-N1: Virtual engineering laboratory for analogue and hybrid neural hardware."""

__version__ = "0.1.0"

from neuroweave_n1.neuron import (
    DENDRITE_NAMES,
    SOMA_CHANNEL_NAMES,
    GraftInterface,
    LIFReferenceNeuron,
    NeuroweaveN1Neuron,
    NeuronSpec,
    SimpleMultiCompartmentNeuron,
)

__all__ = [
    "__version__",
    "DENDRITE_NAMES",
    "SOMA_CHANNEL_NAMES",
    "NeuronSpec",
    "GraftInterface",
    "NeuroweaveN1Neuron",
    "SimpleMultiCompartmentNeuron",
    "LIFReferenceNeuron",
]
