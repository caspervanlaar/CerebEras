import snntorch as snn
import torch


def test_torch_and_snntorch_run() -> None:
    neuron = snn.Leaky(beta=0.9)
    mem = neuron.init_leaky()
    spk, _ = neuron(torch.ones(4), mem)
    assert spk.shape == (4,)
