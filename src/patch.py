"""Saving and replacing layer outputs (activation patching, an existing technique).

"State at layer L" is the output of decoder layer L, counted from 0, at one token position.
"""
from contextlib import contextmanager

import torch


def _hidden(output):
    """Some versions of the library return a tensor, others a tuple that starts with it."""
    return output[0] if isinstance(output, tuple) else output


@contextmanager
def _hooks(layers, functions):
    """Attach one function per layer. Always remove them, even after an error."""
    handles = []
    try:
        for index, function in functions.items():
            handles.append(layers[index].register_forward_hook(function))
        yield
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def save_states(layers, wanted, positions):
    """Yields a dict that fills with {layer: states [positions, width]} on the CPU."""
    saved = {}

    def saver(index):
        def hook(module, inputs, output):
            saved[index] = _hidden(output)[0, positions].detach().cpu().clone()
        return hook

    with _hooks(layers, {i: saver(i) for i in wanted}):
        yield saved


def replace_states(layers, layer, positions, states):
    """Replace the output of one layer at the given positions with donor states."""
    if len(positions) != len(states):
        raise ValueError(f"{len(positions)} positions but {len(states)} donor states")

    def hook(module, inputs, output):
        hidden = _hidden(output).clone()
        hidden[0, positions] = states.to(device=hidden.device, dtype=hidden.dtype)
        return (hidden, *output[1:]) if isinstance(output, tuple) else hidden

    return _hooks(layers, {layer: hook})
