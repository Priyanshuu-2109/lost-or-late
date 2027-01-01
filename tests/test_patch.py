import numpy as np
import pytest
import torch

from src.patch import replace_states, save_states
from src.score import build_prompt


@pytest.fixture()
def prompt(scorer, questions):
    return build_prompt(scorer.tokenizer, questions[0], "romanized")


def hook_count(scorer):
    return sum(len(layer._forward_hooks) for layer in scorer.layers)


def test_self_copy_changes_nothing(scorer, prompt):
    base = scorer.score(prompt["ids"])
    for layer in range(len(scorer.layers)):
        with save_states(scorer.layers, [layer], prompt["positions"]) as saved:
            scorer.score(prompt["ids"])
        patched = scorer.score(prompt["ids"], replace_states(scorer.layers, layer, prompt["positions"], saved[layer]))
        assert np.allclose(base, patched, atol=1e-6)


def test_large_random_patch_changes_scores(scorer, prompt):
    states = 100 * torch.randn(len(prompt["positions"]), 32)
    patched = scorer.score(prompt["ids"], replace_states(scorer.layers, 1, prompt["positions"], states))
    assert np.abs(patched - scorer.score(prompt["ids"])).max() > 1e-3


def test_patch_touches_only_the_chosen_layer_and_positions(scorer, prompt):
    everywhere, layer = list(range(len(prompt["ids"]))), 2
    states = torch.randn(len(prompt["positions"]), 32)
    with save_states(scorer.layers, range(len(scorer.layers)), everywhere) as before:
        scorer.score(prompt["ids"])
    # The saving hooks go on second, so they see the patched output.
    with replace_states(scorer.layers, layer, prompt["positions"], states):
        with save_states(scorer.layers, range(len(scorer.layers)), everywhere) as after:
            scorer.score(prompt["ids"])
    others = [p for p in everywhere if p not in prompt["positions"]]
    for earlier in range(layer):
        assert torch.equal(before[earlier], after[earlier])
    assert torch.equal(before[layer][others], after[layer][others])
    assert torch.equal(after[layer][prompt["positions"]], states)
    assert not torch.equal(before[layer + 1], after[layer + 1])


def test_patching_everything_after_the_last_layer_gives_the_donor_scores(scorer, prompt):
    donor = [5 + (i * 7) % 90 for i in prompt["ids"]]
    donor[0] = prompt["ids"][0]
    last, everywhere = len(scorer.layers) - 1, list(range(len(donor)))
    with save_states(scorer.layers, [last], everywhere) as saved:
        wanted = scorer.score(donor)
    patched = scorer.score(prompt["ids"], replace_states(scorer.layers, last, everywhere, saved[last]))
    assert np.allclose(wanted, patched, atol=1e-5)
    assert not np.allclose(wanted, scorer.score(prompt["ids"]), atol=1e-3)


def test_hooks_are_removed_after_use_and_after_an_error(scorer, prompt):
    states = torch.zeros(len(prompt["positions"]), 32)
    scorer.score(prompt["ids"], replace_states(scorer.layers, 1, prompt["positions"], states))
    assert hook_count(scorer) == 0
    with pytest.raises(RuntimeError):
        with replace_states(scorer.layers, 1, prompt["positions"], states):
            raise RuntimeError("something broke")
    assert hook_count(scorer) == 0
    with pytest.raises(Exception):  # wrong width: the error happens inside the hook
        scorer.score(prompt["ids"], replace_states(scorer.layers, 1, prompt["positions"], states[:, :5]))
    assert hook_count(scorer) == 0


def test_layers_that_return_a_tuple():
    class Tuple(torch.nn.Module):
        def forward(self, x):
            return x * 2, "extra"
    layer = Tuple()
    with replace_states([layer], 0, [1], torch.full((1, 3), 7.0)):
        out, extra = layer(torch.ones(1, 2, 3))
    assert extra == "extra" and out[0, 0].tolist() == [2, 2, 2] and out[0, 1].tolist() == [7, 7, 7]
