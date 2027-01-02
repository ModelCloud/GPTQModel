# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""``model.to()`` after a split placement must move the hooks with the weights (#9685)."""

from __future__ import annotations

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from gptqmodel import GPTQModel, PlacementConfig
from gptqmodel.weight_loader import AlignDevicesHook
from tests.tiny_tokenizer import write_tiny_tokenizer


requires_three_cuda = pytest.mark.skipif(
    torch.cuda.device_count() < 3,
    reason="needs three CUDA devices: source cuda:0, split cuda:1, destination cuda:2",
)


def _tiny_dense(path):
    config = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=False,
    )
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    LlamaForCausalLM(config).save_pretrained(path)
    write_tiny_tokenizer(path, vocab_size=128)
    return path


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    return _tiny_dense(tmp_path_factory.mktemp("move_hooks_9685") / "dense")


@requires_three_cuda
def test_move_after_split_placement_retargets_every_hook(checkpoint):
    model = GPTQModel.load(
        str(checkpoint),
        placement=PlacementConfig(plan={"": "cuda:0", "model.layers.1": "cuda:1", "model.norm": "cuda:1"}),
    )
    layers = dict(model.model.named_modules())
    assert {parameter.device for parameter in layers["model.layers.1"].parameters()} == {
        torch.device("cuda:1")
    }

    assert not model.model.placement_traits.single_device
    model.to("cuda:2")
    target = torch.device("cuda:2")
    assert model.model.placement_traits.execution_devices == frozenset({str(target)})
    assert model.model.placement_traits.single_device

    for name, parameter in model.model.named_parameters():
        assert parameter.device == target, name
    for name, buffer in model.model.named_buffers():
        assert buffer.device == target, name
    for name, module in model.model.named_modules():
        hook = getattr(module, "_placement_hook", None)
        if isinstance(hook, AlignDevicesHook) and not hook.offload:
            assert hook.execution_device == target, name

    out = model.model(input_ids=torch.tensor([[1, 2, 3]], device=target))
    assert out.logits.device == target


@requires_three_cuda
def test_move_rejects_offloaded_hooks_before_mutating(checkpoint):
    model = GPTQModel.load(
        str(checkpoint),
        placement=PlacementConfig(plan={"": "cuda:0", "model.layers.1": "cpu>cuda:0"}),
    )
    before = {name: parameter.device for name, parameter in model.model.named_parameters()}

    with pytest.raises(RuntimeError, match="cpu> / disk>"):
        model.to("cuda:2")

    after = {name: parameter.device for name, parameter in model.model.named_parameters()}
    assert after == before
