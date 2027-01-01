# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Offloaded entries on another accelerator must return their outputs (#6558).

``simple_dispatch_model`` gives resident entries an ``AlignDevicesHook`` with
``io_same_device=True``. ``cpu>accel:N`` entries got a ``CpuOffload`` chain and
``disk>accel:N`` entries got per-leaf offload hooks; neither returned outputs
to the input device. Modules under the root rule carry no hook, so the layer
after an offloaded run received activations on ``accel:N`` and failed with a
device mismatch. ``CpuOffload`` also skipped moving its inputs once the module
was already onloaded (a one-module chain).
"""

from __future__ import annotations

import tempfile

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from gptqmodel.utils.model import simple_dispatch_model
from gptqmodel.weight_loader import Placement


_CHECKPOINT = "ModelCloud/Llama-3.2-1B-gptqmodel-ci-4bit"

requires_two_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="needs two CUDA devices",
)


def _tiny_llama() -> LlamaForCausalLM:
    config = LlamaConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=False,
    )
    torch.manual_seed(6558)
    return LlamaForCausalLM(config).to(torch.float16).eval()


def _logits(model, ids) -> torch.Tensor:
    with torch.inference_mode():
        return model(ids).logits.float().cpu()


@requires_two_cuda
@pytest.mark.parametrize(
    "offloaded",
    [
        ["model.layers.1", "model.layers.2"],  # a chain of two
        ["model.layers.1"],  # a chain of one stays onloaded after its forward
    ],
)
def test_cpu_offload_on_other_device_returns_outputs(offloaded):
    ids = torch.randint(0, 256, (2, 8), generator=torch.Generator().manual_seed(1))
    reference = _tiny_llama().to("cuda:0")
    expected = _logits(reference, ids.to("cuda:0"))
    state = {key: value.detach().cpu() for key, value in reference.state_dict().items()}
    del reference

    model = _tiny_llama()
    model.load_state_dict(state)
    # The loader leaves root-rule modules on their device before dispatch.
    model.to("cuda:0")
    rules = {"": "cuda:0", **dict.fromkeys(offloaded, "cpu>cuda:1")}
    model = simple_dispatch_model(model, Placement(rules))

    # The trigger: the offloaded layers execute on cuda:1 while their
    # neighbours stay on cuda:0 behind the root rule (no hook of their own).
    assert model.hf_device_map[offloaded[0]] == "cpu"
    assert getattr(model.model.layers[3], "_placement_hook", None) is None

    seen = {}

    def record_input_device(module, args):
        seen.setdefault("device", args[0].device)

    handle = model.model.layers[1].self_attn.q_proj.register_forward_pre_hook(record_input_device)
    try:
        for _ in range(2):  # the second call reuses an already onloaded module
            actual = _logits(model, ids.to("cuda:0"))
            torch.testing.assert_close(actual, expected, rtol=0, atol=1e-2)
    finally:
        handle.remove()
    assert seen["device"] == torch.device("cuda:1")


@requires_two_cuda
@pytest.mark.parametrize("storage", ["cpu", "disk"])
def test_quantized_offload_on_other_device_generates(storage):
    from gptqmodel import GPTQModel, PlacementConfig

    reference = GPTQModel.load(_CHECKPOINT, placement=PlacementConfig(device="cuda:0"))
    tokenizer = reference.tokenizer
    encoded = tokenizer(["The capital of France is"], return_tensors="pt")
    with torch.inference_mode():
        expected = reference.model(**encoded.to("cuda:0")).logits.float().cpu()
    expected_tokens = reference.generate(**encoded, max_new_tokens=6, do_sample=False).cpu()
    del reference
    torch.cuda.empty_cache()

    with tempfile.TemporaryDirectory() as offload_dir:
        model = GPTQModel.load(
            _CHECKPOINT,
            placement=PlacementConfig(plan=Placement({"": "accel:0", "model.layers.[2:10]": f"{storage}>accel:1"}, offload_dir=offload_dir)),
        )
        assert model.model.hf_device_map["model.layers.2"] == storage
        with torch.inference_mode():
            actual = model.model(**encoded.to("cuda:0")).logits.float().cpu()
        tokens = model.generate(**encoded, max_new_tokens=6, do_sample=False).cpu()
        del model

    # Offloaded layers run a non-Marlin kernel, so allow a few BF16 ulps.
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=0.25)
    assert torch.equal(actual.argmax(-1), expected.argmax(-1))
    assert torch.equal(tokens, expected_tokens)
