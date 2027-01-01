# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Falcon-H1's parallel norm branches must still be AWQ-scaled (#4741).

`input_layernorm` feeds attention and the Mamba mixer in parallel, so its
scaling group is `[q, k, v, mamba.in_proj]`. The group's replay
boundary used to be `self_attn`, and `_validate_scale_group` rejected the whole
group because `mamba.in_proj` lives in the sibling `mamba` branch. Every layer
then fell back to plain quantization, so an "AWQ" Falcon-H1 checkpoint had RTN
q/k/v and RTN `mamba.in_proj`.

The replay input is the post-norm activation, so the decoder layer cannot be
the boundary (it would apply the norm twice). The group is now split: the
members the boundary covers are scored, and the sibling-branch member is
fold-only. The norm is divided once for all of its consumers, so the same
folded scale is correct for every member.
"""

import logging

import pytest
import torch
from eager_ssm_kernels import eager_torch_ssm_kernels
from safetensors.torch import load_file
from test_awq_scaling_groups import _BASE_CONFIG, _features, _field_names, _tiny_model
from transformers import AutoConfig, AutoModelForCausalLM

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, OffloadConfig
from gptqmodel.looper.awq_processor import AWQProcessor
from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.quantization.awq.utils.module import get_op_name
from gptqmodel.quantization.config import AWQConfig
from gptqmodel.utils.load_policy import PlacementConfig
from tests.tiny_tokenizer import write_tiny_tokenizer


def _falcon_h1_groups(layer, qmodel, tree):
    plan = ModulePlan.from_tree(tree)
    return qmodel.awq_get_modules_for_scaling(layer, _features(layer, plan), {})


def test_parallel_branch_group_scores_only_the_replay_boundary():
    """The merged norm group searches `self_attn` and folds `mamba.in_proj`."""

    _, qmodel, layers, tree = _tiny_model("falcon_h1")
    layer = layers[0]
    nodes = _falcon_h1_groups(layer, qmodel, tree)

    by_prev = {}
    for node in nodes:
        prev_op = node.get("prev_op")
        if prev_op is not None:
            by_prev[get_op_name(layer, prev_op)] = node

    group = by_prev["input_layernorm"]
    members = [get_op_name(layer, module) for module in group["layers"]]
    assert set(members) == {
        "self_attn.q",
        "self_attn.k",
        "self_attn.v",
        "mamba.in_proj",
    }
    assert group["_awq_allow_outside_fold"] is True, (
        "the group spans sibling branches, so the outside member must be fold-only"
    )
    scored = {get_op_name(layer, module) for module in group["_awq_search_layers"]}
    assert scored == {"self_attn.q", "self_attn.k", "self_attn.v"}
    assert "mamba.in_proj" not in scored
    # The Mamba SSM between `conv1d` and `out_proj` is not homogeneous, so a
    # `conv1d -> out_proj` group must not be built at all.
    assert "mamba.conv1d" not in by_prev


def _tiny_falcon_h1_checkpoint(directory):
    directory.mkdir(parents=True, exist_ok=True)
    base = AutoConfig.for_model("falcon_h1")
    fields = _field_names(base)
    kwargs = {key: value for key, value in _BASE_CONFIG.items() if key in fields}
    config = AutoConfig.for_model("falcon_h1", **kwargs)
    torch.manual_seed(0)
    AutoModelForCausalLM.from_config(config).eval().save_pretrained(directory)
    # #6386 rejects a tokenizer that cannot encode ordinary text; an untrained
    # `WordLevel` vocabulary is empty and therefore unusable.
    write_tiny_tokenizer(directory, vocab_size=config.vocab_size)
    assert MODEL_MAP["falcon_h1"] is not None


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_falcon_h1_checkpoint_load_preserves_fp32_a_log(tmp_path, dtype):
    _tiny_falcon_h1_checkpoint(tmp_path)
    checkpoint = load_file(tmp_path / "model.safetensors")
    transitions = {name: weight for name, weight in checkpoint.items() if name.endswith(".mamba.A_log")}
    assert transitions

    model = GPTQModel.load(
        str(tmp_path),
        quantization=AWQConfig(bits=4, group_size=32, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=False)),
        backend=BACKEND.TORCH,
        dtypes=DtypeConfig(compute=dtype),
    )
    for name, weight in transitions.items():
        parameter = model.model.get_parameter(name)
        assert parameter.dtype == torch.float32
        torch.testing.assert_close(parameter, weight, rtol=0, atol=0)

    assert {
        parameter.dtype for name, parameter in model.model.named_parameters() if name not in transitions
    } == {dtype}


class _RecordHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


@pytest.mark.slow
def test_awq_scales_the_parallel_branch_instead_of_falling_back(tmp_path, monkeypatch):
    """No fallback, a split search, and a non-trivial scale for `mamba.in_proj`."""

    _tiny_falcon_h1_checkpoint(tmp_path / "source")
    handler = _RecordHandler()
    root = logging.getLogger()
    root.addHandler(handler)

    calls = []
    original = AWQProcessor._search_best_scale

    def spy(self, module, prev_op, layers, inp, **kwargs):
        result = original(self, module, prev_op, layers, inp, **kwargs)
        calls.append(
            {
                "prev": get_op_name(module, prev_op),
                "scored": [get_op_name(module, layer) for layer in layers],
                "folded": [
                    get_op_name(module, layer)
                    for layer in kwargs.get("fold_layers") or layers
                ],
                "allow_outside_fold": kwargs.get("allow_outside_fold", False),
                "scales": result[2],
            }
        )
        return result

    monkeypatch.setattr(AWQProcessor, "_search_best_scale", spy)

    model = GPTQModel.load(
        str(tmp_path / "source"),
        quantization=AWQConfig(bits=4, group_size=32, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=False)),
        backend=BACKEND.TORCH,
    )
    layer0 = model.model.model.layers[0]
    norm_before = layer0.input_layernorm.weight.detach().clone()
    calibration = [{"input_ids": torch.randint(0, 128, (1, 8))} for _ in range(2)]
    try:
        # The port module is imported while loading, so pin its CPU references
        # for the calibration forwards.
        with eager_torch_ssm_kernels():
            model.quantize(
                CalibrationConfig(dataset=calibration, batch_size=1, min_length=1),
                backend=BACKEND.TORCH,
            )
    finally:
        root.removeHandler(handler)

    fallbacks = [
        message
        for message in handler.messages
        if "plain-quantization fallback" in message and "input_layernorm" in message
    ]
    assert not fallbacks, fallbacks
    assert not any("mamba.conv1d" in message for message in handler.messages)

    groups = [call for call in calls if call["prev"] == "input_layernorm"]
    assert groups, "the input_layernorm scaling group never reached the search"
    for call in groups:
        assert call["allow_outside_fold"] is True
        assert "mamba.in_proj" in call["folded"]
        assert "mamba.in_proj" not in call["scored"]
        assert set(call["scored"]) == {
            "self_attn.q",
            "self_attn.k",
            "self_attn.v",
        }
        assert (call["scales"] - 1).abs().max() > 1e-3, "the search produced an all-ones scale"

    norm_after = layer0.input_layernorm.weight.detach()
    assert not torch.equal(norm_before, norm_after), "the fold never divided the norm gain"
