# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Exact checkpoint ownership and AWQ scale-fold/consumer tests on real InternLM2."""

import pytest
import torch
from awq_neutrality import assert_awq_folds_neutral

from gptqmodel.looper.awq_processor import AWQProcessor
from gptqmodel.looper.loop_processor import CalibrationConfig
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.definitions.internlm2 import InternLM2QModel
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.ports.internlm2 import InternLM2Config, InternLM2ForCausalLM
from gptqmodel.quantization import QuantizeConfig
from gptqmodel.quantization.config import AWQConfig
from gptqmodel.utils.load_policy import PlacementConfig


LINEARS = {"self_attn.fused_qkv", "self_attn.out", "mlp.gate", "mlp.up", "mlp.down"}
NORMS = {"input_layernorm", "ffn_norm"}


def build(heads, bias, device="cpu"):
    c = InternLM2Config(
        vocab_size=48, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=heads, bias=bias,
    )
    with torch.device(device):
        model = InternLM2ForCausalLM(c).eval()
    _convert_model_with_defuser(InternLM2QModel, model, cleanup_original=False)
    return model, InternLM2QModel(model=model, quantized=False, quantize_config=QuantizeConfig())


@pytest.mark.parametrize("heads,bias,device", [(1, True, "meta"), (2, False, "cpu"), (4, True, "cpu")])
def test_checkpoint_weights_exactly_owned_by_live_plan(heads, bias, device):
    model, wrapper = build(heads, bias, device)
    assert MODEL_MAP["internlm2"] is InternLM2QModel
    assert wrapper.lm_head == "output"
    expected = {"model.token_embedding.weight", "model.norm.weight", "output.weight"}
    plan = wrapper.module_plan()
    for i, layer in enumerate(model.model.layers):
        prefix = f"model.layers.{i}."
        keys = {name + ".weight" for name in LINEARS | NORMS}
        if bias:
            keys |= {"self_attn.fused_qkv.bias", "self_attn.out.bias"}
        assert set(layer.state_dict()) == keys
        expected |= {prefix + key for key in keys}
        for key in keys:
            owner = key.rsplit(".", 1)[0]
            spec = plan.find(owner)
            assert spec is not None and layer.get_submodule(owner) is not None
            assert spec.quantize == (owner in LINEARS)
            if owner in NORMS:
                assert "!" in spec.flags
        assert layer.self_attn.fused_qkv.weight.shape == ((4 + 2 * heads) * 8, 32)
    assert set(model.state_dict()) == expected
    for method in ("gptq", "awq"):
        qcfg = QuantizeConfig() if method == "gptq" else AWQConfig()
        blocks = wrapper.simple_layer_modules(model.config, qcfg)
        assert blocks == [["self_attn.fused_qkv"], ["self_attn.out"], ["mlp.gate", "mlp.up"], ["mlp.down"]]
        assert {x for b in blocks for x in b} == LINEARS
    for invalid in ("self_attn.fused_qkv_copy", "self_attn.fused_qkv.undeclared", "not_self_attn.out"):
        assert plan.find(invalid) is None


@pytest.mark.parametrize("heads,bias", [(1, True), (4, False)])
def test_awq_quantizes_every_native_linear_with_norm_folds(monkeypatch, heads, bias):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(57)
        model, wrapper = build(heads, bias)
        layer = model.model.layers[0]
        before = {k: v.detach().clone() for k, v in layer.state_dict().items()}
        processor = AWQProcessor(
            tokenizer=None, qcfg=AWQConfig(placement=PlacementConfig(device="cpu"), group_size=8, fallback=None),
            calibration=CalibrationConfig(), gptq_model=wrapper, model=model, calculate_w_wq_diff=False,
        )
        processor.draw_progress = lambda *args, **kwargs: None
        processor.log_new_row = lambda *args, **kwargs: None
        state = processor._get_layer_state(0)
        state.layer_module = layer
        state.modules = {
            name: NamedModule(layer.get_submodule(name), name, f"model.layers.0.{name}", 0) for name in sorted(LINEARS)
        }
        processor._feature_task_names = set()
        processor._awq_feature_kwargs = {}
        processor.apply_clip = False
        features = {name: torch.randn(8, named.module.in_features) for name, named in state.modules.items()}
        monkeypatch.setattr(processor, "_layer_input_features", lambda state: features)
        processor._quantize_layer(0, state)
        assert state.quantized
        for name, named in state.modules.items():
            assert "q_scales" in named.state and "q_zeros" in named.state and "wq" in named.state
            assert (named.module.weight != before[name + ".weight"]).any()
            assert torch.isfinite(named.module.weight).all()
        # Both RMSNorm gains absorbed the scale searched for the packed wqkv and w1/w3 groups.
        for name in NORMS:
            assert not torch.equal(layer.get_submodule(name).weight, before[name + ".weight"])
        assert torch.isfinite(model(torch.tensor([[1, 5, 7]]), use_cache=False).logits).all()
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize("heads,bias", [(2, False), (4, True)])
def test_awq_scale_folds_preserve_real_layer_output(heads, bias):
    # wqkv packs KV-group-interleaved q/k/v rows, but a norm fold only scales its
    # input columns, so the packing order is irrelevant. wqkv -> wo has no
    # width-matching fold and is filtered out.
    torch.manual_seed(57)
    model, _ = build(heads, bias)
    with torch.no_grad():
        for name, value in model.named_parameters():
            if "norm" in name:
                value.uniform_(0.6, 1.4)
    ids = torch.tensor([[1, 4, 7, 8, 9, 5, 3, 6]])

    def forward():
        return model(ids, use_cache=False).logits

    for layer in model.model.layers:
        checked = assert_awq_folds_neutral(InternLM2QModel, model, layer, forward)
        assert {source: targets for source, targets, _ in checked} == {
            "input_layernorm": ["self_attn.fused_qkv"],
            "ffn_norm": ["mlp.gate", "mlp.up"],
            "mlp.up": ["mlp.down"],
        }


def test_published_input_norm_round_trip():
    from gptqmodel_torch.internlm2 import StandaloneInternLM2

    runtime = "model.layers.1.input_layernorm.weight"
    released = "model.layers.1.attention_norm.weight"
    assert InternLM2QModel.checkpoint_key_for_load(released) == runtime
    assert InternLM2QModel.checkpoint_key_for_save(runtime) == released
    assert StandaloneInternLM2.checkpoint_export_key(runtime) == released
