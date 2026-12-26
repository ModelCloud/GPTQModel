# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""CPU metadata transaction checks; numeric carriers are covered on GB10."""

from types import SimpleNamespace

import pytest
import torch

from gptqmodel.models.base import BaseQModel
from gptqmodel.nn_modules.qlinear import w4a_boundary
from gptqmodel.nn_modules.qlinear.w4a_activation import W4AActivation
from gptqmodel.quantization import activation_calibration as calibration
from gptqmodel.quantization.config import QuantizeConfig


def _fixture(monkeypatch, query_name="q"):
    canonical = query_name == "q"
    out_name = "out" if canonical else "o_proj"
    down_name = "down" if canonical else "down_proj"

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn, self.mlp = torch.nn.Module(), torch.nn.Module()
            query = torch.nn.Module()
            query.register_buffer("qweight", torch.zeros(1, dtype=torch.int32))
            self.self_attn.add_module(query_name, query)
            self.self_attn.add_module(out_name, torch.nn.Module())
            self.mlp.add_module(down_name, torch.nn.Module())

        def forward(self, hidden, **_kwargs):
            value = hidden.codes if isinstance(hidden, W4AActivation) else hidden
            for owner, name, _key in specs:
                value = getattr(owner, f"_w4a_{name}_quantizer")(
                    value, "w4a_nvfp4", recipe="least_squares").codes
            return W4AActivation("w4a_nvfp4", value, torch.ones(1), tuple(value.shape), torch.bfloat16)

    layer = Layer()
    specs = list(w4a_boundary.llama_nvfp4_boundaries([layer], [True]))
    for owner, name, key in specs:
        owner.add_module(f"_w4a_{name}_quantizer", w4a_boundary.NVFP4BoundaryQuantizer(key, "cpu"))
    core = SimpleNamespace(model=SimpleNamespace(layers=[layer]), config=SimpleNamespace(), training=False,
                           _w4a_stream_mode="w4a_nvfp4", _w4a_stream_fused_norms=True,
                           _w4a_stream_recipe="least_squares", _w4a_stream_global_scales=None)
    # The placeholder carrier exercises the metadata transaction only. It
    # deliberately does not claim to represent hardware numeric encoding.
    monkeypatch.setattr(w4a_boundary, "pack_activation", lambda x, mode, **kwargs:
                        W4AActivation(mode, x, torch.ones(1), tuple(x.shape), torch.bfloat16,
                                       global_scale=kwargs.get("global_scale")))
    monkeypatch.setattr(calibration, "_capture_inputs", lambda _core, _samples:
                        [calibration._LayerSample(torch.ones(2, 128), {})])
    qcfg = QuantizeConfig(bits=4, group_size=128, sym=True, desc_act=False, rotation="hadamard",
                          activation={"mode": "w4a_nvfp4", "recipe": "least_squares"})
    return core, qcfg, specs


def test_native_llama_calibration_reads_canonical_token_embedding():
    from gptqmodel.models.ports.native.llama.configuration_llama import LlamaConfig
    from gptqmodel.models.ports.native.llama.modeling_llama import LlamaForCausalLM

    core = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=128,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=4,
            max_position_embeddings=128,
        )
    ).eval()
    ids = torch.tensor([7, 11, 29])
    assert core.get_input_embeddings() is core.model.token_embedding

    with torch.inference_mode():
        expected = core.model.token_embedding(ids.unsqueeze(0))
        (captured,) = calibration._capture_inputs(core, [ids])
        torch.testing.assert_close(captured.hidden, expected, rtol=0, atol=0)

        # With no installed producers, measurement still forwards the actual
        # native model and returns an empty report.
        forwarded = []
        handle = core.model.register_forward_pre_hook(
            lambda _module, _args, kwargs: forwarded.append(kwargs["input_ids"].clone()),
            with_kwargs=True,
        )
        try:
            assert calibration.measure_nvfp4_producers(core, [ids]) == {}
        finally:
            handle.remove()
    assert len(forwarded) == 1
    assert torch.equal(forwarded[0], ids.unsqueeze(0))


@pytest.mark.parametrize("query_name", ["q", "q_proj"])
def test_public_api_updates_serializable_config_and_hf_metadata(monkeypatch, tmp_path, query_name):
    core, qcfg, _specs = _fixture(monkeypatch, query_name=query_name)
    wrapper = SimpleNamespace(model=core, quantize_config=qcfg, quantized=True)
    report = BaseQModel.calibrate_activations(wrapper, [torch.arange(2)])
    assert len(report["global_scales"]) == 5
    canonical = query_name == "q"
    assert set(report["global_scales"]) == {
        "model.layers.0.input",
        f"model.layers.0.self_attn.{'out' if canonical else 'o_proj'}.input",
        "model.layers.0.post_attention_residual",
        f"model.layers.0.mlp.{'down' if canonical else 'down_proj'}.input",
        "model.layers.0.output",
    }
    assert qcfg.activation_global_scales == core._w4a_stream_global_scales == report["global_scales"]
    assert core.config.quantization_config["activation"] == qcfg.activation
    qcfg.save_pretrained(str(tmp_path))
    loaded = QuantizeConfig.from_pretrained(str(tmp_path))
    assert loaded.activation_global_scales == report["global_scales"]


@pytest.mark.parametrize("existing_hf_policy", [False, True])
def test_failed_config_commit_restores_runtime_and_metadata(monkeypatch, existing_hf_policy):
    core, qcfg, specs = _fixture(monkeypatch)
    previous = qcfg.activation
    hf_previous = {"previous": "policy"}
    if existing_hf_policy:
        core.config.quantization_config = hf_previous
    def reject(_payload):
        raise ValueError("deliberate config rejection")
    monkeypatch.setattr(type(qcfg), "from_quant_config", staticmethod(reject))
    with pytest.raises(ValueError, match="deliberate"):
        calibration.calibrate_nvfp4_producers(core, [torch.arange(2)], quantize_config=qcfg)
    assert qcfg.activation is previous
    assert core._w4a_stream_global_scales is None
    if existing_hf_policy:
        assert core.config.quantization_config is hf_previous
    else:
        assert not hasattr(core.config, "quantization_config")
    for owner, name, _key in specs:
        module = getattr(owner, f"_w4a_{name}_quantizer")
        assert not module.calibrated and module.observer is None
        assert module.global_scale.item() == 1


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_observation_rolls_back_all_producers_and_metadata(monkeypatch, bad_value):
    core, qcfg, specs = _fixture(monkeypatch)
    previous = qcfg.activation
    good_sample = torch.full((2, 128), 3.0)
    bad_sample = torch.full((2, 128), 2.0)
    bad_sample[0, 5] = bad_value
    monkeypatch.setattr(
        calibration,
        "_capture_inputs",
        lambda _core, _samples: [
            calibration._LayerSample(good_sample.clone(), {}),
            calibration._LayerSample(bad_sample.clone(), {}),
            calibration._LayerSample(good_sample.clone(), {}),
        ],
    )
    with pytest.raises(ValueError, match="finite"):
        calibration.calibrate_nvfp4_producers(
            core, [torch.arange(2), torch.arange(2), torch.arange(2)], quantize_config=qcfg
        )
    assert qcfg.activation is previous
    assert core._w4a_stream_global_scales is None
    assert not hasattr(core.config, "quantization_config")
    for owner, name, _key in specs:
        module = getattr(owner, f"_w4a_{name}_quantizer")
        assert not module.calibrated and module.observer is None
        assert module.global_scale.item() == 1


@pytest.mark.parametrize("override", [
    {"recipe": "nvidia"},
    {"attention": {"mode": "w4afp8"}},
    {"attention": {"mode": "w4a_nvfp4", "recipe": "nvidia"}},
    {"mlp": {"mode": "w4afp8", "layers": [0]}},
])
def test_mismatched_save_policy_fails_before_observing(monkeypatch, override):
    core, qcfg, specs = _fixture(monkeypatch)
    qcfg.activation.update(override)
    with pytest.raises(ValueError, match="save configuration"):
        calibration.calibrate_nvfp4_producers(core, [torch.arange(2)], quantize_config=qcfg)
    assert all(not getattr(owner, f"_w4a_{name}_quantizer").calibrated for owner, name, _key in specs)


@pytest.mark.parametrize("recipe", ["nvidia_headroom", "least_squares_headroom"])
def test_attention_headroom_rejected_before_producer_calibration(monkeypatch, recipe):
    core, qcfg, specs = _fixture(monkeypatch)
    core._w4a_stream_attention_mode = "w4a_nvfp4"
    core._w4a_stream_attention_recipe = recipe
    qcfg.activation["attention"] = {"mode": "w4a_nvfp4", "recipe": recipe}

    def unexpected_capture(*_args):
        pytest.fail("Headroom policy must be rejected before capturing or mutating scales")

    monkeypatch.setattr(calibration, "_capture_inputs", unexpected_capture)
    with pytest.raises(ValueError, match="headroom"):
        calibration.calibrate_nvfp4_producers(core, [torch.arange(2)], quantize_config=qcfg)
    assert core._w4a_stream_global_scales is None
    for owner, name, _key in specs:
        producer = getattr(owner, f"_w4a_{name}_quantizer")
        assert not producer.calibrated and producer.observer is None


def test_public_api_requires_quantized_weights():
    with pytest.raises(ValueError, match="already quantized"):
        BaseQModel.calibrate_activations(SimpleNamespace(quantized=False), [torch.arange(2)])


def test_calibration_export_preserves_mixed_sub_policies(tmp_path):
    """The export CLI must keep attention/MLP sub-policies while fitting scales.

    Replacing the whole activation dict with an all-NVFP4 policy made reload
    expect producer scales that calibration never fitted.
    """
    import json

    from tests.models.w4a_nvfp4_calibrate import export_view

    source = tmp_path / "source"
    source.mkdir()
    (source / "model.safetensors").write_bytes(b"native-weight-fixture")
    config = {
        "bits": 4, "group_size": 128, "sym": True, "desc_act": False,
        "pack_dtype": "int32", "quant_method": "gptq", "rotation": "hadamard",
        "activation": {
            "mode": "w4a_nvfp4", "recipe": "least_squares",
            "attention": {"mode": "w4afp8"},
            "mlp": {"mode": "w4afp8", "layers": [0]},
        },
    }
    (source / "quantize_config.json").write_text(json.dumps(config))
    (source / "config.json").write_text(json.dumps({"model_type": "llama"}))
    scales = {"model.layers.0.output": .0123, "model.layers.1.output": .0456}
    output = tmp_path / "output"
    export_view(source, output, None, scales, "least_squares")
    exported = json.loads((output / "quantize_config.json").read_text())
    activation = exported["activation"]
    assert activation["attention"] == {"mode": "w4afp8"}
    assert activation["mlp"] == {"mode": "w4afp8", "layers": [0]}
    assert activation["global_scales"] == scales
    # The exported metadata must round-trip into the same mixed policy the
    # runtime installer resolves, without inventing extra NVFP4 producers.
    reloaded = QuantizeConfig.from_quant_config(exported)
    assert reloaded.activation_attention_mode == "w4afp8"
    assert reloaded.activation_attention_recipe is None
    assert reloaded.activation_mlp_fp8_layers == (0,)
