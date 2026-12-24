# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""PLaMo 3 public dense and plain-AWQ checkpoint round trips."""

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from gptqmodel import BACKEND, GPTQModel
from gptqmodel.models.definitions.plamo3 import Plamo3QModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.plamo3 import Plamo3ForCausalLM
from gptqmodel.quantization.config import AWQConfig, CalibrationConfig, GPTQConfig
from gptqmodel.weight_loader import Placement, safe_open
from tests.test_plamo3_local_port import runtime_to_reference_name, tiny_model


FIXTURES = Path(__file__).resolve().parents[1] / "gptqmodel/models/ports/plamo3"
PORT_FIXTURES = Path(__file__).resolve().parent / "fixtures/ports/plamo3"


def save_released(path):
    model = tiny_model()
    path.mkdir(parents=True)
    released = {runtime_to_reference_name(name): value.contiguous() for name, value in model.state_dict().items()}
    save_file(released, path / "model.safetensors")
    config = model.config.to_dict()
    config["architectures"] = ["Plamo3ForCausalLM"]
    (path / "config.json").write_text(json.dumps(config))
    for asset in ["tokenizer.jsonl", "tokenizer_config.json", "special_tokens_map.json"]:
        (path / asset).write_bytes((PORT_FIXTURES / asset).read_bytes())
    return model


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Two accelerators required for split placement")
def test_cached_forward_with_split_layer_placement(tmp_path):
    source = tmp_path / "source"
    dense = save_released(source)
    model = GPTQModel.load(
        str(source),
        placement=Placement({"": "accel:0", "model.layers.[2:]": "accel:1"}),
        dtype=torch.float32,
        attn_implementation="eager",
    ).model
    assert model.model.rotary_emb.full_attention_inv_freq.device == torch.device("cuda:0")
    assert model.model.layers[2].self_attn.fused_qkv.weight.device == torch.device("cuda:1")
    ids = torch.tensor([[3, 4, 5, 6, 7, 8, 9]])
    with torch.inference_mode():
        expected = dense(ids, use_cache=False).logits
        uncached = model(ids, use_cache=False).logits
        prefix = model(ids[:, :5], use_cache=True)
        suffix = model(ids[:, 5:], cache=prefix.cache, use_cache=True)
    torch.testing.assert_close(uncached.cpu(), expected, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(prefix.logits.cpu(), expected[:, :5], atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(suffix.logits.cpu(), expected[:, 5:], atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("offload", [False, True])
def test_public_dense_load_and_plain_awq_roundtrip(tmp_path, offload):
    from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear

    source = tmp_path / "source"
    reference = save_released(source)
    ids = torch.tensor([[3, 4, 5, 6, 7, 8]])
    with torch.inference_mode():
        expected = reference(ids, use_cache=False).logits
    dense = GPTQModel.load(str(source), device="cpu", dtype=torch.float32, attn_implementation="eager")
    assert dense.trust_remote_code is False
    assert type(dense.model).__name__ == "Plamo3ForCausalLM"
    assert dense.tokenizer("hello world", add_special_tokens=False)["input_ids"] == [273, 270, 274]
    with torch.inference_mode():
        torch.testing.assert_close(dense.model(ids, use_cache=False).logits, expected, atol=0, rtol=0)
    # Plain AWQ: no declared scale folds, all supported linears still packed.
    # offload=True exercises CheckpointSource and the released-key mapping;
    # offload=False exercises the direct dense-load path.
    loaded = GPTQModel.load(
        str(source),
        quantize_config=AWQConfig(
            device="cpu",
            group_size=16,
            fallback=None,
            offload_to_disk=offload,
            offload_to_disk_path=str(tmp_path / "offload"),
        ),
        backend=BACKEND.TORCH, dtype=torch.float16, attn_implementation="eager",
    )
    assert (loaded.checkpoint_source is not None) is offload
    if offload:
        from gptqmodel.weight_loader.source import materialize_all_meta_from_source

        materialize_all_meta_from_source(loaded.model, loaded.checkpoint_source)
    reference_state = reference.state_dict()
    loaded_state = loaded.model.state_dict()
    assert set(loaded_state) == set(reference_state)
    for key, value in loaded_state.items():
        torch.testing.assert_close(value, reference_state[key].to(value), atol=0, rtol=0)
    calibration = [
        {"input_ids": torch.tensor([[3, 4, 5, 6, 7, 8, 3, 4]]), "attention_mask": torch.ones(1, 8, dtype=torch.long)}
        for _ in range(2)
    ]
    loaded.quantize(
        CalibrationConfig(dataset=calibration, batch_size=1, min_length=1, sort="desc"), backend=BACKEND.TORCH
    )
    packed = {name for name, module in loaded.model.named_modules() if isinstance(module, AwqTorchLinear)}
    expected_packed = {
        f"model.layers.{layer}.{owner}"
        for layer in range(4)
        for owner in ["self_attn.fused_qkv", "self_attn.out", "mlp.fused_gate_up", "mlp.down"]
    }
    assert packed == expected_packed
    for layer in loaded.model.model.layers:
        assert loaded.awq_fold_declarations(layer) == []
    assert loaded.model.model.layers[0].self_attn.fused_qkv.node_name == "fused_qkv"
    assert loaded.model.model.layers[0].self_attn.fused_qkv.node_path == ".text.layer.0.attention.fused_qkv"
    assert loaded.model.model.layers[0].mlp.fused_gate_up.node_path == ".text.layer.0.mlp.fused_gate_up"
    with torch.inference_mode():
        logits = loaded.model(**calibration[0], use_cache=False).logits
    assert logits.isfinite().all()
    # The generic fusion executor must find no eligible sibling projections in
    # PLaMo 3's already-fused qkv/gate_up layout, even if a config is forced.
    from gptqmodel.models.fusable import FusableConfig, LlamaFusableConfig

    assert Plamo3QModel.fusable is None
    with pytest.raises(ValueError, match="not fusable"):
        loaded.fuse()
    original_fusable = Plamo3QModel.fusable
    Plamo3QModel.fusable = FusableConfig(("plamo3",)).merge(LlamaFusableConfig())
    try:
        plan = loaded.fuse()
        plan_info = plan.to_dict()
        assert plan_info["groups"] and all(not item["enabled"] for item in plan_info["groups"])
        assert all("exactly one distinct declared projection" in item["reason"] for item in plan_info["groups"])
        assert plan_info["fused_calls"] == 0
        with torch.inference_mode():
            torch.testing.assert_close(
                loaded.model(**calibration[0], use_cache=False).logits, logits, atol=0, rtol=0
            )
        assert loaded.fuse(False) is None
    finally:
        Plamo3QModel.fusable = original_fusable
    state = {key: value.clone() for key, value in loaded.model.state_dict().items()}
    stored_keys = {name for name in state if not name.endswith(".qzeros_format")}
    for cycle in range(2):
        destination = tmp_path / f"packed{cycle}"
        loaded.save_quantized(str(destination))
        assert list(destination.glob("*.safetensors")) and not list(destination.glob("*.bin"))
        checkpoint = destination / "model.safetensors"
        with safe_open(str(checkpoint), framework="pt", device="cpu") as reader:
            assert "model.layers.0.self_attn.fused_qkv.qweight" in reader.keys()
            assert "model.layers.0.input_layernorm.weight" in reader.keys()
            assert set(reader.keys()) == stored_keys
            metadata = reader.metadata()
        if offload and cycle == 0:
            released = {runtime_to_reference_name(name): state[name].contiguous() for name in stored_keys}
            save_file(released, checkpoint, metadata=metadata)
        loaded = GPTQModel.load(
            str(destination), backend=BACKEND.TORCH, device="cpu", dtype=torch.float16, attn_implementation="eager"
        )
        assert {
            name for name, module in loaded.model.named_modules() if isinstance(module, AwqTorchLinear)
        } == expected_packed
        assert loaded.model.model.layers[0].self_attn.fused_qkv.node_name == "fused_qkv"
        assert loaded.model.model.layers[0].self_attn.fused_qkv.node_path == ".text.layer.0.attention.fused_qkv"
        actual = loaded.model.state_dict()
        assert set(actual) == set(state)
        for key, value in state.items():
            torch.testing.assert_close(actual[key], value, atol=0, rtol=0)
        with torch.inference_mode():
            torch.testing.assert_close(
                loaded.model(**calibration[0], use_cache=False).logits, logits, atol=0, rtol=0
            )


@pytest.mark.parametrize("method", ["gptq", "awq"])
def test_public_gptq_and_plain_awq_roundtrip(tmp_path, method):
    from gptqmodel.nn_modules.qlinear import BaseQuantLinear
    from gptqmodel.nn_modules.qlinear.torch import TorchLinear
    from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear

    source = tmp_path / "source"
    reference = save_released(source)
    ids = torch.tensor([[3, 4, 5, 6, 7, 8]])
    calibration = [
        {
            "input_ids": torch.tensor([[3, 4, 5, 6, 7, 8, 3, 4]]),
            "attention_mask": torch.ones(1, 8, dtype=torch.long),
        }
        for _ in range(2)
    ]
    with torch.inference_mode():
        dense_logits = reference(ids, use_cache=False).logits
        dense_generate = reference.generate(
            ids, max_new_tokens=3, do_sample=False, eos_token_id=None
        )
    assert dense_logits.isfinite().all()

    qcfg = (
        GPTQConfig(device="cpu", bits=4, group_size=16, offload_to_disk=False)
        if method == "gptq"
        else AWQConfig(
            device="cpu", bits=4, group_size=16, fallback=None, offload_to_disk=False
        )
    )
    wrapper = GPTQModel.load(
        str(source),
        quantize_config=qcfg,
        backend=BACKEND.TORCH,
        dtype=torch.float16,
        attn_implementation="eager",
    )
    assert type(wrapper.model) is Plamo3ForCausalLM

    plan = ModulePlan.from_tree(Plamo3QModel.module_tree)
    expected_packed = {
        f"model.layers.{layer}.{owner}"
        for layer in range(4)
        for owner in (
            "self_attn.fused_qkv",
            "self_attn.out",
            "mlp.fused_gate_up",
            "mlp.down",
        )
    }
    expected_excluded = {
        f"model.layers.{layer}.{owner}"
        for layer in range(4)
        for owner in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
            "self_attn.q_norm",
            "self_attn.k_norm",
        )
    }
    for owner in ("self_attn.fused_qkv", "self_attn.out", "mlp.fused_gate_up", "mlp.down"):
        spec = plan.find(owner)
        assert spec is not None and spec.quantize
    for owner in (
        "input_layernorm",
        "post_attention_layernorm",
        "pre_feedforward_layernorm",
        "post_feedforward_layernorm",
        "self_attn.q_norm",
        "self_attn.k_norm",
    ):
        spec = plan.find(owner)
        assert spec is not None and not spec.quantize

    captured = {index: [] for index in range(4)}
    handles = []

    def make_hook(index):
        def hook(_module, _args, kwargs):
            position_embeddings = kwargs.get("position_embeddings")
            assert isinstance(position_embeddings, tuple) and len(position_embeddings) == 2
            for tensor in position_embeddings:
                assert tensor.shape[0] == 1
                assert tensor.shape[1] == 8
                assert tensor.shape[-1] == wrapper.model.config.head_dim
            captured[index].append(tuple(tensor.clone() for tensor in position_embeddings))

        return hook

    for index, layer in enumerate(wrapper.model.model.layers):
        handles.append(
            layer.register_forward_pre_hook(make_hook(index), with_kwargs=True)
        )
    try:
        wrapper.quantize(
            CalibrationConfig(
                dataset=calibration, batch_size=1, min_length=1, sort="desc"
            ),
            backend=BACKEND.TORCH,
        )
    finally:
        for handle in handles:
            handle.remove()

    for index in range(4):
        assert len(captured[index]) >= len(calibration)
    assert any(
        not torch.equal(sliding, full)
        for sliding, full in zip(captured[0][0], captured[1][0])
    )

    expected_type = TorchLinear if method == "gptq" else AwqTorchLinear
    packed = {
        name: type(module)
        for name, module in wrapper.model.named_modules()
        if isinstance(module, BaseQuantLinear)
    }
    assert set(packed) == expected_packed
    assert len(packed) == 16
    assert set(packed.values()) == {expected_type}

    for layer in wrapper.model.model.layers:
        assert wrapper.awq_fold_declarations(layer) == []
        assert Plamo3QModel.awq_fold_declarations(wrapper, layer) == []

    state = wrapper.model.state_dict()
    for path in expected_packed:
        assert f"{path}.qweight" in state
        assert f"{path}.weight" not in state
    for path in expected_excluded:
        assert f"{path}.weight" in state
        assert f"{path}.qweight" not in state
    for path in ("model.token_embedding", "model.final_layernorm", "lm_head"):
        assert f"{path}.weight" in state
        assert f"{path}.qweight" not in state

    with torch.inference_mode():
        logits = wrapper.model(**calibration[0], use_cache=False).logits
        generated = wrapper.model.generate(
            ids, max_new_tokens=3, do_sample=False, eos_token_id=None
        )
    assert logits.isfinite().all()
    assert generated.shape == dense_generate.shape

    saved_state = {key: value.clone() for key, value in state.items()}
    destination = tmp_path / f"quantized-{method}"
    wrapper.save_quantized(str(destination))
    assert list(destination.glob("*.safetensors"))
    assert not list(destination.glob("*.bin"))
    assert not list(destination.glob("*.pt"))
    assert not list(destination.glob("*.pth"))
    with safe_open(
        str(destination / "model.safetensors"), framework="pt", device="cpu"
    ) as reader:
        keys = set(reader.keys())
    assert "model.layers.0.self_attn.fused_qkv.qweight" in keys
    assert "model.layers.0.input_layernorm.weight" in keys

    reloaded = GPTQModel.load(
        str(destination),
        backend=BACKEND.TORCH,
        device="cpu",
        dtype=torch.float16,
        attn_implementation="eager",
    )
    assert type(reloaded.model) is Plamo3ForCausalLM
    reloaded_packed = {
        name: type(module)
        for name, module in reloaded.model.named_modules()
        if isinstance(module, BaseQuantLinear)
    }
    assert reloaded_packed == packed
    assert set(reloaded.model.state_dict()) == set(saved_state)
    for key, value in saved_state.items():
        torch.testing.assert_close(
            reloaded.model.state_dict()[key], value, atol=0, rtol=0
        )
    with torch.inference_mode():
        reloaded_logits = reloaded.model(**calibration[0], use_cache=False).logits
        reloaded_generated = reloaded.model.generate(
            ids, max_new_tokens=3, do_sample=False, eos_token_id=None
        )
    torch.testing.assert_close(reloaded_logits, logits, atol=0, rtol=0)
    assert torch.equal(reloaded_generated, generated)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/HIP device")
@pytest.mark.parametrize("method", ["gptq", "awq"])
def test_gpu_gptq_and_plain_awq_roundtrip(tmp_path, method):
    from gptqmodel.nn_modules.qlinear import BaseQuantLinear

    source = tmp_path / "source"
    reference = save_released(source)
    calibration = [
        {
            "input_ids": torch.tensor([[3, 4, 5, 6, 7, 8, 3, 4]]),
            "attention_mask": torch.ones(1, 8, dtype=torch.long),
        }
        for _ in range(2)
    ]
    qcfg = (
        GPTQConfig(device="cuda:0", bits=4, group_size=32, offload_to_disk=False)
        if method == "gptq"
        else AWQConfig(
            device="cuda:0",
            bits=4,
            group_size=32,
            fallback=None,
            offload_to_disk=False,
        )
    )
    wrapper = GPTQModel.load(
        str(source),
        quantize_config=qcfg,
        dtype=torch.float16,
        attn_implementation="eager",
    )
    wrapper.quantize(
        CalibrationConfig(
            dataset=calibration, batch_size=1, min_length=1, sort="desc"
        ),
        backend=BACKEND.AUTO,
    )
    expected_packed = {
        f"model.layers.{layer}.{owner}"
        for layer in range(4)
        for owner in (
            "self_attn.fused_qkv",
            "self_attn.out",
            "mlp.fused_gate_up",
            "mlp.down",
        )
    }
    packed = {
        name: type(module).__name__
        for name, module in wrapper.model.named_modules()
        if isinstance(module, BaseQuantLinear)
    }
    assert set(packed) == expected_packed
    assert len(packed) == 16
    if method == "awq":
        assert all(name.startswith("Awq") for name in packed.values())
        for layer in wrapper.model.model.layers:
            assert wrapper.awq_fold_declarations(layer) == []
    else:
        assert all(not name.startswith("Awq") for name in packed.values())

    destination = tmp_path / f"gpu-quantized-{method}"
    wrapper.save_quantized(str(destination))
    assert list(destination.glob("*.safetensors"))
    assert not list(destination.glob("*.bin"))
    reloaded = GPTQModel.load(
        str(destination),
        device="cuda:0",
        dtype=torch.float16,
        attn_implementation="eager",
    )
    reloaded_packed = {
        name: type(module).__name__
        for name, module in reloaded.model.named_modules()
        if isinstance(module, BaseQuantLinear)
    }
    assert set(reloaded_packed) == expected_packed
    if method == "awq":
        assert all(name.startswith("Awq") for name in reloaded_packed.values())

    input_ids = calibration[0]["input_ids"].cuda()
    attention_mask = calibration[0]["attention_mask"].cuda()
    with torch.inference_mode():
        logits = reloaded.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        ).logits
        generated = reloaded.model.generate(
            input_ids[:, :4],
            max_new_tokens=3,
            do_sample=False,
            eos_token_id=None,
        )
    assert logits.isfinite().all()
    assert generated.shape == (1, 7)
    assert generated.min() >= 0
    assert generated.max() < reference.config.vocab
