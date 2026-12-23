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
from gptqmodel.quantization.config import AWQConfig, CalibrationConfig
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
