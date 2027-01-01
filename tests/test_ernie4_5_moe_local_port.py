# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native Transformers 5 ERNIE MoE qualification; no checkpoint Python."""

import copy
import json

import pytest
import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import AutoModelForCausalLM, Ernie4_5_MoeConfig, Ernie4_5_MoeForCausalLM, PreTrainedTokenizerFast

from gptqmodel import (
    BACKEND,
    CalibrationConfig,
    DtypeConfig,
    EagerAttn,
    GPTQModel,
    OffloadConfig,
    PlacementConfig,
    RemoteCodeConfig,
)
from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.definitions.ernie4_5_moe import Ernie4_5_MoeQModel
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.ports.native.ernie4_5_moe.configuration_ernie4_5_moe import (
    Ernie4_5_MoeConfig as VendoredErnie4_5_MoeConfig,
)
from gptqmodel.models.ports.native.ernie4_5_moe.modeling_ernie4_5_moe import (
    Ernie4_5_MoeForCausalLM as VendoredErnie4_5_MoeForCausalLM,
)
from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
from gptqmodel.quantization.config import AWQConfig
from gptqmodel.utils.artifact_security import UnsafeModelArtifactError
from gptqmodel.utils.loading import load_model_config, resolve_trust_remote_code
from gptqmodel.utils.security import BYPASS_ENV
from gptqmodel_torch.checkpoint import runtime_checkpoint_key_map


def tiny_config(**overrides):
    kwargs = {
        "vocab_size": 32, "hidden_size": 16, "intermediate_size": 24, "num_hidden_layers": 3,
        "num_attention_heads": 4, "num_key_value_heads": 2, "max_position_embeddings": 64,
        "moe_intermediate_size": 12, "moe_k": 2, "moe_num_experts": 3,
        "moe_num_shared_experts": 1, "moe_layer_start_index": 1, "tie_word_embeddings": False,
    }
    kwargs.update(overrides)
    config = Ernie4_5_MoeConfig(**kwargs)
    config._attn_implementation = "eager"
    return config


def tiny_model(**overrides):
    torch.manual_seed(42)
    return Ernie4_5_MoeForCausalLM(tiny_config(**overrides)).eval()


def checkpoint(path, **overrides):
    model = tiny_model(**overrides)
    model.save_pretrained(path)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3}, unk_token="<unk>")),
        pad_token="<pad>", bos_token="<bos>", eos_token="<eos>", unk_token="<unk>",
    )
    tokenizer.save_pretrained(path)
    payload = json.loads((path / "config.json").read_text())
    payload["auto_map"] = {
        "AutoConfig": "untrusted.RemoteConfig",
        "AutoModelForCausalLM": "untrusted.RemoteModel",
    }
    (path / "config.json").write_text(json.dumps(payload))
    marker = path / "EXECUTED"
    (path / "untrusted.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).touch()\n"
        "raise AssertionError('checkpoint Python must never execute')\n"
    )
    return model, marker


def test_exact_native_registration_needs_no_legacy_forward_or_remote_permission():
    assert MODEL_MAP["ernie4_5_moe"] is Ernie4_5_MoeQModel
    assert AutoModelForCausalLM._model_mapping[Ernie4_5_MoeConfig] is Ernie4_5_MoeForCausalLM
    assert not Ernie4_5_MoeQModel.require_trust_remote_code
    assert not Ernie4_5_MoeQModel.require_monkeypatch


@pytest.mark.parametrize("trust", [False, True])
@pytest.mark.parametrize("bypass", [False, True])
def test_public_load_ignores_malicious_auto_map_and_preserves_logits(tmp_path, monkeypatch, trust, bypass):
    reference, marker = checkpoint(tmp_path)
    if bypass:
        monkeypatch.setenv(BYPASS_ENV, "1")  # Existing security control under test.
    else:
        monkeypatch.delenv(BYPASS_ENV, raising=False)
    assert resolve_trust_remote_code(tmp_path, trust_remote_code=trust) is False
    assert type(load_model_config(tmp_path, trust_remote_code=trust)) is VendoredErnie4_5_MoeConfig
    loaded = GPTQModel.load(
        str(tmp_path), remote=RemoteCodeConfig(model=trust, tokenizer=trust), placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32),
        attn=EagerAttn(),
    )
    assert isinstance(loaded, Ernie4_5_MoeQModel)
    assert type(loaded.model) is VendoredErnie4_5_MoeForCausalLM
    assert loaded.trust_remote_code is False
    ids = torch.tensor([[1, 7, 8, 9]])
    with torch.inference_mode():
        torch.testing.assert_close(loaded.model(ids).logits, reference(ids).logits, rtol=1e-6, atol=1e-6)
    assert not marker.exists()


@pytest.mark.parametrize("shared,bias,interval,start", [(0, False, 1, 1), (1, True, 1, 0), (2, False, 2, 1)])
def test_defusion_preserves_exact_expert_tensors_and_native_outputs(shared, bias, interval, start):
    model = tiny_model(moe_num_shared_experts=shared, use_bias=bias, moe_layer_interval=interval,
                       moe_layer_start_index=start)
    source = copy.deepcopy(model.state_dict())
    ids = torch.tensor([[1, 7, 8, 9], [1, 4, 5, 0]])
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]])
    with torch.inference_mode():
        baseline = model(ids, attention_mask=mask, output_router_logits=True)
    assert _convert_model_with_defuser(Ernie4_5_MoeQModel, model, cleanup_original=True)
    for index, layer in enumerate(model.model.layers):
        prefix = f"model.layers.{index}.mlp.experts."
        if prefix + "gate_up_proj" not in source:
            continue
        for expert in range(model.config.moe_num_experts):
            gate, up = source[prefix + "gate_up_proj"][expert].chunk(2, dim=0)
            for name, expected in (("gate", gate), ("up", up),
                                   ("down", source[prefix + "down_proj"][expert])):
                actual = layer.get_submodule(f"mlp.experts.{expert}.{name}")
                torch.testing.assert_close(actual.weight, expected, rtol=0, atol=0)
        assert not hasattr(layer.mlp.experts, "gate_up_proj")
        assert not hasattr(layer.mlp.experts, "down_proj")
    with torch.inference_mode():
        actual = model(ids, attention_mask=mask, output_router_logits=True)
    torch.testing.assert_close(actual.logits, baseline.logits, rtol=1e-6, atol=1e-6)
    for expected, result in zip(baseline.router_logits, actual.router_logits, strict=True):
        torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-7)
        assert torch.equal(result.topk(model.config.moe_k).indices, expected.topk(model.config.moe_k).indices)


@pytest.mark.parametrize("shared", [0, 2])
def test_native_cache_continuation_generation_and_safetensors_reload(tmp_path, shared):
    model = tiny_model(moe_num_shared_experts=shared)
    source = copy.deepcopy(model)
    source.save_pretrained(tmp_path)
    assert list(tmp_path.glob("*.safetensors"))
    assert not list(tmp_path.glob("*.bin"))
    assert _convert_model_with_defuser(Ernie4_5_MoeQModel, model, cleanup_original=True)
    ids = torch.tensor([[1, 7, 8, 9], [1, 4, 5, 6]])
    with torch.inference_mode():
        full = model(ids, use_cache=False).logits
        prefix = model(ids[:, :3], use_cache=True)
        assert prefix.cache.get_seq_length() == 3
        suffix = model(ids[:, 3:], cache=prefix.cache, use_cache=True)
        assert suffix.cache.get_seq_length() == 4
        torch.testing.assert_close(suffix.logits, full[:, 3:], rtol=1e-5, atol=1e-6)
        cached = model.generate(ids, min_new_tokens=3, max_new_tokens=3, do_sample=False, use_cache=True)
        uncached = model.generate(ids, min_new_tokens=3, max_new_tokens=3, do_sample=False, use_cache=False)
        assert torch.equal(cached, uncached)
    restored = Ernie4_5_MoeForCausalLM.from_pretrained(tmp_path, attn_implementation="eager").eval()
    assert _convert_model_with_defuser(Ernie4_5_MoeQModel, restored, cleanup_original=True)
    assert model.state_dict().keys() == restored.state_dict().keys()
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], tensor, rtol=0, atol=0)
    with torch.inference_mode():
        torch.testing.assert_close(restored(ids).logits, full, rtol=1e-6, atol=1e-6)
        assert torch.equal(restored.generate(ids, min_new_tokens=3, max_new_tokens=3, do_sample=False), cached)


def test_failed_checkpoint_read_can_retry_without_executing_remote_code(tmp_path, monkeypatch):
    reference, marker = checkpoint(tmp_path)
    monkeypatch.delenv(BYPASS_ENV, raising=False)
    weights = {name: value.clone() for name, value in load_file(tmp_path / "model.safetensors").items()}
    (tmp_path / "model.safetensors").write_bytes(b"invalid header")
    # #6475: the corrupt shard is refused at the trust boundary, before any model init.
    with pytest.raises(UnsafeModelArtifactError, match="Unsafe safetensors file .*invalid header"):
        GPTQModel.load(str(tmp_path), placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32), attn=EagerAttn())
    save_file(weights, tmp_path / "model.safetensors", metadata={"format": "pt"})
    loaded = GPTQModel.load(str(tmp_path), placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32), attn=EagerAttn())
    ids = torch.tensor([[1, 4, 5]])
    with torch.inference_mode():
        torch.testing.assert_close(loaded.model(ids).logits, reference(ids).logits, rtol=1e-6, atol=1e-6)
    assert not marker.exists()


def test_original_numbered_experts_and_legacy_statics_checkpoint_load_exactly(tmp_path):
    reference, marker = checkpoint(tmp_path)
    with torch.no_grad():
        for layer in reference.model.layers[1:]:
            layer.mlp.gate.moe_statics.e_score_correction_bias.copy_(torch.tensor([[0.2, -0.15, 0.08]]))
    original = {}
    for name, tensor in reference.state_dict().items():
        if name.endswith(".experts.gate_up_proj"):
            prefix = name.removesuffix("gate_up_proj")
            for index in range(reference.config.moe_num_experts):
                gate, up = tensor[index].chunk(2, dim=0)
                original[f"{prefix}{index}.gate_proj.weight"] = gate.clone()
                original[f"{prefix}{index}.up_proj.weight"] = up.clone()
        elif name.endswith(".experts.down_proj"):
            prefix = name.removesuffix("down_proj")
            for index in range(reference.config.moe_num_experts):
                original[f"{prefix}{index}.down_proj.weight"] = tensor[index].clone()
        else:
            original[name.replace(".mlp.gate.moe_statics.", ".mlp.moe_statics.")] = tensor.clone()
    save_file(original, tmp_path / "model.safetensors", metadata={"format": "pt"})
    loaded = GPTQModel.load(str(tmp_path), placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32), attn=EagerAttn())
    reference_state = reference.state_dict()
    loaded_state = loaded.model.state_dict()
    mapping = runtime_checkpoint_key_map(loaded.model, reference_state)
    # The canonical runtime keeps routed experts fused under the released name.
    for name in reference_state:
        if name.endswith(".mlp.experts.gate_up_proj"):
            mapping[name] = name
    assert set(mapping) == set(reference_state)
    assert set(mapping.values()) == set(loaded_state)
    for name, expected in reference_state.items():
        torch.testing.assert_close(loaded_state[mapping[name]], expected, rtol=0, atol=0)
    ids = torch.tensor([[1, 5, 8, 9]])
    with torch.inference_mode():
        torch.testing.assert_close(loaded.model(ids).logits, reference(ids).logits, rtol=0, atol=0)
    assert not marker.exists()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_awq_scales_and_quantizes_every_native_projection_and_preserves_routers(tmp_path, caplog, dtype):
    source = tmp_path / "source"
    reference, marker = checkpoint(source, num_hidden_layers=2, intermediate_size=32, moe_intermediate_size=16)
    qcfg = AWQConfig(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=False))
    model = GPTQModel.load(str(source), quantization=qcfg, backend=BACKEND.TORCH,
                          dtypes=DtypeConfig(compute=dtype), attn=EagerAttn())
    reference_state = reference.state_dict()
    canonical = runtime_checkpoint_key_map(model.model, reference_state)
    router = {
        canonical[name]: tensor.clone() for name, tensor in reference_state.items()
        if ".mlp.gate." in name
    }
    ids = torch.tensor([[1, 4, 5, 6, 7, 8, 9, 10]])
    model.quantize(
        CalibrationConfig(dataset=[{"input_ids": ids, "attention_mask": torch.ones_like(ids)}], batch_size=1, min_length=1),
        backend=BACKEND.TORCH,
    )
    packed = {name: module for name, module in model.model.named_modules() if isinstance(module, AwqTorchLinear)}
    expected_names = {
        f"model.layers.{layer}.self_attn.{projection}"
        for layer in range(2) for projection in ("q", "k", "v", "out")
    }
    expected_names.update(f"model.layers.0.mlp.{projection}" for projection in ("gate", "up", "down"))
    expected_names.update(f"model.layers.1.mlp.shared_experts.{projection}"
                          for projection in ("gate", "up", "down"))
    expected_names.update(f"model.layers.1.mlp.experts.{index}.{projection}"
                          for index in range(3) for projection in ("gate", "up", "down"))
    assert len(packed) == 23 and set(packed) == expected_names
    assert all(module.qweight.dtype == torch.int32 for module in packed.values())
    assert "no AWQ scaling groups were generated" not in caplog.text
    searched = {(int(row["layer"]), str(row["module"])) for row in model.quant_log if row["loss"] != "not applicable"}
    # Scale search ran on both the dense prefix and the routed/shared MoE layer.
    assert {(0, "self_attn.q"), (0, "mlp.gate"), (1, "self_attn.q"),
            (1, "mlp.shared_experts.gate")} <= searched
    assert not marker.exists()
    for name, expected in router.items():
        actual = model.model.state_dict()[name]
        assert actual.shape == expected.shape and actual.dtype == torch.float32, name
        if name.endswith("e_score_correction_bias"):
            # The routing bias is added after softmax and never sees the scale.
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        else:
            # The fp32 router stays dense; it only absorbs the folded input scale.
            assert torch.isfinite(actual).all() and not torch.equal(actual, expected), name
    with torch.inference_mode():
        logits = model.model(ids).logits
    assert torch.isfinite(logits).all()
    destination = tmp_path / "quantized"
    model.save(str(destination))
    assert list(destination.glob("*.safetensors"))
    assert not list(destination.glob("*.bin"))
    restored = GPTQModel.load(str(destination), placement=PlacementConfig(device="cpu"), backend=BACKEND.AWQ_TORCH,
                             dtypes=DtypeConfig(compute=dtype), attn=EagerAttn())
    assert restored.model.state_dict().keys() == model.model.state_dict().keys()
    for name, value in model.model.state_dict().items():
        torch.testing.assert_close(restored.model.state_dict()[name], value, rtol=0, atol=0, msg=name)
    with torch.inference_mode():
        torch.testing.assert_close(restored.model(ids).logits, logits, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_router_matches_reference_dtype_rounding(dtype):
    from transformers.models.ernie4_5_moe.modeling_ernie4_5_moe import (
        Ernie4_5_MoeTopKRouter as ReferenceRouter,
    )

    from gptqmodel_torch.ernie45_layers import Ernie4_5_MoeTopKRouter

    device = "cuda" if torch.cuda.is_available() else "cpu"
    kwargs = {"hidden_size": 8, "moe_num_experts": 4, "moe_k": 2, "moe_norm_min": 1e-12}
    expected_router = ReferenceRouter(Ernie4_5_MoeConfig(**kwargs)).to(device=device, dtype=dtype)
    actual_router = Ernie4_5_MoeTopKRouter(VendoredErnie4_5_MoeConfig(**kwargs)).to(
        device=device, dtype=dtype
    )
    torch.manual_seed(0)
    weight = (torch.randn(4, 8, device=device) * 0.5).to(dtype)
    bias = torch.tensor([[-0.1, 0.2, 0.0, 0.05]], device=device, dtype=torch.float32)
    expected_router.weight.data.copy_(weight.float())
    actual_router.weight.data.copy_(weight.float())
    expected_router.moe_statics.e_score_correction_bias.data.copy_(bias)
    actual_router.moe_statics.e_score_correction_bias.data.copy_(bias)
    inputs = (torch.randn(16, 8, device=device) * 2).to(dtype)

    with torch.no_grad():
        expected_logits, expected_weights, expected_indices = expected_router(inputs)
        actual_logits, actual_weights, actual_indices = actual_router(inputs)

    assert actual_weights.dtype == expected_weights.dtype == dtype
    torch.testing.assert_close(actual_logits, expected_logits, atol=0, rtol=0)
    torch.testing.assert_close(actual_weights, expected_weights, atol=0, rtol=0)
    assert torch.equal(actual_indices, expected_indices)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA autocast required")
def test_router_matches_reference_under_autocast():
    from transformers.models.ernie4_5_moe.modeling_ernie4_5_moe import (
        Ernie4_5_MoeTopKRouter as ReferenceRouter,
    )

    from gptqmodel_torch.ernie45_layers import Ernie4_5_MoeTopKRouter

    kwargs = {"hidden_size": 8, "moe_num_experts": 4, "moe_k": 2, "moe_norm_min": 1e-12}
    expected_router = ReferenceRouter(Ernie4_5_MoeConfig(**kwargs)).cuda()
    actual_router = Ernie4_5_MoeTopKRouter(VendoredErnie4_5_MoeConfig(**kwargs)).cuda()
    torch.manual_seed(0)
    weight = torch.randn(4, 8, device="cuda") * 0.5
    bias = torch.tensor([[-0.1, 0.2, 0.0, 0.05]], device="cuda")
    expected_router.weight.data.copy_(weight)
    actual_router.weight.data.copy_(weight)
    expected_router.moe_statics.e_score_correction_bias.data.copy_(bias)
    actual_router.moe_statics.e_score_correction_bias.data.copy_(bias)
    inputs = torch.randn(16, 8, device="cuda") * 2

    with torch.autocast("cuda", dtype=torch.bfloat16), torch.no_grad():
        expected_logits, expected_weights, expected_indices = expected_router(inputs)
        actual_logits, actual_weights, actual_indices = actual_router(inputs)

    assert actual_logits.dtype == torch.float32
    torch.testing.assert_close(actual_logits, expected_logits, atol=0, rtol=0)
    torch.testing.assert_close(actual_weights, expected_weights, atol=0, rtol=0)
    assert torch.equal(actual_indices, expected_indices)
