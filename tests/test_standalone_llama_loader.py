# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Check boundary conditions when assigning safetensors to a meta-device decoder."""

import json

import pytest
import torch
from safetensors.torch import save_file

from gptqmodel_torch import load_llama_checkpoint


@pytest.fixture
def tied_checkpoint(tmp_path):
    from gptqmodel_torch.llama import StandaloneLlama

    config = {
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "vocab_size": 48,
        "hidden_size": 32,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_hidden_layers": 1,
        "intermediate_size": 64,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "hidden_act": "silu",
        "tie_word_embeddings": True,
        "quantization_config": {
            "bits": 4, "group_size": 16, "quant_method": "awq", "version": "gemm", "zero_point": True,
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    with torch.device("meta"):
        template = StandaloneLlama(config).state_dict()
    return tmp_path, {key: torch.ones(t.shape, dtype=t.dtype) for key, t in template.items()}


@pytest.mark.parametrize("omit", ["lm_head.weight", "model.token_embedding.weight", None])
def test_shared_weight_can_be_stored_under_either_name(tied_checkpoint, omit):
    folder, tensors = tied_checkpoint
    if omit:
        del tensors[omit]
    save_file(tensors, folder / "model.safetensors")
    model = load_llama_checkpoint(folder, dtype=torch.bfloat16)
    assert model.lm_head.weight is model.model.token_embedding.weight
    assert model.lm_head.weight.dtype == torch.bfloat16
    assert model.model.layers[0].self_attn.q.qweight.dtype == torch.int32


@pytest.mark.parametrize("query_name", ["q_proj", "proj_q"])
def test_legacy_attention_tensor_names_load_into_registered_slots(tied_checkpoint, query_name):
    folder, tensors = tied_checkpoint
    prefix = "model.layers.0.self_attn."
    names = {"q": query_name, "k": "k_proj", "v": "proj_v"}
    legacy = {}
    for name, tensor in tensors.items():
        if name.startswith(prefix):
            slot, field = name.removeprefix(prefix).split(".", 1)
            name = f"{prefix}{names.get(slot, slot)}.{field}"
        legacy[name] = tensor
    path = folder / "model.safetensors"
    save_file(legacy, path)
    model = load_llama_checkpoint(folder)
    assert set(model.state_dict()) == set(tensors)
    projection = model.get_submodule(prefix + "q")
    assert projection is model.model.layers[0].self_attn.q
    assert projection.node_name == "q"
    assert projection.node_path == ".text.layer.0.attention.q"
    assert model.node_path == "." and model.model.node_path == ".text"
    paths = [module.node_path for module in model.modules()]
    assert len(paths) == len(set(paths))

    legacy[prefix + "q.qweight"] = tensors[prefix + "q.qweight"].clone()
    save_file(legacy, path)
    with pytest.raises(ValueError, match="Conflicting attention projection checkpoint keys"):
        load_llama_checkpoint(folder)


@pytest.mark.parametrize(("change", "message"), [
    ("missing", "Missing checkpoint tensors"), ("extra", "Unexpected"),
    ("shape", "expected shape"), ("packed_dtype", "expected torch.int32"),
    ("tie", "different weights"),
])
def test_invalid_checkpoint_is_rejected(tied_checkpoint, change, message):
    folder, tensors = tied_checkpoint
    key = "model.layers.0.self_attn.q.qweight"
    if change == "missing":
        del tensors[key]
    elif change == "extra":
        tensors["unrecognized"] = torch.ones(1)
    elif change == "shape":
        tensors[key] = tensors[key][:-1]
    elif change == "packed_dtype":
        tensors[key] = tensors[key].float()
    else:
        tensors["lm_head.weight"].zero_()
    save_file(tensors, folder / "model.safetensors")
    with pytest.raises(ValueError, match=message):
        load_llama_checkpoint(folder)


@torch.no_grad()
def test_external_awq_checkpoint_with_dense_down_projection(tmp_path):
    from tests.test_checkpoint_interop_4053 import _build_awq_checkpoint

    oracle = _build_awq_checkpoint(str(tmp_path))
    model = load_llama_checkpoint(tmp_path)
    assert isinstance(model.model.layers[0].mlp.down, torch.nn.Linear)
    ids = torch.tensor([[1, 11, 13, 9], [5, 8, 7, 12]])
    torch.testing.assert_close(model(ids).logits, oracle(ids).logits, atol=6e-4, rtol=3e-3)


@pytest.mark.parametrize("method", ["load", "convert"])
def test_llama_specific_api_rejects_other_model_families(tmp_path, method):
    from gptqmodel_torch.checkpoint import quantize_llama_checkpoint

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "mistral"}))
    with pytest.raises(ValueError, match="Expected model_type='llama'"):
        if method == "load":
            load_llama_checkpoint(tmp_path)
        else:
            quantize_llama_checkpoint(tmp_path, tmp_path / "unpublished")
    assert not (tmp_path / "unpublished").exists()


def test_generic_api_rejects_unregistered_model_family(tmp_path):
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import quantize_checkpoint

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "unregistered_decoder"}))
    with pytest.raises(ValueError, match="Unsupported standalone decoder"):
        load_checkpoint(tmp_path)
    with pytest.raises(ValueError, match="Unsupported standalone decoder"):
        quantize_checkpoint(tmp_path, tmp_path / "unpublished")
    assert not (tmp_path / "unpublished").exists()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("assign", [False, True])
def test_awq_state_dict_materialization_prepares_decode_dtype(device, assign):
    from torch.utils._python_dispatch import TorchDispatchMode

    from gptqmodel_torch.llama import _AWQLinear

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    class RangeScans(TorchDispatchMode):
        def __init__(self):
            self.scans = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops.aten.amin.default and args[0].device.type == device:
                self.scans += 1
            return func(*args, **(kwargs or {}))

    with torch.device("meta" if assign else device):
        layer = torch.nn.Sequential(_AWQLinear(1024, 1024, 128, False)).eval()
    if not assign:
        layer = layer.to(dtype=torch.float16)
    state = {
        "0.qweight": torch.full((1024, 128), -1, dtype=torch.int32, device=device),
        "0.qzeros": torch.zeros((8, 128), dtype=torch.int32, device=device),
        "0.scales": torch.full((8, 1024), 0.125, dtype=torch.float16, device=device),
    }
    layer.load_state_dict(state, assign=assign)
    # The second checkpoint requires a wide decode. Replacing it before the
    # first forward must also refresh the prepared dtype.
    state["0.scales"] = torch.full_like(state["0.scales"], 8192)
    layer.load_state_dict(state, assign=assign)
    for key, value in layer.state_dict().items():
        torch.testing.assert_close(value, state[key], rtol=0, atol=0)
    assert set(layer.state_dict()) == set(state)

    values = torch.zeros((1, 1024), dtype=torch.float16, device=device)
    values[0, 17] = 2.0 ** -15
    with torch.inference_mode(), RangeScans() as probe:
        for _ in range(3):
            result = layer(values)
            expected = torch.full_like(result, 15 * 8192 * 2.0 ** -15)
            torch.testing.assert_close(result, expected, rtol=0, atol=0)
    assert probe.scans == 0
