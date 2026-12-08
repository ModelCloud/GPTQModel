# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""K-EXAONE split expert checkpoint conversion and continuous decoding."""

import json
from shutil import copytree

import pytest
import torch

from gptqmodel_torch import load_checkpoint
from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint
from tests.test_standalone_llama import convert_sharded
from tests.test_standalone_mixtral import check_packed_moe


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    from safetensors.torch import save_file

    from gptqmodel.models.ports.exaone_moe import ExaoneMoeConfig, ExaoneMoeForCausalLM
    from tests.test_llama_local_port import save_tokenizer

    config = ExaoneMoeConfig(
        vocab_size=96, hidden_size=64, intermediate_size=96, moe_intermediate_size=32,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        num_experts=4, num_experts_per_tok=2, sliding_window=3,
        layer_types=["sliding_attention", "full_attention"], mlp_layer_types=["dense", "sparse"],
        rope_parameters={"rope_type": "default", "rope_theta": 1000000.0},
        pad_token_id=0, bos_token_id=1, eos_token_id=2,
    )
    torch.manual_seed(911)
    model = ExaoneMoeForCausalLM(config).bfloat16().eval()
    with torch.no_grad():
        for layer in model.model.layers:
            layer.self_attn.q_norm.weight.uniform_(0.6, 1.4)
            layer.self_attn.k_norm.weight.uniform_(0.6, 1.4)
        gate = model.model.layers[1].mlp.gate.float()
        gate.e_score_correction_bias.copy_(torch.linspace(-0.1, 0.15, 4) + 3e-5)
    root = tmp_path_factory.mktemp("k-exaone")
    fused = root / "fused"
    model.save_pretrained(fused, max_shard_size="35KB", save_original_format=False)
    save_tokenizer(fused)
    path = root / "split"
    path.mkdir()
    for item in fused.iterdir():
        if not item.name.startswith("model"):
            (path / item.name).write_bytes(item.read_bytes())
    cfg = path / "config.json"
    cfg.write_text(json.dumps({**json.loads(cfg.read_text()), "sliding_windows": [3, 0], "num_nextn_predict_layers": 1}))

    weights = {}
    for name, tensor in checkpoint_tensors(fused):
        prefix, _, leaf = name.rpartition(".")
        if ".experts." in name:
            for index, expert in enumerate(tensor):
                if leaf == "gate_up_proj":
                    first, second = expert.chunk(2)
                    weights[f"{prefix}.{index}.gate_proj.weight"] = first.clone()
                    weights[f"{prefix}.{index}.up_proj.weight"] = second.clone()
                else:
                    weights[f"{prefix}.{index}.down_proj.weight"] = expert.clone()
        else:
            weights[name.replace(".gate.e_score_correction_bias", ".e_score_correction_bias")] = tensor
    weights["mtp.fc.weight"] = torch.randn(64, 128, dtype=torch.bfloat16)
    save_file(weights, path / "model.safetensors")
    return fused, path


@pytest.fixture(scope="module", params=["convert", "convert_gptq_v2"])
def packed(source, request):
    fused, split = source
    folder = fused.parent
    path = convert_sharded(fused, folder / request.param, request.param)
    formats = {"convert": "gemm", "convert_gptq_v2": "gptq_v2"}
    alternate = quantize_checkpoint(split, folder / f"{request.param}-split", group_size=32,
                                   checkpoint_format=formats[request.param])
    tensors = dict(checkpoint_tensors(alternate))
    torch.testing.assert_close(tensors.pop("mtp.fc.weight"), dict(checkpoint_tensors(split))["mtp.fc.weight"],
                               atol=0, rtol=0)
    canonical = dict(checkpoint_tensors(path))
    assert canonical.keys() == tensors.keys()
    assert all(torch.equal(tensor, tensors[key]) for key, tensor in canonical.items())
    return path


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_exaone_moe_packed_paged_parity(packed, tmp_path, device):
    check_packed_moe(packed, tmp_path, device, 4 * 2 + 3 * (1 + 4 + 1), attention="sdpa")
    model = load_checkpoint(packed, device=device)
    router = model.model.layers[1].mlp.gate
    assert router.weight.dtype == router.e_score_correction_bias.dtype == torch.float32
    assert model.layer_windows == (3, None)


@pytest.mark.parametrize(
    "overrides, error",
    [
        ({"swiglu_limits": [0, 7]}, "unclipped SwiGLU"),
        ({"sliding_windows": [7, 0]}, "one window size"),
    ],
)
def test_exaone_moe_rejects_unimplemented_layer_settings(source, tmp_path, overrides, error):
    path = tmp_path / "source"
    copytree(source[1], path)
    settings = path / "config.json"
    settings.write_text(json.dumps({**json.loads(settings.read_text()), **overrides}))
    packed = tmp_path / "packed"
    with pytest.raises(ValueError, match=error):
        quantize_checkpoint(path, packed, group_size=32)
    assert not packed.exists()
