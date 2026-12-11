# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compare native DBRX fused-bank conversion and packed split projection decoding."""

import json

import pytest
import torch

from tests.test_standalone_llama import _worker
from tests.test_standalone_mixtral import check_packed_moe


@pytest.fixture(scope="module")
def dbrx_sources(tmp_path_factory):
    from gptqmodel.models.ports.dbrx_converted.configuration_dbrx import DbrxConfig as SplitConfig
    from gptqmodel.models.ports.dbrx_converted.modeling_dbrx import DbrxForCausalLM as SplitLM
    from gptqmodel.models.ports.native.dbrx.configuration_dbrx import DbrxConfig
    from gptqmodel.models.ports.native.dbrx.modeling_dbrx import DbrxForCausalLM
    from tests.test_llama_local_port import save_tokenizer

    root = tmp_path_factory.mktemp("dbrx")
    settings = {
        "d_model": 64,
        "n_heads": 4,
        "n_layers": 2,
        "vocab_size": 96,
        "max_seq_len": 128,
        "attn_config": {"kv_n_heads": 2, "clip_qkv": 0.11, "rope_theta": 12000.0},
        "ffn_config": {
            "ffn_hidden_size": 96,
            "moe_num_experts": 4,
            "moe_top_k": 2,
            "moe_normalize_expert_weights": 2.0,
        },
    }
    torch.manual_seed(502)
    original = DbrxForCausalLM(
        DbrxConfig(**settings, rope_parameters={"rope_type": "default", "rope_theta": 12000.0})
    ).eval()
    split = SplitLM(SplitConfig(**settings)).eval()
    weights = {}
    for key, value in original.state_dict().items():
        key = key.replace(".norm_attn_norm.attn.", ".norm_attn_norm.self_attn.")
        if key.endswith("fused_qkv.weight"):
            for part, tensor in zip(("q", "k", "v"), value.split([64, 32, 32])):
                weights[key.replace("fused_qkv", part)] = tensor
        elif ".experts.mlp." in key:
            base, name = key.rsplit(".", 1)
            for expert, tensor in enumerate(value.split(96)):
                weights[f"{base}.{expert}.{name}.weight"] = tensor.T if name == "w2" else tensor
        else:
            weights[key] = value
    split.load_state_dict(weights, strict=True)
    ids = torch.tensor([[5, 11, 3, 9, 13]])
    with torch.no_grad():
        torch.testing.assert_close(original(ids).logits, split(ids).logits)
    for folder, model in (("dbrx", original), ("dbrx_converted", split)):
        model.save_pretrained(root / folder, max_shard_size="64KB")
        save_tokenizer(root / folder)
    return root


@pytest.fixture(scope="module", params=["dbrx", "dbrx_converted"])
def packed(dbrx_sources, request):
    source = dbrx_sources / request.param
    output = dbrx_sources / (request.param + "-packed")
    _worker("convert", source, "cpu", output)
    assert json.loads((output / "config.json").read_text())["model_type"] == "dbrx_converted"
    return output


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_dbrx_blocked_decode(packed, tmp_path, device):
    check_packed_moe(packed, tmp_path, device, 32)


@pytest.mark.parametrize("calibrated", [False, True])
def test_fused_bank_quantizes_identically_to_converted(dbrx_sources, tmp_path, monkeypatch, calibrated):
    from gptqmodel_torch import checkpoint

    monkeypatch.setattr(checkpoint, "_TILE_BYTES", 8192)
    monkeypatch.setattr(checkpoint, "_SHARD_BYTES", 16384)
    calibration = [torch.tensor([[5, 11, 3, 9, 13], [3, 8, 2, 9, 17]]), [4, 18, 41, 6, 25]] if calibrated else None
    outputs = []
    for name in ("dbrx", "dbrx_converted"):
        path = checkpoint.quantize_checkpoint(
            dbrx_sources / name, tmp_path / name, group_size=32, checkpoint_format="gptq_v2",
            calibration_data=calibration, desc_act=calibrated,
        )
        assert (path / "model.safetensors.index.json").is_file()
        quant = json.loads((path / "config.json").read_text())["quantization_config"]
        assert bool(quant.get("true_sequential")) == calibrated
        outputs.append(dict(checkpoint.checkpoint_tensors(path)))
    left, right = outputs
    assert left.keys() == right.keys()
    assert all(torch.equal(left[key], right[key]) for key in left)
    check_packed_moe(tmp_path / "dbrx", tmp_path, "cpu", 32)


@torch.inference_mode()
def test_uniform_router_preserves_per_request_assignments(dbrx_sources, tmp_path):
    from shutil import copytree

    from gptqmodel import BACKEND, GPTQModel
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import quantize_checkpoint

    source = tmp_path / "uniform"
    copytree(dbrx_sources / "dbrx_converted", source)
    path = source / "config.json"
    config = json.loads(path.read_text())
    config["ffn_config"].update(uniform_expert_assignment=True, moe_normalize_expert_weights=0)
    path.write_text(json.dumps(config))
    packed = quantize_checkpoint(source, tmp_path / "packed", group_size=32)
    standalone = load_checkpoint(packed, dtype=torch.float16)
    native = GPTQModel.load(str(packed), backend=BACKEND.TORCH, device="cpu", dtype=torch.float16).model.eval()
    scheduler = standalone.continuous_dispatch(page_size=2)
    prompts = [[2, 4, 7], [5, 1, 9]]
    for index, prompt in enumerate(prompts):
        scheduler.submit(index, prompt, max_new_tokens=4)
    expected = [native(torch.tensor([prompt]), use_cache=True) for prompt in prompts]
    for step in range(4):
        events = scheduler.step()
        ids = [o.logits[0, -1].argmax().item() for o in expected]
        assert events == [(i, token, step == 3) for i, token in enumerate(ids)]
        expected = [
            native(torch.tensor([[token]]), cache=o.past_key_values, use_cache=True) for token, o in zip(ids, expected)
        ]
