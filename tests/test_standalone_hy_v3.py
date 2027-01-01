# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Check packed Hy3 execution and its released scalar E4M3FN source format."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from gptqmodel import SaveConfig, ShardConfig
from tests.test_standalone_llama import _block_model_dependencies, convert_sharded
from tests.test_standalone_mixtral import check_packed_moe
from tests.test_standalone_moe_calibration import _SAMPLES, _dense_fixture


_TINY = {
    "vocab_size": 96, "hidden_size": 64, "intermediate_size": 96, "moe_intermediate_size": 32,
    "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
    "num_experts": 4, "num_experts_per_tok": 2, "num_shared_experts": 1,
    "pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 2,
}


@pytest.fixture(scope="module", params=["convert", "convert_gptq_v2", "calibrate_gptq_v2"])
def packed(tmp_path_factory, request):
    from gptqmodel.models.ports.native.hy_v3.configuration_hy_v3 import HYV3Config
    from gptqmodel.models.ports.native.hy_v3.modeling_hy_v3 import HYV3ForCausalLM
    from tests.test_llama_local_port import save_tokenizer

    root = tmp_path_factory.mktemp("hy3")
    source = root / "source"
    torch.manual_seed(8613)
    HYV3ForCausalLM(HYV3Config(**_TINY)).save(source, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="64KB")))
    save_tokenizer(source)
    return convert_sharded(source, root / "packed", request.param)


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
])
@torch.inference_mode()
def test_hy_v3_packed_decode(packed, tmp_path, device):
    check_packed_moe(packed, tmp_path, device, projection_count=26)


def test_hy_v3_static_fp8_uses_weight_scales(tmp_path):
    subprocess.run(
        [sys.executable, "-m", "tests.test_standalone_hy_v3", str(tmp_path)],
        cwd=Path(__file__).resolve().parents[1], check=True, timeout=150,
    )


def test_hy_v3_released_causal_inventory():
    from gptqmodel_torch.calibration import calibration_plan
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.llama import decoder_class

    config = {
        "model_type": "hy_v3", "architectures": ["HYV3ForCausalLM"], "num_nextn_predict_layers": 1,
        "enable_lm_head_fp32": True, "enable_moe_fp32_combine": False,
        "quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": 128, "format": "gptq_v2"},
    }
    with torch.device("meta"):
        model = decoder_class(config)(config)
    shapes, projections = _source_shapes(model)
    assert calibration_plan("hy_v3").projection_keys(model) == projections
    assert (len(shapes), len(projections)) == (46545, 46064)
    # All three published Hy3 checkpoint layouts normalize to this causal inventory.
    payload = json.dumps(sorted(shapes.items()), separators=(",", ":")).encode()
    assert hashlib.sha256(payload).hexdigest() == "d4df623dd6d65432f9cfc0e11cde29c5d59e7bdf243eda7b45c36d437a7a67d4"


def _release_name(name):
    return (
        name.replace(".mlp.gate.weight", ".mlp.router.gate.weight")
        .replace(".mlp.e_score_correction_bias", ".mlp.expert_bias")
        .replace(".mlp.shared_experts.", ".mlp.shared_mlp.")
    )


def _fp8_worker(root):
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.calibration import calibration_plan
    from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint

    config = {**_TINY, "model_type": "hy_v3", "architectures": ["HYV3ForCausalLM"],
              "num_nextn_predict_layers": 1, "enable_lm_head_fp32": True}
    weights, model, projections = _dense_fixture(config)
    assert calibration_plan("hy_v3").projection_keys(model) == projections
    scale = torch.tensor(0.003, dtype=torch.bfloat16)
    raw, expanded = {}, {}
    for name, weight in weights.items():
        released = _release_name(name)
        if name in projections:
            stored = (weight / scale.float()).to(torch.float8_e4m3fn)
            raw[released] = stored
            raw[released + "_scale"] = scale.clone()
            raw[released.removesuffix(".weight") + ".input_scale"] = torch.tensor([0.8])
            weight = (stored.float() * scale.float()).to(torch.bfloat16)
        else:
            raw[released] = weight.clone()
        expanded[released] = weight
    raw["model.layers.2.eh_proj.weight"] = torch.zeros(1)
    fp8_source, expanded_source = root / "fp8", root / "expanded"
    fp8_config = {**config, "quantization_config": {
        "quant_method": "fp8", "activation_scheme": "static", "kv_cache_scheme": "static",
        "ignored_layers": ["lm_head", "model.embed_tokens"],
    }}
    for directory, settings, values in ((fp8_source, fp8_config, raw), (expanded_source, config, expanded)):
        directory.mkdir()
        (directory / "config.json").write_text(json.dumps(settings))
        save_file(values, directory / "model.safetensors")
    options = {"group_size": 16, "checkpoint_format": "gptq_v2", "calibration_data": _SAMPLES, "desc_act": True}
    packed_path = quantize_checkpoint(fp8_source, root / "fp8-packed", **options)
    fp8 = dict(checkpoint_tensors(packed_path))
    bf16 = dict(checkpoint_tensors(quantize_checkpoint(expanded_source, root / "bf16-packed", **options)))
    assert fp8.keys() == bf16.keys()
    assert all(torch.equal(tensor, bf16[name]) for name, tensor in fp8.items())
    packed = load_checkpoint(packed_path, dtype=torch.bfloat16)
    assert packed.lm_head.weight.dtype == torch.float32
    assert packed.model.layers[1].mlp.router.weight.dtype == torch.float32
    assert packed(torch.tensor([[1, 11, 2]])).logits.dtype == torch.float32
    invalid = "model.layers.0.self_attn.q.input_scale"
    raw[invalid] = torch.ones((2,))
    save_file(raw, fp8_source / "model.safetensors")
    with pytest.raises(ValueError, match="expected a single FP32 FP8 input scale"):
        quantize_checkpoint(fp8_source, root / "invalid", **options)


if __name__ == "__main__":
    _block_model_dependencies()
    torch.set_num_threads(1)
    _fp8_worker(Path(sys.argv[1]))
