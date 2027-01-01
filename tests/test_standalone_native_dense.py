# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from importlib import import_module

import pytest
import torch

from gptqmodel import SaveConfig, ShardConfig
from tests.test_standalone_llama import _worker, compare_decoding
from tests.test_standalone_rwkv import write_tokenizer


@pytest.fixture(scope="module", params=[
    pytest.param((family, mode), id=f"{family}-{mode}")
    for family in ("helium", "seed_oss", "stablelm", "stablelm_epoch")
    for mode in ("calibrate_gptq_v2", "convert_gptq_v2" if family in ("seed_oss", "stablelm") else "convert")
])
def packed_checkpoint(request, tmp_path_factory):
    family, mode = request.param
    base = "stablelm" if family == "stablelm_epoch" else family
    title = {"stablelm": "StableLm", "seed_oss": "SeedOss", "helium": "Helium"}[base]
    package = f"gptqmodel.models.ports.native.{base}"
    model_class = getattr(import_module(f"{package}.modeling_{base}"), title + "ForCausalLM")
    if family == "stablelm_epoch":
        from gptqmodel.models.ports.llama.dispatch import StableLMEpochConfig as config_class
    else:
        config_class = getattr(import_module(f"{package}.configuration_{base}"), title + "Config")
    options = {
        "helium": {"attention_bias": True, "mlp_bias": True, "head_dim": 16},
        "seed_oss": {"attention_bias": False, "attention_out_bias": True, "mlp_bias": True, "head_dim": 16},
        "stablelm": {
            "qk_layernorm": True,
            "use_parallel_residual": True,
            "use_qkv_bias": True,
            "partial_rotary_factor": 0.5,
        },
        "stablelm_epoch": {"norm_eps": 2e-4, "rope_pct": 0.5, "use_qkv_bias": True},
    }[family]
    config = config_class(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        bos_token_id=1,
        eos_token_id=2,
        **options,
    )
    source = tmp_path_factory.mktemp(family)
    torch.manual_seed(525)
    model = model_class(config).half().eval()
    with torch.no_grad():
        for name, value in model.named_parameters():
            if "norm" in name or name.endswith(".bias"):
                value.add_(torch.randn_like(value) * 0.05)
    model.save(source, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="64KB")))
    write_tokenizer(source)
    target = source / "packed"
    _worker(mode, source, "cpu", target)
    return target


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
    ],
)
def test_native_decode_parity(packed_checkpoint, device, tmp_path):
    compare_decoding(packed_checkpoint, tmp_path, device)
