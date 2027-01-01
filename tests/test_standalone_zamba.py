# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
from pathlib import Path

import pytest
import torch

from gptqmodel import SaveConfig, ShardConfig
from tests.test_llama_local_port import save_tokenizer
from tests.test_standalone_falcon_h1 import compare_hybrid_checkpoint
from tests.test_standalone_llama import convert_sharded


@pytest.fixture(scope="module", params=["convert", "convert_gptq_v2"])
def packed(request, tmp_path_factory):
    from gptqmodel.models.ports.native.zamba.configuration_zamba import ZambaConfig
    from gptqmodel.models.ports.native.zamba.modeling_zamba import ZambaForCausalLM

    root = tmp_path_factory.mktemp("zamba")
    cfg = ZambaConfig(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        n_mamba_heads=2,
        mamba_d_state=8,
        mamba_dt_rank=8,
        layers_block_type=["mamba", "hybrid", "mamba", "hybrid"],
    )
    torch.manual_seed(153)
    model = ZambaForCausalLM(cfg).half()
    model.save(root / "dense", config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="32KB")), save_original_format=False)
    save_tokenizer(root / "dense")
    out = convert_sharded(root / "dense", root / "packed", request.param)
    keys = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    assert sum(k.endswith(".qweight") for k in keys) == 10
    assert [k for k in keys if k.endswith("self_attn.q.weight")] == [
        "model.layers.1.shared_transf.self_attn.q.weight"
    ]
    return out


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_packed_zamba(packed, device, tmp_path):
    compare_hybrid_checkpoint(packed, device, tmp_path)


def test_published_zamba_7b_headers():
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.zamba import StandaloneZamba

    # Zyphra/Zamba-7B-v1, b8c9e7ede2f60ef36c21328bcf578932318db771, all three safetensors headers.
    cfg = json.loads((Path(__file__).parent / "fixtures/ports/zamba/zamba_7b_v1.json").read_text())
    cfg["quantization_config"] = {"quant_method": "awq", "bits": 4, "group_size": 32}
    with torch.device("meta"):
        model = StandaloneZamba(cfg)
        shapes, packed = _source_shapes(model)
    assert model.model.token_embedding.weight is model.lm_head.weight
    shapes.pop("lm_head.weight")
    assert len(packed) == 2 * 76 + 13
    assert len(shapes) == 784
    encoded = json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(encoded).hexdigest() == "0ebb93a6159381362daa4c19668326bfef522c50f28a99d1c2648aa2db879736"
