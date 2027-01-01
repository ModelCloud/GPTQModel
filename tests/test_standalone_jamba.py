# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
from pathlib import Path

import pytest
import torch

from gptqmodel import SaveConfig, ShardConfig
from tests.test_standalone_falcon_h1 import compare_hybrid_checkpoint
from tests.test_standalone_llama import convert_sharded


@pytest.fixture(scope="module", params=["convert", "convert_gptq_v2"])
def packed(request, tmp_path_factory):
    from gptqmodel.models.ports.native.jamba.configuration_jamba import JambaConfig
    from gptqmodel.models.ports.native.jamba.modeling_jamba import JambaForCausalLM
    from tests.test_llama_local_port import save_tokenizer

    root = tmp_path_factory.mktemp("jamba")
    cfg = JambaConfig(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=5,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        mamba_d_state=8,
        mamba_dt_rank=8,
        attn_layer_offset=4 if request.param == "convert" else 1,
        mamba_proj_bias=request.param == "convert_gptq_v2",
    )
    torch.manual_seed(315)
    model = JambaForCausalLM(cfg).half()
    weights = model.state_dict()
    if request.param == "convert":
        # The published checkpoint stores per-expert matrices. The current native port saves fused banks.
        for i, count in enumerate(cfg.layers_num_experts):
            if count == 1:
                continue
            prefix = f"model.layers.{i}.mlp.experts"
            gate_up = weights.pop(prefix + ".gate_up_proj")
            down = weights.pop(prefix + ".down")
            for j in range(count):
                gate, up = gate_up[j].chunk(2, dim=0)
                for proj, matrix in (("gate_proj", gate), ("up_proj", up), ("down_proj", down[j])):
                    weights[f"{prefix}.{j}.{proj}.weight"] = matrix.clone()
    model.save(root / "dense", config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="32KB")), state_dict=weights, save_original_format=False)
    save_tokenizer(root / "dense")
    return convert_sharded(root / "dense", root / "packed", request.param)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_jamba_hybrid_checkpoint(packed, device, tmp_path):
    compare_hybrid_checkpoint(packed, device, tmp_path)
    from safetensors.torch import load_file

    result = load_file(tmp_path / "standalone.safetensors")
    torch.testing.assert_close(result["streamed"], result["logits"], atol=1e-3, rtol=3e-3)


def test_published_jamba_v01_headers():
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.jamba import StandaloneJamba

    # ai21labs/Jamba-v0.1, revision 9efd11575ba791d9e3d25d4c8b670e78506b2df7.
    config = json.loads((Path(__file__).parent / "fixtures/ports/jamba/jamba_v01.json").read_text())
    config["quantization_config"] = {"quant_method": "awq", "bits": 4, "group_size": 32}
    with torch.device("meta"):
        shapes, _ = _source_shapes(StandaloneJamba(config))
    # Digest of the sorted name-to-shape mapping in all 21 published safetensors headers.
    assert len(shapes) == 1251
    encoded = json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(encoded).hexdigest() == "872edd994cfd1c205741794de9bb4354b2a23a66458fdab10d02925e8b1caca9"
