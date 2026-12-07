# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import itertools
import json
from pathlib import Path

import pytest
import torch

from tests.test_standalone_falcon_h1 import compare_hybrid_checkpoint
from tests.test_standalone_llama import convert_sharded


_INVENTORIES = Path(__file__).parent / "fixtures/ports/nemotron_h/checkpoint_shapes.json"


@pytest.fixture(scope="module", params=["released_pattern", "moe", "latent"])
def packed(request, tmp_path_factory):
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    from gptqmodel.models.ports.nemotron_h import NemotronHConfig, NemotronHForCausalLM

    root = tmp_path_factory.mktemp("nemotron_h")
    pattern = (
        json.loads(_INVENTORIES.read_text())["8b"]["config"]["hybrid_override_pattern"]
        if request.param == "released_pattern"
        else "M*E-"
    )
    config = NemotronHConfig(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=96,
        hybrid_override_pattern=pattern,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        mamba_num_heads=8,
        mamba_head_dim=8,
        n_groups=2,
        ssm_state_size=8,
        chunk_size=4,
        time_step_limit=(0.01, 0.35),
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_group=2,
        topk_group=1,
        routed_scaling_factor=1.3,
        moe_intermediate_size=32,
        moe_shared_expert_intermediate_size=64,
        moe_latent_size=32 if request.param == "latent" else None,
    )
    torch.manual_seed(418)
    model = NemotronHForCausalLM(config).half()
    for layer in model.model.layers:
        if layer.block_type == "moe":
            layer.mixer.gate.e_score_correction_bias = torch.tensor([0.12, -0.3, 0.075, -0.06])
    state = model.state_dict()
    if request.param == "released_pattern":
        state = {("backbone." + k[len("model.") :] if k.startswith("model.") else k): v for k, v in state.items()}
    model.save_pretrained(root / "dense", max_shard_size="32KB", state_dict=state)
    if request.param == "released_pattern":
        path = root / "dense/config.json"
        serialized = json.loads(path.read_text())
        serialized.pop("layers_block_type")
        serialized["hybrid_override_pattern"] = pattern
        path.write_text(json.dumps(serialized))
    PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({str(i): i for i in range(96)}, unk_token="0")),
        unk_token="0",
        pad_token="0",
        bos_token="1",
        eos_token="2",
    ).save_pretrained(root / "dense")
    return convert_sharded(
        root / "dense", root / "packed", "convert_gptq_v2" if request.param == "latent" else "convert"
    )


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_nemotron_h_checkpoint(packed, device, tmp_path):
    cfg = json.loads((packed / "config.json").read_text())
    # FP16 GEMM and attention reduction differences accumulate through the full 52-block pattern.
    compare_hybrid_checkpoint(packed, device, tmp_path, atol=2e-3 if "hybrid_override_pattern" in cfg else 1e-3)


@pytest.mark.parametrize("release", ["8b", "nano"])
def test_published_shape_inventory(release):
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.nemotron_h import StandaloneNemotronH

    inventory = json.loads(_INVENTORIES.read_text())[release]
    cfg = dict(inventory["config"], quantization_config={"quant_method": "awq", "bits": 4, "group_size": 32})
    with torch.device("meta"):
        actual, _ = _source_shapes(StandaloneNemotronH(cfg))
    expected = {}
    for template, dimensions, shape in inventory["shapes"]["tensor_key_ranges"]:
        ranges = []
        for dimension in dimensions:
            values = []
            for span in dimension.split(","):
                ends = list(map(int, span.split("-")))
                values.extend(range(ends[0], ends[-1] + 1))
            ranges.append(values)
        for indices in itertools.product(*ranges):
            expected[template.format(*indices).replace("backbone.", "model.", 1)] = tuple(shape)
    assert actual == expected


@pytest.mark.parametrize(
    "fields",
    [
        {"layers_block_type": []},
        {"layers_block_type": ["unknown"]},
        {"num_nextn_predict_layers": 1},
        {"mamba_hidden_act": "gelu"},
    ],
)
def test_rejects_unsupported_configs(fields):
    from gptqmodel_torch.nemotron_h import StandaloneNemotronH

    with torch.device("meta"), pytest.raises(ValueError, match="Nemotron-H"):
        StandaloneNemotronH({"model_type": "nemotron_h", **fields})
