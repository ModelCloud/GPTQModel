# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from gptqmodel import ShardConfig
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
            layer.mixer.router.e_score_correction_bias = torch.tensor([0.12, -0.3, 0.075, -0.06])
    state = model.state_dict()
    if request.param == "released_pattern":
        state = {("backbone." + k[len("model.") :] if k.startswith("model.") else k): v for k, v in state.items()}
    model.save(root / "dense", shard=ShardConfig(layout="flat", max_shard_size="32KB"), state_dict=state)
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
def test_nemotron_h_checkpoint(packed, request, device, tmp_path):
    # FP16 GEMM and attention reduction differences accumulate through the full 52-block pattern.
    atol = 2e-3 if request.node.callspec.params["packed"] == "released_pattern" else 1e-3
    compare_hybrid_checkpoint(packed, device, tmp_path, atol=atol)


@pytest.fixture(scope="module", params=["convert", "convert_gptq_v2"])
def packed_puzzle(request, tmp_path_factory):
    from tests.test_nemotron_h_puzzle_local_port import save_tokenizer, tiny_config, varied_model

    config = tiny_config(
        vocab_size=96, hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        mamba_num_heads=8, mamba_head_dim=8, ssm_state_size=8, moe_latent_size=32,
        moe_shared_expert_intermediate_size=64, max_position_embeddings=128,
        block_configs=[
            {"block_type": "mamba"},
            {"block_type": "moe", "moe_intermediate_size": 32, "num_experts_per_tok": 1},
            {"block_type": "attention"},
            {"block_type": "moe", "moe_intermediate_size": 64, "num_experts_per_tok": 2},
        ],
        mtp_block_configs=[{"block_type": "attention"}, {
            "block_type": "moe", "moe_intermediate_size": 32, "num_experts_per_tok": 2,
        }],
    )
    # The default seed leaves a top-k router boundary at ~1e-3, which FP16
    # cross-device rounding can flip and change the compared logits. Seed 143
    # keeps every boundary at least ~1.3e-2 clear on CPU and CUDA.
    model = varied_model(config, torch.float16, seed=143)
    weights = dict(model.state_dict())
    draft_key = "mtp.layers.0.eh_proj.weight"
    draft_weight = torch.arange(32, dtype=torch.float16).reshape(2, 16)
    weights[draft_key] = draft_weight
    if request.param == "convert_gptq_v2":
        for layer in (1, 3):
            for projection in ("up", "down"):
                parent = f"model.layers.{layer}.mixer.experts"
                weights[f"{parent}.{projection}_proj"] = torch.stack([
                    weights.pop(f"{parent}.{expert}.{projection}.weight") for expert in range(4)
                ])
    source = tmp_path_factory.mktemp("nemotron-puzzle") / "dense"
    model.save(source, shard=ShardConfig(layout="flat", max_shard_size="32KB"), state_dict=weights, save_original_format=False)
    save_tokenizer(source)
    result = convert_sharded(source, source.parent / "packed", request.param)
    from gptqmodel_torch.checkpoint import _checkpoint_index

    torch.testing.assert_close(_checkpoint_index(result).refs[draft_key].load(), draft_weight, atol=0, rtol=0)
    return result


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_nemotron_puzzle_checkpoint(packed_puzzle, device, tmp_path):
    # The FP16 expert and attention reductions can round differently across backends.
    compare_hybrid_checkpoint(packed_puzzle, device, tmp_path, atol=4e-3, state_atol=3e-3)


def _released_shapes(inventory):
    for template, dimensions, shape in inventory["tensor_key_ranges"]:
        ranges = []
        for dimension in dimensions:
            values = []
            for span in dimension.split(","):
                ends = list(map(int, span.split("-")))
                values.extend(range(ends[0], ends[-1] + 1))
            ranges.append(values)
        for indices in itertools.product(*ranges):
            yield template.format(*indices), tuple(shape)


def test_published_puzzle_inventory():
    from gptqmodel_torch.checkpoint import CheckpointIndexView, _model_index, _source_shapes
    from gptqmodel_torch.nemotron_h import StandaloneNemotronHPuzzle

    root = _INVENTORIES.parent.parent / "nemotron_h_puzzle"
    config = json.loads((root / "checkpoint_config.json").read_text())
    config["quantization_config"] = {"quant_method": "awq", "bits": 4, "group_size": 128}
    with torch.device("meta"):
        model = StandaloneNemotronHPuzzle(config)
    inventory = json.loads((root / "checkpoint_shapes.json").read_text())
    released = dict(_released_shapes(inventory["shapes"]))
    index = CheckpointIndexView({
        name: SimpleNamespace(shape=shape) for name, shape in released.items() if name.startswith(("model.", "lm_head."))
    })
    normalized = _model_index(index, model)
    actual, _ = _source_shapes(model)
    assert len(actual) == 41643
    assert actual == {name: ref.shape for name, ref in normalized.refs.items()}
    for index, block in enumerate(config["block_configs"]):
        if block["block_type"] == "moe":
            assert model.model.layers[index].mixer.routing[2] == block["num_experts_per_tok"]


def test_puzzle_layer_routing_config_round_trip():
    from gptqmodel_torch.dimensions import checkpoint_dimensions, model_dimensions

    published = {
        "model_type": "nemotron_h_puzzle",
        "num_experts_per_tok": 2,
        "block_configs": [
            {"block_type": "attention"},
            {"block_type": "moe", "num_experts_per_tok": 1},
            {"block_type": "moe", "num_experts_per_tok": 3},
        ],
        "mtp_block_configs": [
            {"block_type": "attention"},
            {"block_type": "moe", "num_experts_per_tok": 4},
        ],
    }
    runtime = model_dimensions(published)
    assert runtime["experts_per_token"] == 2
    assert runtime["block_configs"][1:] == [
        {"block_type": "moe", "experts_per_token": 1},
        {"block_type": "moe", "experts_per_token": 3},
    ]
    assert runtime["mtp_block_configs"][1]["experts_per_token"] == 4
    assert checkpoint_dimensions(runtime, source=published) == published


@pytest.mark.parametrize("release", ["8b", "nano"])
def test_published_shape_inventory(release):
    from types import SimpleNamespace

    from gptqmodel_torch.checkpoint import CheckpointIndexView, _model_index, _source_shapes
    from gptqmodel_torch.nemotron_h import StandaloneNemotronH

    inventory = json.loads(_INVENTORIES.read_text())[release]
    cfg = dict(inventory["config"], quantization_config={"quant_method": "awq", "bits": 4, "group_size": 32})
    with torch.device("meta"):
        model = StandaloneNemotronH(cfg)
    actual, _ = _source_shapes(model)
    released = {
        name.replace("backbone.", "model.", 1): shape
        for name, shape in _released_shapes(inventory["shapes"])
    }
    index = CheckpointIndexView({
        name: SimpleNamespace(shape=shape) for name, shape in released.items()
    })
    normalized = _model_index(index, model)
    assert actual == {name: ref.shape for name, ref in normalized.refs.items()}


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
