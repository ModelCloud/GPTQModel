# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from gptqmodel import OffloadConfig, SaveConfig, ShardConfig
from gptqmodel.utils.load_policy import PlacementConfig
from tests.test_standalone_llama import _worker, compare_decoding


@pytest.fixture(scope="module", params=["convert", "native_awq"])
def packed(tmp_path_factory, request):
    from gptqmodel.models.ports.qwen4.modeling_qwen4 import Qwen4ForCausalLM
    from tests.test_llama_local_port import save_tokenizer
    from tests.test_qwen4_released_ports import text_config

    root = tmp_path_factory.mktemp("qwen4_dense")
    config = text_config(
        False,
        vocab_size=96,
        hidden_size=64,
        intermediate_size=96,
        head_dim=16,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        indexer_head_dim=16,
        layer_types=["linear_attention", "indexed_attention", "linear_attention"],
        indexer_budget=9,
        indexer_compress_ratio=3,
        output_gate_type="sigmoid",
    )
    torch.manual_seed(932)
    model = Qwen4ForCausalLM(config).half().eval()
    model.save(root / "source", config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="48KB")))
    save_tokenizer(root / "source")
    publish_checkpoint(root, request.param)
    return root / "packed"


def publish_checkpoint(root, mode):
    if mode != "native_awq":
        _worker(mode, root / "source", "cpu", root / "packed")
    else:
        from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, EagerAttn, GPTQModel
        from gptqmodel.quantization import AWQConfig

        quant = AWQConfig(bits=4, group_size=32, sym=False, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=False), fallback=None)
        wrapper = GPTQModel.load(
            str(root / "source"), quantization=quant, backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.float16), attn=EagerAttn()
        )
        ids = torch.randint(3, 96, (5, 48), generator=torch.Generator().manual_seed(55))
        batches = [{"input_ids": row.tolist(), "attention_mask": [1] * len(row)} for row in ids]
        wrapper.quantize(CalibrationConfig(dataset=batches, min_length=1), backend=BACKEND.AWQ_TORCH)
        wrapper.save(str(root / "packed"))


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
def test_qwen4_compressed_and_recurrent_decoding(packed, tmp_path, device):
    compare_decoding(packed, tmp_path, device)


@torch.inference_mode()
def test_dense_alias_masked_compression(packed, tmp_path):
    from gptqmodel_torch import load_checkpoint

    config = json.loads((packed / "config.json").read_text())
    config["model_type"] = "qwen4_dense_text"
    (tmp_path / "config.json").write_text(json.dumps(config))
    for file in packed.iterdir():
        if file.is_file() and file.name != "config.json":
            (tmp_path / file.name).hardlink_to(file)

    model = load_checkpoint(tmp_path, device="cpu", dtype=torch.float16)
    ids = torch.tensor([[0, 0, 1, 7, 4, 8, 6, 5], [1, 3, 2, 7, 4, 9, 6, 2]])
    valid = ids.ne(0)
    positions = (valid.cumsum(dim=1) - 1).clamp_min(0)
    axes = positions.unsqueeze(0)
    expected = model(ids, position_ids=positions, attention_mask=valid).logits
    cache = None
    pieces = []
    for start, end in ((0, 4), (4, 7), (7, 8)):
        result = model(
            ids[:, start:end],
            position_ids=axes[:, :, start:end],
            attention_mask=valid[:, :end],
            cache=cache,
            use_cache=True,
        )
        pieces.append(result.logits)
        cache = result.cache
    torch.testing.assert_close(torch.cat(pieces, dim=1)[valid], expected[valid], atol=1e-3, rtol=2e-3)


@torch.inference_mode()
def _assert_composite_text_heads(source, families, tmp_path):
    from gptqmodel_torch import load_checkpoint

    text_config = json.loads((source / "config.json").read_text())
    quant = text_config.pop("quantization_config")
    config_path = tmp_path / "config.json"
    for file in source.iterdir():
        if file.is_file() and file.name != "config.json":
            (tmp_path / file.name).hardlink_to(file)
    tokens = torch.tensor([[1, 7, 4, 8, 6]])
    model = load_checkpoint(source, dtype=torch.float16)
    expected = model(tokens, use_cache=True)
    continuation = model(tokens[:, -1:], cache=expected.cache, use_cache=True).logits
    for i, family in enumerate(families):
        config = {"model_type": family, "text_config": text_config, "quantization_config": quant}
        if i % 2 == 0:
            config["architectures"] = text_config["architectures"]
        else:
            config["language_model_only"] = True
            causal = text_config["architectures"][0]
            config["architectures"] = [causal.removesuffix("ForCausalLM") + "ForConditionalGeneration"]
        config_path.write_text(json.dumps(config))
        model = load_checkpoint(tmp_path, dtype=torch.float16)
        actual = model(tokens, use_cache=True)
        torch.testing.assert_close(actual.logits, expected.logits, atol=0, rtol=0)
        torch.testing.assert_close(
            model(tokens[:, -1:], cache=actual.cache, use_cache=True).logits, continuation, atol=0, rtol=0,
        )


def test_dense_composite_types_select_text_head(packed, tmp_path):
    _assert_composite_text_heads(packed, ("qwen4", "qwen4_dense", "qwen4dense"), tmp_path)


@pytest.fixture(scope="module", params=["convert_gptq_v2", "native_awq"])
def experimental_packed(tmp_path_factory, request):
    from safetensors import safe_open

    from gptqmodel.models.ports.native.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
    from gptqmodel.models.ports.native.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM
    from tests.test_llama_local_port import save_tokenizer

    options = json.loads((Path(__file__).parent / "fixtures/ports/native_parity/qwen4_exp.json").read_text())["config"]
    options.update(
        hidden_size=64,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=96,
        head_dim=16,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_value_head_dim=16,
        linear_key_head_dim=16,
        indexer_head_dim=16,
        indexer_compress_ratio=3,
        indexer_budget=9,
    )
    root = tmp_path_factory.mktemp("qwen4_experimental")
    torch.manual_seed(44)
    model = Qwen4ExpForCausalLM(Qwen4ExpTextConfig(**options)).half().eval()
    ple = model.model.layers[0].ple
    with torch.no_grad():
        ple.conv1d.weight.uniform_(-0.09, 0.09)
    model.save(root / "source")
    save_tokenizer(root / "source")
    with safe_open(root / "source" / "model.safetensors", framework="pt") as reader:
        assert sum(".ngram_embedding.shard_" in name for name in reader.keys()) == 4
    publish_checkpoint(root, request.param)
    return root / "packed"


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
def test_qwen4_experimental_split_ple_experts_and_cached_decoding(experimental_packed, tmp_path, device):
    compare_decoding(experimental_packed, tmp_path, device)


def test_experimental_composite_type_selects_text_head(experimental_packed, tmp_path):
    _assert_composite_text_heads(experimental_packed, ("qwen4_exp",), tmp_path)


def test_legacy_35b_composite_label_selects_packed_text_layout():
    from gptqmodel.models.definitions.qwen4 import qwen4_35b_text_config
    from gptqmodel_torch.llama import decoder_class
    from gptqmodel_torch.qwen3_vl import StandaloneQwen4VLExp
    from gptqmodel_torch.qwen4 import StandaloneQwen4

    config = {
        "model_type": "qwen4_exp",
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "text_config": qwen4_35b_text_config().to_dict(),
        "quantization_config": {"bits": 4, "group_size": 32, "quant_method": "gptq", "format": "gptq_v2"},
    }
    cls = decoder_class(config)
    assert cls is StandaloneQwen4
    with torch.device("meta"):
        model = cls(config)
    assert model.config["architectures"] == ["Qwen4ExpForCausalLM"]
    assert "model.layers.3.self_attn.q.qweight" in model.state_dict()
    assert not hasattr(model.model, "visual")
    config["text_config"]["max_position_embeddings"] -= 1
    assert decoder_class(config) is StandaloneQwen4VLExp


def test_experimental_root_ple_shards_and_hash_types(experimental_packed, tmp_path):
    from safetensors.torch import save_file

    from gptqmodel_torch.checkpoint import quantize_checkpoint

    source = experimental_packed.parent / "source"
    (tmp_path / "config.json").write_bytes((source / "config.json").read_bytes())
    original = load_file(source / "model.safetensors")
    prefix = "model.layers.0.ple.ple_embedding."
    root = {}
    shards = []
    for name, value in original.items():
        if name.startswith(prefix + "ngram_embedding."):
            name = "model." + name.removeprefix(prefix)
            shards.append(value)
        elif name.startswith(prefix):
            name = "model.ple_embedding." + name.removeprefix(prefix)
        root[name] = value
    save_file(root, tmp_path / "model.safetensors")
    output = tmp_path.parent / (tmp_path.name + "_packed")
    quantize_checkpoint(tmp_path, output, group_size=32)
    packed = load_file(output / "model.safetensors")
    torch.testing.assert_close(packed[prefix + "ngram_embedding.weight"], torch.cat(shards), atol=0, rtol=0)
    assert packed[prefix + "layer_multipliers"].dtype == torch.int64

    key = "model.ple_embedding.layer_multipliers"
    root[key] = root[key].float()
    save_file(root, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="Invalid dense checkpoint tensor.*layer_multipliers"):
        quantize_checkpoint(tmp_path, tmp_path.parent / (tmp_path.name + "_bad_dtype"), group_size=32)
    del root["model.ngram_embedding.shard_1.weight"]
    save_file(root, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="nonconsecutive Qwen4 PLE shards"):
        quantize_checkpoint(tmp_path, tmp_path.parent / (tmp_path.name + "_missing"), group_size=32)


@pytest.fixture(scope="module", params=["convert_gptq_v2", "native_awq"])
def released_moe_packed(tmp_path_factory, request):
    from safetensors import safe_open

    from gptqmodel.models.ports.qwen4_moe import Qwen4MoeForCausalLM, Qwen4MoeTextConfig
    from tests.test_llama_local_port import save_tokenizer

    release = json.loads((Path(__file__).parent / "fixtures/ports/qwen4/moe_35b_inventory.json").read_text())
    options = dict(release["config"]["text_config"])
    options.update(
        vocab_size=96,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        layer_types=["linear_attention", "full_attention"],
        num_experts=4,
        num_experts_per_tok=2,
        norm_topk_prob=request.param == "native_awq",
        moe_intermediate_size=64,
        shared_expert_intermediate_size=96,
        indexer_head_dim=16,
        indexer_n_heads=2,
        indexer_budget=9,
        indexer_compress_ratio=3,
        hc_count=2,
        hc_lowrank=8,
        ple_layer_ids=[1],
        ngram_vocab_size_base=31,
        ple_embed_dim=16,
        split_ngram_parts=4,
        heads_per_ngram=2,
        make_ngram_vocab_size_divisible_by=8,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    torch.manual_seed(77)
    model = Qwen4MoeForCausalLM(Qwen4MoeTextConfig(**options)).half().eval()
    with torch.no_grad():
        # Exact ties exercise the released router's backend top-k ordering.
        model.model.layers[0].mlp.router.weight.zero_()
        model.model.layers[0].ple.conv1d.weight.uniform_(-0.09, 0.09)
    root = tmp_path_factory.mktemp("qwen4_moe")
    model.save(root / "source")
    save_tokenizer(root / "source")
    publish_checkpoint(root, request.param)
    keys = set()
    for file in (root / "packed").glob("*.safetensors"):
        with safe_open(file, framework="pt") as packed_file:
            keys.update(packed_file.keys())
    assert any(".mlp.experts." in key and key.endswith(".qweight") for key in keys)
    assert any(
        f"model.layers.0.mlp.shared_expert.{name}.qweight" in keys for name in ("gate", "gate_proj")
    )
    assert "model.layers.0.ple.ple_embedding.ngram_embedding.weight" in keys
    return root / "packed"


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
def test_released_moe_checkpoint_cached_and_interleaved(released_moe_packed, tmp_path, device):
    compare_decoding(released_moe_packed, tmp_path, device)


def test_moe_composite_types_select_text_head(released_moe_packed, tmp_path):
    _assert_composite_text_heads(released_moe_packed, ("qwen4_moe", "qwen4moe"), tmp_path)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
def test_large_canonical_ple_table_loads_by_rows(tmp_path, device):
    from dataclasses import replace
    from types import SimpleNamespace

    from datashoal import SafeTensors
    from datashoal.safetensors import TensorLimits
    from datashoal.torch_ranges import CheckpointIndex

    from gptqmodel_torch.qwen4_ple import normalize_ple_index
    from gptqmodel_torch.qwen4_ple_config import Qwen4PLEConfig

    prefix = "model.language_model"
    key = prefix + ".layers.0.ple.ple_embedding.ngram_embedding.weight"
    table = torch.arange(384, dtype=torch.float32).reshape(48, 8)
    file = tmp_path / "model.safetensors"
    SafeTensors.save(file, {key: table})
    index = CheckpointIndex([str(file)], limits=replace(TensorLimits(), max_materialized_bytes=96))
    shell = SimpleNamespace(get_submodule=lambda name: SimpleNamespace(weight=torch.empty_like(table, device="meta")))
    index = normalize_ple_index(index, Qwen4PLEConfig(layer_ids=[1], split_parts=2), shell, backbone=prefix)
    [(ref, result)] = index.load(
        granularity="tensor", zero_copy=False, assembly_device=device, assembly_dtype=torch.bfloat16
    )
    assert ref.name == key and result.device.type == device
    torch.testing.assert_close(result.cpu(), table.bfloat16(), atol=0, rtol=0)


def test_qwen4_ple_config_preserves_checkpoint_geometry():
    from gptqmodel_torch.dimensions import checkpoint_dimensions, model_dimensions
    from gptqmodel_torch.qwen4_ple_config import Qwen4PLEConfig

    source = {
        "model_type": "qwen4_moe",
        "text_config": {
            "hidden_size": 16, "ple_layer_ids": [3, 1], "ngram_size": 4,
            "ple_embed_dim": 12, "seed": 97, "split_ngram_parts": 2,
        },
        "vision_config": {"seed": 11},
    }
    runtime = model_dimensions(source)
    text = runtime["text_config"]
    assert text["hidden_size"] == 16
    assert text["ple"] == Qwen4PLEConfig(layer_ids=[3, 1], ngram_size=4, embed_dim=12, seed=97, split_parts=2)
    assert not Qwen4PLEConfig.wire_fields.keys() & text.keys()
    assert runtime["vision_config"] == source["vision_config"]
    assert model_dimensions(runtime) == runtime
    assert checkpoint_dimensions(runtime, source=source) == source
    text["ple"].layer_ids.append(2)
    assert checkpoint_dimensions(runtime, source=source)["text_config"]["ple_layer_ids"] == [3, 1, 2]
    assert source["text_config"]["ple_layer_ids"] == [3, 1]

    implicit = {"model_type": "qwen4_moe_text", "hidden_size": 64, "ple_embed_dim": None}
    grouped = model_dimensions(implicit)
    assert grouped["ple"].embed_dim == 64
    assert checkpoint_dimensions(grouped, source=implicit) == implicit
    with pytest.raises(ValueError, match="Conflicting"):
        model_dimensions({**implicit, "ple": {"embed_dim": 16}})
