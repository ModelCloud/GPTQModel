# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""``dequantize_model()`` must emit a loadable dense model.

The checkpoint-level dequantizer covers AWQ layouts, quantized embeddings, and
legacy ``quantize_config.json``-only checkpoints. The synthetic cases below
build the packed tensors from explicit codes, zero points, and scales, then
compare the dense weights against an independent fp64 oracle.
"""

import json
import math
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM

from gptqmodel import OffloadConfig
from gptqmodel.nn_modules.qlinear.torch import TorchQuantEmbeddings
from gptqmodel.quantization import FORMAT
from gptqmodel.utils.model_dequant import (
    _RESUME_MANIFEST_NAME,
    _gptq_embedding_model_definition,
    _resolve_dense_export_key_fn,
    _resolve_dense_export_transpose_fn,
    _resolve_legacy_dense_export_embedding_fn,
    copy_aux_files,
    dequantize_model,
    detect_format,
    pack_cols,
)


_LOCAL_AWQ = "/monster/data/model/AWQ-Llama-3.2-1B-g128-gemm"


def _pack_rows(values, bits):
    """Pack logical rows into GPTQ ``qweight`` words (32-bit int32)."""

    values = values.to(torch.int32)
    rows, cols = values.shape
    if bits == 3:
        if rows % 32 != 0:
            raise ValueError("3-bit rows must be divisible by 32")
        blocks = rows // 32
        values_i64 = (values.to(torch.int64) & 0x7).reshape(blocks, 32, cols)
        packed = torch.zeros((blocks * 3, cols), dtype=torch.int32)
        for block in range(blocks):
            word0 = torch.zeros((cols,), dtype=torch.int64)
            for idx in range(10):
                word0 |= values_i64[block, idx, :] << (3 * idx)
            word0 |= values_i64[block, 10, :] << 30
            word1 = (values_i64[block, 10, :] >> 2) & 0x1
            for idx in range(10):
                word1 |= values_i64[block, 11 + idx, :] << (1 + 3 * idx)
            word1 |= values_i64[block, 21, :] << 31
            word2 = (values_i64[block, 21, :] >> 1) & 0x3
            for idx in range(10):
                word2 |= values_i64[block, 22 + idx, :] << (2 + 3 * idx)
            packed[block * 3 + 0, :] = word0.to(torch.int32)
            packed[block * 3 + 1, :] = word1.to(torch.int32)
            packed[block * 3 + 2, :] = word2.to(torch.int32)
        return packed

    pack_factor = 32 // bits
    if rows % pack_factor:
        raise ValueError("rows must be divisible by the pack factor")
    words = (values.to(torch.int64) & ((1 << bits) - 1)).reshape(rows // pack_factor, pack_factor, cols)
    shifts = (torch.arange(pack_factor, dtype=torch.int64) * bits).view(1, pack_factor, 1)
    return (words << shifts).sum(dim=1).to(torch.int32)


def _oracle_weight(codes, zeros, scales, group_size):
    in_features = codes.shape[0]
    groups = 1 if group_size <= 0 else in_features // group_size
    g_idx = torch.arange(in_features, dtype=torch.long) // (in_features if groups == 1 else group_size)
    return ((codes.to(torch.float64) - zeros.to(torch.float64)[g_idx]) * scales.to(torch.float64)[g_idx]).T


def _packed_module(prefix, bits, in_features, out_features, group_size, seed):
    generator = torch.Generator().manual_seed(seed)
    high = (1 << bits) - 1
    groups = 1 if group_size <= 0 else in_features // group_size
    codes = torch.randint(0, high + 1, (in_features, out_features), generator=generator, dtype=torch.int32)
    zeros = torch.randint(0, high + 1, (groups, out_features), generator=generator, dtype=torch.int32)
    scales = torch.rand((groups, out_features), generator=generator, dtype=torch.float32) + 0.01
    g_idx = (torch.arange(in_features, dtype=torch.long) // (in_features if groups == 1 else group_size)).to(torch.int32)
    tensors = {
        f"{prefix}.qweight": _pack_rows(codes, bits),
        f"{prefix}.qzeros": pack_cols(zeros, bits, pack_dtype=torch.int32),
        f"{prefix}.scales": scales,
        f"{prefix}.g_idx": g_idx,
    }
    return tensors, _oracle_weight(codes, zeros, scales, group_size)


def _packed_embedding(
    prefix,
    *,
    bits,
    vocab,
    hidden,
    group_size,
    seed,
    fmt=FORMAT.GPTQ_V2,
):
    """Pack a real ``nn.Embedding`` through ``TorchQuantEmbeddings.pack_original``.

    The source rows are exact integers inside the symmetric code range with
    unit scales, so the independent oracle is the source weight itself.
    """

    generator = torch.Generator().manual_seed(seed)
    zero = 1 << (bits - 1)
    high = (1 << bits) - 1 - zero
    source = torch.randint(
        -zero, high + 1, (vocab, hidden), generator=generator, dtype=torch.int32
    ).to(torch.float32)
    embedding = nn.Embedding(vocab, hidden)
    with torch.no_grad():
        embedding.weight.copy_(source)

    groups = math.ceil(vocab / group_size)
    module = TorchQuantEmbeddings(
        bits=bits,
        group_size=group_size,
        sym=True,
        desc_act=False,
        in_features=vocab,
        out_features=hidden,
        pack_dtype=torch.int32,
        bias=False,
        format=fmt,
    )
    module.pack_original(
        embedding,
        scales=torch.ones(hidden, groups, dtype=torch.float32),
        zeros=torch.full((hidden, groups), zero, dtype=torch.int32),
        g_idx=torch.arange(vocab, dtype=torch.int32) // group_size,
    )
    state = {
        name: tensor.contiguous()
        for name, tensor in module.state_dict().items()
        if name != "qzeros_format"
    }
    return {f"{prefix}.{name}": tensor for name, tensor in state.items()}, source


def _write_sharded_checkpoint(path: Path, config: dict, shards: list[dict[str, torch.Tensor]]) -> None:
    """Write a safetensors checkpoint whose tensors are split across explicit shards."""
    path.mkdir()
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    weight_map = {}
    count = len(shards)
    for index, tensors in enumerate(shards, start=1):
        filename = f"model-{index:05d}-of-{count:05d}.safetensors"
        save_file(
            {name: tensor.contiguous() for name, tensor in tensors.items()},
            str(path / filename),
        )
        weight_map.update(dict.fromkeys(tensors, filename))
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}),
        encoding="utf-8",
    )


@pytest.mark.parametrize(
    ("family", "legacy_experts"),
    [("phi3", 0), ("mixtral", 0), ("mixtral", 1), ("mixtral", 2)],
)
def test_dequantize_model_fuses_split_mlp_and_expert_banks(tmp_path, family, legacy_experts):
    """Dense export publishes fused projections for Phi-3 and Mixtral across shards."""
    from safetensors.torch import load_file

    torch.manual_seed(37)
    common = {
        "vocab_size": 64,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "max_position_embeddings": 64,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "tie_word_embeddings": False,
    }
    if family == "phi3":
        cfg = AutoConfig.for_model(
            "phi3",
            ffn_dim=128,
            rotary_dim=16,
            sliding_window=32,
            **common,
        )
    else:
        cfg = AutoConfig.for_model(
            "mixtral",
            num_local_experts=2,
            num_experts_per_tok=1,
            **common,
        )
    stock = AutoModelForCausalLM.from_config(cfg).eval().float()
    state = {name: tensor.detach().clone() for name, tensor in stock.state_dict().items()}

    shards = []
    expected = {}
    if family == "phi3":
        gate_up = state.pop("model.layers.0.mlp.gate_up_proj.weight")
        down = state.pop("model.layers.0.mlp.down_proj.weight")
        gate, up = gate_up.chunk(2, dim=0)
        expected_by_projection = {}
        for projection, weight, seed in (
            ("gate", gate, 1),
            ("up", up, 2),
            ("down", down, 3),
        ):
            packed, oracle = _packed_module(
                f"model.layers.0.mlp.{projection}",
                4,
                weight.shape[1],
                weight.shape[0],
                32,
                seed,
            )
            shards.append(packed)
            expected_by_projection[projection] = oracle
        expected["model.layers.0.mlp.gate_up_proj.weight"] = torch.cat(
            [expected_by_projection["gate"], expected_by_projection["up"]],
            dim=0,
        )
        expected["model.layers.0.mlp.down_proj.weight"] = expected_by_projection["down"]
    else:
        router = state.pop("model.layers.0.mlp.gate.weight")
        router_key = "model.layers.0.block_sparse_moe.gate.weight" if legacy_experts else "model.layers.0.mlp.router.weight"
        state[router_key] = router
        gate_up_bank = state.pop("model.layers.0.mlp.experts.gate_up_proj")
        down_bank = state.pop("model.layers.0.mlp.experts.down_proj")
        gates = []
        ups = []
        downs = []
        for expert in range(2):
            gate, up = gate_up_bank[expert].chunk(2, dim=0)
            down = down_bank[expert]
            for projection, weight, seed in (
                ("gate", gate, 10 + expert * 3),
                ("up", up, 11 + expert * 3),
                ("down", down, 12 + expert * 3),
            ):
                if expert < legacy_experts:
                    legacy_projection = {"gate": "w1", "up": "w3", "down": "w2"}[projection]
                    prefix = f"model.layers.0.block_sparse_moe.experts.{expert}.{legacy_projection}"
                else:
                    prefix = f"model.layers.0.mlp.experts.{expert}.{projection}"
                packed, oracle = _packed_module(
                    prefix,
                    4,
                    weight.shape[1],
                    weight.shape[0],
                    32,
                    seed,
                )
                shards.append(packed)
                if projection == "gate":
                    gates.append(oracle)
                elif projection == "up":
                    ups.append(oracle)
                else:
                    downs.append(oracle)
        expected["model.layers.0.mlp.experts.gate_up_proj"] = torch.stack(
            [torch.cat([gate, up], dim=0) for gate, up in zip(gates, ups)],
            dim=0,
        )
        expected["model.layers.0.mlp.experts.down_proj"] = torch.stack(downs, dim=0)
    shards.append(state)

    source = tmp_path / f"{family}_source"
    config = cfg.to_dict()
    config["quantization_config"] = {
        "quant_method": "gptq",
        "checkpoint_format": "gptq_v2",
        "bits": 4,
        "group_size": 32,
        "sym": True,
        "desc_act": False,
    }
    _write_sharded_checkpoint(source, config, shards)

    out = tmp_path / f"{family}_dense"
    dequantize_model(src=source, dst=out, dtype=torch.float32, device="cpu")
    dense = {}
    for shard in sorted(out.glob("*.safetensors")):
        dense.update(load_file(str(shard)))
    for key, value in expected.items():
        assert key in dense, key
        torch.testing.assert_close(dense[key], value.to(torch.float32), rtol=1e-4, atol=1e-4)
    if family == "phi3":
        assert "model.layers.0.mlp.gate_proj.weight" not in dense
        assert "model.layers.0.mlp.up_proj.weight" not in dense
    else:
        for expert in range(2):
            for projection in ("gate_proj", "up_proj", "down_proj"):
                assert f"model.layers.0.mlp.experts.{expert}.{projection}.weight" not in dense
        assert "model.layers.0.mlp.gate.weight" in dense

    reloaded, info = AutoModelForCausalLM.from_pretrained(
        str(out), dtype=torch.float32, output_loading_info=True
    )
    assert not info["missing_keys"]
    assert not info["unexpected_keys"]
    for key, value in expected.items():
        torch.testing.assert_close(
            reloaded.state_dict()[key], value.to(torch.float32), rtol=1e-4, atol=1e-4
        )
    with torch.no_grad():
        logits = reloaded(torch.tensor([[1, 3, 5, 7]])).logits
        stock.load_state_dict(expected, strict=False)
        reference = stock(torch.tensor([[1, 3, 5, 7]])).logits
    torch.testing.assert_close(logits, reference)

    dequantize_model(src=source, dst=out, dtype=torch.float32, device="cpu", resume=True)
    resumed = {}
    for shard in sorted(out.glob("*.safetensors")):
        resumed.update(load_file(str(shard)))
    assert set(resumed) == set(dense)
    for key in expected:
        torch.testing.assert_close(resumed[key], dense[key])
    assert not list(tmp_path.glob(".gptqmodel-dense-export-fusion-*"))


def test_dequantize_model_rejects_a_fusion_with_no_decoded_members(tmp_path):
    parent = "model.layers.0.mlp"
    gate, _ = _packed_module(f"{parent}.gate", 4, 32, 32, 32, 1)
    up, _ = _packed_module(f"{parent}.up", 4, 32, 32, 32, 2)
    config = {
        "model_type": "phi3",
        "quantization_config": {
            "quant_method": "gptq",
            "checkpoint_format": "gptq_v2",
            "bits": 4,
            "group_size": 32,
            "ignored_layers": [f"{parent}.gate", f"{parent}.up"],
        },
    }
    source = tmp_path / "source"
    out = tmp_path / "dense"
    _write_sharded_checkpoint(source, config, [gate, up, {f"{parent}.down.weight": torch.eye(32)}])

    with pytest.raises(ValueError, match=r"Incomplete dense export fusion.*fused_gate_up"):
        dequantize_model(src=source, dst=out, device="cpu")

    assert not (out / "model.safetensors.index.json").exists()
    assert not (out / "config.json").exists()


def _tiny_llama_checkpoint(path: Path, *, bits: int, lm_head_bits: int, legacy_config: bool):
    hidden = 32
    vocab = 64
    intermediate = 64
    config = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": hidden,
        "intermediate_size": intermediate,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": hidden // 2,
        "vocab_size": vocab,
        "max_position_embeddings": 64,
        "tie_word_embeddings": False,
        "rms_norm_eps": 1e-5,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "dtype": "float32",
    }
    quantize_config = {
        "bits": bits,
        "group_size": 32,
        "desc_act": False,
        "sym": True,
        "quant_method": "gptq",
        "checkpoint_format": "gptq_v2",
        "dynamic": {"lm_head": {"bits": lm_head_bits}},
    }
    if legacy_config:
        (path / "quantize_config.json").write_text(json.dumps(quantize_config), encoding="utf-8")
    else:
        config["quantization_config"] = quantize_config

    embed, embed_expected = _packed_embedding(
        "model.embed_tokens",
        bits=bits,
        vocab=vocab,
        hidden=hidden,
        group_size=32,
        seed=1,
    )
    embed_expected = embed_expected.to(torch.float64)
    q_proj, q_proj_expected = _packed_module(
        "model.layers.0.self_attn.q_proj", bits, hidden, hidden, 32, 2
    )
    lm_head, lm_head_expected = _packed_module("lm_head", lm_head_bits, hidden, vocab, 32, 3)

    generator = torch.Generator().manual_seed(9)
    def dense(shape):
        return torch.randn(shape, generator=generator, dtype=torch.float32) * 0.02

    tensors = {
        **embed,
        **q_proj,
        **lm_head,
        "model.layers.0.input_layernorm.weight": torch.ones(hidden),
        "model.layers.0.post_attn_layernorm.weight": torch.ones(hidden),
        "model.layers.0.self_attn.k_proj.weight": dense((hidden, hidden)),
        "model.layers.0.self_attn.v_proj.weight": dense((hidden, hidden)),
        "model.layers.0.self_attn.o_proj.weight": dense((hidden, hidden)),
        "model.layers.0.mlp.gate_proj.weight": dense((intermediate, hidden)),
        "model.layers.0.mlp.up_proj.weight": dense((intermediate, hidden)),
        "model.layers.0.mlp.down_proj.weight": dense((hidden, intermediate)),
        "model.norm.weight": torch.ones(hidden),
    }
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    save_file({key: value.contiguous() for key, value in tensors.items()}, str(path / "model.safetensors"))
    return {
        "model.embed_tokens.weight": embed_expected,
        "model.layers.0.self_attn.q_proj.weight": q_proj_expected,
        "lm_head.weight": lm_head_expected,
    }


@pytest.mark.parametrize("bits,lm_head_bits", [(3, 4), (4, 8)])
def test_dequantize_model_quantized_embeddings_and_dynamic_bits(tmp_path, bits, lm_head_bits):
    source = tmp_path / "source"
    source.mkdir()
    expected = _tiny_llama_checkpoint(
        source, bits=bits, lm_head_bits=lm_head_bits, legacy_config=False
    )

    out = tmp_path / "out"
    dequantize_model(src=source, dst=out)

    saved_config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert "quantization_config" not in saved_config

    model, loading_info = AutoModelForCausalLM.from_pretrained(str(out), output_loading_info=True)
    assert not loading_info["missing_keys"]
    assert not loading_info["unexpected_keys"]
    logits = model(torch.tensor([[1, 2, 3, 4]])).logits
    assert torch.isfinite(logits).all()

    loaded_state = model.state_dict()
    for key, oracle in expected.items():
        torch.testing.assert_close(
            loaded_state[key].to(torch.float64), oracle, rtol=1e-2, atol=2e-2
        )

    from safetensors import safe_open

    with safe_open(str(out / "model.safetensors"), framework="pt") as reader:
        for key, oracle in expected.items():
            # Export writes the checkpoint dtype (float32 for this fixture);
            # keep the tolerance loose enough for half-precision checkpoints.
            torch.testing.assert_close(
                reader.get_tensor(key).to(torch.float64), oracle, rtol=1e-2, atol=2e-2
            )


def _write_embedding_checkpoint(
    path: Path,
    *,
    prefix: str,
    vocab: int,
    hidden: int,
    bits: int = 4,
    group_size: int = 32,
    fmt: FORMAT = FORMAT.GPTQ_V2,
    metadata: dict | None = None,
    model_type: str = "llama",
):
    tensors, expected = _packed_embedding(
        prefix,
        bits=bits,
        vocab=vocab,
        hidden=hidden,
        group_size=group_size,
        seed=vocab * 1000 + hidden * 10 + bits,
        fmt=fmt,
    )
    quantization_config = {
        "quant_method": "gptq",
        "checkpoint_format": fmt.value,
        "bits": bits,
        "group_size": group_size,
        "sym": True,
        "desc_act": False,
    }
    if metadata is not None:
        quantization_config["meta"] = metadata
    config = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": model_type,
        "hidden_size": hidden,
        "vocab_size": vocab,
        "quantization_config": quantization_config,
    }
    path.mkdir()
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    save_file(tensors, str(path / "model.safetensors"))
    return expected


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="accelerator required"
            ),
        ),
    ],
)
@pytest.mark.parametrize(
    ("vocab", "hidden", "bits", "fmt"),
    [
        (17, 32, 4, FORMAT.GPTQ_V2),
        (32, 32, 4, FORMAT.GPTQ_V2),
        (64, 32, 4, FORMAT.GPTQ_V2),
        (17, 36, 4, FORMAT.GPTQ_V2),
        (17, 36, 4, FORMAT.GPTQ),
        (17, 32, 2, FORMAT.GPTQ_V2),
        (17, 32, 8, FORMAT.GPTQ_V2),
        (32, 32, 4, FORMAT.GPTQ_P),
        (64, 32, 4, FORMAT.GPTQ_P),
        (64, 32, 5, FORMAT.GPTQ_P),
    ],
)
def test_dequantize_model_preserves_quantized_embedding_layout(
    tmp_path, device, vocab, hidden, bits, fmt
):
    """A packed embedding exports ``[vocab, hidden]`` with its padding trimmed."""

    from safetensors.torch import load_file

    prefix = "model.embed_tokens"
    source = tmp_path / "source"
    expected = _write_embedding_checkpoint(
        source,
        prefix=prefix,
        vocab=vocab,
        hidden=hidden,
        bits=bits,
        fmt=fmt,
    )

    out = tmp_path / "dense"
    dequantize_model(src=source, dst=out, dtype=torch.float32, device=device)

    exported = load_file(str(out / "model.safetensors"))
    weight = exported[f"{prefix}.weight"]
    assert tuple(weight.shape) == (vocab, hidden)
    torch.testing.assert_close(weight, expected, rtol=0, atol=0)


def test_dequantize_model_reads_declared_embedding_modules(tmp_path):
    """Checkpoint metadata carries the embedding role for a custom module name."""

    from safetensors.torch import load_file

    prefix = "custom.token_table"
    source = tmp_path / "source"
    expected = _write_embedding_checkpoint(
        source,
        prefix=prefix,
        vocab=17,
        hidden=32,
        metadata={"embedding_modules": [prefix]},
    )

    out = tmp_path / "dense"
    dequantize_model(src=source, dst=out, dtype=torch.float32, device="cpu")

    exported = load_file(str(out / "model.safetensors"))
    weight = exported[f"{prefix}.weight"]
    assert tuple(weight.shape) == (17, 32)
    torch.testing.assert_close(weight, expected, rtol=0, atol=0)


def test_dense_export_rejects_invalid_embedding_metadata_before_creating_output(tmp_path):
    source = tmp_path / "source"
    _write_embedding_checkpoint(
        source, prefix="model.embed_tokens", vocab=32, hidden=32,
        metadata={"embedding_modules": "model.embed_tokens"},
    )
    out = tmp_path / "dense"
    with pytest.raises(ValueError, match="embedding_modules must be a list"):
        dequantize_model(src=source, dst=out, dtype=torch.float32, device="cpu")
    assert not out.exists()


@pytest.mark.parametrize(
    ("model_type", "runtime_prefix"),
    [("llama", "model.token_embedding"), ("qwen2_vl", "model.language_model.token_embedding")],
)
@pytest.mark.parametrize("use_runtime_name", [True, False])
def test_dense_export_uses_dynamic_embedding_bits_with_published_key(
    tmp_path, model_type, runtime_prefix, use_runtime_name,
):
    from safetensors.torch import load_file

    prefix = "model.embed_tokens"
    source = tmp_path / "source"
    expected = _write_embedding_checkpoint(
        source, prefix=prefix, vocab=32, hidden=32, bits=8,
        metadata={"embedding_modules": [prefix]}, model_type=model_type,
    )
    config_path = source / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["quantization_config"].update(
        bits=4, dynamic={(runtime_prefix if use_runtime_name else prefix): {"bits": 8}, ".*": {"bits": 4}},
    )
    config_path.write_text(json.dumps(config), encoding="utf-8")

    out = tmp_path / "dense"
    dequantize_model(src=source, dst=out, dtype=torch.float32, device="cpu")
    exported = load_file(str(out / "model.safetensors"))
    torch.testing.assert_close(exported[f"{prefix}.weight"], expected, rtol=0, atol=0)


def test_dense_export_respects_empty_embedding_module_list(tmp_path):
    from safetensors.torch import load_file

    prefix = "model.embedding"
    source = tmp_path / "source"
    expected = _write_embedding_checkpoint(
        source, prefix=prefix, vocab=32, hidden=32,
        metadata={"embedding_modules": []},
    )
    out = tmp_path / "dense"
    dequantize_model(src=source, dst=out, dtype=torch.float32, device="cpu")
    exported = load_file(str(out / "model.safetensors"))
    torch.testing.assert_close(exported[f"{prefix}.weight"], expected.T, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("model_type", "prefix", "published"),
    [
        ("chatglm", "transformer.embedding.word_embeddings", "transformer.embedding.word_embeddings"),
        ("chatglm", "transformer.embedding.token_embedding", "transformer.embedding.word_embeddings"),
        ("modernbert-decoder", "model.embeddings.token_embedding", "model.embeddings.tok_embeddings"),
        ("xlnet", "transformer.word_embedding", "transformer.word_embedding"),
    ],
)
def test_dequantize_legacy_nested_embeddings(tmp_path, model_type, prefix, published):
    from safetensors.torch import load_file

    source = tmp_path / "source"
    # Use a square, non-symmetric table so transposing it survives a shape check.
    expected = _write_embedding_checkpoint(
        source, prefix=prefix, vocab=32, hidden=32, model_type=model_type,
    )

    out = tmp_path / "dense"
    dequantize_model(src=source, dst=out, dtype=torch.float32, device="cpu")
    exported = load_file(str(out / "model.safetensors"))
    torch.testing.assert_close(exported[f"{published}.weight"], expected, rtol=0, atol=0)


@pytest.mark.parametrize("change", ["exporter", "metadata"])
def test_dense_embedding_resume_rebuilds_stale_orientation(tmp_path, change):
    from safetensors.torch import load_file

    prefix = "custom.token_table"
    name = f"{prefix}.weight"
    source = tmp_path / "source"
    expected = _write_embedding_checkpoint(source, prefix=prefix, vocab=32, hidden=32)
    out = tmp_path / "dense"
    dequantize_model(src=source, dst=out, dtype=torch.float32, device="cpu")

    shard = out / "model.safetensors"
    torch.testing.assert_close(load_file(str(shard))[name], expected.T, rtol=0, atol=0)

    config_path = source / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["quantization_config"]["meta"] = {"embedding_modules": [prefix]}
    config_path.write_text(json.dumps(config), encoding="utf-8")

    if change == "exporter":
        # Start with the current source identity, but substitute a completed
        # shard in the layout and manifest version used by the previous exporter.
        dequantize_model(src=source, dst=out, dtype=torch.float32, device="cpu", resume=True)
        save_file({name: expected.T.contiguous()}, str(shard))
        manifest = out / _RESUME_MANIFEST_NAME
        identity = json.loads(manifest.read_text(encoding="utf-8"))
        identity["export_key_vocabulary"] = "published_v5"
        manifest.write_text(json.dumps(identity), encoding="utf-8")

    dequantize_model(src=source, dst=out, dtype=torch.float32, device="cpu", resume=True)
    torch.testing.assert_close(load_file(str(shard))[name], expected, rtol=0, atol=0)


def test_gptq_dense_export_preserves_gpt2_conv1d_layout(tmp_path):
    """GPT-2 GPTQ weights export as published Conv1D [in, out] matrices."""
    from test_llama_local_port import save_tokenizer

    from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, PlacementConfig, QuantizeConfig

    source = tmp_path / "gpt2"
    config = AutoConfig.for_model(
        "gpt2",
        vocab_size=64,
        n_positions=64,
        n_embd=64,
        n_layer=1,
        n_head=4,
        n_inner=128,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    AutoModelForCausalLM.from_config(config).eval().half().save_pretrained(source)
    save_tokenizer(source)
    quantize_config = QuantizeConfig(
        bits=4, group_size=32, desc_act=False, sym=True, offload=OffloadConfig(enabled=False)
    )
    model = GPTQModel.load(
        str(source),
        quantization=quantize_config,
        dtypes=DtypeConfig(compute=torch.float16),
        backend=BACKEND.TORCH,
        placement=PlacementConfig(device="cpu"),
    )
    calibration = [
        {"input_ids": [1, 3, 5, 7, 9, 11, 13, 15], "attention_mask": [1] * 8}
    ] * 4
    model.quantize(CalibrationConfig(dataset=calibration, batch_size=2, min_length=1))

    packed = tmp_path / "packed"
    model.save(str(packed))
    dense = tmp_path / "dense"
    dequantize_model(src=packed, dst=dense, dtype=torch.float32, device="cpu")

    loaded, info = AutoModelForCausalLM.from_pretrained(
        str(dense), dtype=torch.float32, output_loading_info=True
    )
    assert not info["missing_keys"]
    assert not info["unexpected_keys"]
    with torch.inference_mode():
        assert torch.isfinite(loaded(torch.tensor([[1, 3, 5, 7]])).logits).all()



@pytest.mark.parametrize("family,quant_format", (("gpt2", "gptq"), ("gpt2", "fp8"), ("gpt_bigcode", "gptq")))
def test_dense_export_preserves_dense_neighbors_and_cross_attention(tmp_path, family, quant_format):
    config_kwargs = {"multi_query": False} if family == "gpt_bigcode" else {}
    config = AutoConfig.for_model(
        family,
        vocab_size=64,
        n_positions=64,
        n_embd=32,
        n_layer=1,
        n_head=4,
        n_inner=64,
        add_cross_attention=True,
        bos_token_id=1,
        eos_token_id=2,
        **config_kwargs,
    )
    stock = AutoModelForCausalLM.from_config(config)
    source = tmp_path / "packed"
    config.save_pretrained(source)
    config_path = source / "config.json"
    config_dict = json.loads(config_path.read_text())
    block = "transformer.h.0"
    packed_key = f"{block}.attn.c_attn.weight"
    packed_module = f"{block}.self_attn.fused_qkv"
    expected = stock.state_dict()
    if quant_format == "gptq":
        config_dict["quantization_config"] = {
            "quant_method": "gptq",
            "format": "gptq_v2",
            "bits": 4,
            "group_size": 32,
        }
        packed_tensors, logical_weight = _packed_module(packed_module, 4, 32, 96, 32, seed=11)
    else:
        config_dict["quantization_config"] = {"quant_method": "fp8", "weight_block_size": [96, 32]}
        codes = (torch.arange(96 * 32).reshape(96, 32) % 13 - 6).to(torch.float8_e4m3fn)
        packed_tensors = {
            f"{packed_module}.weight": codes,
            f"{packed_module}.weight_scale": torch.tensor([[0.25]]),
        }
        logical_weight = codes.float() * 0.25
    config_path.write_text(json.dumps(config_dict))
    expected[packed_key] = (logical_weight.T if family == "gpt2" else logical_weight).float()
    cross_attention = {
        f"{block}.crossattention.c_attn": f"{block}.cross_attn.fused_qkv",
        f"{block}.crossattention.q_attn": f"{block}.cross_attn.q",
        f"{block}.crossattention.c_proj": f"{block}.cross_attn.out",
    }
    for name, tensor in stock.state_dict().items():
        if name != packed_key:
            module, field = name.rsplit(".", 1)
            packed_tensors[f"{cross_attention.get(module, module)}.{field}"] = tensor.clone()
    save_file(packed_tensors, source / "model.safetensors")

    dense = tmp_path / "dense"
    dequantize_model(src=source, dst=dense, dtype=torch.float32, device="cpu")
    loaded, info = AutoModelForCausalLM.from_pretrained(dense, output_loading_info=True)
    assert not info["missing_keys"], info["missing_keys"]
    assert not info["unexpected_keys"], info["unexpected_keys"]
    torch.testing.assert_close(loaded.state_dict(), expected, rtol=0, atol=0)


def test_dequantize_model_accepts_legacy_quantize_config_only(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    expected = _tiny_llama_checkpoint(
        source, bits=4, lm_head_bits=4, legacy_config=True
    )

    out = tmp_path / "out"
    dequantize_model(src=source, dst=out)

    assert (out / "model.safetensors").is_file()
    model, loading_info = AutoModelForCausalLM.from_pretrained(str(out), output_loading_info=True)
    assert not loading_info["missing_keys"]
    assert not loading_info["unexpected_keys"]
    assert torch.isfinite(model(torch.tensor([[1, 2, 3]])).logits).all()

    from safetensors import safe_open

    with safe_open(str(out / "model.safetensors"), framework="pt") as reader:
        for key, oracle in expected.items():
            torch.testing.assert_close(
                reader.get_tensor(key).to(torch.float64), oracle, rtol=1e-2, atol=2e-2
            )


@pytest.mark.skipif(not Path(_LOCAL_AWQ).is_dir(), reason="local AWQ checkpoint not present")
def test_dequantize_model_awq_checkpoint_reloads(tmp_path):
    out = tmp_path / "out"
    dequantize_model(src=_LOCAL_AWQ, dst=out)

    saved_config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert "quantization_config" not in saved_config

    model = AutoModelForCausalLM.from_pretrained(str(out))
    logits = model(torch.tensor([[1, 2, 3]])).logits
    assert logits.shape[-1] == model.config.vocab_size
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize(
    ("method", "format_name"),
    [
        ("gguf", "q4_k_m"),
        ("exl3", "exl3"),
        ("gptvq", "gptvq"),
        ("spqr", "spqr"),
        ("duquant", "duquant"),
    ],
)
def test_dequantize_model_refuses_a_method_without_a_dense_decoder(tmp_path, method, format_name):
    """Tensor-name sniffing decoded these with a different layout (#4786).

    Paro and MACaQ each carry packed tensor names that overlap another
    method. Decoding them with the wrong layout dropped their rotation,
    reported success, and wrote a dense checkpoint whose weights ran but were
    garbage (nll 1.5 -> 13); they now have explicit decoders and are covered
    by their own export tests.
    """

    model_dir = tmp_path / "quantized"
    model_dir.mkdir()
    save_file(
        {
            "model.layers.0.mlp.up_proj.qweight": torch.zeros((8, 8), dtype=torch.int32),
        },
        str(model_dir / "model.safetensors"),
    )
    payload = {
        "quantization_config": {"method": method, "format": format_name, "bits": 4}
    }
    (model_dir / "config.json").write_text(json.dumps(payload), encoding="utf-8")

    output_dir = tmp_path / "dense"
    with pytest.raises(NotImplementedError, match=method):
        dequantize_model(src=model_dir, dst=output_dir)
    # The refusal happens before the output directory is created, so a failed
    # export leaves nothing behind for the next run to mistake for a result.
    assert not output_dir.exists()

    # The declared method decides; its `format` is only a sub-format of it.
    assert detect_format(model_dir, payload) == method
_QUANT_METADATA_FILES = ("quantize_config.json", "quant_config.json", "quant_log.csv")


def test_dequantize_model_drops_quantization_metadata(tmp_path):
    """A dense checkpoint must not keep metadata that makes it look quantized."""

    source = tmp_path / "source"
    source.mkdir()
    _tiny_llama_checkpoint(source, bits=4, lm_head_bits=4, legacy_config=True)
    (source / "quant_config.json").write_text("{}", encoding="utf-8")
    (source / "quant_log.csv").write_text("layer,bits\n", encoding="utf-8")

    out = tmp_path / "out"
    dequantize_model(src=source, dst=out)

    assert (out / "model.safetensors").is_file()
    for name in _QUANT_METADATA_FILES:
        assert not (out / name).exists(), f"dense output kept quantization metadata: {name}"
        assert (source / name).exists(), f"dequantization must not delete the source file: {name}"


def test_copy_aux_files_still_copies_quantization_metadata(tmp_path):
    """Quantized checkpoints keep their metadata; only the dense output drops it."""

    source = tmp_path / "source"
    source.mkdir()
    for name in _QUANT_METADATA_FILES:
        (source / name).write_text("{}", encoding="utf-8")

    out = tmp_path / "out"
    out.mkdir()
    copy_aux_files(source, out, skip=set())

    for name in _QUANT_METADATA_FILES:
        assert (out / name).is_file()


def test_dequantize_model_maps_canonical_runtime_keys_to_published_hf_names(tmp_path):
    """Canonical GPTQModel 7.15 runtime keys must export under published HF names (#8079)."""
    hidden = 32
    vocab = 64
    intermediate = 64
    source = tmp_path / "canonical_source"
    source.mkdir()
    config = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": hidden,
        "intermediate_size": intermediate,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": hidden // 2,
        "vocab_size": vocab,
        "max_position_embeddings": 64,
        "tie_word_embeddings": False,
        "rms_norm_eps": 1e-5,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "dtype": "float32",
        "quantization_config": {
            "bits": 4,
            "group_size": 32,
            "desc_act": False,
            "sym": True,
            "quant_method": "gptq",
            "checkpoint_format": "gptq_v2",
        },
    }
    q_packed, q_expected = _packed_module("model.layers.0.self_attn.q", 4, hidden, hidden, 32, 11)
    down_packed, down_expected = _packed_module("model.layers.0.mlp.down", 4, intermediate, hidden, 32, 12)

    generator = torch.Generator().manual_seed(17)

    def dense(shape):
        return torch.randn(shape, generator=generator, dtype=torch.float32) * 0.02

    embed_weight = dense((vocab, hidden))
    tensors = {
        **q_packed,
        **down_packed,
        "model.token_embedding.weight": embed_weight,
        "model.layers.0.input_layernorm.weight": torch.ones(hidden),
        "model.layers.0.post_attn_layernorm.weight": torch.ones(hidden),
        "model.layers.0.self_attn.k.weight": dense((hidden, hidden)),
        "model.layers.0.self_attn.v.weight": dense((hidden, hidden)),
        "model.layers.0.self_attn.out.weight": dense((hidden, hidden)),
        "model.layers.0.mlp.gate.weight": dense((intermediate, hidden)),
        "model.layers.0.mlp.up.weight": dense((intermediate, hidden)),
        "model.norm.weight": torch.ones(hidden),
        "lm_head.weight": dense((vocab, hidden)),
    }
    (source / "config.json").write_text(json.dumps(config), encoding="utf-8")
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(source / "model.safetensors"))

    out = tmp_path / "dense"
    dequantize_model(src=source, dst=out)

    index = json.loads((out / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert "model.embed_tokens.weight" in index["weight_map"]
    assert "model.token_embedding.weight" not in index["weight_map"]
    assert "model.layers.0.self_attn.q_proj.weight" in index["weight_map"]
    assert "model.layers.0.mlp.down_proj.weight" in index["weight_map"]

    loaded, loading_info = AutoModelForCausalLM.from_pretrained(str(out), output_loading_info=True)
    assert not loading_info["missing_keys"]
    assert not loading_info["unexpected_keys"]

    loaded_state = loaded.state_dict()
    torch.testing.assert_close(loaded_state["model.embed_tokens.weight"], embed_weight)
    torch.testing.assert_close(
        loaded_state["model.layers.0.self_attn.q_proj.weight"].to(torch.float64),
        q_expected,
        rtol=1e-2,
        atol=2e-2,
    )
    torch.testing.assert_close(
        loaded_state["model.layers.0.mlp.down_proj.weight"].to(torch.float64),
        down_expected,
        rtol=1e-2,
        atol=2e-2,
    )


def test_resolve_dense_export_key_fn_uses_family_hooks():
    """Family-specific checkpoint_export_key hooks override default leaf spellings."""
    qwen_omni_fn = _resolve_dense_export_key_fn({"model_type": "qwen2_5_omni"})
    assert (
        qwen_omni_fn("thinker.audio_tower.layers.0.self_attn.out.weight")
        == "thinker.audio_tower.layers.0.self_attn.out_proj.weight"
    )
    assert qwen_omni_fn("thinker.audio_tower.layers.0.up.weight") == "thinker.audio_tower.layers.0.fc1.weight"
    assert (
        qwen_omni_fn("thinker.visual.blocks.0.attn.qkv.weight")
        == "thinker.visual.blocks.0.attn.qkv.weight"
    )
    assert (
        qwen_omni_fn("thinker.model.layers.0.self_attn.q.weight")
        == "thinker.model.layers.0.self_attn.q_proj.weight"
    )

    internlm2_fn = _resolve_dense_export_key_fn({"model_type": "internlm2"})
    assert internlm2_fn("model.layers.0.attention.out.weight") == "model.layers.0.attention.wo.weight"
    assert internlm2_fn("model.layers.0.feed_forward.down.weight") == "model.layers.0.feed_forward.w2.weight"

    modernbert_fn = _resolve_dense_export_key_fn({"model_type": "modernbert-decoder"})
    assert modernbert_fn("model.layers.0.mlp.fused_gate_up.weight") == "model.layers.0.mlp.Wi.weight"
    assert modernbert_fn("model.layers.0.mlp.down.weight") == "model.layers.0.mlp.Wo.weight"


def test_resolve_dense_export_key_fn_uses_published_decoder_layouts():
    """Legacy decoder families export their published embedding, norm, attention and MLP keys."""
    cases = {
        "gpt2": ("transformer.h.0.self_attn.fused_qkv.weight", "transformer.h.0.attn.c_attn.weight"),
        "opt": ("model.decoder.layers.0.up.weight", "model.decoder.layers.0.fc1.weight"),
        "gpt_neox": (
            "gpt_neox.layers.0.self_attn.fused_qkv.weight",
            "gpt_neox.layers.0.attention.query_key_value.weight",
        ),
        "bloom": ("transformer.h.0.self_attn.out.weight", "transformer.h.0.self_attention.dense.weight"),
        "gptj": ("transformer.h.0.self_attn.q.weight", "transformer.h.0.attn.q_proj.weight"),
        "phi": ("model.layers.0.mlp.up.weight", "model.layers.0.mlp.fc1.weight"),
        "starcoder2": ("model.layers.0.mlp.down.weight", "model.layers.0.mlp.c_proj.weight"),
        "falcon": (
            "transformer.h.0.self_attn.fused_qkv.weight",
            "transformer.h.0.self_attention.query_key_value.weight",
        ),
        "gpt_neo": (
            "transformer.h.0.self_attn.attn.q.weight",
            "transformer.h.0.attn.attention.q_proj.weight",
        ),
        "gpt_bigcode": ("transformer.h.0.mlp.down.weight", "transformer.h.0.mlp.c_proj.weight"),
        "codegen": ("transformer.h.0.self_attn.fused_qkv.weight", "transformer.h.0.attn.qkv_proj.weight"),
    }
    for model_type, (runtime, published) in cases.items():
        export_key = _resolve_dense_export_key_fn({"model_type": model_type})
        assert export_key(runtime) == published, model_type
        # Published names stay stable when a source checkpoint already uses them.
        assert export_key(published) == published, model_type


def test_legacy_dense_export_accepts_published_embedding_prefixes():
    """Embedding detection covers runtime and published checkpoint module keys."""
    config = {"model_type": "qwen2_vl"}
    qwen2_vl = _resolve_legacy_dense_export_embedding_fn(
        _gptq_embedding_model_definition(config), _resolve_dense_export_key_fn(config)
    )
    assert qwen2_vl("model.language_model.embed_tokens")
    assert qwen2_vl("model.embed_tokens")
    assert not qwen2_vl("model.language_model.layers.0.self_attn.q_proj")

    config = {"model_type": "gpt_oss"}
    gpt_oss = _resolve_legacy_dense_export_embedding_fn(
        _gptq_embedding_model_definition(config), _resolve_dense_export_key_fn(config)
    )
    assert gpt_oss("model.token_embedding")
    assert gpt_oss("model.embed_tokens")
    assert not gpt_oss("model.layers.0.self_attn.q_proj")


def test_resolve_dense_export_transpose_fn_marks_gpt2_conv1d_weights():
    """GPT-2's published Conv1D matrices are transposed from canonical linear weights."""
    transpose = _resolve_dense_export_transpose_fn({"model_type": "gpt2"})
    assert transpose is not None
    for key in (
        "transformer.h.0.attn.c_attn.weight",
        "transformer.h.0.attn.c_proj.weight",
        "transformer.h.0.mlp.c_fc.weight",
        "transformer.h.0.mlp.c_proj.weight",
    ):
        assert transpose(key), key
    assert not transpose("transformer.h.0.attn.c_attn.bias")
    assert not transpose("transformer.h.0.mlp.c_fc.bias")
    assert not transpose("transformer.wte.weight")
    assert not transpose("lm_head.weight")
    assert _resolve_dense_export_transpose_fn({"model_type": "llama"}) is None


def test_resolve_dense_export_key_fn_publishes_moe_routers_as_gate():
    """A canonical ``mlp.router`` is published under the released ``mlp.gate`` name."""
    for model_type in ("qwen3_moe", "mixtral", "k2_horizon", "llama"):
        export_key = _resolve_dense_export_key_fn({"model_type": model_type})
        assert export_key("model.layers.0.mlp.router.weight") == "model.layers.0.mlp.gate.weight"
        assert (
            export_key("model.layers.0.mlp.router.e_score_correction_bias")
            == "model.layers.0.mlp.gate.e_score_correction_bias"
        )
        # A nested router MLP keeps its own released leaves.
        assert (
            export_key("model.layers.0.mlp.router.router_mlp.fc1.weight")
            == "model.layers.0.mlp.gate.router_mlp.fc1.weight"
        )
        # A dense FFN gate is still the projection leaf.
        assert export_key("model.layers.0.mlp.gate.weight") == "model.layers.0.mlp.gate_proj.weight"


def test_resume_rebuilds_when_the_export_key_vocabulary_changes(tmp_path):
    """Shards written with canonical or pre-#8125 published names must not be reused."""
    from gptqmodel.utils.model_dequant import (
        _resume_identity,
        _reusable_resume_shards,
        _write_resume_manifest,
    )

    source = tmp_path / "source"
    source.mkdir()
    (source / "model.safetensors").write_bytes(b"stub")
    identity = _resume_identity(
        source, ["model.safetensors"], torch.float16, decode_config={}, format_name="gptq"
    )
    assert identity["export_key_vocabulary"] != "published"

    out = tmp_path / "dense"
    out.mkdir()
    _write_resume_manifest(out, identity, ["model.safetensors"])
    assert _reusable_resume_shards(out, identity) == {"model.safetensors"}

    # Pre-#8086 manifest (no export_key_vocabulary field)
    legacy = {key: value for key, value in identity.items() if key != "export_key_vocabulary"}
    _write_resume_manifest(out, legacy, ["model.safetensors"])
    assert _reusable_resume_shards(out, identity) == set()

    # #8086 manifest ("published" vocabulary before #8125/#8137/#8148 fixes)
    old_published = {**identity, "export_key_vocabulary": "published"}
    _write_resume_manifest(out, old_published, ["model.safetensors"])
    assert _reusable_resume_shards(out, identity) == set()

    # Previous family mappings and Conv1D layout rules must invalidate resumes.
    for vocabulary in ("published_v2", "published_v3", "published_v4", "published_v5"):
        older_identity = {**identity, "export_key_vocabulary": vocabulary}
        _write_resume_manifest(out, older_identity, ["model.safetensors"])
        assert _reusable_resume_shards(out, identity) == set()


def test_resolve_dense_export_key_fn_preserves_native_router_families():
    """Families whose published HF schema uses native ``router`` keep it verbatim."""
    from transformers import GptOssConfig, GptOssForCausalLM

    with torch.device("meta"):
        stock = GptOssForCausalLM(GptOssConfig(num_hidden_layers=1))
    stock_keys = set(stock.state_dict())

    gpt_oss_export = _resolve_dense_export_key_fn({"model_type": "gpt_oss"})
    for leaf in ("weight", "bias"):
        key = f"model.layers.0.mlp.router.{leaf}"
        assert key in stock_keys
        assert gpt_oss_export(key) == key
    assert gpt_oss_export("model.layers.0.self_attn.q.weight") == "model.layers.0.self_attn.q_proj.weight"
    assert gpt_oss_export("model.token_embedding.weight") == "model.embed_tokens.weight"

    for model_type, key in (
        ("granitemoe", "model.layers.0.block_sparse_moe.router.weight"),
        ("granitemoehybrid", "model.layers.0.block_sparse_moe.router.weight"),
        ("granitemoeshared", "model.layers.0.block_sparse_moe.router.weight"),
        ("llama4", "model.layers.0.feed_forward.router.weight"),
        ("phimoe", "model.layers.0.mlp.router.weight"),
    ):
        export_key = _resolve_dense_export_key_fn({"model_type": model_type})
        assert export_key(key) == key


def test_dequantize_gpt_oss_preserves_router_on_stock_reload(tmp_path):
    """Fresh GPT-OSS dense export preserves native router weight/bias on stock reload."""
    from safetensors.torch import load_file
    from transformers import GptOssConfig, GptOssForCausalLM

    torch.manual_seed(17)
    cfg = GptOssConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=32,
        num_local_experts=4,
        num_experts_per_tok=2,
        tie_word_embeddings=False,
    )
    stock = GptOssForCausalLM(cfg).to(torch.float32)
    state = {k: v.detach().clone() for k, v in stock.state_dict().items()}
    router_weights = {}
    router_biases = {}
    for layer_idx in range(cfg.num_hidden_layers):
        rw = torch.full_like(state[f"model.layers.{layer_idx}.mlp.router.weight"], 0.25 * (layer_idx + 1))
        rb = torch.full_like(state[f"model.layers.{layer_idx}.mlp.router.bias"], -0.125 * (layer_idx + 1))
        state[f"model.layers.{layer_idx}.mlp.router.weight"] = rw
        state[f"model.layers.{layer_idx}.mlp.router.bias"] = rb
        router_weights[layer_idx] = rw
        router_biases[layer_idx] = rb

    # Replace one attention projection with a packed GPTQ v2 canonical key.
    state.pop("model.layers.0.self_attn.q_proj.weight")
    q_packed, _ = _packed_module("model.layers.0.self_attn.q", 4, 64, 64, 32, seed=101)
    state.update(q_packed)

    source = tmp_path / "gpt_oss_src"
    source.mkdir()
    cfg_dict = cfg.to_dict()
    cfg_dict["quantization_config"] = {
        "quant_method": "gptq",
        "checkpoint_format": "gptq_v2",
        "bits": 4,
        "group_size": 32,
        "sym": True,
        "desc_act": False,
    }
    (source / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")
    save_file(state, str(source / "model.safetensors"))

    out = tmp_path / "gpt_oss_dense"
    dequantize_model(src=source, dst=out, dtype=torch.float32, device="cpu")
    exported = load_file(str(out / "model.safetensors"))
    for layer_idx in range(cfg.num_hidden_layers):
        assert f"model.layers.{layer_idx}.mlp.router.weight" in exported
        assert f"model.layers.{layer_idx}.mlp.router.bias" in exported
        assert f"model.layers.{layer_idx}.mlp.gate.weight" not in exported

    reloaded, info = GptOssForCausalLM.from_pretrained(str(out), dtype=torch.float32, output_loading_info=True)
    assert not info["missing_keys"]
    assert not info["unexpected_keys"]
    reloaded_sd = reloaded.state_dict()
    for layer_idx in range(cfg.num_hidden_layers):
        torch.testing.assert_close(reloaded_sd[f"model.layers.{layer_idx}.mlp.router.weight"], router_weights[layer_idx])
        torch.testing.assert_close(reloaded_sd[f"model.layers.{layer_idx}.mlp.router.bias"], router_biases[layer_idx])


def test_dequantize_qwen3_moe_publishes_gate_and_rebuilds_stale_resume(tmp_path):
    """Qwen3-MoE dense export publishes mlp.gate and resume rebuilds pre-#8125 router shards."""
    from safetensors.torch import load_file
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    from gptqmodel.utils.model_dequant import _resume_identity, _write_resume_manifest

    torch.manual_seed(23)
    cfg = Qwen3MoeConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=32,
        num_experts=4,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        tie_word_embeddings=False,
    )
    stock = Qwen3MoeForCausalLM(cfg).to(torch.float32)
    state = {k: v.detach().clone() for k, v in stock.state_dict().items()}
    marked_gate = torch.full_like(state.pop("model.layers.0.mlp.gate.weight"), 0.75)
    # Canonical runtime router key as saved by GPT-QModel.
    state["model.layers.0.mlp.router.weight"] = marked_gate
    state.pop("model.layers.0.self_attn.q_proj.weight")
    q_packed, _ = _packed_module("model.layers.0.self_attn.q", 4, 64, 64, 32, seed=202)
    state.update(q_packed)

    source = tmp_path / "qwen3_moe_src"
    source.mkdir()
    cfg_dict = cfg.to_dict()
    cfg_dict["quantization_config"] = {
        "quant_method": "gptq",
        "checkpoint_format": "gptq_v2",
        "bits": 4,
        "group_size": 32,
        "sym": True,
        "desc_act": False,
    }
    (source / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")
    save_file(state, str(source / "model.safetensors"))

    # Seed output with a stale pre-#8125 shard carrying mlp.router.weight and #8086 manifest.
    out = tmp_path / "qwen3_moe_dense"
    out.mkdir()
    stale_shard = dict(stock.state_dict())
    stale_shard.pop("model.layers.0.mlp.gate.weight")
    stale_shard["model.layers.0.mlp.router.weight"] = torch.zeros_like(marked_gate)
    save_file(stale_shard, str(out / "model.safetensors"))
    old_identity = _resume_identity(
        source, ["model.safetensors"], torch.float32, decode_config=cfg_dict, format_name="gptq"
    )
    old_identity["export_key_vocabulary"] = "published"
    _write_resume_manifest(out, old_identity, ["model.safetensors"])

    dequantize_model(src=source, dst=out, dtype=torch.float32, device="cpu", resume=True)

    exported = load_file(str(out / "model.safetensors"))
    assert "model.layers.0.mlp.gate.weight" in exported
    assert "model.layers.0.mlp.router.weight" not in exported
    torch.testing.assert_close(exported["model.layers.0.mlp.gate.weight"], marked_gate)

    index_path = out / "model.safetensors.index.json"
    if index_path.exists():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        assert "model.layers.0.mlp.gate.weight" in weight_map
        assert "model.layers.0.mlp.router.weight" not in weight_map

    reloaded, info = Qwen3MoeForCausalLM.from_pretrained(str(out), dtype=torch.float32, output_loading_info=True)
    assert not info["missing_keys"]
    assert not info["unexpected_keys"]
    torch.testing.assert_close(reloaded.state_dict()["model.layers.0.mlp.gate.weight"], marked_gate)


def test_dequantize_glm4v_preserves_vision_norm_and_qkv_on_stock_reload(tmp_path):
    """GLM-4V dense export publishes model.visual.post_layernorm and attn.qkv for stock reload."""
    from safetensors.torch import load_file
    from transformers import Glm4vConfig, Glm4vForConditionalGeneration

    with torch.device("meta"):
        meta_stock = Glm4vForConditionalGeneration(
            Glm4vConfig(text_config={"num_hidden_layers": 1}, vision_config={"depth": 1})
        )
    meta_keys = set(meta_stock.state_dict())
    export_glm = _resolve_dense_export_key_fn({"model_type": "glm4v"})
    for src_key, expected_key in (
        ("model.visual.final_layernorm.weight", "model.visual.post_layernorm.weight"),
        ("model.visual.blocks.0.attn.qkv.weight", "model.visual.blocks.0.attn.qkv.weight"),
        ("model.visual.blocks.0.self_attn.fused_qkv.weight", "model.visual.blocks.0.attn.qkv.weight"),
        ("model.visual.blocks.0.self_attn.proj.weight", "model.visual.blocks.0.attn.proj.weight"),
        ("model.visual.blocks.0.input_layernorm.weight", "model.visual.blocks.0.norm1.weight"),
        ("model.visual.blocks.0.post_attn_layernorm.weight", "model.visual.blocks.0.norm2.weight"),
        ("model.visual.blocks.0.mlp.gate.weight", "model.visual.blocks.0.mlp.gate_proj.weight"),
        ("model.visual.merger.down.weight", "model.visual.merger.down_proj.weight"),
        ("model.language_model.layers.0.self_attn.q.weight", "model.language_model.layers.0.self_attn.q_proj.weight"),
    ):
        assert export_glm(src_key) == expected_key
        assert expected_key in meta_keys

    # GLM-4V-MoE inherits vision export mapping while still mapping MoE routers to gate.
    export_glm_moe = _resolve_dense_export_key_fn({"model_type": "glm4v_moe"})
    assert export_glm_moe("model.visual.final_layernorm.weight") == "model.visual.post_layernorm.weight"
    assert export_glm_moe("model.visual.blocks.0.attn.qkv.weight") == "model.visual.blocks.0.attn.qkv.weight"
    assert (
        export_glm_moe("model.language_model.layers.0.mlp.router.weight")
        == "model.language_model.layers.0.mlp.gate.weight"
    )

    torch.manual_seed(31)
    cfg = Glm4vConfig(
        text_config={
            "vocab_size": 64,
            "hidden_size": 64,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "rope_parameters": {"rope_theta": 10000.0, "partial_rotary_factor": 0.5, "mrope_section": [4, 6, 6]},
        },
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "out_hidden_size": 64,
            "num_heads": 2,
            "image_size": 28,
            "patch_size": 14,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
        },
        tie_word_embeddings=False,
    )
    stock = Glm4vForConditionalGeneration(cfg).to(torch.float32)
    state = {k: v.detach().clone() for k, v in stock.state_dict().items()}
    marked_norm = torch.full_like(state.pop("model.visual.post_layernorm.weight"), 1.375)
    state["model.visual.final_layernorm.weight"] = marked_norm
    marked_qkv = torch.full_like(state["model.visual.blocks.0.attn.qkv.weight"], -0.625)
    state["model.visual.blocks.0.attn.qkv.weight"] = marked_qkv

    state.pop("model.language_model.layers.0.self_attn.q_proj.weight")
    q_packed, _ = _packed_module("model.language_model.layers.0.self_attn.q", 4, 64, 64, 32, seed=303)
    state.update(q_packed)

    source = tmp_path / "glm4v_src"
    source.mkdir()
    cfg_dict = cfg.to_dict()
    cfg_dict["quantization_config"] = {
        "quant_method": "gptq",
        "checkpoint_format": "gptq_v2",
        "bits": 4,
        "group_size": 32,
        "sym": True,
        "desc_act": False,
    }
    (source / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")
    save_file(state, str(source / "model.safetensors"))

    out = tmp_path / "glm4v_dense"
    dequantize_model(src=source, dst=out, dtype=torch.float32, device="cpu")
    exported = load_file(str(out / "model.safetensors"))
    assert "model.visual.post_layernorm.weight" in exported
    assert "model.visual.final_layernorm.weight" not in exported
    assert "model.visual.blocks.0.attn.qkv.weight" in exported
    assert "model.visual.blocks.0.attn.qkv_proj.weight" not in exported

    reloaded, info = Glm4vForConditionalGeneration.from_pretrained(
        str(out), dtype=torch.float32, output_loading_info=True
    )
    assert not info["missing_keys"]
    assert not info["unexpected_keys"]
    reloaded_sd = reloaded.state_dict()
    torch.testing.assert_close(reloaded_sd["model.visual.post_layernorm.weight"], marked_norm)
    torch.testing.assert_close(reloaded_sd["model.visual.blocks.0.attn.qkv.weight"], marked_qkv)
