# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""One ArchSpec-owned contract for the llama.cpp target graph (#6067).

The writer's own read-back check compares the file with the plan it just
executed, so it cannot tell whether that plan describes the graph llama.cpp
loads. These tests drive the contract from the *source config* and then check
the emitted file against an independent reader (and, where available,
llama.cpp itself).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from test_gguf_package import (
    HEAD_DIM,
    HEADS,
    HIDDEN,
    INTERMEDIATE,
    KV_HEADS,
    LAYERS,
    VOCAB,
    _build_checkpoint,
    _layer,
    _run_package,
    _tensors,
    _tiny_tokenizer,
)

from gptqmodel.packaging import (
    CheckpointFormatError,
    PackageError,
    UnsafeTransformError,
    UnsupportedArchitectureError,
)
from gptqmodel.packaging.arch import resolve_spec
from gptqmodel.utils.internal_gguf import GGUFReader as NativeGGUFReader


def _bytelevel_tokenizer():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    from gptqmodel.models.ports.runtime import TokenizersBackend

    vocab = {token: index for index, token in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    vocab["ab"] = len(vocab)
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[("a", "b")]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    return TokenizersBackend(tokenizer_object=backend, eos_token="<|endoftext|>")


def _resolved_config(model_type, **overrides):
    config = {
        "model_type": model_type,
        "hidden_size": HIDDEN,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "vocab_size": VOCAB,
        "tie_word_embeddings": False,
    }
    config.update(overrides)
    return config


def _target_graph(model_type, **overrides):
    spec = resolve_spec(model_type, False)
    config = spec.with_config_defaults(_resolved_config(model_type, **overrides))
    return spec, spec.target_graph(config, LAYERS)


@pytest.mark.parametrize("model_type", ["qwen2", "qwen3", "llama"])
def test_verified_spec_declares_one_target_graph(model_type):
    """Required, optional and forbidden leaves come from one declaration."""

    overrides = {}
    if model_type == "llama":
        overrides = {"attention_bias": True, "mlp_bias": True}
    spec, graph = _target_graph(model_type, **overrides)

    assert spec.verified is True
    assert graph.arch == model_type
    assert graph.dims.hidden_size == HIDDEN
    assert graph.dims.vocab_size == VOCAB
    assert graph.dims.intermediate_size == INTERMEDIATE
    assert graph.dims.head_dim == HEAD_DIM
    assert graph.dims.num_attention_heads == HEADS
    assert graph.dims.num_key_value_heads == KV_HEADS
    assert graph.dims.num_hidden_layers == LAYERS

    # The same declaration supplies the logical shape for every leaf.
    assert graph.block_leaves["attn_q.weight"].shape == (HEADS * HEAD_DIM, HIDDEN)
    assert graph.block_leaves["attn_k.weight"].shape == (KV_HEADS * HEAD_DIM, HIDDEN)
    assert graph.block_leaves["attn_output.weight"].shape == (HIDDEN, HEADS * HEAD_DIM)
    assert graph.block_leaves["ffn_gate.weight"].shape == (INTERMEDIATE, HIDDEN)
    assert graph.block_leaves["ffn_down.weight"].shape == (HIDDEN, INTERMEDIATE)

    if model_type == "qwen2":
        assert graph.block_leaves["attn_q.bias"].requirement == "required"
        assert graph.block_leaves["attn_output.bias"].requirement == "forbidden"
        assert graph.block_leaves["ffn_down.bias"].requirement == "forbidden"
    elif model_type == "qwen3":
        assert graph.block_leaves["attn_q_norm.weight"].requirement == "required"
        assert graph.block_leaves["attn_k_norm.weight"].requirement == "required"
        assert graph.block_leaves["attn_output.bias"].requirement == "forbidden"
        assert graph.block_leaves["ffn_down.bias"].requirement == "forbidden"
    else:
        for leaf in (
            "attn_q.bias",
            "attn_k.bias",
            "attn_v.bias",
            "attn_output.bias",
            "ffn_gate.bias",
            "ffn_up.bias",
            "ffn_down.bias",
        ):
            assert graph.block_leaves[leaf].requirement == "required"

    # Metadata is resolved from the same dimensions, not re-read from config.
    assert graph.metadata[f"{model_type}.embedding_length"] == HIDDEN
    assert graph.metadata[f"{model_type}.attention.head_count"] == HEADS
    assert graph.metadata[f"{model_type}.attention.head_count_kv"] == KV_HEADS
    assert graph.metadata[f"{model_type}.attention.key_length"] == HEAD_DIM
    assert graph.metadata[f"{model_type}.vocab_size"] == VOCAB


def test_contract_covers_attention_and_mlp_bias_rules():
    """Family bias rules are visible in the declaration itself."""

    _, qwen3 = _target_graph("qwen3")
    for leaf in (
        "attn_q.bias",
        "attn_k.bias",
        "attn_v.bias",
        "attn_output.bias",
        "ffn_gate.bias",
        "ffn_up.bias",
        "ffn_down.bias",
    ):
        assert qwen3.block_leaves[leaf].requirement == "forbidden", leaf

    _, llama = _target_graph("llama", attention_bias=False, mlp_bias=False)
    for leaf in (
        "attn_q.bias",
        "attn_k.bias",
        "attn_v.bias",
        "attn_output.bias",
        "ffn_gate.bias",
        "ffn_up.bias",
        "ffn_down.bias",
    ):
        assert llama.block_leaves[leaf].requirement == "forbidden", leaf

    _, llama_biased = _target_graph("llama", attention_bias=True, mlp_bias=True)
    assert llama_biased.block_leaves["attn_output.bias"].shape == (HIDDEN,)
    assert llama_biased.block_leaves["ffn_down.bias"].shape == (HIDDEN,)


@pytest.mark.parametrize("model_type", ["qwen2", "qwen3", "llama"])
def test_output_projection_is_optional_only_when_tied(model_type):
    _, tied = _target_graph(model_type, tie_word_embeddings=True)
    _, untied = _target_graph(model_type, tie_word_embeddings=False)

    assert tied.global_leaves["output.weight"].requirement == "optional"
    assert untied.global_leaves["output.weight"].requirement == "required"
    assert "output.weight" not in tied.missing({})
    assert "output.weight" in untied.missing({})


@pytest.mark.parametrize("model_type", ["qwen2", "qwen3", "llama"])
def test_target_graph_accounts_for_known_derived_buffers(model_type):
    _, graph = _target_graph(model_type)

    assert graph.is_derived_buffer("model.layers.0.self_attn.rotary_emb.inv_freq")
    assert graph.is_derived_buffer("model.layers.0.attention.masked_bias")
    assert not graph.is_derived_buffer("model.layers.0.self_attn.rotary_emb.inv_freq_scale")


def test_readback_verifier_checks_the_contract_not_only_the_plan():
    """A plan/file pair can agree and still describe a forbidden leaf."""

    _, graph = _target_graph("qwen3")
    written = {name: leaf.shape for name, leaf in graph.by_requirement("required").items()}
    written["blk.0.attn_output.bias"] = (HIDDEN,)

    with pytest.raises(PackageError, match=r"blk\.0\.attn_output\.bias"):
        graph.verify_file(written)


def test_unverified_path_stays_separate_from_the_contract():
    spec = resolve_spec("gemma3", True)
    config = _resolved_config("gemma3")

    assert spec.verified is False
    assert spec.with_config_defaults(config) is config
    with pytest.raises(UnsupportedArchitectureError):
        spec.target_graph(config, LAYERS)


@pytest.mark.parametrize("model_type", ["qwen2", "qwen3", "llama"])
def test_width_64_eight_heads_across_families(tmp_path, model_type):
    """hidden 256 with eight heads of width 64: qwen2 refuses, qwen3/llama load."""

    tokenizer = _bytelevel_tokenizer()
    root = tmp_path / "ckpt"
    root.mkdir()
    _build_checkpoint(
        root,
        model_type=model_type,
        vocab_size=len(tokenizer),
        heads=2 * HEADS,
        attention_bias=model_type == "llama",
        mlp_bias=model_type == "llama",
    )

    out = tmp_path / "model.gguf"
    existing = b"pre-existing destination"
    out.write_bytes(existing)
    if model_type == "qwen2":
        with pytest.raises(UnsafeTransformError, match="query width"):
            _run_package(root, tmp_path, tokenizer=tokenizer, overwrite=True)
        assert out.read_bytes() == existing
        return

    llama_cpp = pytest.importorskip("llama_cpp")
    packaged = _run_package(root, tmp_path, tokenizer=tokenizer, overwrite=True)
    model = llama_cpp.Llama(
        model_path=str(packaged), n_ctx=32, n_gpu_layers=0, n_threads=1, logits_all=True, verbose=False
    )
    try:
        ids = model.tokenize(b"ab", add_bos=False)
        assert ids
        model.eval(ids)
        logits = model.scores[model.n_tokens - 1]
        assert np.isfinite(logits).all()
        assert np.any(logits != 0)
    finally:
        model.close()


@pytest.mark.parametrize("declared", [True, False])
def test_qwen3_output_bias_is_forbidden_by_flag_and_tensor(tmp_path, declared):
    root = tmp_path / "ckpt"
    root.mkdir()
    extra = {} if declared else {_layer(0, "self_attn.o_proj.bias"): torch.ones(HIDDEN)}
    _build_checkpoint(
        root,
        model_type="qwen3",
        config_overrides={"attention_bias": declared},
        extra=extra,
    )

    out = tmp_path / "model.gguf"
    existing = b"pre-existing destination"
    out.write_bytes(existing)
    with pytest.raises(UnsafeTransformError, match="output projection bias"):
        _run_package(root, tmp_path, overwrite=True)
    assert out.read_bytes() == existing


@pytest.mark.parametrize("leaf", ["ffn_gate", "ffn_up", "ffn_down"])
def test_qwen3_mlp_bias_is_forbidden(tmp_path, leaf):
    width = INTERMEDIATE if leaf != "ffn_down" else HIDDEN
    root = tmp_path / "ckpt"
    root.mkdir()
    _build_checkpoint(
        root,
        model_type="qwen3",
        extra={_layer(0, f"mlp.{leaf[4:]}_proj.bias"): torch.ones(width) * 0.01},
    )

    out = tmp_path / "model.gguf"
    existing = b"pre-existing destination"
    out.write_bytes(existing)
    with pytest.raises(UnsafeTransformError, match=rf"blk\.0\.{leaf}\.bias"):
        _run_package(root, tmp_path, overwrite=True)
    assert out.read_bytes() == existing


@pytest.mark.parametrize(
    ("leaf", "width"),
    [("attn_output", HIDDEN), ("ffn_gate", INTERMEDIATE), ("ffn_up", INTERMEDIATE), ("ffn_down", HIDDEN)],
)
def test_qwen2_output_and_mlp_biases_are_forbidden(tmp_path, leaf, width):
    module = "self_attn" if leaf == "attn_output" else "mlp"
    projection = "o_proj" if leaf == "attn_output" else f"{leaf[4:]}_proj"
    root = tmp_path / "ckpt"
    root.mkdir()
    _build_checkpoint(
        root,
        model_type="qwen2",
        extra={_layer(0, f"{module}.{projection}.bias"): torch.ones(width) * 0.01},
    )

    out = tmp_path / "model.gguf"
    existing = b"pre-existing destination"
    out.write_bytes(existing)
    with pytest.raises(UnsafeTransformError, match=rf"blk\.0\.{leaf}\.bias"):
        _run_package(root, tmp_path, overwrite=True)
    assert out.read_bytes() == existing


@pytest.mark.parametrize("case", ["missing", "wrong_width", "correct"])
def test_llama_mlp_down_bias_contract(tmp_path, case):
    from safetensors.torch import save_file

    root = tmp_path / "ckpt"
    root.mkdir()
    _, tensors = _build_checkpoint(root, model_type="llama", mlp_bias=True)
    key = _layer(0, "mlp.down_proj.bias")
    bias = tensors.pop(key)
    path = str(root / "model.safetensors")

    if case == "missing":
        save_file(tensors, path)
        out = tmp_path / "model.gguf"
        existing = b"pre-existing destination"
        out.write_bytes(existing)
        with pytest.raises(CheckpointFormatError, match=r"blk\.0\.ffn_down\.bias"):
            _run_package(root, tmp_path, overwrite=True)
        assert out.read_bytes() == existing
        return

    if case == "wrong_width":
        tensors[key] = bias[:-1]
        save_file(tensors, path)
        out = tmp_path / "model.gguf"
        existing = b"pre-existing destination"
        out.write_bytes(existing)
        with pytest.raises(UnsafeTransformError, match=r"blk\.0\.ffn_down\.bias"):
            _run_package(root, tmp_path, overwrite=True)
        assert out.read_bytes() == existing
        return

    tensors[key] = bias
    save_file(tensors, path)
    written = _tensors(_run_package(root, tmp_path))
    np.testing.assert_array_equal(written["blk.0.ffn_down.bias"].data, bias.numpy())


def test_llama_rejects_a_bias_the_resolved_config_forbids(tmp_path):
    root = tmp_path / "ckpt"
    root.mkdir()
    _build_checkpoint(
        root,
        model_type="llama",
        config_overrides={"mlp_bias": False},
        extra={_layer(0, "mlp.down_proj.bias"): torch.ones(HIDDEN) * 0.01},
    )

    out = tmp_path / "model.gguf"
    existing = b"pre-existing destination"
    out.write_bytes(existing)
    with pytest.raises(UnsafeTransformError, match=r"blk\.0\.ffn_down\.bias"):
        _run_package(root, tmp_path, overwrite=True)
    assert out.read_bytes() == existing


@pytest.mark.parametrize(
    ("model_type", "context_length"),
    [("qwen2", 32768), ("qwen3", 32768), ("llama", 2048)],
)
def test_defaulted_metadata_matches_independent_family_values(tmp_path, model_type, context_length):
    """Read the file back with the native reader, not with the writer's spec."""

    root = tmp_path / "ckpt"
    root.mkdir()
    _build_checkpoint(
        root,
        model_type=model_type,
        omit_config_keys=("max_position_embeddings", "rms_norm_eps"),
    )

    out = _run_package(root, tmp_path, tokenizer=_tiny_tokenizer())
    reader = NativeGGUFReader(out)
    assert int(reader.get_field(f"{model_type}.context_length").contents()) == context_length
    assert float(
        reader.get_field(f"{model_type}.attention.layer_norm_rms_epsilon").contents()
    ) == pytest.approx(1e-6)
    assert int(reader.get_field(f"{model_type}.attention.head_count").contents()) == HEADS
    assert int(reader.get_field(f"{model_type}.attention.head_count_kv").contents()) == KV_HEADS
    assert int(reader.get_field(f"{model_type}.vocab_size").contents()) == VOCAB


@pytest.mark.parametrize("model_type", ["qwen2", "qwen3", "llama"])
def test_omitted_rope_theta_uses_the_family_default(tmp_path, model_type):
    """A minimal config without `rope_theta` exports at the documented 10000.0 (#6267)."""

    root = tmp_path / "ckpt"
    root.mkdir()
    _build_checkpoint(root, model_type=model_type, omit_config_keys=("rope_theta",))

    out = _run_package(root, tmp_path)
    reader = NativeGGUFReader(out)
    assert float(reader.get_field(f"{model_type}.rope.freq_base").contents()) == 10000.0


@pytest.mark.parametrize("model_type", ["qwen2", "qwen3", "llama"])
def test_explicit_rope_theta_is_honoured_verbatim(tmp_path, model_type):
    root = tmp_path / "ckpt"
    root.mkdir()
    _build_checkpoint(root, model_type=model_type, config_overrides={"rope_theta": 500000.0})

    out = _run_package(root, tmp_path)
    reader = NativeGGUFReader(out)
    assert float(reader.get_field(f"{model_type}.rope.freq_base").contents()) == 500000.0


@pytest.mark.parametrize("model_type", ["qwen2", "qwen3", "llama"])
@pytest.mark.parametrize("value", ["not-a-number", -1.0, 0.0])
def test_invalid_rope_theta_still_raises(tmp_path, model_type, value):
    """A present-but-invalid `rope_theta` must not fall back to the default."""

    root = tmp_path / "ckpt"
    root.mkdir()
    _build_checkpoint(root, model_type=model_type, config_overrides={"rope_theta": value})

    out = tmp_path / "model.gguf"
    existing = b"pre-existing destination"
    out.write_bytes(existing)
    with pytest.raises(CheckpointFormatError, match="rope_theta"):
        _run_package(root, tmp_path, overwrite=True)
    assert out.read_bytes() == existing


@pytest.mark.parametrize("model_type", ["qwen2", "qwen3", "llama"])
def test_defaulted_metadata_loads_in_llama_cpp(tmp_path, model_type):
    llama_cpp = pytest.importorskip("llama_cpp")

    tokenizer = _tiny_tokenizer()
    root = tmp_path / "ckpt"
    root.mkdir()
    _build_checkpoint(
        root,
        model_type=model_type,
        omit_config_keys=("max_position_embeddings", "rms_norm_eps"),
    )
    out = _run_package(root, tmp_path, tokenizer=tokenizer)

    model = llama_cpp.Llama(
        model_path=str(out), n_ctx=32, n_gpu_layers=0, n_threads=1, logits_all=True, verbose=False
    )
    try:
        ids = model.tokenize(b"ab", add_bos=False)
        assert ids
        model.eval(ids)
        logits = model.scores[model.n_tokens - 1]
        assert np.isfinite(logits).all()
        assert np.any(logits != 0)
    finally:
        model.close()
