# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json

import pytest
import torch

from gptqmodel import BACKEND, AWQConfig, CalibrationConfig, GPTQConfig, GPTQModel, ModelConfig
from gptqmodel.models.definitions.t5 import MT5QModel, T5QModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.t5.checkpoint import checkpoint_key
from gptqmodel.models.ports.t5.configuration import MT5Config, T5Config, T5StackConfig
from gptqmodel.models.ports.t5.modeling import (
    MT5ForConditionalGeneration,
    T5ForConditionalGeneration,
    T5Layer,
    T5RelativeAttentionBias,
)
from gptqmodel_torch.tokenization.legacy_t5 import T5Tokenizer


# Released Small/Base checkpoint shapes after consolidating shared embeddings.
@pytest.mark.parametrize(("model_type", "geometry", "count", "digest"), [
    ("t5", {}, 131, "d5f743dd68e7ba69fbf76918123a6997202ce336d13b8925a46ec8064ff5feb7"),
    ("t5", {
        "d_model": 768, "d_ff": 3072, "num_heads": 12, "num_layers": 12,
    }, 257, "8c22047f742cbe9ab2cc265cbcb5d480837a0836aa4afda47ad699ac6e0feea8"),
    ("t5", {
        "d_ff": 1024, "num_heads": 6, "num_layers": 8, "feed_forward_proj": "gated-gelu",
        "tie_word_embeddings": False,
    }, 190, "b56373a980b52164e43a9db6e9ea6df7f81d33fdde5b6a0c825d28ec92adfb52"),
    ("t5", {
        "d_model": 768, "d_ff": 2048, "num_heads": 12, "num_layers": 12, "feed_forward_proj": "gated-gelu",
        "tie_word_embeddings": False,
    }, 282, "0a6699b641cd897805ae33995eb88070fd6287ec75e0347244556f2f232971ea"),
    ("mt5", {"tie_word_embeddings": False}, 190,
     "7964a6c5e8f7944b1e507ecb60889fee966ec94294b32d12dd246e304384a5db"),
    ("mt5", {
        "d_model": 768, "d_ff": 2048, "num_heads": 12, "num_layers": 12, "tie_word_embeddings": False,
    }, 282, "e9bdcf8e5b0bb178db00e1cbd7cef8fca36da4394987838114dfe8fb1f5ef281"),
])
def test_released_t5_inventory_and_plan(model_type, geometry, count, digest):
    definition, model_class = (MT5QModel, MT5ForConditionalGeneration) if model_type == "mt5" else (
        T5QModel, T5ForConditionalGeneration,
    )
    config = ModelConfig.build(model_type, **geometry)
    with torch.device("meta"):
        model = model_class(config)
    shapes = {name: list(value.shape) for name, value in model.state_dict().items()}
    if config.tie_word_embeddings:
        assert shapes.pop("lm_head.weight") == shapes["encoder.token_embedding.weight"]
    assert len(shapes) == count
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest() == digest
    tree = definition._resolve_effective_module_tree(model, None)
    plan = ModulePlan.from_tree(tree)
    expected = {f"{branch}.{projection}" for branch in ("self_attn", "cross_attn")
                for projection in ("q", "k", "v", "out")} | {"mlp.up", "mlp.down"}
    if config.decoder.gated_mlp:
        expected.add("mlp.gate")
    for name in model.decoder.layers[0].state_dict():
        owner = name.rsplit(".", 1)[0]
        spec = plan.find(owner)
        assert spec is not None and spec.quantize == (owner in expected)
    blocks = definition.build_layer_modules(tree)
    assert {name for group in blocks for name in group if not name.endswith(":!")} == expected


def test_relative_bias_buckets_are_directional_and_logarithmic():
    bidirectional = T5StackConfig(relative_attention_num_buckets=8, relative_attention_max_distance=16,
                                  num_attention_heads=1, num_key_value_heads=1)
    causal = T5StackConfig(relative_attention_num_buckets=8, relative_attention_max_distance=16,
                           num_attention_heads=1, num_key_value_heads=1, is_causal=True)
    for config, expected in (
        (bidirectional, [3, 2, 1, 0, 5, 6, 7, 7]),
        (causal, [6, 2, 1, 0, 0, 0, 0, 0]),
    ):
        bias = T5RelativeAttentionBias(config)
        with torch.no_grad():
            bias.weight.copy_(torch.arange(8).reshape(8, 1))
            positions = torch.tensor([0, 6, 7, 8, 9, 10, 15, 32])
            torch.testing.assert_close(
                bias(torch.tensor([8]), positions).flatten(), torch.tensor(expected, dtype=torch.float32),
            )


@pytest.mark.parametrize("branch", ["self_attn", "cross_attn", "mlp"])
@torch.no_grad()
def test_t5_handles_overflow_in_fp16_residuals(branch):
    config = T5StackConfig(hidden_size=4, intermediate_size=8, num_attention_heads=1,
                           num_key_value_heads=1, attention_head_dim=4, is_causal=True)
    layer = T5Layer(config, index=1).eval().half()
    hidden = torch.tensor([[[49152.0, -49152.0, 0.0, 1.0]]], dtype=torch.float16)
    update = hidden.clone()

    for name in ("self_attn", "cross_attn", "mlp"):
        projection = getattr(layer, name)
        branch_update = update if name == branch else torch.zeros_like(hidden)
        result = branch_update if name == "mlp" else (branch_update, None)
        projection.register_forward_hook(lambda _module, _args, _output, result=result: result)

    result = layer(hidden, memory=hidden)
    expected = torch.tensor([[[64512.0, -64512.0, 0.0, 2.0]]], dtype=torch.float16)
    torch.testing.assert_close(result, expected, atol=0, rtol=0)


def tiny_settings(gated):
    return {
        "vocab_size": 32, "d_model": 32, "d_kv": 16, "d_ff": 64,
        "num_heads": 3, "num_layers": 2, "num_decoder_layers": 3,
        "relative_attention_num_buckets": 8, "relative_attention_max_distance": 16,
        "dropout_rate": 0.0, "feed_forward_proj": "gated-gelu" if gated else "relu",
        "tie_word_embeddings": not gated, "decoder_start_token_id": 0,
    }


def checkpoint(tmp_path, gated, model_type="t5"):
    pieces = ["<pad>", "</s>", "<unk>", "▁", *"abcdefghijklmnopqrstuvwxyz"]
    T5Tokenizer(vocab=[(piece, -float(index)) for index, piece in enumerate(pieces)], extra_ids=0).save(tmp_path)
    with torch.random.fork_rng():
        torch.manual_seed(37)
        settings = tiny_settings(gated)
        model = (
            MT5ForConditionalGeneration(MT5Config(**settings)) if model_type == "mt5"
            else T5ForConditionalGeneration(T5Config(**settings))
        ).eval()
    state = model.state_dict()
    for source, runtime in (
        ("shared.weight", "encoder.token_embedding.weight"),
        ("encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight",
         "encoder.layers.0.self_attn.relative_attention_bias.weight"),
        ("decoder.block.0.layer.1.EncDecAttention.o.weight", "decoder.layers.0.cross_attn.out.weight"),
        ("decoder.block.0.layer.2.DenseReluDense.wo.weight", "decoder.layers.0.mlp.down.weight"),
    ):
        state[source] = state.pop(runtime)
    if model_type == "t5":
        state["decoder.block.0.layer.1.EncDecAttention.relative_attention_bias.weight"] = torch.full((8, 3), 9.0)
    else:
        # XLSum serializes all three paths for its shared input embedding.
        state["encoder.embed_tokens.weight"] = state["shared.weight"].clone()
        state["decoder.embed_tokens.weight"] = state["shared.weight"].clone()
    model.save(tmp_path, state_dict=state)
    return model


def example():
    return {
        "input_ids": torch.tensor([[5, 3, 9, 1, 0], [6, 7, 12, 18, 1]]),
        "attention_mask": torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]]),
        "labels": torch.tensor([[6, 8, 1, -100], [11, 12, 6, 1]]),
    }


@pytest.mark.parametrize("gated", [False, True])
@torch.no_grad()
def test_local_t5_cached_decoder_and_embedding_ownership(tmp_path, gated):
    original = checkpoint(tmp_path, gated)
    wrapped = GPTQModel.load(tmp_path, dtype=torch.float32, device="cpu", backend=BACKEND.TORCH,
                             attn_implementation="eager")
    model = wrapped.model
    assert isinstance(wrapped.tokenizer.tokenizer, T5Tokenizer)
    row = example()
    expected = original(**row, use_cache=False)
    actual = model(**row, use_cache=False)
    torch.testing.assert_close(actual.logits, expected.logits)
    assert (model.get_input_embeddings().weight is model.get_output_embeddings().weight) == (not gated)
    encoded = model.encoder(row["input_ids"], row["attention_mask"])
    ids = model.prepare_decoder_input_ids_from_labels(row["labels"])
    prompt = model(encoder_outputs=encoded, attention_mask=row["attention_mask"], decoder_input_ids=ids[:, :-1],
                   use_cache=True)
    tail = model(encoder_outputs=encoded, attention_mask=row["attention_mask"], decoder_input_ids=ids[:, -1:],
                 cache=prompt.cache, use_cache=True)
    torch.testing.assert_close(tail.logits, expected.logits[:, -1:])
    kwargs = {"input_ids": row["input_ids"], "attention_mask": row["attention_mask"], "max_new_tokens": 4}
    torch.testing.assert_close(wrapped.generate(**kwargs), wrapped.generate(**kwargs, use_cache=False))


@pytest.mark.parametrize(("model_type", "gated", "method"), [
    ("t5", False, GPTQConfig), ("t5", False, AWQConfig),
    ("t5", True, GPTQConfig), ("t5", True, AWQConfig),
    ("mt5", True, GPTQConfig), ("mt5", True, AWQConfig),
])
def test_t5_quantizes_paired_batches_and_reloads(tmp_path, model_type, gated, method):
    original = checkpoint(tmp_path, gated, model_type)
    quant = method(bits=4, group_size=16, device="cpu", offload_to_disk=method is GPTQConfig)
    if method is AWQConfig:
        quant.fallback = None
    wrapped = GPTQModel.load(tmp_path, quant=quant, dtype=torch.bfloat16, backend=BACKEND.TORCH)
    if method is GPTQConfig:
        assert wrapped.checkpoint_source is not None
        source, *_ = wrapped.checkpoint_source.resolve_tensor_source("encoder.token_embedding", "weight")
        assert source == "shared.weight"
    row = example()
    wrapped.quantize(CalibrationConfig(dataset=[row], batch_size=1), backend=BACKEND.TORCH)
    output = tmp_path / "packed"
    wrapped.save(output)
    loaded = GPTQModel.load(output, device="cpu", dtype=torch.bfloat16, backend=BACKEND.TORCH)
    model = loaded.model
    assert model.config.model_type == model_type
    assert sum(hasattr(module, "qweight") for module in model.decoder.modules()) == 3 * (11 if gated else 10)
    assert (model.get_input_embeddings().weight is model.get_output_embeddings().weight) == (not gated)
    for name, value in model.encoder.state_dict().items():
        torch.testing.assert_close(value, original.encoder.state_dict()[name].to(value.dtype))
    head = model.get_output_embeddings().weight
    torch.testing.assert_close(head, original.get_output_embeddings().weight.to(head.dtype))
    with torch.no_grad():
        assert torch.isfinite(model(**row, use_cache=False).logits).all()
        output_ids = loaded.generate(input_ids=row["input_ids"], attention_mask=row["attention_mask"], max_new_tokens=3)
    assert output_ids.shape[0] == 2 and output_ids.shape[-1] > 1


@pytest.mark.parametrize(("model_type", "gated"), [("t5", False), ("t5", True), ("mt5", True)])
@torch.no_grad()
def test_independent_t5_reference(model_type, gated):
    reference_framework = pytest.importorskip("transformers")
    settings = tiny_settings(gated)
    if model_type == "mt5":
        # Shared-head mT5 still projects without T5's inverse-width scaling.
        settings["tie_word_embeddings"] = True
        reference_config = reference_framework.MT5Config(**settings)
        reference_class = reference_framework.MT5ForConditionalGeneration
        native_config = MT5Config(**settings)
        native_class = MT5ForConditionalGeneration
    else:
        reference_config = reference_framework.T5Config(**settings)
        reference_class = reference_framework.T5ForConditionalGeneration
        native_config = T5Config(**settings)
        native_class = T5ForConditionalGeneration
    reference_config._attn_implementation = "eager"
    torch_reference = reference_class(reference_config).eval()
    native_config._attn_implementation = "eager"
    native = native_class(native_config).eval()
    state = {checkpoint_key(name): tensor for name, tensor in torch_reference.state_dict().items()}
    native.load_state_dict(state, strict=True)
    row = example()
    actual = native(**row, use_cache=False)
    expected = torch_reference(**row, use_cache=False)
    torch.testing.assert_close(actual.logits, expected.logits, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(actual.encoder_last_hidden_state, expected.encoder_last_hidden_state)
