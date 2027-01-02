# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json

import pytest
import torch

from gptqmodel import (
    BACKEND,
    AWQConfig,
    CalibrationConfig,
    DtypeConfig,
    EagerAttn,
    GPTQConfig,
    GPTQModel,
    ModelConfig,
    OffloadConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.longt5 import LongT5FeaturesQModel, LongT5QModel
from gptqmodel.models.local import local_model_loader_for_config
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.longt5.configuration import LongT5Config
from gptqmodel.models.ports.longt5.modeling import LongT5ForConditionalGeneration, LongT5Model, _sum_global_slots
from gptqmodel.models.ports.t5.checkpoint import checkpoint_key
from gptqmodel_torch.tokenization.legacy_t5 import T5Tokenizer


@pytest.mark.parametrize(("mode", "geometry", "head_present", "count", "digest"), [
    ("local", (768, 2048, 12, 12), False, 281, "49443b7eabb3b5efca060f5329535a97f6ea9d7472a3700d24f4756d19dd1a0f"),
    ("transient-global", (768, 2048, 12, 12), True, 295, "2118a52e06c665db5d032add5478e273de427491b633c05e8ea4124891407098"),
    ("transient-global", (1024, 2816, 16, 24), False, 582, "f54a246bbee916c70aac6d7dd01154b0055cac03a11346c920ee5e3f1bcaa237"),
])
def test_longt5_released_inventory_and_quantization_plan(mode, geometry, head_present, count, digest):
    hidden, intermediate, heads, layers = geometry
    config = ModelConfig.build(
        "longt5", d_model=hidden, d_ff=intermediate, num_heads=heads, num_layers=layers,
        feed_forward_proj="gated-gelu", encoder_attention_type=mode, tie_word_embeddings=not head_present,
        scale_decoder_outputs=False,
    )
    with torch.device("meta"):
        model = LongT5ForConditionalGeneration(config)
    # The inventory predates the relative bias rename.
    shapes = {name.replace("relative_attn_bias", "relative_attention_bias"): list(value.shape) for name, value in model.state_dict().items()}
    if not head_present:
        assert shapes.pop("lm_head.weight") == shapes["encoder.token_embedding.weight"]
    assert len(shapes) == count
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest() == digest
    with torch.device("meta"):
        features = LongT5Model(config)
    assert set(features.state_dict()) == set(model.state_dict()) - {"lm_head.weight"}
    tree = LongT5FeaturesQModel._resolve_effective_module_tree(features, None)
    assert tree == LongT5QModel._resolve_effective_module_tree(model, None)
    plan = ModulePlan.from_tree(tree)
    expected = {
        "self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out",
        "cross_attn.q", "cross_attn.k", "cross_attn.v", "cross_attn.out",
        "mlp.gate", "mlp.up", "mlp.down",
    }
    for name in model.decoder.layers[0].state_dict():
        owner = name.rsplit(".", 1)[0]
        spec = plan.find(owner)
        assert spec is not None and spec.quantize == (owner in expected)
    blocks = LongT5QModel.build_layer_modules(tree)
    assert {name for group in blocks for name in group if not name.endswith(":!")} == expected


def settings(mode, **options):
    return {
        "vocab_size": 32, "d_model": 32, "d_kv": 16, "d_ff": 64, "num_heads": 2,
        "num_layers": 2, "num_decoder_layers": 3, "decoder_start_token_id": 0, "encoder_attention_type": mode,
        "local_radius": 3, "global_block_size": 3, "dropout_rate": 0.,
        "feed_forward_proj": "gated-gelu", "tie_word_embeddings": False, **options,
    }


def batches():
    return {
        "input_ids": torch.tensor([[3, 4, 5, 6, 7, 8, 9, 10, 1], [0, 11, 12, 13, 14, 15, 0, 1, 0]]),
        "attention_mask": torch.tensor([[1] * 9, [0, 1, 1, 1, 1, 1, 0, 1, 0]]),
        "labels": torch.tensor([[7, 6, 14, 1], [15, 8, 1, -100]]),
    }


@torch.no_grad()
def test_longt5_window_visibility_and_orphan_group_sums():
    config = LongT5Config(**settings("transient-global"))
    model = LongT5ForConditionalGeneration(config).eval()
    mask = batches()["attention_mask"].bool()
    layout = model.encoder.layers[0].self_attn.prepare_layout(mask)
    assert layout.bias.shape == (2, 3, 2, 4, 15)
    visible = layout.bias[1, 0, 0, 2] > -1e5
    assert visible.nonzero().flatten().tolist() == [5, 6, 7, 8, 9, 12, 13]
    values = torch.arange(1, 10, dtype=torch.float32).reshape(1, 9, 1).repeat(2, 1, 1)
    groups = _sum_global_slots(values, mask, layout.last_global_slot, block_size=3)
    # Positions 3, 4, 5 and the orphan at position 7 share the second slot in the second example.
    torch.testing.assert_close(groups[..., 0], torch.tensor([[6., 15., 24.], [5., 23., 0.]]))
    short_mask = torch.tensor([[True, False]])
    fp16_layout = model.encoder.layers[0].self_attn.prepare_layout(short_mask, sdpa_dtype=torch.float16)
    assert fp16_layout.bias.dtype == torch.float16 and torch.isfinite(fp16_layout.bias).all()
    assert fp16_layout.fully_masked[0, 0].tolist() == [False, True, True, True]
    assert fp16_layout.bias[0, 0, :, 1:].count_nonzero() == 0


@pytest.mark.parametrize("mode", ["local", "transient-global"])
@torch.no_grad()
def test_longt5_matches_independent_reference(mode):
    transformers = pytest.importorskip("transformers")
    options = settings(mode)
    hf_config = transformers.LongT5Config(**options, attn_implementation="eager")
    reference = transformers.LongT5ForConditionalGeneration(hf_config).eval()
    native = LongT5ForConditionalGeneration(LongT5Config(**options, attn_implementation="eager")).eval()
    native.load_state_dict({checkpoint_key(name): value for name, value in reference.state_dict().items()}, strict=True)
    row = batches()
    for length in (2, 9):
        args = {**row, "input_ids": row["input_ids"][:, :length], "attention_mask": row["attention_mask"][:, :length]}
        expected = reference(**args, use_cache=False, output_attentions=True)
        actual = native(**args, use_cache=False, output_attentions=True)
        torch.testing.assert_close(actual.encoder_last_hidden_state, expected.encoder_last_hidden_state, atol=4e-6, rtol=1e-5)
        torch.testing.assert_close(actual.logits, expected.logits, atol=2e-5, rtol=1e-5)
        for weights, reference_weights in zip(actual.encoder_attentions, expected.encoder_attentions, strict=True):
            torch.testing.assert_close(weights, reference_weights)
    generation = {key: row[key] for key in ("input_ids", "attention_mask")}
    tokens = reference.generate(**generation, max_new_tokens=4, num_beams=2, use_cache=False)
    torch.testing.assert_close(native.generate(**generation, max_new_tokens=4, num_beams=2), tokens)
    torch.testing.assert_close(native.generate(**generation, max_new_tokens=4, num_beams=2, use_cache=False), tokens)


@pytest.mark.parametrize("mode", ["local", "transient-global"])
@torch.inference_mode()
def test_longt5_feature_states_and_cache(mode):
    transformers = pytest.importorskip("transformers")
    options = settings(mode, attn_implementation="eager")
    reference = transformers.LongT5Model(transformers.LongT5Config(**options)).eval()
    native = LongT5Model(LongT5Config(**options)).eval()
    native.load_state_dict({checkpoint_key(k): v for k, v in reference.state_dict().items()}, strict=True)
    inputs = batches()
    tokens = native.prepare_decoder_input_ids_from_labels(inputs.pop("labels"))
    expected = reference(**inputs, decoder_input_ids=tokens, use_cache=False)
    full = native(**inputs, decoder_input_ids=tokens, use_cache=False)
    torch.testing.assert_close(full.encoder_last_hidden_state, expected.encoder_last_hidden_state)
    torch.testing.assert_close(full.last_hidden_state, expected.last_hidden_state)
    prefix = native(**inputs, decoder_input_ids=tokens[:, :-1], use_cache=True)
    bank = prefix.cache.cross_attention_cache.layers[0].keys
    resumed = native(
        attention_mask=inputs["attention_mask"], decoder_input_ids=tokens[:, -1:],
        encoder_outputs=(prefix.encoder_last_hidden_state,), cache=prefix.cache, use_cache=True,
    )
    assert resumed.cache.cross_attention_cache.layers[0].keys is bank
    assert resumed.cache.get_seq_length() == tokens.shape[1]
    torch.testing.assert_close(resumed.last_hidden_state, full.last_hidden_state[:, -1:])


def checkpoint(path, mode, *, shared_head=False, model_cls=LongT5ForConditionalGeneration):
    pieces = ["<pad>", "</s>", "<unk>", "▁", *"abcdefghijklmnopqrstuvwxyz"]
    T5Tokenizer(vocab=[(piece, -float(index)) for index, piece in enumerate(pieces)], extra_ids=0).save(path)
    config = LongT5Config(**settings(mode, tie_word_embeddings=shared_head, scale_decoder_outputs=False))
    with torch.random.fork_rng():
        torch.manual_seed(47)
        model = model_cls(config).eval()
    state = model.state_dict()
    state["shared.weight"] = state.pop("encoder.token_embedding.weight")
    if shared_head:
        state.pop("lm_head.weight")
        config.tie_word_embeddings = False  # The older exports used this field to describe logit scaling.
    attn = "LocalSelfAttention" if mode == "local" else "TransientGlobalSelfAttention"
    head = f"encoder.block.0.layer.0.{attn}"
    for key in ("q.weight", "relative_attention_bias.weight"):
        state[f"{head}.{key}"] = state.pop(f"encoder.layers.0.self_attn.{key}".replace("relative_attention_bias", "relative_attn_bias"))
    if mode == "transient-global":
        state[f"{head}.global_input_layer_norm.weight"] = state.pop("encoder.layers.0.self_attn.global_input_layernorm.weight")
        state[f"{head}.global_relative_attention_bias.weight"] = state.pop("encoder.layers.0.self_attn.global_relative_attn_bias.weight")
    model.save(path, state_dict=state)
    return model


@pytest.mark.parametrize("mode", ["local", "transient-global"])
@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("model_cls", [LongT5ForConditionalGeneration, LongT5Model])
def test_longt5_packed_round_trip(tmp_path, mode, method, model_cls):
    features = model_cls is LongT5Model
    shared_head = mode == "local" and not features
    original = checkpoint(tmp_path, mode, shared_head=shared_head, model_cls=model_cls)
    wrapped = GPTQModel.load(tmp_path, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32), backend=BACKEND.TORCH, attn=EagerAttn())
    assert not wrapped.model.config.scale_decoder_outputs
    if features:
        assert type(wrapped) is LongT5FeaturesQModel
        assert local_model_loader_for_config(json.loads((tmp_path / "config.json").read_text())) is wrapped.loader
        assert wrapped.awq_fold_declarations(wrapped.model.decoder.layers[0]) == []
        assert not hasattr(wrapped.model, "lm_head")
    else:
        assert (wrapped.model.get_input_embeddings().weight is wrapped.model.get_output_embeddings().weight) == shared_head
    row = batches()
    field = "last_hidden_state" if features else "logits"
    with torch.no_grad():
        torch.testing.assert_close(wrapped.model(**row, use_cache=False)[field], original(**row, use_cache=False)[field])

    quant = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig))
    if method is AWQConfig:
        quant.fallback = None
    source = GPTQModel.load(tmp_path, quantization=quant, dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    if method is GPTQConfig:
        assert source.checkpoint_source is not None
    source.quantize(CalibrationConfig(dataset=[row], batch_size=1), backend=BACKEND.TORCH)
    output = tmp_path / "packed"
    source.save(output)
    loaded = GPTQModel.load(output, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    model = loaded.model
    assert model.config.model_type == "longt5" and not model.config.scale_decoder_outputs
    assert type(model) is model_cls
    if not features:
        assert (model.get_input_embeddings().weight is model.get_output_embeddings().weight) == shared_head
    assert sum(hasattr(module, "qweight") for module in model.decoder.modules()) == 33
    for name, tensor in model.encoder.state_dict().items():
        torch.testing.assert_close(tensor, original.encoder.state_dict()[name].to(tensor.dtype))
    with torch.no_grad():
        result = model(**row, use_cache=False)
        assert torch.isfinite(result[field]).all()
        if features:
            torch.testing.assert_close(dict(result), dict(source.model(**row, use_cache=False)), atol=0, rtol=0)
            return
        tokens = loaded.generate(input_ids=row["input_ids"], attention_mask=row["attention_mask"], max_new_tokens=3)
    assert tokens.shape[0] == 2 and tokens.shape[-1] > 1
