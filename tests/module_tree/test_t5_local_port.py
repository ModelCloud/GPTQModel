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
    HubConfig,
    ModelConfig,
    OffloadConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.t5 import MT5QModel, T5EncoderQModel, T5QModel, UMT5QModel
from gptqmodel.models.definitions.t5_token import T5TokenQModel, token_checkpoint_key
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.t5.checkpoint import checkpoint_key
from gptqmodel.models.ports.t5.configuration import MT5Config, T5Config, T5StackConfig, UMT5Config
from gptqmodel.models.ports.t5.modeling import (
    MT5ForConditionalGeneration,
    T5EncoderModel,
    T5ForConditionalGeneration,
    T5Layer,
    T5RelativeAttnBias,
    UMT5ForConditionalGeneration,
)
from gptqmodel.models.ports.t5.token_classification import T5ForTokenClassification
from gptqmodel_torch.tokenization.legacy_t5 import T5Tokenizer


_FAMILIES = {
    "t5": (T5QModel, T5Config, T5ForConditionalGeneration),
    "mt5": (MT5QModel, MT5Config, MT5ForConditionalGeneration),
    "umt5": (UMT5QModel, UMT5Config, UMT5ForConditionalGeneration),
}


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
    ("umt5", {"vocab_size": 256384, "tie_word_embeddings": False}, 204,
     "9ccff11ee4979310ab6e530b4c6735c7b652c5771c0abfc7573e4fc8f4021e40"),
    ("umt5", {
        "d_model": 768, "d_ff": 2048, "num_heads": 12, "num_layers": 12,
        "vocab_size": 256384, "tie_word_embeddings": False,
    }, 304, "04286c491ab15cb58f0328b624de616fb820d7d0ae684d1ad94ace0bbfed367e"),
])
def test_released_t5_inventory_and_plan(model_type, geometry, count, digest):
    definition, _, model_class = _FAMILIES[model_type]
    config = ModelConfig.build(model_type, **geometry)
    with torch.device("meta"):
        model = model_class(config)
    # The inventory predates the relative bias rename.
    shapes = {name.replace("relative_attn_bias", "relative_attention_bias"): list(value.shape) for name, value in model.state_dict().items()}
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
    for layer in model.decoder.layers:
        for name in layer.state_dict():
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
        bias = T5RelativeAttnBias(config)
        with torch.no_grad():
            bias.weight.copy_(torch.arange(8).reshape(8, 1))
            positions = torch.tensor([0, 6, 7, 8, 9, 10, 15, 32])
            torch.testing.assert_close(
                bias(torch.tensor([8]), positions).flatten(), torch.tensor(expected, dtype=torch.float32),
            )


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("length, keys, seen, start", [(512, 512, 0, 0), (3, 17, 19, 5), (1, 32, 7, 0), (0, 0, 0, 0)])
def test_t5_diagonal_bias_matches_pairwise_positions_and_gradients(causal, length, keys, seen, start):
    table = T5RelativeAttnBias(T5StackConfig(is_causal=causal, num_attention_heads=3)).double()
    queries = torch.arange(length) + seen
    positions = torch.arange(keys) + start
    buckets = table.sequence_buckets(queries, positions)
    assert buckets.shape == (1, max(0, length + keys - 1))
    expected = table(queries, positions)
    actual = table(queries, positions, consecutive=True)
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    upstream = torch.randn_like(actual)
    grad = torch.autograd.grad(actual, table.weight, upstream)[0]
    torch.testing.assert_close(grad, torch.autograd.grad(expected, table.weight, upstream)[0])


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


def checkpoint(tmp_path, gated, model_type="t5", *, shared_only=False, encoder_class=None):
    pieces = ["<pad>", "</s>", "<unk>", "▁", *"abcdefghijklmnopqrstuvwxyz"]
    T5Tokenizer(vocab=[(piece, -float(index)) for index, piece in enumerate(pieces)], extra_ids=0).save(tmp_path)
    with torch.random.fork_rng():
        torch.manual_seed(37)
        _, config_class, model_class = _FAMILIES[model_type]
        if encoder_class is not None:
            model_class = encoder_class
        model = model_class(config_class(**tiny_settings(gated))).eval()
    state = model.state_dict()
    for source, runtime in (
        ("shared.weight", "encoder.token_embedding.weight"),
        ("encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight",
         "encoder.layers.0.self_attn.relative_attn_bias.weight"),
        ("decoder.block.0.layer.1.EncDecAttention.o.weight", "decoder.layers.0.cross_attn.out.weight"),
        ("decoder.block.0.layer.2.DenseReluDense.wo.weight", "decoder.layers.0.mlp.down.weight"),
    ):
        if encoder_class is not None and runtime.startswith("decoder."):
            continue
        state[source] = state.pop(runtime)
    if encoder_class is not None:
        if encoder_class is T5ForTokenClassification:
            state = {key if key.startswith("classifier.") else "transformer." + key: value for key, value in state.items()}
        model.save(tmp_path, state_dict=state)
        return model
    if model_type == "t5":
        state["decoder.block.0.layer.1.EncDecAttention.relative_attention_bias.weight"] = torch.full((8, 3), 9.0)
    else:
        # Published multilingual ZIP checkpoints may serialize all three input embedding paths.
        state["encoder.embed_tokens.weight"] = state["shared.weight"].clone()
        state["decoder.embed_tokens.weight"] = state["shared.weight"].clone()
    if model_type == "umt5":
        for stack in ("encoder", "decoder"):
            for layer in range(len(getattr(model, stack).layers)):
                key = f"{stack}.layers.{layer}.self_attn.relative_attn_bias.weight"
                if key in state:
                    state[f"{stack}.block.{layer}.layer.0.SelfAttention.relative_attention_bias.weight"] = state.pop(key)
    if shared_only:
        state.pop("lm_head.weight")
    model.save(tmp_path, state_dict=state)
    if model_type == "umt5" or shared_only:
        config_path = tmp_path / "config.json"
        config = json.loads(config_path.read_text())
        if model_type == "umt5":
            config.pop("model_type")
        if shared_only:
            # Legacy exports used the tying flag as the only scaling hint.
            config.pop("scale_decoder_outputs", None)
        config_path.write_text(json.dumps(config))
    return model


def example():
    return {
        "input_ids": torch.tensor([[5, 3, 9, 1, 0], [6, 7, 12, 18, 1]]),
        "attention_mask": torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]]),
        "labels": torch.tensor([[6, 8, 1, -100], [11, 12, 6, 1]]),
    }


@pytest.mark.parametrize("model_type", ["t5", "mt5"])
@torch.no_grad()
def test_unscaled_shared_checkpoint(tmp_path, model_type):
    original = checkpoint(tmp_path, gated=True, model_type=model_type, shared_only=True)
    original.lm_head.weight = original.encoder.token_embedding.weight
    model = GPTQModel.load(tmp_path, dtypes=DtypeConfig(compute=torch.float32), placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH).model
    assert model.get_input_embeddings().weight is model.get_output_embeddings().weight
    assert model.config.scale_decoder_outputs is False
    torch.testing.assert_close(model(**example(), use_cache=False).logits, original(**example(), use_cache=False).logits)


@pytest.mark.parametrize("gated", [False, True])
@torch.no_grad()
def test_local_t5_cached_decoder_and_embedding_ownership(tmp_path, gated):
    original = checkpoint(tmp_path, gated)
    wrapped = GPTQModel.load(tmp_path, dtypes=DtypeConfig(compute=torch.float32), placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH,
                             attn=EagerAttn())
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
    ("umt5", True, GPTQConfig), ("umt5", True, AWQConfig),
])
def test_t5_quantizes_paired_batches_and_reloads(tmp_path, model_type, gated, method):
    original = checkpoint(tmp_path, gated, model_type)
    quant = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig))
    if method is AWQConfig:
        quant.fallback = None
    wrapped = GPTQModel.load(tmp_path, quantization=quant, dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    if method is GPTQConfig:
        assert wrapped.checkpoint_source is not None
        source, *_ = wrapped.checkpoint_source.resolve_tensor_source("encoder.token_embedding", "weight")
        assert source == "shared.weight"
    row = example()
    observed = set()

    def observe_relative_bias(module, _args, kwargs):
        assert kwargs["relative_bias"] is None
        assert kwargs["relative_buckets"].dtype == torch.long
        actual = module.relative_attn_bias.weight
        expected = original.decoder.layers[module.layer_idx].self_attn.relative_attn_bias.weight
        torch.testing.assert_close(actual, expected.to(actual))
        observed.add(module.layer_idx)

    hooks = []
    if model_type == "umt5":
        hooks = [
            layer.self_attn.register_forward_pre_hook(observe_relative_bias, with_kwargs=True)
            for layer in wrapped.model.decoder.layers
        ]
    try:
        wrapped.quantize(CalibrationConfig(dataset=[row], batch_size=1), backend=BACKEND.TORCH)
    finally:
        for hook in hooks:
            hook.remove()
    if model_type == "umt5":
        assert observed == {0, 1, 2}
    output = tmp_path / "packed"
    wrapped.save(output)
    loaded = GPTQModel.load(output, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    model = loaded.model
    assert model.config.model_type == model_type
    assert sum(hasattr(module, "qweight") for module in model.decoder.modules()) == 3 * (11 if gated else 10)
    assert (model.get_input_embeddings().weight is model.get_output_embeddings().weight) == (not gated)
    for name, value in model.encoder.state_dict().items():
        torch.testing.assert_close(value, original.encoder.state_dict()[name].to(value.dtype))
    if model_type == "umt5":
        for layer, original_layer in zip(model.decoder.layers, original.decoder.layers, strict=True):
            bias = layer.self_attn.relative_attn_bias.weight
            torch.testing.assert_close(bias, original_layer.self_attn.relative_attn_bias.weight.to(bias))
    head = model.get_output_embeddings().weight
    torch.testing.assert_close(head, original.get_output_embeddings().weight.to(head.dtype))
    with torch.no_grad():
        assert torch.isfinite(model(**row, use_cache=False).logits).all()
        output_ids = loaded.generate(input_ids=row["input_ids"], attention_mask=row["attention_mask"], max_new_tokens=3)
    assert output_ids.shape[0] == 2 and output_ids.shape[-1] > 1


@pytest.mark.parametrize(("model_type", "gated", "scale"), [
    ("t5", False, None), ("t5", True, None), ("t5", False, False), ("t5", True, True), ("mt5", True, None),
    ("umt5", True, False), ("umt5", True, True),
])
@torch.no_grad()
def test_independent_t5_reference(model_type, gated, scale):
    reference_framework = pytest.importorskip("transformers")
    settings = tiny_settings(gated)
    if model_type in {"mt5", "umt5"}:
        settings["tie_word_embeddings"] = True
    if scale is not None:
        settings["scale_decoder_outputs"] = scale
    _, config_class, native_class = _FAMILIES[model_type]
    reference_config = getattr(reference_framework, config_class.__name__)(**settings)
    reference_class = getattr(reference_framework, native_class.__name__)
    native_config = config_class(**settings)
    reference_config._attn_implementation = "eager"
    torch_reference = reference_class(reference_config).eval()
    native_config.resolved_attn = "eager"
    native = native_class(native_config).eval()
    state = {checkpoint_key(name): tensor for name, tensor in torch_reference.state_dict().items()}
    native.load_state_dict(state, strict=True)
    row = example()
    actual = native(**row, use_cache=False)
    expected = torch_reference(**row, use_cache=False)
    torch.testing.assert_close(actual.logits, expected.logits, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(actual.loss, expected.loss)
    torch.testing.assert_close(actual.encoder_last_hidden_state, expected.encoder_last_hidden_state)
    if model_type == "umt5":
        generation = {key: row[key] for key in ("input_ids", "attention_mask")}
        tokens = torch_reference.generate(**generation, max_new_tokens=4, num_beams=2, use_cache=False)
        torch.testing.assert_close(native.generate(**generation, max_new_tokens=4, num_beams=2), tokens)


@pytest.mark.parametrize("container", ["SelfAttention", "SelfAttn"])
def test_t5_attn_checkpoint_container(container):
    from gptqmodel.models.ports.t5.checkpoint import checkpoint_key, checkpoint_key_for_lazy_load

    prefix = f"encoder.block.0.layer.0.{container}."
    for rename in (checkpoint_key, checkpoint_key_for_lazy_load):
        assert rename(prefix + "relative_attention_bias.weight") == "encoder.layers.0.self_attn.relative_attn_bias.weight"
        assert rename(prefix + "q.weight") == "encoder.layers.0.self_attn.q.weight"


@pytest.mark.parametrize("gated", [False, True])
@torch.inference_mode()
def test_t5_encoder_features(gated):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    settings = tiny_settings(gated)
    ref = oracle.T5EncoderModel(oracle.T5Config(**settings, attn_implementation="eager")).eval()
    model = T5EncoderModel(T5Config(**settings, architectures=["T5EncoderModel"])).eval()
    model.load_state_dict({checkpoint_key(k): v for k, v in ref.state_dict().items()}, strict=True)
    row = example()
    row.pop("labels")
    expected = ref(**row, output_hidden_states=True)
    actual = model(**row, output_hidden_states=True)
    torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states)
    embedded = model.get_input_embeddings()(row.pop("input_ids"))
    torch.testing.assert_close(model(**row, inputs_embeds=embedded, return_dict=False), (actual.last_hidden_state,))


@pytest.mark.parametrize("gated", [False, True])
@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("model_cls, definition, field", [
    (T5EncoderModel, T5EncoderQModel, "last_hidden_state"),
    (T5ForTokenClassification, T5TokenQModel, "logits"),
])
def test_t5_encoder_packed_reload(tmp_path, gated, method, model_cls, definition, field):
    original = checkpoint(tmp_path, gated, encoder_class=model_cls)
    tree = definition._resolve_effective_module_tree(original, None)
    plan = ModulePlan.from_tree(tree)
    targets = {name for name, module in original.named_modules() if name.startswith("encoder.") and isinstance(module, torch.nn.Linear)}
    assert len(targets) == 2 * (7 if gated else 6)
    for layer in original.encoder.layers:
        for name, module in layer.named_modules():
            if name and list(module.parameters(recurse=False)):
                assert plan.find(name).quantize == isinstance(module, torch.nn.Linear)
    cpu = PlacementConfig(device="cpu")
    opts = {"dtypes": DtypeConfig(compute=torch.bfloat16), "backend": BACKEND.TORCH, "hub": HubConfig(offline=True)}
    quant = method(bits=4, group_size=16, placement=cpu, fallback=None)
    wrapper = GPTQModel.load(tmp_path, quantization=quant, **opts)
    row = example()
    row.pop("labels")
    wrapper.quantize(CalibrationConfig(dataset=[row], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    wrapper.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=cpu, **opts)
    assert isinstance(packed.model, model_cls)
    assert not packed.model.config.is_encoder_decoder
    assert not hasattr(packed.model, "decoder")
    assert {k for k, module in packed.model.named_modules() if hasattr(module, "qweight")} == targets
    restored = packed.model.state_dict()
    for key, tensor in original.state_dict().items():
        if key.removesuffix(".weight") not in targets:
            torch.testing.assert_close(restored[key], tensor.bfloat16(), atol=0, rtol=0)
    with torch.inference_mode():
        torch.testing.assert_close(packed(**row)[field], wrapper(**row)[field], atol=0, rtol=0)


@pytest.mark.parametrize("gated", [False, True])
@torch.inference_mode()
def test_t5_token_classification(gated):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    options = dict(**tiny_settings(gated), num_labels=4, attn_implementation="eager")
    reference = oracle.T5ForTokenClassification(oracle.T5Config(**options)).eval()
    native = T5ForTokenClassification(T5Config(**options, architectures=["T5ForTokenClassification"])).eval()
    native.load_state_dict({token_checkpoint_key(k): v for k, v in reference.state_dict().items()}, strict=True)
    row = example()
    row["labels"] = (row["input_ids"] % 4).masked_fill(row["attention_mask"] == 0, -100)
    expected = reference(**row, output_hidden_states=True, output_attentions=True)
    actual = native(**row, output_hidden_states=True, output_attentions=True)
    assert actual.logits.shape == (2, 5, 4)
    for name in ("logits", "loss", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[name], expected[name])
    embedded = native.get_input_embeddings()(row.pop("input_ids"))
    result = native(**row, inputs_embeds=embedded, return_dict=False)
    torch.testing.assert_close(result, (actual.loss, actual.logits))
