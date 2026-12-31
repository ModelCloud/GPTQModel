# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Black-box behavioral checks for the independent Phi-3-small port."""

import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.ports.phi3small import (
    SUPPRESSED_TOKEN_IDS,
    Phi3SmallConfig,
    Phi3SmallForCausalLM,
    gegelu,
    phi3small_key_for_load,
    released_checkpoint_name,
    runtime_checkpoint_name,
)
from gptqmodel.models.ports.phi3small.checkpoint import (
    CHECKPOINT_MAP,
    conversion_map,
    phi3small_key_for_save,
)
from gptqmodel.models.ports.runtime import DynamicCache, StaticCache


FIXTURE_DIR = Path(__file__).parent / "fixtures" / "cleanroom" / "phi3small"
TAGS = ("dense", "sparse", "mixed", "long")
TOLERANCE_LOGITS_HIDDEN = 2e-5
TOLERANCE_CACHE = 1e-5


@pytest.fixture
def work_dir():
    root = Path(__file__).resolve().parents[1]
    path = Path(tempfile.mkdtemp(prefix=".phi3small-test-", dir=root))
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


@pytest.fixture(scope="module")
def cleanroom():
    if not FIXTURE_DIR.is_dir():
        pytest.skip("cleanroom Phi-3-small fixtures are not present")
    inputs = load_file(FIXTURE_DIR / "inputs.safetensors")
    weights = load_file(FIXTURE_DIR / "weights.safetensors")
    expected = {tag: load_file(FIXTURE_DIR / f"{tag}.safetensors") for tag in TAGS}
    configs = {
        tag: json.loads((FIXTURE_DIR / f"{tag}.json").read_text()) for tag in TAGS
    }
    return {
        "inputs": inputs,
        "weights": weights,
        "expected": expected,
        "configs": configs,
    }


def _assert_tensor(actual, expected, tolerance):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert not torch.isnan(actual).any()
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)


def _assert_logits(actual, expected, dummy_indices, tolerance=TOLERANCE_LOGITS_HIDDEN):
    _assert_tensor(actual, expected, tolerance)
    minimum = torch.finfo(torch.float32).min
    for index in dummy_indices:
        assert torch.equal(
            actual[..., index],
            torch.full_like(actual[..., index], minimum),
        )


def _write_released_checkpoint(work_dir, cleanroom, tag, *, with_inv_freq=False):
    directory = work_dir / f"released-{tag}"
    directory.mkdir()
    config = dict(cleanroom["configs"][tag])
    config["model_type"] = "phi3small"
    (directory / "config.json").write_text(json.dumps(config))
    weights = dict(cleanroom["weights"])
    if with_inv_freq:
        head_dim = config["hidden_size"] // config["num_attention_heads"]
        for layer in range(config["num_hidden_layers"]):
            weights[f"model.layers.{layer}.self_attn.rotary_emb.inv_freq"] = torch.arange(
                head_dim // 2, dtype=torch.float32
            )
    save_file(weights, str(directory / "model.safetensors"))
    return directory


def _load_released(work_dir, cleanroom, tag, *, with_inv_freq=False):
    directory = _write_released_checkpoint(
        work_dir, cleanroom, tag, with_inv_freq=with_inv_freq
    )
    return MODEL_MAP["phi3small"].loader.load(
        directory, output_loading_info=True
    )


@pytest.mark.parametrize("tag", TAGS)
def test_released_checkpoint_loads_strictly(work_dir, cleanroom, tag):
    model, info = _load_released(work_dir, cleanroom, tag, with_inv_freq=True)
    assert not info["missing_keys"]
    assert not info["unexpected_keys"]
    assert not info["mismatched_keys"]
    assert model.lm_head.weight.data_ptr() == model.model.token_embedding.weight.data_ptr()
    assert model.generation_config.eos_token_id == 2
    assert model.generation_config.suppress_tokens is None


@pytest.mark.parametrize("tag", TAGS)
def test_frozen_fixture_replay(work_dir, cleanroom, tag):
    torch.set_num_threads(1)
    model, info = _load_released(work_dir, cleanroom, tag)
    assert not info["missing_keys"]
    assert not info["unexpected_keys"]
    model.eval()
    expected = cleanroom["expected"][tag]
    inputs = cleanroom["inputs"]
    dummy_indices = cleanroom["configs"][tag]["dummy_token_indices"]

    with torch.no_grad():
        full = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            position_ids=inputs["position_ids"],
            use_cache=False,
            output_hidden_states=True,
        )
    _assert_logits(full.logits, expected["full.logits"], dummy_indices)
    _assert_tensor(
        full.hidden_states[-1], expected["full.hidden"], TOLERANCE_LOGITS_HIDDEN
    )

    cache = DynamicCache()
    with torch.no_grad():
        prefix = model(
            input_ids=inputs["input_ids"][:, :10],
            attention_mask=inputs["attention_mask"][:, :10],
            position_ids=inputs["position_ids"][:, :10],
            cache=cache,
            use_cache=True,
            output_hidden_states=True,
        )
    assert prefix.cache is cache
    _assert_logits(prefix.logits, expected["prefill.logits"], dummy_indices)
    _assert_tensor(
        prefix.hidden_states[-1], expected["prefill.hidden"], TOLERANCE_LOGITS_HIDDEN
    )
    for layer_index, layer in enumerate(cache.layers):
        _assert_tensor(
            layer.keys, expected[f"prefill.{layer_index}.keys"], TOLERANCE_CACHE
        )
        _assert_tensor(
            layer.values, expected[f"prefill.{layer_index}.values"], TOLERANCE_CACHE
        )

    for step in range(1, 4):
        column = 9 + step
        with torch.no_grad():
            outputs = model(
                input_ids=inputs["input_ids"][:, column : column + 1],
                attention_mask=inputs["attention_mask"][:, : column + 1],
                position_ids=inputs["position_ids"][:, column : column + 1],
                cache=cache,
                use_cache=True,
                output_hidden_states=True,
            )
        _assert_logits(outputs.logits, expected[f"step{step}.logits"], dummy_indices)
        _assert_tensor(
            outputs.hidden_states[-1],
            expected[f"step{step}.hidden"],
            TOLERANCE_LOGITS_HIDDEN,
        )
        for layer_index, layer in enumerate(cache.layers):
            _assert_tensor(
                layer.keys, expected[f"step{step}.{layer_index}.keys"], TOLERANCE_CACHE
            )
            _assert_tensor(
                layer.values,
                expected[f"step{step}.{layer_index}.values"],
                TOLERANCE_CACHE,
            )


def test_longrope_transition_preserves_cached_prefix(work_dir, cleanroom):
    torch.set_num_threads(1)
    model, _ = _load_released(work_dir, cleanroom, "long")
    model.eval()
    inputs = cleanroom["inputs"]
    expected = cleanroom["expected"]["long"]
    dummy_indices = cleanroom["configs"]["long"]["dummy_token_indices"]
    cache = DynamicCache()
    with torch.no_grad():
        model(
            input_ids=inputs["input_ids"][:, :10],
            attention_mask=inputs["attention_mask"][:, :10],
            position_ids=inputs["position_ids"][:, :10],
            cache=cache,
            use_cache=True,
        )
        for step in (1, 2):
            column = 9 + step
            model(
                input_ids=inputs["input_ids"][:, column : column + 1],
                attention_mask=inputs["attention_mask"][:, : column + 1],
                position_ids=inputs["position_ids"][:, column : column + 1],
                cache=cache,
                use_cache=True,
            )
        before = [layer.keys.clone() for layer in cache.layers]
        column = 12
        outputs = model(
            input_ids=inputs["input_ids"][:, column : column + 1],
            attention_mask=inputs["attention_mask"][:, : column + 1],
            position_ids=inputs["position_ids"][:, column : column + 1],
            cache=cache,
            use_cache=True,
        )
    _assert_logits(outputs.logits, expected["step3.logits"], dummy_indices)
    for layer_index, layer in enumerate(cache.layers):
        _assert_tensor(layer.keys[..., :12, :], before[layer_index], TOLERANCE_CACHE)
        _assert_tensor(
            layer.keys, expected[f"step3.{layer_index}.keys"], TOLERANCE_CACHE
        )


@pytest.mark.parametrize("tag", TAGS)
def test_frozen_generation(work_dir, cleanroom, tag):
    torch.set_num_threads(1)
    model, _ = _load_released(work_dir, cleanroom, tag)
    model.eval()
    expected = cleanroom["expected"][tag]
    prompt = cleanroom["inputs"]["input_ids"][0:1, 2:10]
    for cache_enabled in (False, True):
        for sample in (False, True):
            torch.manual_seed(531)
            kwargs = {
                "max_new_tokens": 4,
                "use_cache": cache_enabled,
                "do_sample": sample,
            }
            if sample:
                kwargs.update(top_k=0, top_p=1.0, temperature=1.0)
            with torch.no_grad():
                generated = model.generate(input_ids=prompt, **kwargs)
            key = f"generate.cache{cache_enabled}.sample{sample}"
            assert torch.equal(generated, expected[key]), key


def test_sparse_validation_and_cache_atomicity(work_dir, cleanroom):
    model, _ = _load_released(work_dir, cleanroom, "sparse")
    model.eval()
    inputs = cleanroom["inputs"]
    ids = inputs["input_ids"][:, :10]
    mask = inputs["attention_mask"][:, :10]
    positions = inputs["position_ids"][:, :10]

    cache = DynamicCache()
    with pytest.raises(ValueError, match="attention weights"):
        model(
            input_ids=ids,
            attention_mask=mask,
            position_ids=positions,
            cache=cache,
            use_cache=True,
            output_attentions=True,
        )
    assert len(cache) == 0

    static = StaticCache(config=model.config, max_cache_len=16)
    with pytest.raises(ValueError, match="DynamicCache"):
        model(
            input_ids=ids,
            attention_mask=mask,
            position_ids=positions,
            cache=static,
            use_cache=True,
        )

    cache = DynamicCache()
    with torch.no_grad():
        model(
            input_ids=ids[:, :2],
            attention_mask=mask[:, :2],
            position_ids=positions[:, :2],
            cache=cache,
            use_cache=True,
        )
    keys_before = [layer.keys.clone() for layer in cache.layers]
    values_before = [layer.values.clone() for layer in cache.layers]
    with pytest.raises(ValueError, match="single-token continuation"):
        model(
            input_ids=ids[:, 2:4],
            attention_mask=mask[:, :4],
            position_ids=positions[:, 2:4],
            cache=cache,
            use_cache=True,
        )
    for index, layer in enumerate(cache.layers):
        assert torch.equal(layer.keys, keys_before[index])
        assert torch.equal(layer.values, values_before[index])

    bad_masks = (
        mask.unsqueeze(1),
        mask[:, :-1],
        mask[:1].repeat(3, 1),
        mask[:, None, :, None],
    )
    for bad_mask in bad_masks:
        fresh = DynamicCache()
        with pytest.raises(ValueError):
            model(
                input_ids=ids,
                attention_mask=bad_mask,
                position_ids=positions,
                cache=fresh,
                use_cache=True,
            )
        assert len(fresh) == 0


def test_dense_attention_weights_and_mask_grids(work_dir, cleanroom):
    model, _ = _load_released(work_dir, cleanroom, "dense")
    model.eval()
    inputs = cleanroom["inputs"]
    ids = inputs["input_ids"][:, 3:11]
    mask = torch.ones_like(ids)
    positions = torch.arange(8, dtype=torch.long).unsqueeze(0).expand(2, -1)
    with torch.no_grad():
        baseline = model(
            input_ids=ids,
            attention_mask=mask,
            position_ids=positions,
            use_cache=False,
            output_attentions=True,
        )
    assert len(baseline.attentions) == 2
    for weights in baseline.attentions:
        assert weights.shape == (2, 4, 8, 8)
        torch.testing.assert_close(
            weights.sum(dim=-1), torch.ones_like(weights.sum(dim=-1))
        )

    batch, length = ids.shape
    keep = torch.tril(torch.ones(length, length, dtype=torch.bool))
    keep = keep[None, None].expand(batch, 1, length, length)
    additive = torch.zeros((batch, 1, length, length), dtype=torch.float32)
    additive = additive.masked_fill(~keep, torch.finfo(torch.float32).min)
    with torch.no_grad():
        bool_outputs = model(
            input_ids=ids,
            attention_mask=keep,
            position_ids=positions,
            use_cache=False,
        )
        additive_outputs = model(
            input_ids=ids,
            attention_mask=additive,
            position_ids=positions,
            use_cache=False,
        )
        broadcast_outputs = model(
            input_ids=ids,
            attention_mask=keep[:1],
            position_ids=positions,
            use_cache=False,
        )
    _assert_tensor(bool_outputs.logits, baseline.logits, 1e-6)
    _assert_tensor(additive_outputs.logits, baseline.logits, 1e-6)
    _assert_tensor(broadcast_outputs.logits, baseline.logits, 1e-6)

    packed_positions = torch.tensor(
        [[0, 1, 2, 0, 1, 2, 3, 4], [0, 1, 2, 0, 1, 2, 3, 4]]
    )
    with torch.no_grad():
        packed = model(
            input_ids=ids,
            position_ids=packed_positions,
            use_cache=False,
            output_attentions=True,
        )
    packed_weights = packed.attentions[0]
    assert torch.all(packed_weights[..., :3, 3:] == 0)
    assert torch.all(packed_weights[..., 3:, :3] == 0)


def test_logits_controls_dummy_sentinels_and_loss(work_dir, cleanroom):
    model, _ = _load_released(work_dir, cleanroom, "dense")
    model.eval()
    inputs = cleanroom["inputs"]
    ids = inputs["input_ids"][:, :8]
    mask = inputs["attention_mask"][:, :8]
    positions = inputs["position_ids"][:, :8]
    dummy = cleanroom["configs"]["dense"]["dummy_token_indices"]
    with torch.no_grad():
        full = model(input_ids=ids, attention_mask=mask, position_ids=positions)
    assert full.logits.shape == (2, 8, 40)
    _assert_logits(full.logits, full.logits, dummy, tolerance=0.0)

    with torch.no_grad():
        zero = model(
            input_ids=ids, attention_mask=mask, position_ids=positions, logits_to_keep=0
        )
        suffix = model(
            input_ids=ids, attention_mask=mask, position_ids=positions, logits_to_keep=2
        )
        indices = model(
            input_ids=ids,
            attention_mask=mask,
            position_ids=positions,
            logits_to_keep=torch.tensor([0, 2, 5]),
        )
        listed = model(
            input_ids=ids,
            attention_mask=mask,
            position_ids=positions,
            logits_to_keep=[1, 4],
        )
        per_row = torch.tensor([[0, 2], [3, 5]])
        selected = model(
            input_ids=ids, attention_mask=mask, position_ids=positions, logits_to_keep=per_row,
        )
        selected_mask = torch.zeros_like(ids, dtype=torch.bool).scatter_(1, per_row, True)
        masked = model(
            input_ids=ids, attention_mask=mask, position_ids=positions, logits_to_keep=selected_mask,
        )
    assert torch.equal(zero.logits, full.logits)
    assert torch.equal(suffix.logits, full.logits[:, -2:])
    assert torch.equal(indices.logits, full.logits[:, [0, 2, 5]])
    assert torch.equal(listed.logits, full.logits[:, [1, 4]])
    assert torch.equal(selected.logits, full.logits[torch.arange(2)[:, None], per_row])
    assert torch.equal(masked.logits, full.logits[selected_mask])

    labels = ids.clone()
    labels[mask == 0] = -100
    with torch.no_grad():
        trained = model(
            input_ids=ids,
            attention_mask=mask,
            position_ids=positions,
            labels=labels,
        )
    expected_loss = torch.nn.functional.cross_entropy(
        full.logits[:, :-1].reshape(-1, 40),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
    )
    torch.testing.assert_close(trained.loss, expected_loss, atol=1e-6, rtol=1e-6)


def test_inputs_embeds_default_positions_and_cache_positions(work_dir, cleanroom):
    model, _ = _load_released(work_dir, cleanroom, "dense")
    model.eval()
    inputs = cleanroom["inputs"]
    ids = inputs["input_ids"][:, :6]
    mask = inputs["attention_mask"][:, :6]
    positions = torch.arange(6, dtype=torch.long).unsqueeze(0).expand(2, -1)
    with torch.no_grad():
        direct = model(input_ids=ids, attention_mask=mask, position_ids=positions)
        embeds = model.model.token_embedding(ids)
        from_embeds = model(
            inputs_embeds=embeds, attention_mask=mask, position_ids=positions
        )
        default_positions = model(input_ids=ids, attention_mask=mask)
        explicit_positions = model(
            input_ids=ids,
            attention_mask=mask,
            position_ids=torch.arange(6, dtype=torch.long).unsqueeze(0).expand(2, -1),
        )
    assert torch.equal(direct.logits, from_embeds.logits)
    assert torch.equal(default_positions.logits, explicit_positions.logits)

    cache_default = DynamicCache()
    cache_explicit = DynamicCache()
    with torch.no_grad():
        for cache in (cache_default, cache_explicit):
            model(
                input_ids=ids[:, :3],
                attention_mask=mask[:, :3],
                position_ids=positions[:, :3],
                cache=cache,
                use_cache=True,
            )
        default_next = model(
            input_ids=ids[:, 3:4],
            attention_mask=mask[:, :4],
            cache=cache_default,
            use_cache=True,
        )
        explicit_next = model(
            input_ids=ids[:, 3:4],
            attention_mask=mask[:, :4],
            position_ids=positions[:, 3:4],
            cache=cache_explicit,
            use_cache=True,
        )
    assert torch.equal(default_next.logits, explicit_next.logits)

    with pytest.raises(ValueError):
        model(input_ids=ids, inputs_embeds=embeds)
    with pytest.raises(ValueError):
        model(input_ids=ids.float())
    with pytest.raises(ValueError):
        model(input_ids=ids, position_ids=positions[:, :-1])


def test_gegelu_bounds_only_finite_values():
    values = torch.tensor([-100.0, 100.0, -1.5, 1.5])
    linear = torch.tensor([-100.0, 100.0, -2.0, 2.0])
    bounded_gate = torch.clamp(values, max=2.0)
    bounded_linear = torch.clamp(linear, min=-2.0, max=2.0)
    expected = bounded_gate * torch.sigmoid(1.702 * bounded_gate) * (1 + bounded_linear)
    torch.testing.assert_close(gegelu((values, linear), 2.0), expected)
    stacked = torch.stack((values, linear), dim=-1)
    torch.testing.assert_close(gegelu(stacked, 2.0), expected)
    unbounded = values * torch.sigmoid(1.702 * values) * (1 + linear)
    torch.testing.assert_close(gegelu((values, linear), None), unbounded)

    nonfinite_gate = torch.tensor([float("inf"), float("nan"), 1.0, 1.0])
    nonfinite_linear = torch.tensor([1.0, 1.0, float("inf"), float("nan")])
    output = gegelu((nonfinite_gate, nonfinite_linear), 2.0)
    assert torch.isinf(output[0]) and output[0] > 0
    assert torch.isnan(output[1])
    assert torch.isinf(output[2]) and output[2] > 0
    assert torch.isnan(output[3])

    with pytest.raises(ValueError):
        gegelu((values, linear), 0.0)
    with pytest.raises(ValueError):
        gegelu(torch.ones(2, 3), 2.0)
    with pytest.raises(ValueError):
        gegelu((values,), 2.0)


def test_checkpoint_key_translation():
    pairs = {
        "model.embed_tokens.weight": "model.token_embedding.weight",
        "model.layers.0.self_attn.query_key_value.weight": "model.layers.0.self_attn.fused_qkv.weight",
        "model.layers.3.self_attn.dense.bias": "model.layers.3.self_attn.out.bias",
        "model.layers.1.mlp.up_proj.weight": "model.layers.1.mlp.fused_gate_up.weight",
        "model.layers.1.mlp.down_proj.bias": "model.layers.1.mlp.down.bias",
        "model.final_layernorm.weight": "model.final_layernorm.weight",
        "model.layers.2.input_layernorm.bias": "model.layers.2.input_layernorm.bias",
        "model.layers.2.post_attention_layernorm.weight": "model.layers.2.post_attn_layernorm.weight",
    }
    for released, runtime in pairs.items():
        assert runtime_checkpoint_name(released) == runtime
        assert released_checkpoint_name(runtime) == released
        assert phi3small_key_for_load(released) == runtime
        assert phi3small_key_for_save(runtime) == released
    canonical = "model.layers.2.post_attn_layernorm.weight"
    assert runtime_checkpoint_name(canonical) == canonical
    unknown = "model.layers.0.self_attn.rotary_emb.inv_freq"
    assert runtime_checkpoint_name(unknown) is None
    assert released_checkpoint_name(unknown) is None
    assert phi3small_key_for_load(unknown) == unknown
    assert phi3small_key_for_save(unknown) == unknown
    assert len(CHECKPOINT_MAP) == len(conversion_map()) == 6


def test_public_package_exports_and_config_defaults():
    from gptqmodel.models.ports.phi3small import (
        Phi3Small,
        Phi3SmallModel,
        Phi3SmallModelBase,
        Phi3SmallTokenizer,
    )

    assert Phi3Small is Phi3SmallModel
    assert issubclass(Phi3SmallModelBase, Phi3SmallModel.__mro__[1])
    assert Phi3SmallTokenizer.__name__ == "Phi3SmallTokenizer"
    released = json.loads(
        (Path(__file__).parent / "fixtures/ports/phi3small/released_config.json").read_text()
    )
    config = Phi3SmallConfig.from_dict(released)
    assert config.model_type == "phi3small"
    assert (config.vocab, config.layers_hidden, config.attn_heads, config.kv_heads) == (
        100352, 32, 32, 8
    )
    assert config.head_dim == 128
    assert config.intermediate_size == 14336
    assert config.rope_parameters == {"rope_type": "default", "rope_theta": 1000000.0}
    assert config.pad_token_id is None
    assert config.bos_token_id == config.eos_token_id == 100257
    assert config.tie_word_embeddings and config.use_cache
    assert "head_dim" not in config.to_dict()
    assert "intermediate_size" not in config.to_dict()

    normalized = Phi3SmallConfig(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        ff_intermediate_size=None,
        ff_dim_multiplier=3.0,
        gegelu_pad_to_256=False,
    )
    assert normalized.ff_intermediate_size == 30
    padded = Phi3SmallConfig(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        ff_intermediate_size=None,
        ff_dim_multiplier=3.0,
        gegelu_pad_to_256=True,
    )
    assert padded.ff_intermediate_size == 256
    roundtrip = Phi3SmallConfig.from_dict(padded.to_dict())
    assert roundtrip.ff_intermediate_size == 256
    assert roundtrip.ff_dim_multiplier is None

    for overrides in (
        {"hidden_size": 15},
        {"num_key_value_heads": 3},
        {"ff_intermediate_size": 24, "ff_dim_multiplier": 2.0},
        {"ff_intermediate_size": None, "ff_dim_multiplier": None},
        {"hidden_act": "silu"},
        {"dense_attention_every_n_layers": 0},
        {"blocksparse_num_local_blocks": -1},
    ):
        defaults = {
            "vocab_size": 32,
            "hidden_size": 16,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "ff_intermediate_size": 24,
        }
        defaults.update(overrides)
        with pytest.raises(ValueError):
            Phi3SmallConfig(**defaults)


def test_released_generation_metadata():
    config = Phi3SmallConfig(
        vocab_size=100352,
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        ff_intermediate_size=24,
        blocksparse_block_size=4,
        blocksparse_num_local_blocks=2,
        blocksparse_vert_stride=3,
    )
    model = Phi3SmallForCausalLM(config)
    assert model.generation_config.eos_token_id == [100257, 100266]
    assert list(model.generation_config.suppress_tokens) == list(SUPPRESSED_TOKEN_IDS)
    assert len(model.generation_config.suppress_tokens) == 91


def test_longrope_configuration_validation_and_defaults():
    factors = [1.0, 2.0]
    config = Phi3SmallConfig(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        ff_intermediate_size=24,
        rope_parameters={
            "rope_type": "su",
            "rope_theta": 10000.0,
            "original_max_position_embeddings": 16,
            "short_factor": factors,
            "long_factor": [2.0, 4.0],
        },
    )
    rope = config.rope_parameters
    assert rope["rope_type"] == "longrope"
    assert rope["short_mscale"] == 1.0
    expected_mscale = math.sqrt(
        1 + math.log(64 / 16) / math.log(16)
    )
    assert math.isclose(rope["long_mscale"], expected_mscale, rel_tol=1e-12)

    for bad in (
        {"rope_type": "yarn", "factor": 2.0},
        {"rope_type": "longrope", "rope_theta": 10000.0, "original_max_position_embeddings": 16,
         "short_factor": [1.0], "long_factor": [1.0, 2.0]},
        {"rope_type": "longrope", "rope_theta": 10000.0, "original_max_position_embeddings": 1,
         "short_factor": [1.0, 1.0], "long_factor": [1.0, 2.0]},
        {"rope_type": "longrope", "rope_theta": 10000.0, "original_max_position_embeddings": 16,
         "short_factor": [1.0, -1.0], "long_factor": [1.0, 2.0]},
        {"rope_type": "default", "rope_theta": 10000.0, "factor": 2.0},
    ):
        with pytest.raises(ValueError):
            Phi3SmallConfig(
                vocab_size=32,
                hidden_size=16,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                ff_intermediate_size=24,
                rope_parameters=bad,
            )


def test_canonical_save_and_strict_reload(work_dir, cleanroom):
    model, _ = _load_released(work_dir, cleanroom, "dense")
    model.eval()
    inputs = cleanroom["inputs"]
    with torch.no_grad():
        original = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            position_ids=inputs["position_ids"],
        )
    state_keys = set(model.state_dict())
    assert "model.token_embedding.weight" in state_keys
    assert "model.layers.0.self_attn.fused_qkv.weight" in state_keys
    assert "model.layers.0.self_attn.out.weight" in state_keys
    assert "model.layers.0.mlp.fused_gate_up.weight" in state_keys
    assert "model.layers.0.mlp.down.weight" in state_keys
    assert not any("query_key_value" in key for key in state_keys)
    assert not any("up_proj" in key for key in state_keys)

    canonical = work_dir / "saved-canonical"
    model.save(canonical)
    canonical_keys = set(load_file(canonical / "model.safetensors"))
    assert "model.token_embedding.weight" in canonical_keys
    assert "model.layers.0.self_attn.fused_qkv.weight" in canonical_keys
    assert "model.embed_tokens.weight" not in canonical_keys
    assert "lm_head.weight" not in canonical_keys
    config_json = json.loads((canonical / "config.json").read_text())
    assert config_json["model_type"] == "phi3small"
    assert config_json["ff_intermediate_size"] == 24
    assert config_json["ff_dim_multiplier"] is None
    assert (canonical / "generation_config.json").is_file()
    canonical_reloaded, canonical_info = MODEL_MAP["phi3small"].loader.load(
        canonical, output_loading_info=True
    )
    assert not canonical_info["missing_keys"]
    assert not canonical_info["unexpected_keys"]
    assert canonical_reloaded.lm_head.weight.data_ptr() == (
        canonical_reloaded.model.token_embedding.weight.data_ptr()
    )
    with torch.no_grad():
        canonical_outputs = canonical_reloaded(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            position_ids=inputs["position_ids"],
        )
    assert torch.equal(original.logits, canonical_outputs.logits)

    original_format = work_dir / "saved-original-format"
    model.save(original_format, save_original_format=True)
    released_keys = set(load_file(original_format / "model.safetensors"))
    assert "model.embed_tokens.weight" in released_keys
    assert "model.layers.0.self_attn.query_key_value.weight" in released_keys
    assert "model.token_embedding.weight" not in released_keys
    assert "lm_head.weight" not in released_keys
    reloaded, info = MODEL_MAP["phi3small"].loader.load(
        original_format, output_loading_info=True
    )
    assert not info["missing_keys"]
    assert not info["unexpected_keys"]
    assert reloaded.lm_head.weight.data_ptr() == reloaded.model.token_embedding.weight.data_ptr()
    with torch.no_grad():
        restored = reloaded(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            position_ids=inputs["position_ids"],
        )
    assert torch.equal(original.logits, restored.logits)


def test_public_compatibility_aliases_and_sdpa(work_dir, cleanroom):
    config = Phi3SmallConfig.from_dict(cleanroom["configs"]["dense"])
    assert config.layer_types == ["full_attention"] * config.layers_hidden
    assert isinstance(config.dummy_token_indices, tuple)
    config._attn_implementation = "eager"
    model = Phi3SmallForCausalLM(config).eval()
    assert model.model.rotary_emb is model.model.rotary_embeddings
    assert torch.equal(
        model.dummy_tokens_mask,
        torch.tensor(
            [index in set(config.dummy_token_indices) for index in range(config.vocab)],
            dtype=torch.bool,
        ),
    )

    inputs = cleanroom["inputs"]
    with torch.no_grad():
        eager = model(
            input_ids=inputs["input_ids"],
            attention_mask=torch.ones_like(inputs["input_ids"]),
            position_ids=inputs["position_ids"],
        ).logits
    model.config._attn_implementation = "sdpa"
    seen_masks = []
    handle = model.model.layers[0].self_attn.register_forward_pre_hook(
        lambda _module, _args, kwargs: seen_masks.append(kwargs.get("attention_mask")),
        with_kwargs=True,
    )
    try:
        with torch.no_grad():
            sdpa = model(
                input_ids=inputs["input_ids"],
                attention_mask=torch.ones_like(inputs["input_ids"]),
                position_ids=inputs["position_ids"],
            ).logits
    finally:
        handle.remove()
    assert seen_masks and all(mask is None for mask in seen_masks)
    torch.testing.assert_close(sdpa, eager, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires an accelerator"
            ),
        ),
    ],
)
def test_sdpa_matches_eager_for_padded_unpadded_and_packed_inputs(
    work_dir, cleanroom, device
):
    directory = _write_released_checkpoint(work_dir, cleanroom, "dense")
    eager, info = MODEL_MAP["phi3small"].loader.load(
        directory, attn_implementation="eager", output_loading_info=True
    )
    assert not info["missing_keys"]
    assert not info["unexpected_keys"]
    sdpa, info = MODEL_MAP["phi3small"].loader.load(
        directory, attn_implementation="sdpa", output_loading_info=True
    )
    assert not info["missing_keys"]
    assert not info["unexpected_keys"]
    eager.eval().to(device)
    sdpa.eval().to(device)

    inputs = cleanroom["inputs"]
    ids = inputs["input_ids"].to(device)
    mask = inputs["attention_mask"].to(device)
    positions = inputs["position_ids"].to(device)
    ones = torch.ones_like(mask)
    packed_positions = torch.tensor(
        [
            [0, 1, 2, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            [0, 1, 2, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        ],
        device=device,
    )

    for label, mask_arg, position_arg in (
        ("padded", mask, positions),
        ("unpadded", ones, positions),
        ("packed", None, packed_positions),
    ):
        with torch.no_grad():
            expected = eager(
                input_ids=ids,
                attention_mask=mask_arg,
                position_ids=position_arg,
                use_cache=False,
                output_hidden_states=True,
            )
            actual = sdpa(
                input_ids=ids,
                attention_mask=mask_arg,
                position_ids=position_arg,
                use_cache=False,
                output_hidden_states=True,
            )
        torch.testing.assert_close(
            actual.logits.cpu(), expected.logits.cpu(), atol=2e-5, rtol=2e-5, msg=label
        )
        torch.testing.assert_close(
            actual.hidden_states[-1].cpu(),
            expected.hidden_states[-1].cpu(),
            atol=2e-5,
            rtol=2e-5,
            msg=label,
        )

    eager_cache = DynamicCache()
    sdpa_cache = DynamicCache()
    with torch.no_grad():
        expected = eager(
            input_ids=ids[:, :10],
            attention_mask=mask[:, :10],
            position_ids=positions[:, :10],
            cache=eager_cache,
            use_cache=True,
            output_hidden_states=True,
        )
        actual = sdpa(
            input_ids=ids[:, :10],
            attention_mask=mask[:, :10],
            position_ids=positions[:, :10],
            cache=sdpa_cache,
            use_cache=True,
            output_hidden_states=True,
        )
    torch.testing.assert_close(
        actual.logits.cpu(), expected.logits.cpu(), atol=2e-5, rtol=2e-5
    )
    torch.testing.assert_close(
        actual.hidden_states[-1].cpu(),
        expected.hidden_states[-1].cpu(),
        atol=2e-5,
        rtol=2e-5,
    )
    for eager_layer, sdpa_layer in zip(eager_cache.layers, sdpa_cache.layers):
        torch.testing.assert_close(
            sdpa_layer.keys.cpu(), eager_layer.keys.cpu(), atol=1e-5, rtol=1e-5
        )
        torch.testing.assert_close(
            sdpa_layer.values.cpu(), eager_layer.values.cpu(), atol=1e-5, rtol=1e-5
        )


@pytest.mark.parametrize("tag", TAGS)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
def test_accelerator_frozen_fixture_replay(work_dir, cleanroom, tag):
    model, info = _load_released(work_dir, cleanroom, tag)
    assert not info["missing_keys"]
    assert not info["unexpected_keys"]
    model.eval().to("cuda")
    inputs = {
        name: value.to("cuda") for name, value in cleanroom["inputs"].items()
    }
    expected = cleanroom["expected"][tag]
    with torch.no_grad():
        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            position_ids=inputs["position_ids"],
            use_cache=False,
            output_hidden_states=True,
        )
    _assert_logits(
        outputs.logits.cpu(),
        expected["full.logits"],
        cleanroom["configs"][tag]["dummy_token_indices"],
    )
    _assert_tensor(
        outputs.hidden_states[-1].detach().cpu(),
        expected["full.hidden"],
        TOLERANCE_LOGITS_HIDDEN,
    )


def test_out_of_range_pad_token_id_is_ignored_for_tiny_vocab():
    config = Phi3SmallConfig(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        ff_intermediate_size=12,
        gegelu_pad_to_256=False,
        max_position_embeddings=64,
        pad_token_id=100257,
        dummy_token_indices=[31],
    )
    model = Phi3SmallForCausalLM(config)
    assert model.model.token_embedding.padding_idx is None
    assert model.dummy_tokens_mask[31].item()


def test_initialization_contract(work_dir, cleanroom):
    torch.manual_seed(1234)
    config = Phi3SmallConfig.from_dict(cleanroom["configs"]["dense"])
    model = Phi3SmallForCausalLM(config)
    assert torch.all(model.model.token_embedding.weight[config.pad_token_id] == 0)
    for layer in model.model.layers:
        assert torch.all(layer.input_layernorm.weight == 1)
        assert torch.all(layer.input_layernorm.bias == 0)
        assert torch.all(layer.post_attn_layernorm.weight == 1)
        assert torch.all(layer.post_attn_layernorm.bias == 0)
        assert torch.all(layer.self_attn.fused_qkv.bias == 0)
        assert torch.all(layer.self_attn.out.bias == 0)
        assert torch.all(layer.mlp.fused_gate_up.bias == 0)
        assert torch.all(layer.mlp.down.bias == 0)
        expected_down_std = config.initializer_range / math.sqrt(2 * config.layers_hidden)
        actual_down_std = layer.mlp.down.weight.float().std().item()
        assert 0.6 * expected_down_std < actual_down_std < 1.5 * expected_down_std
        actual_qkv_std = layer.self_attn.fused_qkv.weight.float().std().item()
        assert 0.6 * config.initializer_range < actual_qkv_std < 1.5 * config.initializer_range
    assert torch.all(model.model.final_layernorm.weight == 1)
    assert torch.all(model.model.final_layernorm.bias == 0)
    assert torch.all(model.lm_head.weight == model.model.token_embedding.weight)


def test_standalone_import_without_transformers(work_dir, cleanroom):
    repo_root = Path(__file__).resolve().parents[1]
    directory = _write_released_checkpoint(work_dir, cleanroom, "mixed")
    script = f"""
import importlib.abc
import sys

class BlockTransformers(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == 'transformers' or fullname.startswith('transformers.'):
            raise ImportError('blocked ' + fullname)

sys.meta_path.insert(0, BlockTransformers())
import torch
import base64
from pathlib import Path

from gptqmodel.models.ports.phi3small import (
    Phi3SmallConfig,
    Phi3SmallForCausalLM,
    Phi3SmallTokenizer,
    phi3small_key_for_load,
)
from safetensors.torch import load_file
config = Phi3SmallConfig.from_pretrained({str(directory)!r})
model = Phi3SmallForCausalLM(config).eval()
weights = {{phi3small_key_for_load(k): v for k, v in load_file({str(directory / 'model.safetensors')!r}).items()}}
model.load_state_dict(weights, strict=False)
with torch.no_grad():
    output = model(input_ids=torch.tensor([[1, 2, 3]]))
assert output.logits.shape == (1, 3, 40)
vocab_path = Path({str(work_dir / 'standalone-cl100k.tiktoken')!r})
vocab_path.write_bytes(b''.join(
    base64.b64encode(bytes([value])) + b' ' + str(value).encode() + b'\\n'
    for value in range(256)
))
tokenizer = Phi3SmallTokenizer(vocab_file=str(vocab_path))
encoded = tokenizer.encode('<|user|>hi', allowed_special='all')
assert tokenizer.decode(encoded) == '<|user|>hi'
assert not any(name == 'transformers' or name.startswith('transformers.') for name in sys.modules)
print('standalone-ok')
"""
    environment = dict(**__import__("os").environ)
    environment["PYTHONPATH"] = str(repo_root)
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repo_root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    assert "standalone-ok" in completed.stdout


@pytest.mark.parametrize("heads, rows", [(3, 4), (1, 2)])
@torch.no_grad()
def test_dense_invalid_grid_preserves_cache(work_dir, cleanroom, heads, rows):
    model, _ = _load_released(work_dir, cleanroom, "dense")
    model.eval()
    ids = cleanroom["inputs"]["input_ids"][:, 3:9]
    cache = DynamicCache()
    model(input_ids=ids[:, :2], cache=cache, use_cache=True)
    grid = torch.ones(1, heads, rows, 6, dtype=torch.bool)
    with pytest.raises(ValueError, match="attention grid"):
        model(input_ids=ids[:, 2:], attention_mask=grid, cache=cache, use_cache=True)
    assert all(layer.keys.shape[-2] == layer.values.shape[-2] == 2 for layer in cache.layers)
    retry = model(input_ids=ids[:, 2:], cache=cache, use_cache=True)
    torch.testing.assert_close(retry.logits, model(input_ids=ids).logits[:, 2:])


@pytest.mark.parametrize("implementation", ["eager", "sdpa"])
@torch.no_grad()
def test_dense_fully_masked_additive_row(work_dir, cleanroom, implementation):
    model, _ = _load_released(work_dir, cleanroom, "dense")
    model.eval()
    model.config._attn_implementation = implementation
    ids = cleanroom["inputs"]["input_ids"][:, 3:9]
    keep = torch.ones(1, 1, 6, 6, dtype=torch.bool).tril()
    keep[..., 0] = False
    additive = torch.zeros_like(keep, dtype=torch.float32).masked_fill(~keep, -torch.inf)
    expected = model(input_ids=ids, attention_mask=keep).logits
    actual = model(input_ids=ids, attention_mask=additive).logits
    torch.testing.assert_close(actual, expected)


def test_standalone_released_layer_norms(cleanroom):
    config = Phi3SmallConfig.from_dict(cleanroom["configs"]["mixed"])
    model = Phi3SmallForCausalLM(config)
    state = {phi3small_key_for_load(k): v for k, v in cleanroom["weights"].items()}
    info = model.load_state_dict(state, strict=False)
    assert not info.unexpected_keys
    assert set(info.missing_keys) <= {"lm_head.weight"}
