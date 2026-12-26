# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MiniCPM-SALA frozen replay, cache transitions, and public model behavior."""

import json
import math
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from gptqmodel.models.ports.minicpm_sala import (
    MiniCPMSALACache,
    MiniCPMSALAConfig,
    MiniCPMSALAForCausalLM,
)
from gptqmodel.models.ports.minicpm_sala.modeling_minicpm_sala import (
    _sparse_block_output,
)


FIXTURES = Path(__file__).resolve().parent / "fixtures" / "cleanroom" / "minicpm_sala"
CASES = ("hybrid", "sparse", "grouped")


def _config(case):
    return MiniCPMSALAConfig(**json.loads((FIXTURES / case / "config.json").read_text()))


def _model(case):
    torch.manual_seed(144)
    return MiniCPMSALAForCausalLM(_config(case)).eval()


def _assert_close(actual, expected, atol, rtol, name):
    try:
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    except AssertionError as exc:
        diff = (actual.float() - expected.float()).abs()
        index = torch.nonzero(diff > atol + rtol * expected.float().abs())
        first = tuple(index[0].tolist()) if index.numel() else ()
        actual_value = actual[first].item() if first else actual.item()
        expected_value = expected[first].item() if first else expected.item()
        raise AssertionError(
            f"{name}: first mismatch {first}, actual={actual_value}, expected={expected_value}, "
            f"max_abs={diff.max().item():.3g}"
        ) from exc


@pytest.fixture(scope="module", autouse=True)
def _deterministic_cpu():
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    yield
    torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
    torch.set_num_threads(threads)


@pytest.mark.parametrize("case", CASES)
def test_frozen_fixture_replay(case):
    torch.manual_seed(144)
    config = _config(case)
    model = MiniCPMSALAForCausalLM(config).eval()
    weights = load_file(FIXTURES / case / "weights.safetensors")
    translated = {
        "model.token_embedding.weight": weights["model.embed_tokens.weight"],
        "model.final_layernorm.weight": weights["model.norm.weight"],
        "lm_head.weight": weights["lm_head.weight"],
    }
    for key, value in weights.items():
        if key.startswith("model.layers."):
            parts = key.split(".")
            layer = parts[2]
            tail = ".".join(parts[3:])
            for old, new in (
                ("self_attn.q_proj", "self_attn.q"),
                ("self_attn.k_proj", "self_attn.k"),
                ("self_attn.v_proj", "self_attn.v"),
                ("self_attn.o_proj", "self_attn.out"),
                ("self_attn.o_gate", "self_attn.gate"),
                ("self_attn.z_proj", "self_attn.gate"),
                ("mlp.gate_proj", "mlp.gate"),
                ("mlp.up_proj", "mlp.up"),
                ("mlp.down_proj", "mlp.down"),
            ):
                if tail == old or tail.startswith(old + "."):
                    tail = new + tail[len(old):]
                    break
            translated[f"model.layers.{layer}.{tail}"] = value
    missing, unexpected = model.load_state_dict(translated, strict=False)
    assert not missing and not unexpected
    model.eval()

    inputs = load_file(FIXTURES / case / "inputs.safetensors")
    expected = load_file(FIXTURES / case / "expected.safetensors")
    ids = inputs["ids"]
    mask = inputs["mask"]
    positions = inputs["positions"]
    prompt = inputs["prompt"]

    with torch.inference_mode():
        outputs = model(
            input_ids=ids,
            attention_mask=mask,
            position_ids=positions,
            labels=ids,
            use_cache=False,
            output_hidden_states=True,
        )
        _assert_close(outputs.logits, expected["logits"], 1e-5, 2e-5, f"{case}.logits")
        _assert_close(outputs.loss, expected["loss"], 3e-6, 3e-6, f"{case}.loss")
        _assert_close(outputs.hidden_states[-1], expected["hidden"], 3e-5, 2e-5, f"{case}.hidden")

        base = model.model(
            input_ids=ids,
            attention_mask=mask,
            position_ids=positions,
            use_cache=False,
        )
        _assert_close(base.last_hidden_state, expected["hidden"], 3e-5, 2e-5, f"{case}.base.hidden")

        suffix = model(
            input_ids=ids,
            attention_mask=mask,
            position_ids=positions,
            use_cache=False,
            logits_to_keep=2,
        )
        _assert_close(suffix.logits, expected["last2"], 1e-5, 2e-5, f"{case}.last2")

        cache = None
        previous = 0
        for step in (7, 8, 66, 67):
            step_outputs = model(
                input_ids=ids[:, previous:step],
                attention_mask=mask[:, :step],
                position_ids=positions[:, previous:step],
                cache=cache,
                use_cache=True,
            )
            cache = step_outputs.cache
            previous = step
            _assert_close(
                step_outputs.logits,
                expected[f"step{step}.logits"],
                1e-5,
                2e-5,
                f"{case}.step{step}.logits",
            )
            assert cache.get_seq_length() == expected[f"step{step}.length"].item()
            full = cache.layers[0]
            lightning = cache.layers[1]
            _assert_close(
                full.keys, expected[f"step{step}.keys"], 3e-6, 3e-6, f"{case}.step{step}.keys"
            )
            _assert_close(
                full.values,
                expected[f"step{step}.values"],
                3e-6,
                3e-6,
                f"{case}.step{step}.values",
            )
            _assert_close(
                lightning.state,
                expected[f"step{step}.state"],
                5e-5,
                2e-5,
                f"{case}.step{step}.state",
            )
            for row in range(ids.shape[0]):
                for name in ("k1", "k2"):
                    key = f"step{step}.{name}.{row}"
                    actual = getattr(full, f"compressed_{name}")[row]
                    if key in expected:
                        _assert_close(
                            actual, expected[key], 3e-6, 3e-6, f"{case}.{key}"
                        )
                    else:
                        assert actual is None, (case, key)

        original_keys = cache.layers[0].keys.clone()
        original_values = cache.layers[0].values.clone()
        original_k1 = [
            None if value is None else value.clone() for value in cache.layers[0].compressed_k1
        ]
        cache.reorder_cache(torch.tensor([1, 0, 1]))
        assert torch.equal(cache.layers[0].keys, original_keys[[1, 0, 1]])
        assert torch.equal(cache.layers[0].values, original_values[[1, 0, 1]])
        for index, source in enumerate((1, 0, 1)):
            if original_k1[source] is None:
                assert cache.layers[0].compressed_k1[index] is None
            else:
                assert torch.equal(cache.layers[0].compressed_k1[index], original_k1[source])
        _assert_close(
            cache.layers[1].state,
            expected["reordered"],
            5e-5,
            2e-5,
            f"{case}.reordered",
        )
        cache.reset()
        assert cache.get_seq_length() == expected["reset"].item() == 0

        for use_cache in (True, False):
            for sample in (False, True):
                torch.manual_seed(267)
                kwargs = {
                    "max_new_tokens": 5,
                    "pad_token_id": 0,
                    "eos_token_id": None,
                    "use_cache": use_cache,
                    "do_sample": sample,
                }
                if sample:
                    kwargs.update(temperature=0.85, top_k=0)
                generated = model.generate(prompt, **kwargs)
                assert torch.equal(
                    generated, expected[f"generate.{use_cache}.{sample}"]
                ), (case, use_cache, sample)


def test_sparse_block_selection_breaks_ties_by_lower_index():
    config = MiniCPMSALAConfig(
        vocab_size=16,
        hidden_size=4,
        intermediate_size=4,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=4,
        lightning_nh=1,
        lightning_nkv=1,
        lightning_head_dim=4,
        sparse_config={
            "kernel_size": 2,
            "kernel_stride": 1,
            "init_blocks": 0,
            "block_size": 2,
            "window_size": 2,
            "topk": 2,
            "dense_len": 4,
        },
    )
    keys = torch.ones(1, 12, 4)
    values = torch.zeros(1, 12, 4)
    values[0, :, 0] = torch.arange(12, dtype=torch.float32)
    query = torch.ones(1, 1, 4)
    output = _sparse_block_output(
        query, keys, values, torch.ones(1, 11, 4), torch.ones(1, 2, 4),
        torch.tensor([12]), config.sparse_config, scale=0.5,
    )
    # The local window forces blocks 4 and 5; equal scores for the remaining
    # blocks select the lowest index, block 0.
    assert output[0, 0, 0].item() == pytest.approx(6.5)
    assert torch.equal(output[0, 0, 1:], torch.zeros(3))


def test_sparse_block_selection_rounds_the_fp32_ratio():
    sparse = {"kernel_size": 1, "kernel_stride": 1, "init_blocks": 0,
              "block_size": 1, "window_size": 1, "topk": 2}
    # The first two candidate scores straddle a BF16 midpoint after division.
    fine = torch.tensor([[[-4.853099823], [-4.849201202], [-4.853099823], [-4.853099823]]])
    coarse = torch.tensor([[[-4.853099823]]])
    output = _sparse_block_output(
        torch.ones(1, 1, 1), torch.zeros(1, 4, 1), torch.tensor([0.0, 3.0, 6.0, 9.0]).view(1, 4, 1),
        fine, coarse, torch.tensor([4]), sparse, scale=1.0,
    )
    # The higher score selects block 1 alongside the two pinned blocks.
    assert output.item() == pytest.approx(6.0)


def test_embedding_scale_direct_embeds_and_replacement():
    config = _config("hybrid")
    model = MiniCPMSALAForCausalLM(config).eval()
    tokens = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    with torch.inference_mode():
        from_ids = model(input_ids=tokens, use_cache=False).logits
        embeds = model.get_input_embeddings()(tokens) * config.scale_emb
        from_embeds = model(inputs_embeds=embeds, use_cache=False).logits
    torch.testing.assert_close(from_ids, from_embeds, atol=0, rtol=0)

    replacement = torch.nn.Embedding(config.vocab_size, config.hidden_size)
    torch.manual_seed(41)
    with torch.no_grad():
        replacement.weight.normal_()
    model.set_input_embeddings(replacement)
    assert model.get_input_embeddings() is replacement
    with torch.inference_mode():
        replaced = model(input_ids=tokens, use_cache=False).logits
        manual = model(
            inputs_embeds=replacement(tokens) * config.scale_emb,
            use_cache=False,
        ).logits
    torch.testing.assert_close(replaced, manual, atol=0, rtol=0)


def test_tied_and_untied_embeddings():
    tied_config = _tiny_config(tie_word_embeddings=True)
    tied = MiniCPMSALAForCausalLM(tied_config)
    assert tied.lm_head.weight.data_ptr() == tied.model.token_embedding.weight.data_ptr()
    untied_config = _tiny_config(tie_word_embeddings=False)
    untied = MiniCPMSALAForCausalLM(untied_config)
    assert untied.lm_head.weight.data_ptr() != untied.model.token_embedding.weight.data_ptr()


def _tiny_config(**kwargs):
    values = {
        "vocab_size": 32,
        "hidden_size": 16,
        "intermediate_size": 24,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "lightning_nh": 2,
        "lightning_nkv": 2,
        "lightning_head_dim": 8,
        "mixer_types": ["minicpm4", "lightning-attn"],
        "max_position_embeddings": 64,
        "pad_token_id": 0,
    }
    values.update(kwargs)
    return MiniCPMSALAConfig(**values)


def test_logits_to_keep_and_input_validation():
    config = _tiny_config(mixer_types=["minicpm4", "minicpm4"], tie_word_embeddings=False)
    model = MiniCPMSALAForCausalLM(config).eval()
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    with torch.inference_mode():
        full = model(input_ids=ids, use_cache=False).logits
        suffix = model(input_ids=ids, use_cache=False, logits_to_keep=2).logits
        index_1d = model(
            input_ids=ids,
            use_cache=False,
            logits_to_keep=torch.tensor([0, 3]),
        ).logits
        index_2d = model(
            input_ids=ids,
            use_cache=False,
            logits_to_keep=torch.tensor([[0, 3]]),
        ).logits
    torch.testing.assert_close(suffix, full[:, -2:], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(index_1d, full[:, [0, 3]], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(index_2d, full[:, [0, 3]], atol=1e-6, rtol=1e-6)

    with pytest.raises(ValueError):
        model()
    with pytest.raises(ValueError):
        model(
            input_ids=ids,
            inputs_embeds=torch.zeros(1, 5, config.hidden_size),
        )
    with pytest.raises(TypeError):
        model(input_ids=ids, cache=object())


def test_mask_alignment_and_custom_4d_masks():
    config = _tiny_config(mixer_types=["minicpm4", "minicpm4"], tie_word_embeddings=False)
    model = MiniCPMSALAForCausalLM(config).eval()
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    base_mask = torch.tensor([[1, 0, 1, 1, 0]])
    short_mask = base_mask[:, -3:]
    short_expected = torch.cat(
        (torch.ones(1, 2, dtype=base_mask.dtype), short_mask), dim=1
    )
    overlong_mask = torch.cat(
        (torch.zeros(1, 2, dtype=base_mask.dtype), base_mask), dim=1
    )
    with torch.inference_mode():
        direct = model(
            input_ids=ids,
            attention_mask=base_mask,
            use_cache=False,
        ).logits
        short = model(
            input_ids=ids,
            attention_mask=short_mask,
            use_cache=False,
        ).logits
        short_explicit = model(
            input_ids=ids,
            attention_mask=short_expected,
            use_cache=False,
        ).logits
        overlong = model(
            input_ids=ids,
            attention_mask=overlong_mask,
            use_cache=False,
        ).logits
    torch.testing.assert_close(short, short_explicit, atol=0, rtol=0)
    torch.testing.assert_close(overlong, direct, atol=0, rtol=0)

    causal = torch.tril(torch.ones(5, 5, dtype=torch.bool))[None, None]
    additive = torch.zeros(1, 1, 5, 5)
    additive.masked_fill_(~causal, float("-inf"))
    with torch.inference_mode():
        baseline = model(input_ids=ids, use_cache=False).logits
        bool_mask = model(
            input_ids=ids,
            attention_mask=causal,
            use_cache=False,
        ).logits
        additive_mask = model(
            input_ids=ids,
            attention_mask=additive,
            use_cache=False,
        ).logits
    torch.testing.assert_close(bool_mask, baseline, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(additive_mask, baseline, atol=1e-6, rtol=1e-6)

    hybrid = _model("hybrid")
    with pytest.raises(ValueError, match="2D attention mask"):
        hybrid(input_ids=ids, attention_mask=causal, use_cache=False)
    with pytest.raises(ValueError, match="custom 4D"):
        model(input_ids=ids, attention_mask=torch.zeros(1, 1, 4, 4), use_cache=False)


def test_dense_attention_weights_keep_causality_with_sdpa_requested():
    config = _tiny_config(
        mixer_types=["minicpm4", "minicpm4"],
        tie_word_embeddings=False,
    )
    config._attn_implementation = "sdpa"
    model = MiniCPMSALAForCausalLM(config).eval()
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    with torch.inference_mode():
        outputs = model(
            input_ids=ids,
            use_cache=False,
            output_attentions=True,
        )
    assert len(outputs.attentions) == 2
    for weights in outputs.attentions:
        assert weights.shape == (1, 2, 5, 5)
        assert torch.all(weights.triu(diagonal=1) == 0)
        torch.testing.assert_close(
            weights.sum(dim=-1),
            torch.ones(1, 2, 5),
            atol=1e-5,
            rtol=1e-5,
        )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_low_precision_attention_with_fp32_additive_mask(dtype, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA or ROCm is required")
    if device == "cuda" and dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 attention requires a supported accelerator")
    model = MiniCPMSALAForCausalLM(
        _tiny_config(mixer_types=["minicpm4"], attention_bias=True)
    ).to(device=device, dtype=dtype).eval()
    model.config._attn_implementation = "sdpa"
    ids = torch.tensor([[1, 2, 3, 4]], device=device)
    visible = torch.ones(1, 2, 4, 4, device=device, dtype=torch.bool).tril()
    visible[..., 0, :] = False
    visible[:, 1, 3, 1] = False
    additive = torch.zeros_like(visible, dtype=torch.float32).masked_fill(~visible, -torch.inf)
    with torch.inference_mode():
        reference = model(input_ids=ids, attention_mask=visible, use_cache=False)
        masked_sdpa_requested = model(input_ids=ids, attention_mask=additive, use_cache=False)
        masked = model(input_ids=ids, attention_mask=additive, use_cache=False, output_attentions=True)
    torch.testing.assert_close(masked_sdpa_requested.logits, masked.logits, atol=0, rtol=0)
    torch.testing.assert_close(masked.logits, reference.logits, atol=2e-4, rtol=5e-3)
    assert torch.isfinite(masked.logits).all()
    weights = masked.attentions[0]
    assert weights.dtype == dtype
    assert weights.masked_select(~visible).count_nonzero() == 0


def test_invalid_custom_mask_leaves_the_cache_ready_for_retry():
    model = MiniCPMSALAForCausalLM(_tiny_config(mixer_types=["minicpm4"])).eval()
    ids = torch.tensor([[1, 2, 3]])
    with torch.inference_mode():
        cache = model(input_ids=ids[:, :2], use_cache=True).cache
        with pytest.raises(ValueError, match="head dimension"):
            model(input_ids=ids[:, 2:], cache=cache, attention_mask=torch.ones(1, 3, 1, 3))
        assert cache.get_seq_length() == 2
        continued = model(input_ids=ids[:, 2:], cache=cache)
        reference = model(input_ids=ids, use_cache=False).logits[:, -1:]
    torch.testing.assert_close(continued.logits, reference, atol=1e-6, rtol=1e-6)


def test_lightning_retains_fp32_decay_in_bfloat16_model():
    model = MiniCPMSALAForCausalLM(
        _tiny_config(num_hidden_layers=1, mixer_types=["lightning"], lightning_use_rope=False)
    ).to(dtype=torch.bfloat16).eval()
    with torch.inference_mode():
        first = model(input_ids=torch.tensor([[1]]), use_cache=True)
        state = first.cache.layers[0].state.clone()
        assert state.count_nonzero() > 0
        second = model(
            inputs_embeds=torch.zeros(1, 1, 16, dtype=torch.bfloat16),
            cache=first.cache,
            use_cache=True,
        )
    decay = torch.tensor([math.exp(-2.0**-4), math.exp(-2.0**-8)]).view(1, 2, 1, 1)
    actual = second.cache.layers[0].state
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, state * decay, atol=0, rtol=1e-6)


def test_sparse_cache_owns_only_its_unfinished_tail():
    model = MiniCPMSALAForCausalLM(
        _tiny_config(num_key_value_heads=1, mixer_types=["minicpm4"], sparse_config={
            "kernel_size": 4, "kernel_stride": 2, "block_size": 4,
            "window_size": 4, "topk": 3, "dense_len": 8,
        })
    ).eval()
    ids = torch.arange(1, 20).view(1, -1)
    with torch.inference_mode():
        cache = model(input_ids=ids[:, :-1], use_cache=True).cache
        layer = cache.layers[0]
        windows = (layer.compressed_k1[0], layer.compressed_k2[0])
        model(input_ids=ids[:, -1:], cache=cache, use_cache=True)
    assert layer.compressed_k1[0] is windows[0]
    assert layer.compressed_k2[0] is windows[1]
    for tail, start in ((layer.tail1[0], 16), (layer.tail2[0], 8)):
        torch.testing.assert_close(tail, layer.keys[0, :, start:])
        assert tail.untyped_storage().nbytes() == tail.numel() * tail.element_size()


def test_sparse_cache_rebuilds_when_past_visibility_changes():
    model = _model("sparse")
    ids = torch.arange(1, 31).view(1, -1)
    mask = torch.ones_like(ids)
    mask[:, 0] = 0
    with torch.inference_mode():
        cache = model(input_ids=ids[:, :-1], use_cache=True).cache
        layer = cache.layers[0]
        old_windows = layer.compressed_k1[0].clone()
        model(input_ids=ids[:, -1:], attention_mask=mask, cache=cache, use_cache=True)

    visible_k = layer.keys[0, :, 1:]
    expected = torch.stack([visible_k[:, start:start + 4].mean(1) for start in range(0, 26, 2)], dim=1)
    assert not torch.equal(old_windows, expected)
    torch.testing.assert_close(layer.compressed_k1[0], expected, atol=0, rtol=0)


def test_cache_batch_transforms_reset_and_crop():
    lightning_config = _tiny_config(
        mixer_types=["lightning-attn", "lightning-attn"],
        tie_word_embeddings=False,
    )
    lightning_model = MiniCPMSALAForCausalLM(lightning_config).eval()
    with torch.inference_mode():
        first = lightning_model(
            input_ids=torch.tensor([[1, 2, 3]]),
            use_cache=True,
        )
        assert first.cache.get_seq_length() == 3
        second = lightning_model(
            input_ids=torch.tensor([[4, 5]]),
            cache=first.cache,
            use_cache=True,
        )
    assert second.cache.get_seq_length() == 5
    assert second.cache.batch_size == 1
    assert second.cache.layers[0].state.dtype == torch.float32
    assert second.cache.layers[0].state.shape == (1, 2, 8, 8)

    sparse_model = MiniCPMSALAForCausalLM(_config("sparse")).eval()
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [2, 3, 4, 5, 6, 7, 8, 9, 10, 11]])
    with torch.inference_mode():
        output = sparse_model(input_ids=ids, use_cache=True)
    cache = output.cache
    full = cache.layers[0]
    assert cache.get_seq_length() == 10
    assert full.compressed_k1[0] is not None and full.compressed_k1[1] is not None
    keys = full.keys.clone()
    values = full.values.clone()
    k1 = [value.clone() for value in full.compressed_k1]

    cache.batch_repeat_interleave(2)
    assert cache.batch_size == 4
    assert torch.equal(full.keys, keys.repeat_interleave(2, dim=0))
    assert torch.equal(full.values, values.repeat_interleave(2, dim=0))
    assert len(full.compressed_k1) == 4
    assert torch.equal(full.compressed_k1[0], k1[0])
    assert torch.equal(full.compressed_k1[1], k1[0])
    assert torch.equal(full.compressed_k1[2], k1[1])
    assert torch.equal(full.compressed_k1[3], k1[1])

    cache.batch_select_indices(torch.tensor([3, 0]))
    assert cache.batch_size == 2
    assert torch.equal(full.keys, keys[[1, 0]])
    assert torch.equal(full.values, values[[1, 0]])
    assert torch.equal(full.compressed_k1[0], k1[1])
    assert torch.equal(full.compressed_k1[1], k1[0])

    cache.reset()
    assert cache.get_seq_length() == 0
    assert cache.batch_size == -1
    assert full.compressed_k1 == []
    with torch.inference_mode():
        different_batch = sparse_model(
            input_ids=torch.tensor([[1, 2, 3]]),
            cache=cache,
            use_cache=True,
        )
    assert different_batch.cache.get_seq_length() == 3
    different_batch.cache.crop(0)
    with pytest.raises(NotImplementedError):
        different_batch.cache.crop(-1)
    with pytest.raises(NotImplementedError):
        different_batch.cache.crop(1)


def test_cached_chunks_match_dense_prefix():
    model = _model("hybrid")
    ids = torch.tensor(
        [[1, 2, 3, 4, 5, 6, 7, 8], [8, 7, 6, 5, 4, 3, 2, 1]]
    )
    with torch.inference_mode():
        expected = model(input_ids=ids, use_cache=False).logits
        cache = None
        previous = 0
        for end in (3, 5, 8):
            output = model(
                input_ids=ids[:, previous:end],
                attention_mask=torch.ones(2, end, dtype=torch.long),
                cache=cache,
                use_cache=True,
            )
            cache = output.cache
            torch.testing.assert_close(
                output.logits,
                expected[:, previous:end],
                atol=2e-5,
                rtol=2e-5,
            )
            previous = end
    assert cache.get_seq_length() == 8
    assert isinstance(cache, MiniCPMSALACache)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("offset", [0.0, 100.0, -120.0])
def test_sparse_block_selection_preserves_local_blocks_under_logit_shifts(device, offset):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("Requires an accelerator")
    sparse = {"kernel_size": 1, "kernel_stride": 1, "init_blocks": 0,
              "block_size": 1, "window_size": 1, "topk": 2}
    keys = torch.tensor([0., 1., 0., 0.], device=device).view(1, 4, 1) + offset
    values = torch.tensor([0., 1., 2., 3.], device=device).view(1, 4, 1)
    output = _sparse_block_output(
        torch.ones(1, 1, 1, device=device), keys, values, keys, keys.mean(dim=1, keepdim=True),
        torch.tensor([4], device=device), sparse, scale=1.0,
    )
    # Block 1 wins the free slot. Local blocks 2 and 3 must always survive.
    assert output.item() == pytest.approx((math.e + 5) / (math.e + 2))


def test_saturated_sparse_scores_cannot_displace_pinned_blocks():
    sparse = {"kernel_size": 1, "kernel_stride": 1, "init_blocks": 0,
              "block_size": 1, "window_size": 1, "topk": 2}
    keys = torch.tensor([100., 100., 100., -300.]).view(1, 4, 1)
    values = torch.tensor([0., 9., 2., 3.]).view(1, 4, 1)
    output = _sparse_block_output(
        torch.ones(1, 1, 1), keys, values, keys, keys.mean(dim=1, keepdim=True),
        torch.tensor([4]), sparse, scale=1.0,
    )
    # Blocks 0 and 1 tie for the free slot. Block 3 has negligible attention.
    assert output.item() == pytest.approx(1.0)
