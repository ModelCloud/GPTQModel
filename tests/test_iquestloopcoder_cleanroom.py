# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Independent clean-room replay of the IQuest looped Coder fixtures."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from gptqmodel import DtypeConfig, GPTQModel, OffloadConfig, PlacementConfig, RemoteCodeConfig
from gptqmodel.models.definitions.iquestloopcoder import IQuestLoopCoderQModel
from gptqmodel.models.local import LocalModelLoader
from gptqmodel.models.ports.iquestloopcoder import (
    IQuestLoopCoderCache,
    IQuestLoopCoderConfig,
    IQuestLoopCoderForCausalLM,
    IQuestLoopCoderModel,
    IQuestLoopForCausalLM,
)
from gptqmodel_torch.checkpoint_keys import iquestloopcoder_checkpoint_key_for_load
from gptqmodel_torch.iquestloopcoder import StandaloneIQuestLoopCoder
from gptqmodel_torch.iquestloopcoder_calibration import IQUEST_LOOP_CALIBRATION


FIXTURES = Path(__file__).parent / "fixtures" / "cleanroom" / "iquestloopcoder"
CASES = ("single", "dual", "triple")
BACKENDS = ("eager", "sdpa")
TEST_DEVICES = (
    "cpu",
    pytest.param("cuda:0", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="requires a CUDA or ROCm accelerator"
    )),
)


def _write_tokenizer(path: Path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(
        WordLevel(
            {"[PAD]": 0, "[UNK]": 1, "[EOS]": 2, **{str(i): i for i in range(3, 32)}},
            unk_token="[UNK]",
        )
    )
    PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]", eos_token="[EOS]"
    ).save_pretrained(path)


@pytest.fixture(autouse=True)
def _deterministic_cpu():
    previous_threads = torch.get_num_threads()
    previous_deterministic = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.set_num_threads(previous_threads)
        torch.use_deterministic_algorithms(previous_deterministic)


def _fixture(case: str):
    raw = json.loads((FIXTURES / f"{case}.json").read_text())
    released = load_file(FIXTURES / f"{case}-released.safetensors")
    canonical = load_file(FIXTURES / f"{case}-weights.safetensors")
    canonical = {iquestloopcoder_checkpoint_key_for_load(k): v for k, v in canonical.items()}
    inputs = load_file(FIXTURES / "inputs.safetensors")
    return raw, released, canonical, inputs


def _config(case: str, backend: str = "eager") -> IQuestLoopCoderConfig:
    raw, _, _, _ = _fixture(case)
    config = IQuestLoopCoderConfig(**raw)
    config._attn_implementation = backend
    return config


def _integrated(case: str, backend: str = "eager"):
    raw, released, canonical, inputs = _fixture(case)
    config = _config(case, backend)
    model = IQuestLoopCoderForCausalLM(config).eval()
    translated = {
        iquestloopcoder_checkpoint_key_for_load(key): value
        for key, value in released.items()
    }
    assert set(translated) == set(canonical)
    for key in canonical:
        torch.testing.assert_close(translated[key], canonical[key], atol=0, rtol=0)
    model.load_state_dict(translated, strict=True)
    for key, value in canonical.items():
        torch.testing.assert_close(model.state_dict()[key], value, atol=0, rtol=0)
    return model, config, inputs, released, canonical


def _standalone(case: str):
    raw, _, canonical, inputs = _fixture(case)
    model = StandaloneIQuestLoopCoder(raw).eval()
    model.load_state_dict(canonical, strict=True)
    return model, inputs


def _assert_tensor(actual, expected, *, atol: float, rtol: float, label: str):
    assert actual.shape == expected.shape, f"{label}: shape {actual.shape} != {expected.shape}"
    assert actual.dtype == expected.dtype, f"{label}: dtype {actual.dtype} != {expected.dtype}"
    assert torch.isfinite(actual).all(), f"{label}: non-finite values"
    difference = (actual.float() - expected.float()).abs()
    limit = atol + rtol * expected.float().abs()
    assert (difference <= limit).all(), f"{label}: max difference {difference.max().item()}"


def _assert_outputs(actual, expected, *, logits_atol=5e-6, hidden_atol=1e-5, attention_atol=2e-6):
    assert actual.keys() == expected.keys()
    for key, reference in expected.items():
        value = actual[key]
        if key.startswith(("prefix.", "chunk.", "step.", "retry.")) and key.endswith((".k", ".v")):
            _assert_tensor(value, reference, atol=2e-6, rtol=2e-6, label=key)
        elif key in ("hidden",):
            _assert_tensor(value, reference, atol=hidden_atol, rtol=hidden_atol, label=key)
        elif key in ("attention",):
            _assert_tensor(value, reference, atol=attention_atol, rtol=attention_atol, label=key)
        elif key in ("loss", "length"):
            _assert_tensor(value, reference, atol=5e-6, rtol=5e-6, label=key)
        elif key in ("greedy0", "greedy1", "beam0", "beam1", "sample0", "sample1"):
            assert torch.equal(value, reference), key
        else:
            _assert_tensor(value, reference, atol=logits_atol, rtol=logits_atol, label=key)


def _forward(model, inputs, **kwargs):
    with torch.inference_mode():
        return model(**kwargs)


def _check_cached(cache, expected, tag):
    assert cache.get_seq_length() == int(expected[f"{tag}.length"].item())
    for key, reference in expected.items():
        if not key.startswith(f"{tag}.") or key in (f"{tag}.logits", f"{tag}.length"):
            continue
        stem, field = key.rsplit(".", 1)
        _, layer, pass_index = stem.split(".")
        if int(pass_index) == 0:
            actual = cache.global_key_value(int(layer))
        else:
            actual = cache.local_key_value(int(layer), int(pass_index))
        if actual is None:
            assert reference.numel() == 0, key
            continue
        _assert_tensor(actual[0 if field == "k" else 1], reference, atol=2e-6, rtol=2e-6, label=key)


def _run_cached(cache, expected, tag, model, input_ids):
    with torch.inference_mode():
        output = model(input_ids=input_ids, cache=cache, use_cache=True)
    _assert_tensor(output.logits, expected[f"{tag}.logits"], atol=5e-6, rtol=5e-6, label=f"{tag}.logits")
    _check_cached(cache, expected, tag)
    return output


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("backend", BACKENDS)
def test_integrated_replays_frozen_case(case, backend):
    model, config, inputs, _, _ = _integrated(case, backend)
    expected = load_file(FIXTURES / f"{case}-{backend}.safetensors")
    ids = inputs["ids"]

    with torch.inference_mode():
        _assert_tensor(model(input_ids=ids).logits, expected["full"], atol=5e-6, rtol=5e-6, label="full")
        _assert_tensor(
            model(input_ids=ids, position_ids=inputs["packed"]).logits,
            expected["packed"], atol=5e-6, rtol=5e-6, label="packed",
        )
        _assert_tensor(
            model(input_ids=ids, attention_mask=inputs["bias"]).logits,
            expected["biased"], atol=5e-6, rtol=5e-6, label="biased",
        )
        _assert_tensor(
            model(
                input_ids=inputs["padded"],
                attention_mask=inputs["mask"],
                position_ids=inputs["positions"],
            ).logits,
            expected["padded"], atol=5e-6, rtol=5e-6, label="padded",
        )
        if backend == "eager":
            hidden = model.model(input_ids=ids).last_hidden_state
            _assert_tensor(hidden, expected["hidden"], atol=1e-5, rtol=1e-5, label="hidden")
            loss = model(input_ids=ids, labels=ids).loss
            _assert_tensor(loss, expected["loss"], atol=5e-6, rtol=5e-6, label="loss")
            attn = torch.stack(
                list(model(input_ids=ids, output_attentions=True).attentions)
            )
            _assert_tensor(attn, expected["attention"], atol=2e-6, rtol=2e-6, label="attention")

        cache = IQuestLoopCoderCache(config)
        _run_cached(cache, expected, "prefix", model, ids[:, :5])
        _run_cached(cache, expected, "chunk", model, ids[:, 5:7])
        _run_cached(cache, expected, "step", model, ids[:, 7:8])


@pytest.mark.parametrize("case", CASES)
def test_integrated_generation_fixtures(case):
    model, _, inputs, _, _ = _integrated(case, "eager")
    expected = load_file(FIXTURES / f"{case}-eager.safetensors")
    prompt = inputs["ids"][0:1, :5]
    common = {
        "input_ids": prompt,
        "max_new_tokens": 4,
        "eos_token_id": -1,
        "pad_token_id": 0,
    }
    for suffix, use_cache in (("0", False), ("1", True)):
        torch.manual_seed(311)
        greedy = model.generate(**common, use_cache=use_cache, do_sample=False)
        assert torch.equal(greedy, expected[f"greedy{suffix}"])
        torch.manual_seed(311)
        beam = model.generate(**common, use_cache=use_cache, num_beams=2)
        assert torch.equal(beam, expected[f"beam{suffix}"])
        torch.manual_seed(311)
        sample = model.generate(
            **common, use_cache=use_cache, do_sample=True, temperature=0.8, top_k=5
        )
        assert torch.equal(sample, expected[f"sample{suffix}"])


def test_dual_retry_recording_and_crop():
    model, config, inputs, _, _ = _integrated("dual", "eager")
    expected = load_file(FIXTURES / "dual-eager.safetensors")
    ids = inputs["ids"]
    cache = IQuestLoopCoderCache(config)
    with torch.inference_mode():
        model(input_ids=ids[:, :5], cache=cache, use_cache=True)
        cache.activate_past_recording(recurrent_states_to_keep=2)
        assert cache.is_recording_past()
        model(input_ids=ids[:, 5:7], cache=cache, use_cache=True)
        cache.crop(-2)
        output = model(input_ids=ids[:, 7:8], cache=cache, use_cache=True)
    _assert_tensor(output.logits, expected["retry.logits"], atol=5e-6, rtol=5e-6, label="retry.logits")
    assert cache.get_seq_length() == int(expected["retry.length"].item())
    for key, reference in expected.items():
        if not key.startswith("retry.") or key in ("retry.logits", "retry.length"):
            continue
        stem, field = key.rsplit(".", 1)
        _, layer, pass_index = stem.split(".")
        pair = (
            cache.global_key_value(int(layer))
            if int(pass_index) == 0
            else cache.local_key_value(int(layer), int(pass_index))
        )
        _assert_tensor(pair[0 if field == "k" else 1], reference, atol=2e-6, rtol=2e-6, label=key)
    cache.stop_recording()
    assert not cache.is_recording_past()


@pytest.mark.parametrize("standalone", [False, True])
def test_local_history_owns_only_the_retained_window(standalone):
    if standalone:
        model, inputs = _standalone("dual")
    else:
        model, _, inputs, _, _ = _integrated("dual")
    ids = inputs["ids"][:1]

    def assert_retained_storage(cache):
        for layer_idx in range(2):
            for tensor in cache.local_key_value(layer_idx, 1):
                assert tensor.shape[-2] == 3
                assert tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size()

    with torch.inference_mode():
        cache = model(ids[:, :5], use_cache=True).cache
        assert_retained_storage(cache)
        cache.activate_past_recording()
        model(ids[:, 5:7], cache=cache, use_cache=True)
        cache.crop(-2)
        assert_retained_storage(cache)
        model(ids[:, 5:7], cache=cache, use_cache=True)
        cache.stop_recording()
        assert_retained_storage(cache)
        actual = model(ids[:, 7:8], cache=cache, use_cache=True).logits
        expected = model(ids, use_cache=False).logits[:, -1:]
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("case", CASES)
def test_standalone_replays_frozen_case(case):
    model, inputs = _standalone(case)
    expected = load_file(FIXTURES / f"{case}-standalone.safetensors")
    ids = inputs["ids"]
    with torch.inference_mode():
        _assert_tensor(model(ids).logits, expected["full"], atol=5e-8, rtol=5e-8, label="standalone full")
        _assert_tensor(
            model(ids, position_ids=inputs["packed"]).logits,
            expected["packed"], atol=5e-8, rtol=5e-8, label="standalone packed",
        )
        _assert_tensor(
            model(ids, attention_mask=inputs["bias"]).logits,
            expected["biased"], atol=5e-8, rtol=5e-8, label="standalone biased",
        )
        _assert_tensor(
            model(
                inputs["padded"],
                position_ids=inputs["positions"],
                attention_mask=inputs["mask"],
            ).logits,
            expected["padded"], atol=5e-8, rtol=5e-8, label="standalone padded",
        )
        cache = None
        for tag, columns in (("prefix", (0, 5)), ("chunk", (5, 7)), ("step", (7, 8))):
            output = model(ids[:, columns[0]:columns[1]], cache=cache, use_cache=True)
            cache = output.cache
            _assert_tensor(
                output.logits, expected[f"{tag}.logits"], atol=5e-8, rtol=5e-8, label=f"{tag}.logits"
            )
            _check_cached(cache, expected, tag)

    for suffix, cached in (("0", False), ("1", True)):
        generated = ids[0:1, :5].clone()
        if not cached:
            for _ in range(4):
                logits = model(generated).logits
                generated = torch.cat((generated, logits[:, -1].argmax(-1, keepdim=True)), dim=1)
        else:
            output = model(generated, use_cache=True)
            cache = output.cache
            generated = torch.cat((generated, output.logits[:, -1].argmax(-1, keepdim=True)), dim=1)
            for _ in range(3):
                output = model(generated[:, -1:], cache=cache, use_cache=True)
                generated = torch.cat((generated, output.logits[:, -1].argmax(-1, keepdim=True)), dim=1)
        assert torch.equal(generated, expected[f"greedy{suffix}"])


def test_config_defaults_and_validation():
    config = IQuestLoopCoderConfig()
    assert config.vocab_size == 76800
    assert config.hidden_size == 5120
    assert config.intermediate_size == 27648
    assert config.num_hidden_layers == 80
    assert config.loop_num == 2
    assert config.loop_window_size == 64
    assert config.num_attention_heads == 40
    assert config.num_key_value_heads == 8
    assert config.head_dim == 128
    assert config.max_position_embeddings == 8192
    assert config.hidden_act == "silu"
    assert config.rms_norm_eps == 1e-5
    assert config.initializer_range == 0.02
    assert config.attention_bias is False and config.mlp_bias is False
    assert config.tie_word_embeddings is False
    assert config.rope_parameters == {
        "rope_type": "default", "rope_theta": 500000.0, "partial_rotary_factor": 1.0,
    }

    base = {
        "vocab_size": 32, "hidden_size": 32, "intermediate_size": 48,
        "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
        "head_dim": 8, "max_position_embeddings": 64, "loop_num": 2, "loop_window_size": 4,
    }
    invalid = [
        {"loop_num": 0}, {"loop_num": True}, {"loop_window_size": 0},
        {"loop_window_size": 65}, {"num_attention_heads": 4.0}, {"num_key_value_heads": 0},
        {"num_key_value_heads": 3}, {"head_dim": 7}, {"hidden_size": 31},
        {"tie_word_embeddings": True}, {"attention_bias": True}, {"mlp_bias": True},
        {"hidden_act": "not-registered"}, {"rope_theta": 0.0}, {"rope_theta": float("nan")},
        {"rope_parameters": {"rope_type": "linear", "rope_theta": 10.0}},
        {"rope_parameters": {"rope_type": "default", "rope_theta": 10.0, "partial_rotary_factor": 0.5}},
        {"rope_parameters": {"rope_type": "default", "rope_theta": 10.0, "factor": 2.0}},
        {"rope_parameters": {"type": "linear", "rope_type": "default", "rope_theta": 10.0}},
        {"rope_scaling": {"rope_type": "linear", "factor": 2.0}},
    ]
    for changes in invalid:
        with pytest.raises(ValueError):
            IQuestLoopCoderConfig(**{**base, **changes})


def test_definition_loader_and_inventory(tmp_path):
    loader = IQuestLoopCoderQModel.loader
    assert isinstance(loader, LocalModelLoader)
    assert loader.config_class == "gptqmodel.models.ports.iquestloopcoder.IQuestLoopCoderConfig"
    assert loader.model_class == "gptqmodel.models.ports.iquestloopcoder.IQuestLoopCoderForCausalLM"
    assert IQuestLoopCoderQModel.require_trust_remote_code is False

    _, released, canonical, _ = _fixture("dual")
    config = json.loads((FIXTURES / "dual.json").read_text())
    config["auto_map"] = {"AutoConfig": "evil.Configuration", "AutoModel": "evil.Model"}
    (tmp_path / "config.json").write_text(json.dumps(config))
    save_file(released, tmp_path / "model.safetensors", metadata={"format": "pt"})
    _write_tokenizer(tmp_path)
    loaded = GPTQModel.load(str(tmp_path), placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32), remote=RemoteCodeConfig(model=False, tokenizer=False))
    model = loaded.model
    assert isinstance(model, IQuestLoopCoderForCausalLM)
    state = model.state_dict()
    assert len(state) == 3 + 11 * 2
    assert set(state) == set(canonical)
    for key, value in canonical.items():
        torch.testing.assert_close(state[key], value, atol=0, rtol=0)


def test_cache_operations_and_rejections():
    config = _config("dual")
    model, _, inputs, _, _ = _integrated("dual", "eager")
    ids = inputs["ids"]
    cache = IQuestLoopCoderCache(config)
    assert not cache.is_initialized
    with torch.inference_mode():
        model(input_ids=ids[:, :5], cache=cache, use_cache=True, attention_mask=torch.ones(2, 5, dtype=torch.long))
        model(input_ids=ids[:, 5:7], cache=cache, use_cache=False, attention_mask=torch.ones(2, 7, dtype=torch.long))
    assert cache.is_initialized
    assert cache.get_seq_length() == 7
    assert cache.local_seq_length(0, 1) == 3
    with pytest.raises(RuntimeError):
        cache.crop(-1)
    assert cache.get_seq_length() == 7
    cache.reset()
    assert cache.get_seq_length() == 0
    assert not cache.is_initialized

    with pytest.raises((TypeError, ValueError)):
        model(input_ids=ids, cache=torch.nn.Identity(), use_cache=True)


def test_calibration_plan_contract():
    assert IQUEST_LOOP_CALIBRATION.groups == (
        ("self_attn.q", "self_attn.k", "self_attn.v"),
        ("self_attn.out",),
        ("mlp.gate", "mlp.up"),
        ("mlp.down",),
    )
    single = _config("single")
    dual = _config("dual")
    assert IQUEST_LOOP_CALIBRATION.is_sequential(single)
    assert not IQUEST_LOOP_CALIBRATION.is_sequential(dual)
    assert IQUEST_LOOP_CALIBRATION.layer_windows(StandaloneIQuestLoopCoder(_fixture("dual")[0])) == (None, None)
    model = StandaloneIQuestLoopCoder(_fixture("dual")[0])
    assert IQUEST_LOOP_CALIBRATION.projection_keys(model) == {
        f"model.layers.{layer}.{path}.weight"
        for layer in range(2)
        for path in (
            "self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out",
            "mlp.gate", "mlp.up", "mlp.down",
        )
    }


def test_released_inventory_hash_and_canonical_export(tmp_path):
    released = ["lm_head.weight", "model.embed_tokens.weight", "model.norm.weight"]
    for index in range(80):
        released.extend(
            f"model.layers.{index}.{leaf}"
            for leaf in (
                "input_layernorm.weight",
                "mlp.down_proj.weight",
                "mlp.gate_proj.weight",
                "mlp.up_proj.weight",
                "post_attention_layernorm.weight",
                "self_attn.k_proj.weight",
                "self_attn.o_proj.weight",
                "self_attn.q_proj.weight",
                "self_attn.v_proj.weight",
            )
        )
        released.extend(
            (f"model.gate_projections.{index}.bias", f"model.gate_projections.{index}.weight")
        )
    payload = "".join(name + "\n" for name in sorted(released))
    assert hashlib.sha256(payload.encode()).hexdigest() == (
        "bf0fa1991e28f8eec3181fd09d19dd95d15929ed2257aa616bfe5efa9be5b645"
    )

    model, _, _, _, _ = _integrated("single", "eager")
    output = tmp_path / "export"
    model.save(output)
    _write_tokenizer(output)
    exported = load_file(output / "model.safetensors")
    assert set(exported) == set(model.state_dict())
    assert all(not key.endswith(("inv_freq", "original_inv_freq")) for key in exported)
    reloaded = GPTQModel.load(str(output), placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32), remote=RemoteCodeConfig(model=False, tokenizer=False)).model
    assert set(reloaded.state_dict()) == set(exported)
    for key, value in exported.items():
        torch.testing.assert_close(reloaded.state_dict()[key], value, atol=0, rtol=0)


def test_config_rotary_boundary_and_public_exports():
    config = IQuestLoopCoderConfig(
        rope_parameters={"rope_type": "default", "rope_theta": 123.0}
    )
    assert config.rope_theta == 123.0
    assert config.rope_parameters["rope_theta"] == 123.0
    assert IQuestLoopForCausalLM is IQuestLoopCoderForCausalLM
    assert IQuestLoopCoderModel.__name__ == "IQuestLoopCoderModel"
    with pytest.raises(ValueError, match="Conflicting rope_theta"):
        IQuestLoopCoderConfig(
            rope_theta=10.0,
            rope_parameters={"rope_type": "default", "rope_theta": 20.0},
        )
    roundtrip = IQuestLoopCoderConfig.from_dict(config.to_dict())
    assert roundtrip.rope_theta == 123.0


def test_backbone_inputs_outputs_and_attention_reporting():
    model, config, inputs, _, _ = _integrated("dual", "eager")
    ids = inputs["ids"]
    with torch.inference_mode():
        outputs = model(
            input_ids=ids, output_hidden_states=True, output_attentions=True
        )
        full = outputs.logits
        assert full.dtype == torch.float32
        assert len(outputs.hidden_states) == 1 + 2 * 2
        assert len(outputs.attentions) == 2 * 2
        assert outputs.attentions[0].shape == (2, 4, 8, 8)
        tail = model(input_ids=ids, logits_to_keep=2).logits
        assert torch.equal(tail, full[:, -2:])
        indices = torch.tensor([1, 5])
        selected = model(input_ids=ids, logits_to_keep=indices).logits
        assert torch.equal(selected, full[:, indices])
        backbone = model.model(input_ids=ids).last_hidden_state
        assert backbone.shape == (2, 8, config.hidden_size)
        assert model.model.get_input_embeddings() is model.model.token_embedding
        replacement = torch.nn.Embedding(config.vocab, config.hidden_size)
        model.model.set_input_embeddings(replacement)
        assert model.model.get_input_embeddings() is replacement
        embeds = torch.nn.Embedding(config.vocab, config.hidden_size).weight
        with pytest.raises(ValueError):
            model(input_ids=ids, inputs_embeds=embeds[ids])
        for kwargs in (
            {},
            {"input_ids": ids[:1, :0]},
            {"input_ids": ids.float()},
            {"input_ids": ids + config.vocab},
        ):
            with pytest.raises(ValueError):
                model(**kwargs)
    assert config.attention_dropout == 0.0


def test_cache_operations_wrong_family_shapes_and_failure_recovery():
    config = _config("dual", "eager")
    model, _, inputs, _, _ = _integrated("dual", "eager")
    ids = inputs["ids"]
    cache = IQuestLoopCoderCache(config)
    with torch.inference_mode():
        model(input_ids=ids[:, :5], cache=cache, use_cache=True)
    before = cache.snapshot()
    key = cache.global_key_value(0)[0]
    with pytest.raises(ValueError):
        cache._state.update_global(0, key[:, :1], key)
    assert cache.get_seq_length() == 5
    assert cache.global_key_value(0)[0].shape == key.shape

    with pytest.raises((TypeError, ValueError)):
        model(input_ids=ids, cache=torch.nn.Identity(), use_cache=True)
    with pytest.raises(RuntimeError):
        model.model.layers[0].self_attn(
            torch.zeros(1, 8, config.hidden_size),
            position_embeddings=model.model.rotary_emb(
                torch.zeros(1, 8, config.hidden_size),
                torch.arange(8).unsqueeze(0),
            ),
            cache=IQuestLoopCoderCache(config),
            pass_index=1,
        )

    layer = model.model.layers[1]
    original = layer.mlp.forward

    def fail(_hidden):
        raise RuntimeError("injected failure")

    layer.mlp.forward = fail
    try:
        with pytest.raises(RuntimeError, match="injected failure"):
            with torch.inference_mode():
                model(input_ids=ids[:, 5:6], cache=cache, use_cache=True)
    finally:
        layer.mlp.forward = original
    after = cache.snapshot()
    assert after[2][0].shape == before[2][0].shape
    assert torch.equal(after[2][0], before[2][0])
    assert after[4] == before[4]

    cache.crop(0)
    cache.reset()
    assert cache.get_seq_length() == 0


def test_cache_reorder_repeat_select_crop_and_w1_visibility():
    config = _config("dual", "eager")
    model, _, inputs, _, _ = _integrated("dual", "eager")
    ids = inputs["ids"]
    cache = IQuestLoopCoderCache(config)
    with torch.inference_mode():
        model(input_ids=ids[:, :4], cache=cache, use_cache=True)
    original_global = cache.global_key_value(0)[0]
    cache.reorder_cache(torch.tensor([1, 0], dtype=torch.int32))
    reordered = cache.global_key_value(0)[0]
    assert torch.equal(reordered[0], original_global[1])
    assert torch.equal(reordered[1], original_global[0])
    before_invalid = cache.snapshot()
    with pytest.raises(IndexError):
        cache.reorder_cache(torch.tensor([0, 2], dtype=torch.int32))
    assert cache.snapshot()[2][0].shape == before_invalid[2][0].shape
    cache.batch_repeat_interleave(2)
    assert cache.global_key_value(0)[0].shape[0] == 4
    cache.batch_select_indices(torch.tensor([3, 0], dtype=torch.int16))
    assert cache.global_key_value(0)[0].shape[0] == 2

    with pytest.raises(ValueError):
        cache.crop(1)
    with pytest.raises(TypeError):
        cache.crop(True)
    before_crop = cache.get_seq_length()
    with pytest.raises(RuntimeError):
        cache.crop(-10)
    assert cache.get_seq_length() == before_crop
    with pytest.raises(RuntimeError):
        cache.crop(-1)
    assert cache.get_seq_length() == before_crop

    single = _config("single", "eager")
    single_model, _, single_inputs, _, _ = _integrated("single", "eager")
    single_cache = IQuestLoopCoderCache(single)
    with torch.inference_mode():
        single_model(input_ids=single_inputs["ids"][:, :4], cache=single_cache, use_cache=True)
    single_cache.crop(-1)
    assert single_cache.get_seq_length() == 3

    triple_raw, _, triple_weights, triple_inputs = _fixture("triple")
    triple_cache = IQuestLoopCoderCache(_config("triple", "eager"))
    with torch.inference_mode():
        _integrated("triple", "eager")[0](
            input_ids=triple_inputs["ids"][:, :4], cache=triple_cache, use_cache=True
        )
    assert triple_cache.local_key_value(0, 1) is None
    standalone = StandaloneIQuestLoopCoder(triple_raw).eval()
    standalone.load_state_dict(triple_weights, strict=True)
    with torch.inference_mode():
        output = standalone(triple_inputs["ids"][:, :4], use_cache=True)
    local = output.cache.local_key_value(0, 1)
    assert local is not None and local[0].shape[-2] == 0


def test_gradient_checkpointing_contract():
    model, _, inputs, _, _ = _integrated("dual", "eager")
    ids = inputs["ids"]
    reference = copy.deepcopy(model)
    reference.train()
    model.train()
    model.gradient_checkpointing_enable()
    reference_out = reference(input_ids=ids, labels=ids, use_cache=True)
    checkpointed_out = model(input_ids=ids, labels=ids, use_cache=True)
    assert checkpointed_out.cache is None
    torch.testing.assert_close(checkpointed_out.loss, reference_out.loss, atol=0, rtol=0)
    reference_out.loss.backward()
    checkpointed_out.loss.backward()
    for name, parameter in model.named_parameters():
        other = dict(reference.named_parameters())[name]
        assert (parameter.grad is None) == (other.grad is None), name
        if parameter.grad is not None:
            torch.testing.assert_close(parameter.grad, other.grad, atol=0, rtol=0)
    supplied = IQuestLoopCoderCache(model.config)
    with pytest.raises(ValueError, match="Gradient checkpointing"):
        model(input_ids=ids, cache=supplied, use_cache=True)


@pytest.mark.parametrize("recording", [False, True])
def test_assisted_generation_restores_recording(recording):
    model, _, inputs, _, _ = _integrated("dual", "eager")
    prompt = inputs["ids"][0:1, :5]
    cache = IQuestLoopCoderCache(model.config)
    if recording:
        cache.activate_past_recording()
    with torch.inference_mode():
        greedy = model.generate(
            input_ids=prompt, max_new_tokens=4, use_cache=True, eos_token_id=-1, pad_token_id=0
        )
        assisted = model.generate(
            input_ids=prompt,
            max_new_tokens=4,
            use_cache=True,
            eos_token_id=-1,
            pad_token_id=0,
            assistant_model=model,
            return_dict_in_generate=True,
            cache=cache,
        )
    assert torch.equal(assisted.sequences, greedy)
    assert assisted.cache is cache
    assert cache.is_recording_past() is recording


@pytest.mark.parametrize("standalone", [False, True])
def test_forward_failure_after_decoder_restores_cache(standalone, monkeypatch):
    if standalone:
        model, inputs = _standalone("dual")
        final_module = model.lm_head
    else:
        language_model, _, inputs, _, _ = _integrated("dual")
        model = language_model.model
        final_module = model.norm
    ids = inputs["ids"][:1]

    def fail(_hidden):
        raise RuntimeError("injected failure after decoder layers")

    with torch.inference_mode():
        cache = model(ids[:, :5], use_cache=True).cache
        old_global = cache.global_key_value(0)[0]
        old_local = cache.local_key_value(0, 1)[0]
        with monkeypatch.context() as patch:
            patch.setattr(final_module, "forward", fail)
            with pytest.raises(RuntimeError, match="injected failure"):
                model(ids[:, 5:7], cache=cache, use_cache=True)
        assert cache.get_seq_length() == 5
        torch.testing.assert_close(cache.global_key_value(0)[0], old_global)
        torch.testing.assert_close(cache.local_key_value(0, 1)[0], old_local)
        model(ids[:, 5:7], cache=cache, use_cache=True)
        assert cache.get_seq_length() == 7


def test_standalone_validation_embeddings_and_dispatch():
    model, inputs = _standalone("dual")
    ids = inputs["ids"]
    with torch.inference_mode(), torch.no_grad():
        from_ids = model(ids).logits
        embeds = model.embed(ids)
        from_embeds = model(inputs_embeds=embeds).logits
    torch.testing.assert_close(from_embeds, from_ids, atol=0, rtol=0)
    output = model(ids, use_cache=False)
    assert output.cache is None
    with pytest.raises(NotImplementedError):
        model.continuous_dispatch(input_ids=ids)
    with pytest.raises(Exception):
        model.continuous_batcher(input_ids=ids)
    for kwargs in (
        {},
        {"input_ids": ids, "inputs_embeds": embeds},
        {"input_ids": ids[:, :0]},
        {"input_ids": ids.float()},
        {"inputs_embeds": embeds[:, :, :-1]},
    ):
        with pytest.raises(ValueError):
            model(**kwargs)
    with pytest.raises(TypeError):
        model(ids, cache=object(), use_cache=True)


def test_calibration_traversal_order_and_replay_context():
    from gptqmodel_torch.iquestloopcoder_calibration import _traverse_loop

    raw, _, _, _ = _fixture("dual")
    raw = {**raw, "loop_num": 3}
    decoder = StandaloneIQuestLoopCoder(raw).eval()
    ids = torch.tensor([[1, 11, 7, 8, 3, 19, 5, 13]])
    hidden = decoder.embed(ids)
    positions = torch.arange(ids.shape[1]).unsqueeze(0)
    replay = type(
        "Replay",
        (),
        {
            "decoder": decoder,
            "layers": decoder.model.layers,
            "hidden": [hidden, hidden],
            "positions": [positions, positions],
        },
    )()
    visits = []

    def visit(layer_index, _hidden, rotations, pass_index, global_pair, local_pair):
        visits.append((layer_index, pass_index, global_pair is not None, local_pair is not None))
        assert rotations[0].shape[0] == 1

    with torch.no_grad():
        _traverse_loop(replay, visit)
    assert len(visits) == 2 * 3 * 2
    per_sample = visits[: 3 * 2]
    assert per_sample == [
        (0, 0, False, False),
        (1, 0, False, False),
        (0, 1, True, False),
        (1, 1, True, False),
        (0, 2, True, False),
        (1, 2, True, False),
    ]
    from gptqmodel_torch.iquestloopcoder_calibration import _run_captured_layer

    seen = {}
    layer = decoder.model.layers[0]
    original = layer.forward

    def spy(hidden, position_embeddings, attention_mask=None, cache=None, pass_index=0,
            query_offset=0, replay_global_key_value=None, replay_local_key_value=None):
        seen.update(
            pass_index=pass_index,
            cache=cache,
            global_pair=replay_global_key_value,
            local_pair=replay_local_key_value,
        )
        return original(
            hidden,
            position_embeddings,
            attention_mask=attention_mask,
            cache=cache,
            pass_index=pass_index,
            query_offset=query_offset,
            replay_global_key_value=replay_global_key_value,
            replay_local_key_value=replay_local_key_value,
        )

    layer.forward = spy
    try:
        with torch.no_grad():
            _run_captured_layer(
                layer,
                hidden[:, :1],
                rotations=(torch.ones(1, 1, 1, 8), torch.zeros(1, 1, 1, 8)),
                pass_index=2,
                global_pair=(torch.zeros(1, 2, 1, 8), torch.zeros(1, 2, 1, 8)),
                local_pair=(torch.zeros(1, 2, 0, 8), torch.zeros(1, 2, 0, 8)),
            )
    finally:
        layer.forward = original
    assert seen["pass_index"] == 2
    assert seen["cache"] is None
    assert seen["global_pair"] is not None
    assert seen["local_pair"] is not None


@pytest.mark.parametrize("method", ["gptq", "awq"])
@pytest.mark.parametrize("device", TEST_DEVICES)
def test_tiny_quantize_save_reload_generate(tmp_path, method, device):
    from gptqmodel import BACKEND
    from gptqmodel.nn_modules.qlinear.torch import TorchLinear
    from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
    from gptqmodel.quantization.config import AWQConfig, CalibrationConfig, QuantizeConfig

    raw, _, canonical, inputs = _fixture("dual")
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text(json.dumps(raw))
    save_file(canonical, source / "model.safetensors", metadata={"format": "pt"})
    _write_tokenizer(source)

    options = {"bits": 4, "group_size": 16, "device": device, "offload": OffloadConfig(enabled=False)}
    if method == "awq":
        qcfg = AWQConfig(**options, sym=False, fallback=None)
        packed_type = AwqTorchLinear
    else:
        qcfg = QuantizeConfig(**options, desc_act=False)
        packed_type = TorchLinear
    wrapper = GPTQModel.load(
        str(source),
        quantization=qcfg,
        backend=BACKEND.TORCH,
        dtypes=DtypeConfig(compute=torch.float16),
        remote=RemoteCodeConfig(model=False, tokenizer=False),
    )
    ids = inputs["ids"]
    prompt = ids[:1, :4].to(device)
    wrapper.model.to(device)
    with torch.inference_mode():
        dense_logits = wrapper.model(prompt, use_cache=False).logits
    assert torch.isfinite(dense_logits).all()
    samples = [
        {"input_ids": ids[row : row + 1], "attention_mask": torch.ones(1, 8, dtype=torch.long)}
        for row in range(2)
    ]
    wrapper.quantize(
        CalibrationConfig(dataset=samples, batch_size=1, min_length=1),
        backend=BACKEND.TORCH,
    )
    packed = [
        name
        for name, module in wrapper.model.named_modules()
        if isinstance(module, packed_type)
    ]
    assert len(packed) == 14
    assert all(".self_attn." in name or ".mlp." in name for name in packed)
    for layer in wrapper.model.model.layers:
        assert isinstance(layer.self_attn.query_gate.weight, torch.nn.Parameter)
        assert isinstance(layer.input_layernorm.weight, torch.nn.Parameter)
        assert isinstance(layer.post_attn_layernorm.weight, torch.nn.Parameter)

    destination = tmp_path / "quantized"
    wrapper.save(str(destination))
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        if (source / name).exists():
            (destination / name).write_bytes((source / name).read_bytes())
    reloaded = GPTQModel.load(
        str(destination), backend=BACKEND.TORCH, placement=PlacementConfig(device=device), dtypes=DtypeConfig(compute=torch.float16)
    )
    with torch.inference_mode(), torch.no_grad():
        logits = reloaded.model(input_ids=prompt).logits
        generated = reloaded.model.generate(
            input_ids=prompt,
            max_new_tokens=2,
            eos_token_id=-1,
            pad_token_id=0,
            use_cache=True,
        )
    assert logits.shape == (1, 4, raw["vocab_size"])
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()
    assert generated.shape == (1, 6)


def test_standalone_gptq_calibration_pack_and_load(tmp_path):
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import quantize_checkpoint

    raw, released, _, inputs = _fixture("dual")
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text(json.dumps(raw))
    save_file(released, source / "model.safetensors", metadata={"format": "pt"})
    destination = tmp_path / "packed"
    quantize_checkpoint(
        source,
        destination,
        group_size=16,
        checkpoint_format="gptq",
        calibration_data=[inputs["ids"][0], inputs["ids"][1]],
        damp_percent=0.05,
        desc_act=False,
    )
    packed_config = json.loads((destination / "config.json").read_text())
    assert packed_config["quantization_config"]["true_sequential"] is False
    packed_weights = load_file(destination / "model.safetensors")
    for layer in range(2):
        for path in (
            "self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out",
            "mlp.gate", "mlp.up", "mlp.down",
        ):
            assert f"model.layers.{layer}.{path}.qweight" in packed_weights
        for leaf in ("weight", "bias"):
            torch.testing.assert_close(
                packed_weights[f"model.layers.{layer}.self_attn.query_gate.{leaf}"],
                released[f"model.gate_projections.{layer}.{leaf}"],
                atol=0,
                rtol=0,
            )
        assert f"model.layers.{layer}.input_layernorm.weight" in packed_weights
    model = load_checkpoint(destination, dtype=torch.float32)
    with torch.inference_mode():
        logits = model(inputs["ids"][:1, :4]).logits
    assert logits.shape == (1, 4, 32)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()


def test_standalone_config_geometry_defaults():
    raw, _, _, inputs = _fixture("dual")
    for key in ("loop_num", "loop_window_size", "num_key_value_heads", "head_dim"):
        del raw[key]
    model = StandaloneIQuestLoopCoder(raw)
    assert model.text_backbone.layers[0].self_attn.q.node_path == ".text.layer.0.self_attn.q"
    with torch.inference_mode():
        result = model(inputs["ids"][:1], use_cache=True)
    assert result.cache.get_seq_length() == inputs["ids"].shape[1]
    assert result.cache.global_key_value(0)[0].shape[1] == raw["num_attention_heads"]
    assert result.cache.local_seq_length(0, 1) == inputs["ids"].shape[1]


def test_causal_lm_tuple_config_keeps_decoder_output_accessible():
    model, config, inputs, _, _ = _integrated("dual")
    ids = inputs["ids"]
    with torch.inference_mode():
        expected = model(ids, use_cache=False, return_dict=True).logits
        config.return_dict = False
        (logits,) = model(ids, use_cache=False)
    torch.testing.assert_close(logits, expected)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("standalone", [False, True])
@pytest.mark.parametrize("device", TEST_DEVICES)
def test_fp16_attention_preserves_finite_fp32_mask_bias(backend, standalone, device):
    if standalone:
        raw, _, weights, inputs = _fixture("dual")
        model = StandaloneIQuestLoopCoder({**raw, "_attn_implementation": backend})
        model.load_state_dict(weights, strict=True)
    else:
        model, _, inputs, _, _ = _integrated("dual", backend)
    model.eval().to(device=device, dtype=torch.float16)
    ids = inputs["ids"][:1].to(device)
    length = ids.shape[-1]
    visible = torch.ones(length, length, dtype=torch.bool).tril()
    mask = torch.arange(length, dtype=torch.float32).expand(length, length)
    mask = mask.masked_fill(~visible, -torch.inf)[None, None].to(device)
    with torch.inference_mode():
        expected = model(ids, attention_mask=mask, use_cache=False).logits
        for shift in (-100_000, 100_000):
            actual = model(ids, attention_mask=mask + shift, use_cache=False).logits
            torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-3)


def test_standalone_runs_without_transformers():
    script = """
import importlib.abc
import json
import os
import sys
import tempfile
from pathlib import Path

assert tempfile.gettempdir() == os.environ["EXPECTED_TEMPDIR"]

class BlockTransformers(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "transformers" or fullname.startswith("transformers."):
            raise ImportError("transformers is unavailable in this process")
        return None

sys.meta_path.insert(0, BlockTransformers())
import torch
from safetensors.torch import load_file
from gptqmodel_torch.iquestloopcoder import StandaloneIQuestLoopCoder

root = Path("tests/fixtures/cleanroom/iquestloopcoder")
config = json.loads((root / "dual.json").read_text())
weights = load_file(root / "dual-weights.safetensors")
from gptqmodel_torch.checkpoint_keys import iquestloopcoder_checkpoint_key_for_load
weights = {iquestloopcoder_checkpoint_key_for_load(k): v for k, v in weights.items()}
inputs = load_file(root / "inputs.safetensors")
model = StandaloneIQuestLoopCoder(config).eval()
model.load_state_dict(weights, strict=True)
with torch.inference_mode():
    output = model(inputs["ids"], use_cache=True)
assert output.logits.shape == (2, 8, 32)
assert "transformers" not in sys.modules
print("standalone-ok")
"""
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    environment["EXPECTED_TEMPDIR"] = tempfile.gettempdir()
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[1],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().endswith("standalone-ok")
