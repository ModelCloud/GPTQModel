# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Black-box contract replay for the Clover block-diffusion text model."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from gptqmodel.models.definitions.clover_moe import CloverMoeQModel
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.clover_moe.configuration_clover_moe import CloverMoeConfig
from gptqmodel.models.ports.clover_moe.modeling_clover_moe import (
    CloverCache,
    CloverMoEBlock,
    CloverMoeModelLM,
)
from gptqmodel.models.ports.clover_moe.tokenization_clover_moe import (
    CloverGenerationConfig,
    CloverTokenizer,
)


FIXTURES = Path(__file__).parent / "fixtures/cleanroom/clover_moe"


def _load_tensors(path: Path) -> dict[str, torch.Tensor]:
    result = {}
    with safe_open(path, framework="pt", device="cpu") as handle:
        for key in handle.keys():
            result[key] = handle.get_tensor(key)
    return result


def _config(mode: str) -> CloverMoeConfig:
    data = json.loads((FIXTURES / f"{mode}.json").read_text())
    data.setdefault("model_type", "clover_moe")
    return CloverMoeConfig(**data)


def _model(mode: str) -> CloverMoeModelLM:
    model = CloverMoeModelLM(_config(mode)).eval()
    state = _load_tensors(FIXTURES / f"{mode}.weights.safetensors")
    # Exercise the released -> canonical checkpoint boundary, then strict load.
    translated = {
        CloverMoeQModel.checkpoint_key_for_load(key): value
        for key, value in state.items()
    }
    model.load_state_dict(translated, strict=True)
    return model


def _inputs():
    data = _load_tensors(FIXTURES / "inputs.safetensors")
    return data["ids"], data["mask"], data["block"]


def _expected(mode: str):
    return _load_tensors(FIXTURES / f"{mode}.expected.safetensors")


def _released_key(runtime_key: str, layer_types: list[str]) -> str:
    parts = runtime_key.split(".")
    if parts[:2] == ["model", "layers"] and parts[3] == "self_attn":
        if layer_types[int(parts[2])] == "linear_attention":
            parts[3] = "linear_attn"
            parts[4] = {
                "log_decay": "A_log",
                "decay_bias": "dt_bias",
                "o_norm": "norm",
                "conv": "conv1d",
                "fused_qkv": "in_proj_qkv",
                "gate": "in_proj_z",
                "decay": "in_proj_a",
                "update_rate": "in_proj_b",
                "out": "out_proj",
            }.get(parts[4], parts[4])
            return ".".join(parts)
    replacements = (
        ("model.token_embedding.", "model.embed_tokens."),
        (".self_attn.q.", ".self_attn.q_proj."),
        (".self_attn.k.", ".self_attn.k_proj."),
        (".self_attn.v.", ".self_attn.v_proj."),
        (".self_attn.out.", ".self_attn.o_proj."),
        (".mlp.router.", ".mlp.gate."),
        (".mlp.experts.fused_gate_up", ".mlp.experts.gate_up_proj"),
        (".mlp.experts.down", ".mlp.experts.down_proj"),
        (".mlp.shared_expert.gate.", ".mlp.shared_expert.gate_proj."),
        (".mlp.shared_expert.up.", ".mlp.shared_expert.up_proj."),
        (".mlp.shared_expert.down.", ".mlp.shared_expert.down_proj."),
    )
    for source, target in replacements:
        runtime_key = runtime_key.replace(source, target)
    return runtime_key


def _assert_close(actual, expected, tol, *, atol=None, rtol=None):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    if actual.is_floating_point():
        a, e = actual.float(), expected.float()
        if (e == float("-inf")).any():
            assert torch.equal(a == float("-inf"), e == float("-inf"))
            finite = torch.isfinite(e)
            a, e = a[finite], e[finite]
        assert torch.isfinite(a).all()
        if a.numel():
            torch.testing.assert_close(a, e, atol=atol if atol is not None else tol,
                                       rtol=rtol if rtol is not None else tol)
    else:
        assert torch.equal(actual, expected)


@pytest.mark.parametrize("mode", ["eager", "sdpa"])
def test_frozen_forward_cache_and_generation_replay(mode):
    model = _model(mode)
    ids, mask, block = _inputs()
    expected = _expected(mode)

    # Dense backbone and LM logits.
    dense = model(input_ids=ids, attention_mask=mask, use_cache=False)
    _assert_close(dense.logits, expected["dense.logits"], 1e-5)
    hidden = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    _assert_close(hidden, expected["hidden"], 5e-6)

    # Prefix commit, preview immutability, and full commit from the same prefix.
    prefix = model.commit(input_ids=ids[:, :3], attention_mask=mask[:, :3], use_cache=True)
    _assert_close(prefix.logits, expected["prefix.logits"], 1e-5)
    cache = prefix.cache
    assert isinstance(cache, CloverCache)
    assert cache.get_seq_length() == 3
    assert cache.get_mask_sizes(4, layer_idx=1) == (7, 0)
    _assert_close(cache.layers[0].conv, expected["prefix.0.conv"], 2e-6)
    _assert_close(cache.layers[0].ssm, expected["prefix.0.ssm"], 2e-6)
    _assert_close(cache.layers[1].key, expected["prefix.1.key"], 5e-6)
    _assert_close(cache.layers[1].value, expected["prefix.1.value"], 5e-6)
    assert torch.equal(cache.mask, expected["prefix.mask"])
    before = {name: value.clone() for name, value in cache.snapshot().items()}

    preview = model.preview(
        input_ids=block,
        attention_mask=mask[:, -4:],
        cache=cache,
        use_cache=True,
    )
    _assert_close(preview.logits, expected["preview.logits"], 1e-5)
    assert preview.cache is cache
    _assert_close(cache.layers[0].conv, expected["preview.0.conv"], 2e-6)
    _assert_close(cache.layers[0].ssm, expected["preview.0.ssm"], 2e-6)
    _assert_close(cache.layers[1].key, expected["preview.1.key"], 5e-6)
    _assert_close(cache.layers[1].value, expected["preview.1.value"], 5e-6)
    for name, value in cache.snapshot().items():
        assert torch.equal(value, before[name]), name

    # Repeated preview remains immutable and commit continues from the prefix.
    repeated = model.preview(
        input_ids=block, attention_mask=mask[:, -4:], cache=cache, use_cache=True
    )
    _assert_close(repeated.logits, expected["preview.logits"], 1e-5)
    assert repeated.cache is cache

    commit = model.commit(
        input_ids=ids[:, 3:],
        attention_mask=mask,
        cache=cache,
        use_cache=True,
    )
    _assert_close(commit.logits, expected["commit.logits"], 1e-5)
    assert commit.cache is not cache
    assert commit.cache.get_seq_length() == 7
    _assert_close(commit.cache.layers[0].conv, expected["commit.0.conv"], 2e-6)
    _assert_close(commit.cache.layers[0].ssm, expected["commit.0.ssm"], 2e-6)
    _assert_match_commit_layer(commit.cache, expected, mode)
    assert torch.equal(commit.cache.mask, expected["commit.mask"])

    # Offset preview without prefix or mask.
    offset = model.preview(
        input_ids=block[:, :2],
        attention_mask=torch.ones_like(block[:, :2], dtype=torch.bool),
        position_ids=torch.tensor([[4, 7], [5, 9]]),
        use_cache=True,
    )
    _assert_close(offset.logits, expected["offset.logits"], 1e-5)
    assert offset.cache is None

    # Greedy with penalties and structured scores.
    greedy = model.generate(
        input_ids=torch.tensor([[1, 3, 4]]),
        attention_mask=torch.ones(1, 3, dtype=torch.bool),
        max_new_tokens=6,
        eos_token_id=[],
        pad_token_id=0,
        do_sample=False,
        presence_penalty=0.4,
        frequency_penalty=0.2,
        repetition_penalty=1.1,
        return_dict_in_generate=True,
        output_scores=True,
    )
    _assert_close(greedy.sequences, expected["greedy"], 0)
    _assert_close(greedy.scores, expected["scores"], 1e-5)
    first_generated = int(greedy.sequences[0, 3])

    # Sampling with the pinned CPU RNG.
    torch.manual_seed(111)
    sampled = model.generate(
        input_ids=torch.tensor([[1, 3, 4]]),
        attention_mask=torch.ones(1, 3, dtype=torch.bool),
        max_new_tokens=6,
        eos_token_id=[],
        pad_token_id=0,
        do_sample=True,
        temperature=0.8,
        top_k=7,
        top_p=0.85,
    )
    _assert_close(sampled, expected["sample"], 0)

    # Batched prefix, threshold 0 and block size 2.
    batched = model.generate(
        input_ids=ids[:, :3],
        attention_mask=mask[:, :3],
        max_new_tokens=6,
        eos_token_id=[],
        pad_token_id=0,
        threshold=0.0,
        block_size=2,
    )
    _assert_close(batched, expected["batch"], 0)

    # Stop on the first greedy token.
    stopped = model.generate(
        input_ids=torch.tensor([[1, 3, 4]]),
        attention_mask=torch.ones(1, 3, dtype=torch.bool),
        max_new_tokens=6,
        eos_token_id=[model.config.eos_token_id, first_generated],
        pad_token_id=0,
        presence_penalty=0.4,
        frequency_penalty=0.2,
        repetition_penalty=1.1,
    )
    _assert_close(stopped, expected["stop"], 0)

    # Length and thinking ramps.
    ramps = model.generate(
        input_ids=torch.tensor([[1, 3, 4]]),
        attention_mask=torch.ones(1, 3, dtype=torch.bool),
        max_new_tokens=6,
        eos_token_id=2,
        pad_token_id=2,
        dllm_length_penalty=9.0,
        dllm_length_penalty_start=4,
        dllm_length_penalty_window=1,
        dllm_think_end_bias=8.0,
        dllm_think_end_start=0,
        dllm_think_end_window=1,
        dllm_think_end_token_id=19,
    )
    _assert_close(ramps, expected["ramps"], 0)


def _assert_match_commit_layer(cache, expected, mode):
    _assert_close(cache.layers[1].key, expected["commit.1.key"], 5e-6)
    _assert_match_value(cache, expected)


def _assert_match_value(cache, expected):
    # Kept separate so a future checkpoint schema change names the exact field.
    if "commit.1.value" in expected:
        _assert_close(cache.layers[1].value, expected["commit.1.value"], 5e-6)


def test_hostile_auto_map_is_ignored_and_checkpoint_loads(tmp_path, monkeypatch):
    mode = "eager"
    config = json.loads((FIXTURES / f"{mode}.json").read_text())
    config["auto_map"] = dict.fromkeys(
        ("AutoConfig", "AutoModel", "AutoModelForCausalLM", "AutoTokenizer"),
        "evil.CheckpointCode",
    )
    (tmp_path / "config.json").write_text(json.dumps(config))
    shutil.copyfile(FIXTURES / f"{mode}.weights.safetensors", tmp_path / "model.safetensors")
    marker = tmp_path / "EXECUTED"
    (tmp_path / "evil.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).touch()\nraise RuntimeError('checkpoint Python')\n"
    )
    monkeypatch.setenv("GPTQ_BYPASS_SAFETY_CHECKS", "1")
    loaded = CloverMoeQModel.loader.from_pretrained(
        tmp_path, trust_remote_code=True, attn_implementation="eager"
    ).eval()
    assert not marker.exists()
    ids, mask, _ = _inputs()
    expected = _expected(mode)
    actual = loaded(input_ids=ids[:1], attention_mask=mask[:1], use_cache=False).logits
    _assert_close(actual, expected["dense.logits"][:1], 1e-5)


def test_configuration_defaults_and_validation():
    release = json.loads((FIXTURES / "release.json").read_text())
    config = CloverMoeConfig()
    for key, value in release.items():
        if key == "layer_types":
            continue
        assert getattr(config, key) == value, key
    assert config.layer_types == release["layer_types"]

    generation = json.loads((FIXTURES / "generation.json").read_text())
    gen = CloverGenerationConfig.from_dict(generation)
    for key, value in generation.items():
        assert getattr(gen, key) == value, key

    invalid = [
        {"num_attention_heads": 3, "num_key_value_heads": 2},
        {"linear_num_value_heads": 3, "linear_num_key_heads": 2},
        {"block_size": 0},
        {"linear_conv_kernel_dim": 0},
        {"head_dim": 5, "partial_rotary_factor": 0.2},
        {"mask_token_id": 41, "vocab_size": 41},
        {"num_experts_per_tok": 0, "num_experts": 5},
        {"num_experts_per_tok": 6, "num_experts": 5},
        {"num_shared_experts": 2},
        {"moe_block_coreset_top_p": 0.0},
        {"moe_block_coreset_top_p": 1.1},
        {"attention_backend": "flash"},
        {"attn_output_gate": False},
        {"hidden_act": "gelu"},
        {"mamba_ssm_dtype": "bfloat16"},
        {"denoising_config": {"algorithm": "entropy", "threshold": 0.95}},
        {"layer_types": ["linear_attention"]},
        {"layer_types": ["linear_attention", "unknown"]},
    ]
    for overrides in invalid:
        with pytest.raises(ValueError):
            CloverMoeConfig(**overrides)


def test_initialization_missing_and_saved_slots(tmp_path):
    torch.manual_seed(763)
    config = _config("eager")
    model = CloverMoeModelLM(config).eval()
    layer = model.model.layers[0]
    initial_conv = layer.self_attn.conv.weight.detach().clone()
    assert torch.equal(layer.input_layernorm.weight, torch.zeros_like(layer.input_layernorm.weight))
    assert torch.equal(layer.self_attn.o_norm.weight, torch.ones_like(layer.self_attn.o_norm.weight))
    assert torch.equal(layer.self_attn.log_decay, torch.zeros_like(layer.self_attn.log_decay))
    assert torch.equal(layer.self_attn.decay_bias, torch.ones_like(layer.self_attn.decay_bias))
    assert torch.equal(layer.self_attn.conv_right_weight,
                       torch.zeros_like(layer.self_attn.conv_right_weight))
    assert torch.equal(layer.self_attn.bd_softmax_logit_scale,
                       torch.full_like(layer.self_attn.bd_softmax_logit_scale, 10.0))
    assert torch.equal(layer.self_attn.bd_softmax_history_bias,
                       torch.full_like(layer.self_attn.bd_softmax_history_bias, 5.0))
    assert torch.equal(layer.self_attn.bd_softmax_history_c,
                       torch.full_like(layer.self_attn.bd_softmax_history_c, 1.0))

    state = _load_tensors(FIXTURES / "eager.weights.safetensors")
    del state["model.layers.0.linear_attn.norm.weight"]
    decay_bias = state["model.layers.0.linear_attn.dt_bias"].fill_(0.375)
    save_file(state, tmp_path / "model.safetensors")
    shutil.copyfile(FIXTURES / "eager.json", tmp_path / "config.json")
    loaded = CloverMoeQModel.loader.from_pretrained(tmp_path, attn_implementation="eager")
    attention = loaded.model.layers[0].self_attn
    assert not torch.equal(attention.conv.weight, initial_conv)
    assert torch.equal(attention.o_norm.weight, torch.ones_like(attention.o_norm.weight))
    assert torch.equal(attention.decay_bias, decay_bias)


def test_left_padding_keeps_eager_attention_gradients_finite():
    model = _model("eager")
    ids = torch.tensor([[0, 3, 4]])
    mask = torch.tensor([[False, True, True]])
    inputs = model.get_input_embeddings()(ids).detach().requires_grad_()
    logits = model(inputs_embeds=inputs, attention_mask=mask, use_cache=False).logits
    logits[:, 1:].sum().backward()
    assert torch.isfinite(inputs.grad).all()


def test_direct_generation_disables_gradients():
    model = _model("eager")
    grad_states = []
    with model.lm_head.register_forward_hook(
        lambda *_: grad_states.append(torch.is_grad_enabled())
    ):
        model.generate(torch.tensor([[1, 3, 4]]), max_new_tokens=1)
    assert grad_states and not any(grad_states)


@pytest.mark.parametrize("as_dict", [True, False])
def test_generation_rejects_configured_token_constraints(as_dict):
    model = _model("eager")
    ids = torch.tensor([[1, 3, 4]])
    token = model.generate(ids, max_new_tokens=1)[0, -1].item()
    for options in (
        {"suppress_tokens": [token]},
        {"bad_words_ids": [[token]]},
        {"forced_eos_token_id": (token + 1) % model.config.vocab},
    ):
        config = options if as_dict else CloverGenerationConfig(**options)
        with pytest.raises(NotImplementedError):
            model.generate(ids, max_new_tokens=1, generation_config=config)


def test_generation_rejects_invalid_and_unsupported_settings():
    model = _model("eager")
    ids = torch.tensor([[1, 3, 4]])
    mask = torch.ones(1, 3, dtype=torch.bool)
    with pytest.raises(NotImplementedError):
        model.generate(ids, attention_mask=mask, max_new_tokens=2, use_cache=False)
    with pytest.raises(ValueError):
        model.generate(ids, attention_mask=mask, max_new_tokens=-1)
    with pytest.raises(ValueError):
        model.generate(ids, attention_mask=mask, max_new_tokens=29)
    with pytest.raises(ValueError):
        model.generate(ids, attention_mask=mask, max_new_tokens=2, block_size=3)
    with pytest.raises(ValueError):
        model.generate(ids, attention_mask=mask, max_new_tokens=2, threshold=1.1)
    with pytest.raises(ValueError):
        model.generate(ids, attention_mask=mask, max_new_tokens=2, top_p=0.0)
    with pytest.raises(ValueError):
        model.generate(ids, attention_mask=mask, max_new_tokens=2, do_sample=True, temperature=0.0)
    with pytest.raises(TypeError):
        model.generate(ids.max(), unsupported=True)


def test_chat_template_text_and_mask_mapping(tmp_path):
    chat = json.loads((FIXTURES / "chat.json").read_text())
    messages = chat["messages"]
    for case in chat["cases"]:
        text = CloverTokenizer.render_chat_template(
            messages,
            add_generation_prompt=True,
            enable_thinking=case["enable_thinking"],
        )
        assert text == case["text"]

    from tokenizers import AddedToken, Tokenizer
    from tokenizers.models import BPE

    backend = Tokenizer(BPE({"a": 0, "b": 1, "<|mask|>": 2, "<|endoftext|>": 3}, []))
    backend.add_special_tokens([AddedToken("<|mask|>", special=True, normalized=False)])
    backend.save(str(tmp_path / "tokenizer.json"))
    tokenizer = CloverMoeQModel.loader.load_tokenizer(tmp_path)
    text = "a<|mask|>b"
    assert tokenizer(text, add_special_tokens=False).input_ids == [0, 2, 1]
    assert tokenizer.encode(text, add_special_tokens=False) == [0, 2, 1]
    assert tokenizer.encode(
        text, add_special_tokens=False, truncation=True, max_length=2
    ) == [0, 2]
    encoded = tokenizer.encode(text, add_special_tokens=False, return_tensors="pt")
    assert encoded.tolist() == [[0, 2, 1]]


def test_full_release_inventory_digest_and_shape():
    release = json.loads((FIXTURES / "release.json").read_text())
    config = CloverMoeConfig(**release)
    with torch.device("meta"):
        model = CloverMoeModelLM(config)
    released = {
        _released_key(name, config.layer_types): list(value.shape)
        for name, value in model.state_dict().items()
    }
    assert len(released) == 813
    compact = json.dumps(
        released, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    assert hashlib.sha256(compact).hexdigest() == (
        "83aec171b2dd554972986c5f6a5a9c9d86a02163e4f209d25cfb6bc64b13c90a"
    )
    assert released["model.layers.0.linear_attn.conv_right_weight"] == [8192, 1, 3]
    assert released["model.layers.0.linear_attn.bd_softmax_logit_scale"] == [32]
    assert released["model.layers.0.mlp.experts.gate_up_proj"] == [256, 1024, 2048]
    assert released["model.layers.3.mlp.experts.down_proj"] == [256, 2048, 512]


def test_expert_defusing_preserves_row_order_and_plan_ownership():
    torch.manual_seed(7)
    config = _config("eager")
    model = CloverMoeModelLM(config).eval()
    assert model.model.layers[0].mlp.experts.is_transposed is False
    fused = {
        index: layer.mlp.experts.fused_gate_up.detach().clone()
        for index, layer in enumerate(model.model.layers)
    }
    down = {
        index: layer.mlp.experts.down.detach().clone()
        for index, layer in enumerate(model.model.layers)
    }
    assert _convert_model_with_defuser(
        CloverMoeQModel, model, cleanup_original=False
    )
    intermediates = config.moe_intermediate_size
    for index, layer in enumerate(model.model.layers):
        for expert in range(config.num_experts):
            gate = layer.get_submodule(
                f"mlp.experts.{expert}.gate"
            ).weight
            up = layer.get_submodule(f"mlp.experts.{expert}.up").weight
            down_proj = layer.get_submodule(
                f"mlp.experts.{expert}.down"
            ).weight
            assert torch.equal(gate, fused[index][expert, :intermediates])
            assert torch.equal(up, fused[index][expert, intermediates:])
            assert torch.equal(down_proj, down[index][expert])
    keys = set(model.state_dict())
    assert not any("gate_up_proj" in key or ".experts.down." in key for key in keys)

    plan = ModulePlan.from_tree(CloverMoeQModel.module_tree)
    declared = {
        name
        for block in CloverMoeQModel.simple_layer_modules(
            config, type("Quant", (), {"dynamic": None})()
        )
        for name in block
    }
    for layer in model.model.layers:
        for key in layer.state_dict():
            owner = key.rsplit(".", 1)[0]
            spec = plan.find(owner)
            assert spec is not None, key
            assert spec.quantize == (owner in declared), owner
            if not spec.quantize:
                assert "!" in spec.flags or spec.capture_only


def test_embedding_replacement_and_canonical_safetensors_roundtrip(tmp_path):
    model = _model("eager")
    keys_before = set(model.state_dict())
    old_embedding = model.model.token_embedding
    replacement = torch.nn.Embedding(
        model.config.vocab_size,
        model.config.hidden_size,
        padding_idx=model.config.pad_token_id,
    )
    model.set_input_embeddings(replacement)
    assert model.get_input_embeddings() is replacement
    assert model.model.token_embedding is replacement
    assert replacement.node_name == old_embedding.node_name == "token_embedding"
    assert replacement.node_path == old_embedding.node_path == ".text.token_embedding"
    assert model.model.layers[0].self_attn.fused_qkv.node_path == ".text.layer.0.attention.fused_qkv"
    assert set(model.state_dict()) == keys_before
    calls = {"old": 0, "new": 0}
    old_handle = old_embedding.register_forward_hook(
        lambda *args: calls.__setitem__("old", calls["old"] + 1)
    )
    new_handle = replacement.register_forward_hook(
        lambda *args: calls.__setitem__("new", calls["new"] + 1)
    )
    try:
        model(input_ids=torch.tensor([[1, 3]]), use_cache=False)
    finally:
        old_handle.remove()
        new_handle.remove()
    assert calls == {"old": 0, "new": 1}

    fresh = _model("eager")
    save_dir = tmp_path / "saved"
    fresh.save_pretrained(save_dir)
    with safe_open(save_dir / "model.safetensors", framework="pt", device="cpu") as handle:
        saved_keys = set(handle.keys())
    assert "model.token_embedding.weight" in saved_keys
    assert "model.layers.1.self_attn.q.weight" in saved_keys
    assert "model.layers.0.self_attn.conv_right_weight" in saved_keys
    assert "model.layers.0.self_attn.fused_qkv.weight" in saved_keys
    assert not any(".linear_attn." in key for key in saved_keys)
    assert "model.layers.1.self_attn.q_proj.weight" not in saved_keys
    loaded = CloverMoeQModel.loader.from_pretrained(
        save_dir, attn_implementation="eager"
    ).eval()
    assert set(loaded.state_dict()) == set(fresh.state_dict())
    for key, value in fresh.state_dict().items():
        assert torch.equal(loaded.state_dict()[key], value), key
    ids, mask, _ = _inputs()
    with torch.inference_mode():
        expected = fresh(input_ids=ids, attention_mask=mask, use_cache=False).logits
        actual = loaded(input_ids=ids, attention_mask=mask, use_cache=False).logits
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


def _write_released_layout(checkpoint):
    source = _load_tensors(FIXTURES / "eager.weights.safetensors")
    main = {}
    conv = {}
    scalars = {}
    for key, value in source.items():
        leaf = key.rsplit(".", 1)[-1]
        if leaf == "conv_right_weight":
            conv[key] = value
        elif leaf.startswith("bd_softmax_"):
            scalars[key] = value
        else:
            main[key] = value
    assert conv and scalars
    checkpoint.mkdir()
    shards = {
        "model-00001-of-00001.safetensors": main,
        "bd_gdn_conv_right_weight.safetensors": conv,
        "bd_gdn_softmax_scalars.safetensors": scalars,
    }
    for filename, tensors in shards.items():
        save_file(tensors, checkpoint / filename)
    weight_map = {key: filename for filename, tensors in shards.items() for key in tensors}
    (checkpoint / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    shutil.copyfile(FIXTURES / "eager.json", checkpoint / "config.json")
    return source


def test_indexed_sidecars_supply_preview_weights(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    source = _write_released_layout(checkpoint)
    loaded = CloverMoeQModel.loader.from_pretrained(
        checkpoint, attn_implementation="eager"
    ).eval()
    for suffix in ("conv_right_weight", "bd_softmax_logit_scale",
                   "bd_softmax_history_bias", "bd_softmax_history_c"):
        torch.testing.assert_close(
            loaded.get_parameter(f"model.layers.0.self_attn.{suffix}"),
            source[f"model.layers.0.linear_attn.{suffix}"],
            atol=0,
            rtol=0,
        )
    ids, mask, block = _inputs()
    with torch.inference_mode():
        prefix = loaded.commit(input_ids=ids[:, :3], attention_mask=mask[:, :3])
        preview = loaded.preview(input_ids=block, attention_mask=mask[:, 3:], cache=prefix.cache)
    _assert_close(preview.logits, _expected("eager")["preview.logits"], 1e-5)

    (checkpoint / "bd_gdn_softmax_scalars.safetensors").unlink()
    with pytest.raises(OSError, match="bd_gdn_softmax_scalars.safetensors"):
        CloverMoeQModel.loader.from_pretrained(
            checkpoint, attn_implementation="eager"
        )


def test_invalid_forward_inputs_and_cache_boundaries():
    model = _model("eager")
    ids, mask, block = _inputs()
    with pytest.raises(ValueError):
        model(input_ids=torch.empty(1, 0, dtype=torch.long))
    with pytest.raises(ValueError):
        model(input_ids=torch.tensor([[1, 2]]), attention_mask=torch.ones(1, 3))
    with pytest.raises(ValueError):
        model(input_ids=torch.tensor([[1.0, 2.0]]))
    with pytest.raises(ValueError):
        model(input_ids=torch.tensor([[41, 2]]))
    with pytest.raises(ValueError):
        model(
            input_ids=torch.tensor([[1, 2]]),
            attention_mask=torch.tensor([[1, 2]]),
        )
    with pytest.raises(ValueError):
        model(
            input_ids=torch.tensor([[1, 2]]),
            position_ids=torch.tensor([[0, 32]]),
        )
    with pytest.raises(TypeError):
        model(input_ids=torch.tensor([[1, 2]]), cache=object())
    with pytest.raises(TypeError):
        model(input_ids=torch.tensor([[1, 2]]), unsupported=True)
    empty_cache = CloverCache(model.config)
    with pytest.raises(TypeError):
        model(
            input_ids=torch.tensor([[1, 2]]),
            attention_mask=torch.ones(1, 2),
            past_key_values=empty_cache,
            cache=empty_cache,
        )
    with pytest.raises(ValueError):
        model(
            input_ids=torch.tensor([[2]]),
            attention_mask=torch.ones(1, 1),
            inputs_embeds=torch.zeros(1, 1, model.config.hidden_size),
        )
    with pytest.raises(NotImplementedError):
        model(
            input_ids=torch.tensor([[2]]),
            attention_mask=torch.ones(1, 1),
            labels=torch.tensor([[2]]),
        )
    with pytest.raises(NotImplementedError):
        model.preview(
            input_ids=torch.tensor([[2]]),
            attention_mask=torch.ones(1, 1),
            labels=torch.tensor([[2]]),
        )
    with pytest.raises(ValueError):
        model(input_ids=None, inputs_embeds=None)
    with pytest.raises(ValueError):
        model(
            input_ids=torch.tensor([[2]]),
            attention_mask=torch.ones(1, 1),
            inputs_embeds=torch.zeros(1, 1, model.config.hidden_size),
        )
    with pytest.raises(TypeError, match="cache must be a CloverCache"):
        model(
            input_ids=torch.tensor([[2]]),
            attention_mask=torch.ones(1, 1),
            cache="bad",
        )

    prefix = model.commit(
        input_ids=ids[:, :3], attention_mask=mask[:, :3], use_cache=True
    )
    assert prefix.past_key_values is prefix.cache
    with pytest.raises((TypeError, ValueError)):
        model.preview(
            input_ids=block[:1],
            attention_mask=mask[:1, -4:],
            cache=prefix.cache,
            use_cache=True,
        )
    bad_mask = mask.clone()
    bad_mask[0, 0] = ~bad_mask[0, 0]
    with pytest.raises(ValueError, match="cached prefix mask changed"):
        model.commit(
            input_ids=ids[:, 3:],
            attention_mask=bad_mask,
            cache=prefix.cache,
            use_cache=True,
        )
    with pytest.raises(ValueError, match="preview time"):
        bad_block = torch.tensor([[40, 12, 40]])
        model.preview(
            input_ids=bad_block,
            attention_mask=torch.ones_like(bad_block, dtype=torch.bool),
            use_cache=True,
        )
    no_cache = model.preview(
        input_ids=block,
        attention_mask=mask[:, -4:],
        cache=prefix.cache,
        use_cache=False,
    )
    assert no_cache.cache is None


def test_router_ties_and_coreset_restriction_preview_only():
    config = _config("sdpa")
    block = CloverMoEBlock(config).eval()

    class Recorder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.indices = None
            self.weights = None

        def forward(self, hidden_states, top_k_index, top_k_weights):
            self.indices = top_k_index.clone()
            self.weights = top_k_weights.clone()
            return torch.zeros_like(hidden_states)

    recorder = Recorder()
    block.experts = recorder
    with torch.no_grad():
        block.router.weight.zero_()
    hidden = torch.zeros(1, 2, config.hidden_size)
    mask = torch.ones(1, 2, dtype=torch.bool)
    block(hidden, mask, preview=False)
    assert recorder.indices.tolist() == [[0, 1], [0, 1]]
    assert torch.allclose(recorder.weights, torch.full_like(recorder.weights, 0.5))

    with torch.no_grad():
        block.router.weight.zero_()
        block.router.weight[:, 0] = torch.tensor([5.0, 4.0, 0.0, 0.0, 0.0])
        block.router.weight[:, 1] = torch.tensor([0.0, 0.0, 5.0, 4.0, 0.0])
    hidden = torch.zeros(1, 2, config.hidden_size)
    hidden[0, 0, 0] = 1.0
    hidden[0, 1, 1] = 1.0
    block(hidden, mask, preview=False)
    assert recorder.indices.tolist() == [[0, 1], [2, 3]]
    block(hidden, mask, preview=True)
    assert recorder.indices.tolist() == [[0, 2], [2, 0]]

    logits = torch.tensor(
        [[5.0, 4.0, 0.0, 0.0, 0.0], [0.0, 0.0, 5.0, 4.0, 0.0]]
    )
    restricted = block._restrict_coreset(
        logits.reshape(-1), mask, 1, 2, 5
    ).reshape(2, 5)
    assert torch.isneginf(restricted[0, 1])
    assert torch.isneginf(restricted[0, 3])
    assert torch.isneginf(restricted[1, 1])
    assert torch.isneginf(restricted[1, 3])
    assert torch.equal(restricted[0, 0], logits[0, 0])
    assert torch.equal(restricted[0, 2], logits[0, 2])
    assert torch.equal(restricted[1, 0], logits[1, 0])
    assert torch.equal(restricted[1, 2], logits[1, 2])

    invalid = torch.tensor([[True, False]])
    partial = block._restrict_coreset(
        logits.reshape(-1), invalid, 1, 2, 5
    ).reshape(2, 5)
    assert torch.equal(partial[1], logits[1])
    assert torch.isneginf(partial[0, 1:]).all()
    assert torch.equal(partial[0, 0], logits[0, 0])


def test_integrated_gptq_calibration_pack_save_reload_and_generate(tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    from gptqmodel import BACKEND, CalibrationConfig, GPTQModel
    from gptqmodel.quantization.config import GPTQConfig

    source = tmp_path / "source"
    released_weights = _write_released_layout(source)
    vocab = {f"t{index}": index for index in range(41)}
    vocab.update({"hello": 10, "world": 11})
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            WordLevel(vocab, unk_token="t3")
        ),
        pad_token="t0",
        bos_token="t1",
        eos_token="t2",
        unk_token="t3",
    )
    tokenizer.save_pretrained(source)
    config = GPTQConfig(
        bits=4,
        group_size=-1,
        device="cpu",
        offload_to_disk=True,
        offload_to_disk_path=str(tmp_path / "offload"),
    )
    wrapper = GPTQModel.load(
        str(source),
        tokenizer=tokenizer,
        quantize_config=config,
        backend=BACKEND.TORCH,
        dtype=torch.float16,
        attn_implementation="eager",
    )
    assert wrapper.checkpoint_source is not None
    ids = torch.tensor([[0, 1, 3, 4, 5, 6, 7]])
    mask = torch.ones_like(ids, dtype=torch.bool)
    wrapper.quantize(
        CalibrationConfig(
            dataset=[
                {
                    "input_ids": ids[0].tolist(),
                    "attention_mask": [1] * 7,
                }
            ],
            min_length=1,
        ),
        backend=BACKEND.TORCH,
    )
    with torch.inference_mode():
        first = wrapper.model(
            input_ids=ids, attention_mask=mask, use_cache=False
        ).logits
    for suffix in ("conv_right_weight", "bd_softmax_logit_scale",
                   "bd_softmax_history_bias", "bd_softmax_history_c"):
        actual = wrapper.model.get_parameter(f"model.layers.0.self_attn.{suffix}")
        expected = released_weights[f"model.layers.0.linear_attn.{suffix}"].to(actual.dtype)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    destination = tmp_path / "packed"
    wrapper.save(str(destination))
    restored = GPTQModel.load(
        str(destination),
        tokenizer=tokenizer,
        device="cpu",
        dtype=torch.float16,
        backend=BACKEND.TORCH,
        attn_implementation="eager",
    )
    with torch.inference_mode():
        second = restored.model(
            input_ids=ids, attention_mask=mask, use_cache=False
        ).logits
    torch.testing.assert_close(first, second, atol=0, rtol=0)
    assert first.shape == (1, 7, 41)
    assert torch.isfinite(first).all()
    generated = restored.generate(
        torch.tensor([[1, 3, 4]]),
        attention_mask=torch.ones(1, 3, dtype=torch.bool),
        max_new_tokens=4,
        eos_token_id=[],
        pad_token_id=0,
    )
    assert generated.shape == (1, 7)
    with torch.inference_mode():
        logits = restored.model(
            input_ids=generated,
            attention_mask=torch.ones_like(generated, dtype=torch.bool),
            use_cache=False,
        ).logits
    assert torch.isfinite(logits).all()
