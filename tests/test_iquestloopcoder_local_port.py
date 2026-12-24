# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Independent parity and checkpoint-contract tests for iquestloopcoder."""

import hashlib
import json

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch.nn import functional as F

from gptqmodel.models.definitions.iquestloopcoder import (
    IQuestLoopCoderQModel,
    iquestloopcoder_checkpoint_key_for_load,
)
from gptqmodel.models.local import LocalModelLoader
from gptqmodel.models.ports.iquestloopcoder import (
    IQuestLoopCoderCache,
    IQuestLoopCoderConfig,
    IQuestLoopCoderForCausalLM,
)
from gptqmodel_torch.calibration import calibration_plan
from gptqmodel_torch.iquestloopcoder_calibration import _traverse
from gptqmodel_torch.llama import decoder_class
from gptqmodel_torch.tokenization._tokenizer_classes import tokenizer_class_from_name


@pytest.fixture(autouse=True)
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def tiny_config(**kwargs):
    args = {
        "vocab_size": 32,
        "hidden_size": 32,
        "intermediate_size": 48,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "max_position_embeddings": 32,
        "loop_num": 2,
        "loop_window_size": 4,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    args.update(kwargs)
    return IQuestLoopCoderConfig(**args)


def tiny_model(**kwargs):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(41)
        model = IQuestLoopCoderForCausalLM(tiny_config(**kwargs)).eval()
        with torch.no_grad():
            for name, param in model.named_parameters():
                if "layernorm" in name or name == "model.norm.weight":
                    param.uniform_(0.7, 1.3)
                else:
                    param.normal_(0, 0.1)
            model.lm_head.weight.normal_(0, 0.1)
    return model


@pytest.fixture(params=["eager", "sdpa", "standalone"])
def decoder(request):
    model = tiny_model(attn_implementation="eager" if request.param == "standalone" else request.param)
    if request.param != "standalone":
        return model
    config = model.config.to_dict()
    standalone = decoder_class(config)(config).eval()
    standalone.load_state_dict(model.state_dict(), strict=True)
    return standalone


def oracle(model, ids, mask=None, positions=None):
    """Independent float64 equations for both loop passes."""
    config = model.config
    state = {name: value.detach().double() for name, value in model.state_dict().items()}
    hidden = F.embedding(ids, state["model.token_embedding.weight"])
    batch, length = ids.shape
    if positions is None:
        positions = torch.arange(length).expand(batch, -1)
    inv = config.rope_parameters["rope_theta"] ** (
        -torch.arange(0, config.head_dim, 2).double() / config.head_dim
    )
    angles = positions.double()[..., None] * inv
    angles = torch.cat((angles, angles), dim=-1)[:, None]
    cos, sin = angles.cos(), angles.sin()

    def norm(value, prefix):
        return value * torch.rsqrt(
            value.square().mean(-1, keepdim=True) + config.rms_norm_eps
        ) * state[prefix + ".weight"]

    def linear(value, prefix):
        return F.linear(value, state[prefix + ".weight"])

    def rotate(value):
        half = value.shape[-1] // 2
        return value * cos + torch.cat((-value[..., half:], value[..., :half]), -1) * sin

    rows = torch.arange(length)[:, None]
    cols = torch.arange(length)[None, :]
    causal = (cols <= rows)[None, None].expand(batch, 1, -1, -1)
    bias = None
    if mask is not None:
        if mask.ndim == 2:
            causal = causal & mask[:, None, None, :].bool()
        else:
            causal = causal & (mask > torch.finfo(mask.dtype).min)
            bias = mask.double()

    def probabilities(scores, allowed):
        if bias is not None:
            scores = scores + bias
        return scores.masked_fill(~allowed, torch.finfo(torch.float64).min).softmax(-1)

    first_keys, first_values = [], []
    for layer in range(config.num_hidden_layers):
        prefix = f"model.layers.{layer}."
        normed = norm(hidden, prefix + "input_layernorm")
        query = (
            linear(normed, prefix + "self_attn.q")
            .view(batch, length, config.num_attention_heads, config.head_dim)
            .transpose(1, 2)
        )
        key = (
            linear(normed, prefix + "self_attn.k")
            .view(batch, length, config.num_key_value_heads, config.head_dim)
            .transpose(1, 2)
        )
        value = (
            linear(normed, prefix + "self_attn.v")
            .view(batch, length, config.num_key_value_heads, config.head_dim)
            .transpose(1, 2)
        )
        query, key = rotate(query), rotate(key)
        first_keys.append(key)
        first_values.append(value)
        repeated_key = key.repeat_interleave(
            config.num_attention_heads // config.num_key_value_heads, 1
        )
        repeated_value = value.repeat_interleave(
            config.num_attention_heads // config.num_key_value_heads, 1
        )
        scores = (query @ repeated_key.transpose(-1, -2)) / config.head_dim**0.5
        probs = probabilities(scores, causal)
        context = (probs @ repeated_value).transpose(1, 2).reshape(batch, length, -1)
        hidden = hidden + linear(context, prefix + "self_attn.out")
        hidden = hidden + linear(
            F.silu(linear(norm(hidden, prefix + "post_attention_layernorm"), prefix + "mlp.gate"))
            * linear(norm(hidden, prefix + "post_attention_layernorm"), prefix + "mlp.up"),
            prefix + "mlp.down",
        )

    second_keys, second_values = [], []
    for layer in range(config.num_hidden_layers):
        prefix = f"model.layers.{layer}."
        normed = norm(hidden, prefix + "input_layernorm")
        query = (
            linear(normed, prefix + "self_attn.q")
            .view(batch, length, config.num_attention_heads, config.head_dim)
            .transpose(1, 2)
        )
        key = (
            linear(normed, prefix + "self_attn.k")
            .view(batch, length, config.num_key_value_heads, config.head_dim)
            .transpose(1, 2)
        )
        value = (
            linear(normed, prefix + "self_attn.v")
            .view(batch, length, config.num_key_value_heads, config.head_dim)
            .transpose(1, 2)
        )
        query, key = rotate(query), rotate(key)
        second_keys.append(key)
        second_values.append(value)
        groups = config.num_attention_heads // config.num_key_value_heads
        local = causal & ((rows - cols) < config.loop_window_size)[None, None]

        def attend(k, v, allowed):
            k = k.repeat_interleave(groups, 1)
            v = v.repeat_interleave(groups, 1)
            scores = (query @ k.transpose(-1, -2)) / config.head_dim**0.5
            return probabilities(scores, allowed) @ v

        global_context = attend(first_keys[layer], first_values[layer], causal)
        local_context = attend(key, value, local)
        gate = torch.sigmoid(
            (query * state[prefix + "self_attn.query_gate.weight"][None, :, None, :]).sum(-1)
            + state[prefix + "self_attn.query_gate.bias"][None, :, None]
        )[..., None]
        mixed = (gate * global_context + (1.0 - gate) * local_context).transpose(1, 2).reshape(batch, length, -1)
        hidden = hidden + linear(mixed, prefix + "self_attn.out")
        hidden = hidden + linear(
            F.silu(linear(norm(hidden, prefix + "post_attention_layernorm"), prefix + "mlp.gate"))
            * linear(norm(hidden, prefix + "post_attention_layernorm"), prefix + "mlp.up"),
            prefix + "mlp.down",
        )
    hidden = norm(hidden, "model.norm")
    return linear(hidden, "lm_head")


def test_config_defaults_validation_and_rope_normalization():
    config = IQuestLoopCoderConfig()
    assert config.model_type == "iquestloopcoder"
    assert (config.vocab_size, config.hidden_size, config.intermediate_size) == (76800, 5120, 27648)
    assert (config.num_hidden_layers, config.num_attention_heads, config.num_key_value_heads) == (80, 40, 8)
    assert (config.head_dim, config.max_position_embeddings, config.loop_num, config.loop_window_size) == (
        128, 8192, 2, 64
    )
    assert config.eos_token_id == 2
    assert config.pad_token_id is None
    assert config.rope_parameters == {
        "rope_type": "default", "rope_theta": 500000.0, "partial_rotary_factor": 1.0
    }
    released = IQuestLoopCoderConfig(
        vocab_size=76800, hidden_size=5120, intermediate_size=27648, num_hidden_layers=80,
        num_attention_heads=40, num_key_value_heads=8, head_dim=128, max_position_embeddings=131072,
        eos_token_id=[2, 75864, 75869], rope_theta=500000, tie_word_embeddings=False,
    )
    assert released.eos_token_id == [2, 75864, 75869]
    assert released.rope_parameters["rope_theta"] == 500000.0
    for kwargs in (
        {"attention_bias": True},
        {"mlp_bias": True},
        {"tie_word_embeddings": True},
        {"loop_num": 0},
        {"loop_window_size": 0},
        {"hidden_act": "unsupported"},
        {"rope_scaling": {"rope_type": "linear", "factor": 2.0}},
    ):
        with pytest.raises(ValueError):
            tiny_config(**kwargs)


def test_meta_inventory_matches_released_shapes():
    config = IQuestLoopCoderConfig(
        vocab_size=76800, hidden_size=5120, intermediate_size=27648, num_hidden_layers=80,
        num_attention_heads=40, num_key_value_heads=8, head_dim=128, max_position_embeddings=131072,
        eos_token_id=[2, 75864, 75869],
    )
    with torch.device("meta"):
        model = IQuestLoopCoderForCausalLM(config)
    state = model.state_dict()
    assert len(state) == 883
    # Sorted keys from the pinned release's model.safetensors.index.json.
    released_keys = "".join(f"{key}\n" for key in sorted(released_state_dict(model)))
    assert hashlib.sha256(released_keys.encode()).hexdigest() == (
        "bf0fa1991e28f8eec3181fd09d19dd95d15929ed2257aa616bfe5efa9be5b645"
    )
    assert tuple(state["model.token_embedding.weight"].shape) == (76800, 5120)
    assert tuple(state["model.layers.0.self_attn.k.weight"].shape) == (1024, 5120)
    assert tuple(state["model.layers.79.self_attn.query_gate.weight"].shape) == (40, 128)
    assert tuple(state["model.layers.40.self_attn.query_gate.bias"].shape) == (40,)
    assert tuple(state["lm_head.weight"].shape) == (76800, 5120)
    assert model.lm_head.weight is not model.model.token_embedding.weight


@pytest.mark.parametrize("backend", ["eager", "sdpa"])
def test_tiny_matches_independent_two_pass_equations(backend):
    model = tiny_model(attn_implementation=backend)
    ids = torch.tensor([[4, 5, 6, 7, 8, 9, 3], [9, 7, 8, 6, 5, 4, 2]])
    with torch.inference_mode():
        expected = oracle(model, ids)
        actual = model(ids, use_cache=False).logits
    torch.testing.assert_close(actual.double(), expected, atol=2e-4, rtol=2e-4)


def test_cacheless_matches_cached_prefill_and_decode():
    model = tiny_model()
    ids = torch.tensor([[4, 5, 6, 7, 8, 9, 3, 2], [9, 7, 8, 6, 5, 4, 2, 1]])
    with torch.inference_mode():
        cacheless = model(ids, use_cache=False).logits
        prefill = model(ids[:, :5], use_cache=True)
        torch.testing.assert_close(prefill.logits, cacheless[:, :5], atol=2e-6, rtol=2e-6)
        cache = prefill.past_key_values
        assert isinstance(cache, IQuestLoopCoderCache)
        for step in range(5, 8):
            output = model(ids[:, step:step + 1], cache=cache, use_cache=True)
            torch.testing.assert_close(output.logits[:, -1], cacheless[:, step], atol=2e-6, rtol=2e-6)
            cache = output.past_key_values
        assert cache.get_seq_length() == 8


@pytest.mark.parametrize("length", [4, 5, 8])
def test_local_window_boundaries_and_finite_early_logits(length):
    model = tiny_model(loop_window_size=4)
    ids = torch.arange(length, dtype=torch.long)[None] + 3
    with torch.inference_mode():
        logits = model(ids, use_cache=False).logits
    assert torch.isfinite(logits).all()
    expected = oracle(model, ids)
    torch.testing.assert_close(logits.double(), expected, atol=2e-4, rtol=2e-4)


def test_padded_batch_respects_padding_and_positions():
    model = tiny_model()
    ids = torch.tensor([[3, 4, 5, 6, 7, 8], [2, 3, 4, 5, 0, 0]])
    mask = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0]])
    positions = torch.tensor([[0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 2, 2]])
    with torch.inference_mode():
        actual = model(ids, attention_mask=mask, position_ids=positions, use_cache=False).logits
    expected = oracle(model, ids, mask=mask, positions=positions)
    torch.testing.assert_close(actual.double(), expected, atol=2e-4, rtol=2e-4)


def test_prepared_mask_preserves_local_window_and_attention_bias(decoder):
    ids = torch.tensor([[4, 5, 6, 7, 8, 9, 3, 2]])
    positions = torch.arange(ids.size(1))
    blocked = (positions[None, :] > positions[:, None]) | (positions[None, :] == 1)
    bias = (-0.25 * positions).expand(ids.size(1), -1)
    mask = bias.masked_fill(blocked, torch.finfo(bias.dtype).min)[None, None]
    with torch.inference_mode():
        expected = oracle(tiny_model(), ids, mask=mask)
        prefix = decoder(ids[:, :5], attention_mask=mask[..., :5, :5], use_cache=True)
        suffix = decoder(ids[:, 5:], attention_mask=mask[..., 5:, :], cache=prefix.cache, use_cache=True)
    torch.testing.assert_close(prefix.logits.double(), expected[:, :5], atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(suffix.logits.double(), expected[:, 5:], atol=2e-6, rtol=2e-6)


def test_prepared_mask_handles_fully_masked_left_padding(decoder):
    ids = torch.tensor([[0, 0, 4, 5, 6, 7]])
    positions = torch.arange(ids.size(-1))
    allowed = (positions >= 2) & (positions[None, :] <= positions[:, None])
    full_mask = torch.zeros((1, 1, *allowed.shape)).masked_fill(~allowed, float("-inf"))
    padding = ids.ne(0)
    with torch.inference_mode():
        reference = decoder(ids, attention_mask=padding, use_cache=False).logits
        actual = decoder(ids, attention_mask=full_mask, use_cache=False).logits
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual[:, 2:], reference[:, 2:], atol=2e-6, rtol=2e-6)


def test_cache_rollback_restores_local_history_after_window():
    model = tiny_model()
    prefix = torch.tensor([[4, 5, 6, 7, 8, 9]])
    draft = torch.tensor([[12, 13, 14]])
    next_token = torch.tensor([[11]])
    with torch.inference_mode():
        expected = model(torch.cat((prefix, next_token), dim=-1), use_cache=False).logits[:, -1:]
        cache = model(prefix, use_cache=True).cache
        with pytest.raises(RuntimeError, match="discarded local history"):
            cache.crop(-1)
        assert cache.get_seq_length() == prefix.size(1)
        cache.activate_past_recording()
        model(draft, cache=cache, use_cache=True)
        cache.crop(-draft.size(1))
        assert cache.get_seq_length() == prefix.size(1)
        for layer_idx in range(model.config.num_hidden_layers):
            key, value = cache.local_key_value(layer_idx, 1)
            assert key.size(-2) == model.config.loop_window_size - 1
            assert key.untyped_storage().nbytes() == key.numel() * key.element_size()
            assert value.untyped_storage().nbytes() == value.numel() * value.element_size()
        actual = model(next_token, cache=cache, use_cache=True).logits
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("use_reentrant", [False, True])
def test_activation_checkpointing_matches_normal_forward_and_gradients(use_reentrant):
    model = tiny_model().train()
    checkpointed = tiny_model().train()
    checkpointed.gradient_checkpointing_enable({"use_reentrant": use_reentrant})
    ids = torch.tensor([[4, 5, 6, 7, 8, 9]])
    expected = model(ids, labels=ids, use_cache=False)
    actual = checkpointed(ids, labels=ids, use_cache=False)
    torch.testing.assert_close(actual.logits, expected.logits)
    expected.loss.backward()
    actual.loss.backward()
    for (name, weight), (_, other) in zip(model.named_parameters(), checkpointed.named_parameters(), strict=True):
        assert weight.grad is not None, name
        torch.testing.assert_close(other.grad, weight.grad, msg=name)


@pytest.mark.parametrize("num_beams", [1, 3])
def test_generate_cached_matches_cacheless_after_local_window(num_beams):
    model = tiny_model()
    ids = torch.tensor([[4, 5, 6, 7, 8, 9]])
    options = {"max_new_tokens": 4, "num_beams": num_beams, "eos_token_id": None}
    reference = model.generate(ids, use_cache=False, **options)
    actual = model.generate(ids, use_cache=True, **options)
    assert actual.shape[-1] == ids.shape[-1] + 4
    assert torch.equal(actual, reference)


def test_query_gate_initializes_only_missing_checkpoint_slots(tmp_path):
    model = tiny_model()
    saved = model.state_dict()
    prefix = "model.layers.0.self_attn.query_gate."
    weight = saved.pop(prefix + "weight")
    assert not torch.equal(weight, torch.zeros_like(weight))
    model.config.save_pretrained(tmp_path)
    save_file(saved, tmp_path / "model.safetensors")
    loaded = IQuestLoopCoderQModel.loader.from_pretrained(tmp_path, dtype=torch.float32)
    gate = loaded.model.layers[0].self_attn.query_gate
    torch.testing.assert_close(gate.weight, torch.zeros_like(gate.weight), atol=0, rtol=0)
    torch.testing.assert_close(gate.bias, saved[prefix + "bias"], atol=0, rtol=0)


def test_eager_attentions_are_recorded_for_both_passes():
    model = tiny_model(attn_implementation="eager")
    ids = torch.tensor([[4, 5, 6, 7, 8, 9]])
    with torch.inference_mode():
        step = model(ids[:, :-1], use_cache=True)
        result = model(ids[:, -1:], cache=step.cache, use_cache=True, output_attentions=True)
    assert len(result.attentions) == 2 * model.config.num_hidden_layers
    for weights in result.attentions:
        assert weights.shape == (1, model.config.num_attention_heads, 1, ids.size(1))
        torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights[..., 0]))


def test_query_gate_is_per_head_and_only_affects_second_pass():
    model = tiny_model()
    ids = torch.tensor([[4, 5, 6, 7, 8, 9]])
    with torch.inference_mode():
        baseline = model(ids, use_cache=False, output_hidden_states=True)
        changed = tiny_model()
        changed.load_state_dict(model.state_dict())
        changed.model.layers[0].self_attn.query_gate.bias.add_(3.0)
        updated = changed(ids, use_cache=False, output_hidden_states=True)
    torch.testing.assert_close(
        baseline.hidden_states[1], updated.hidden_states[1], atol=0, rtol=0
    )
    assert not torch.allclose(baseline.logits, updated.logits)


def released_state_dict(model):
    """Describe the checkpoint's source keys independently of the load mapping."""
    state = model.state_dict()
    released = {
        "model.embed_tokens.weight": state["model.token_embedding.weight"],
        "model.norm.weight": state["model.norm.weight"],
        "lm_head.weight": state["lm_head.weight"],
    }
    projections = (
        ("self_attn.q_proj", "self_attn.q"),
        ("self_attn.k_proj", "self_attn.k"),
        ("self_attn.v_proj", "self_attn.v"),
        ("self_attn.o_proj", "self_attn.out"),
        ("mlp.gate_proj", "mlp.gate"),
        ("mlp.up_proj", "mlp.up"),
        ("mlp.down_proj", "mlp.down"),
        ("input_layernorm", "input_layernorm"),
        ("post_attention_layernorm", "post_attention_layernorm"),
    )
    for index in range(model.config.num_hidden_layers):
        layer_prefix = f"model.layers.{index}."
        gate_prefix = f"model.gate_projections.{index}."
        for source, runtime in projections:
            released[f"{layer_prefix}{source}.weight"] = state[f"{layer_prefix}{runtime}.weight"]
        for leaf in ("weight", "bias"):
            released[gate_prefix + leaf] = state[layer_prefix + "self_attn.query_gate." + leaf]
    return released


def test_checkpoint_mapping_accepts_released_and_canonical_paths():
    model = tiny_model()
    targets = model.state_dict()
    for source, value in released_state_dict(model).items():
        target = iquestloopcoder_checkpoint_key_for_load(source)
        torch.testing.assert_close(targets[target], value, atol=0, rtol=0)
        assert iquestloopcoder_checkpoint_key_for_load(target) == target


def test_module_node_identity_survives_embedding_replacement():
    model = tiny_model()
    q = model.model.layers[0].self_attn.q
    assert (q.node_name, q.node_path) == ("q", ".text.layer.0.attention.q")
    old_embedding = model.get_input_embeddings()
    expected_keys = set(model.state_dict())
    replacement = torch.nn.Embedding(model.config.vocab_size, model.config.hidden_size)
    model.set_input_embeddings(replacement)
    assert model.get_input_embeddings() is replacement
    assert model.model.token_embedding is replacement
    assert set(model.state_dict()) == expected_keys
    assert (replacement.node_name, replacement.node_path) == ("token_embedding", ".text.token_embedding")
    assert replacement.node_path == old_embedding.node_path
    ids = torch.tensor([[3, 4, 5]])
    with torch.inference_mode():
        expected = model(inputs_embeds=replacement(ids), use_cache=False).logits
        actual = model(ids, use_cache=False).logits
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_definition_owns_loader_without_checkpoint_python():
    assert isinstance(IQuestLoopCoderQModel.loader, LocalModelLoader)
    assert not IQuestLoopCoderQModel.require_trust_remote_code
    assert IQuestLoopCoderQModel.fusable is None
    assert IQuestLoopCoderQModel.looped_capture_device == "cpu"
    assert IQuestLoopCoderQModel.checkpoint_key_for_load(
        "model.gate_projections.2.weight"
    ) == "model.layers.2.self_attn.query_gate.weight"
    tokenizer = tokenizer_class_from_name("IQuestCoderTokenizer")
    assert tokenizer is not None
    assert tokenizer.__name__ == "TokenizersBackend"


def test_loader_reads_released_checkpoint_names_without_checkpoint_python(tmp_path):
    model = tiny_model()
    config = model.config.to_dict()
    config["architectures"] = ["IQuestLoopCoderForCausalLM"]
    config["model_type"] = "iquestloopcoder"
    (tmp_path / "config.json").write_text(json.dumps(config))
    released = released_state_dict(model)
    assert "model.gate_projections.0.weight" in released
    assert "model.layers.0.self_attn.q_proj.weight" in released
    save_file(released, tmp_path / "model.safetensors")
    loaded = IQuestLoopCoderQModel.loader.from_pretrained(
        tmp_path, dtype=torch.float32
    ).eval()
    for name, tensor in model.state_dict().items():
        assert torch.equal(loaded.state_dict()[name], tensor), name


def test_lazy_loader_materializes_released_query_gate_weights(tmp_path):
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    from gptqmodel import BACKEND, CalibrationConfig, GPTQModel
    from gptqmodel.quantization import QuantizeConfig

    source = tmp_path / "source"
    source.mkdir()
    model = tiny_model().half()
    config = model.config.to_dict()
    config["architectures"] = ["IQuestLoopCoderForCausalLM"]
    config["model_type"] = "iquestloopcoder"
    (source / "config.json").write_text(json.dumps(config))
    released = released_state_dict(model)
    save_file(released, source / "model.safetensors")
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            models.WordLevel({str(i): i for i in range(32)}, unk_token="0")
        ),
        unk_token="0",
        pad_token="0",
        bos_token="1",
        eos_token="2",
    )
    tokenizer.save_pretrained(source)
    tokenizer_config = json.loads((source / "tokenizer_config.json").read_text())
    tokenizer_config["tokenizer_class"] = "IQuestCoderTokenizer"
    tokenizer_config["auto_map"] = {
        "AutoTokenizer": ["tokenization_iquestcoder.IQuestCoderTokenizer", None]
    }
    (source / "tokenizer_config.json").write_text(json.dumps(tokenizer_config))

    wrapper = GPTQModel.load(
        str(source),
        quantize_config=QuantizeConfig(
            bits=4, group_size=16, offload_to_disk_path=str(tmp_path / "offload")
        ),
        backend=BACKEND.TORCH,
        dtype=torch.float16,
    )
    ids = torch.tensor([[3, 4, 5, 6, 7, 8]])
    wrapper.quantize(
        CalibrationConfig(
            dataset=[{"input_ids": ids, "attention_mask": torch.ones_like(ids)}],
            min_length=1,
        ),
        backend=BACKEND.TORCH,
    )
    gate = wrapper.model.model.layers[0].self_attn.query_gate
    torch.testing.assert_close(gate.weight, released["model.gate_projections.0.weight"], atol=0, rtol=0)
    torch.testing.assert_close(gate.bias, released["model.gate_projections.0.bias"], atol=0, rtol=0)
    wrapper.model.to("cpu")
    with torch.inference_mode():
        logits = wrapper.model(ids, use_cache=False).logits
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize("loop_num", [1, 2])
def test_standalone_matches_integrated_and_uses_custom_cache(loop_num):
    model = tiny_model(loop_num=loop_num)
    config = model.config.to_dict()
    config["model_type"] = "iquestloopcoder"
    standalone = decoder_class(config)(config).eval()
    standalone.load_state_dict(model.state_dict(), strict=True)
    ids = torch.tensor([[4, 5, 6, 7, 8, 9, 3]])
    with torch.inference_mode():
        expected = model(ids, use_cache=False).logits
        actual = standalone(ids, use_cache=False).logits
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
        prefill = standalone(ids[:, :5], use_cache=True)
        torch.testing.assert_close(prefill.logits, expected[:, :5], atol=2e-6, rtol=2e-6)
        step = standalone(ids[:, 5:6], cache=prefill.cache, use_cache=True)
        torch.testing.assert_close(step.logits, expected[:, 5:6], atol=2e-6, rtol=2e-6)


def test_calibration_visits_every_physical_layer_on_both_passes():
    model = tiny_model()
    config = model.config.to_dict()
    config["model_type"] = "iquestloopcoder"
    standalone = decoder_class(config)(config).eval()
    ids = torch.tensor([[4, 5, 6, 7, 8, 9, 3, 2]])
    hidden = standalone.embed(ids)
    replay = type(
        "Replay",
        (),
        {
            "decoder": standalone,
            "layers": list(standalone.model.layers),
            "hidden": [hidden],
            "positions": [torch.arange(ids.size(1))[None]],
        },
    )()
    visits = []
    _traverse(replay, lambda index, *_context: visits.append(index))
    assert visits == [0, 1, 0, 1]
    assert calibration_plan("iquestloopcoder") is not None


@pytest.mark.parametrize("loop_num", [1, 2])
def test_standalone_calibrated_export_accepts_released_weights_and_writes_canonical_keys(tmp_path, loop_num):
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import quantize_checkpoint

    model = tiny_model(loop_num=loop_num)
    source = tmp_path / "released"
    model.config.save_pretrained(source)
    released = released_state_dict(model)
    save_file(released, source / "model.safetensors")
    target = quantize_checkpoint(
        source,
        tmp_path / "packed",
        group_size=16,
        checkpoint_format="gptq_v2",
        calibration_data=[[4, 5, 6, 7, 8, 9, 3], [6, 2, 5, 8, 4]],
    )
    quant_config = json.loads((target / "quantize_config.json").read_text())
    assert quant_config["true_sequential"] == (loop_num == 1)
    with safe_open(target / "model.safetensors", framework="pt") as checkpoint:
        keys = set(checkpoint.keys())
        assert len([key for key in keys if key.endswith(".qweight")]) == 14
        assert "model.layers.0.self_attn.q.qweight" in keys
        assert "model.layers.0.self_attn.q_proj.qweight" not in keys
        torch.testing.assert_close(
            checkpoint.get_tensor("model.layers.1.self_attn.query_gate.weight"),
            released["model.gate_projections.1.weight"],
            atol=0,
            rtol=0,
        )
    decoder = load_checkpoint(target, device="cpu", dtype=torch.float32).eval()
    with torch.inference_mode():
        logits = decoder(torch.tensor([[4, 5, 6, 7, 8, 9]])).logits
    assert torch.isfinite(logits).all()


def test_looped_capture_records_both_invocations_per_layer():
    from gptqmodel.models.definitions.iquestloopcoder import IQuestLoopCoderQModel
    from gptqmodel.quantization import QuantizeConfig

    model = tiny_model()
    wrapper = IQuestLoopCoderQModel(
        model=model, quantized=False, quantize_config=QuantizeConfig(bits=4, group_size=16)
    )
    rows = [torch.tensor([[3, 4, 5, 6]]), torch.tensor([[6, 5, 4, 3]])]
    cache = wrapper.build_quantization_input_cache(
        layers=list(model.model.layers),
        calibration_data=[
            {"input_ids": ids, "attention_mask": torch.ones_like(ids)} for ids in rows
        ],
        use_cache=False,
        layer_names=["model.layers.0", "model.layers.1"],
    )
    assert [len(bucket["layer_inputs"]) for bucket in wrapper._looped_per_layer.values()] == [4, 4]
    assert [kwargs["pass_index"] for kwargs in cache.layer_input_kwargs] == [0, 1, 0, 1]
    for kwargs in cache.layer_input_kwargs[1::2]:
        assert "replay_global_key_value" in kwargs
        assert "replay_local_key_value" not in kwargs


@pytest.mark.parametrize("method", ["awq", "gptq"])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda:0",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires CUDA or ROCm accelerator"
            ),
        ),
    ],
)
def test_plain_quantization_keeps_gate_and_norms_dense_and_round_trips(tmp_path, method, device):
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    from gptqmodel import BACKEND, CalibrationConfig, GPTQModel
    from gptqmodel.nn_modules.qlinear.torch import TorchLinear
    from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
    from gptqmodel.quantization import AWQConfig, QuantizeConfig
    from gptqmodel_torch import load_checkpoint

    source = tmp_path / "source"
    source.mkdir()
    model = tiny_model().half()
    model.save_pretrained(source)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            models.WordLevel({str(i): i for i in range(32)}, unk_token="0")
        ),
        unk_token="0",
        pad_token="0",
        bos_token="1",
        eos_token="2",
    )
    tokenizer.save_pretrained(source)
    tokenizer_config = json.loads((source / "tokenizer_config.json").read_text())
    tokenizer_config["tokenizer_class"] = "IQuestCoderTokenizer"
    tokenizer_config["auto_map"] = {
        "AutoTokenizer": ["tokenization_iquestcoder.IQuestCoderTokenizer", None]
    }
    (source / "tokenizer_config.json").write_text(json.dumps(tokenizer_config))

    options = {"bits": 4, "group_size": 16, "device": device, "offload_to_disk": False}
    if method == "awq":
        qconfig = AWQConfig(**options, sym=False, fallback=None)
        packed_type = AwqTorchLinear
    else:
        qconfig = QuantizeConfig(**options)
        packed_type = TorchLinear
    wrapper = GPTQModel.load(
        str(source), quantize_config=qconfig, backend=BACKEND.TORCH, dtype=torch.float16
    )
    wrapper.model.to(device)
    ids_cpu = torch.tensor([[3, 4, 5, 6]])
    ids = ids_cpu.to(device)
    generation = {"max_new_tokens": 4, "do_sample": False, "eos_token_id": None}
    with torch.inference_mode():
        dense_logits = wrapper.model(ids, use_cache=False).logits
        dense_generated = wrapper.model.generate(ids, **generation)
    assert torch.isfinite(dense_logits).all()
    assert dense_generated.shape == (1, ids.shape[1] + generation["max_new_tokens"])

    wrapper.quantize(
        CalibrationConfig(
            dataset=[
                {
                    "input_ids": torch.tensor([[3, 4, 5, 6, 7, 8]]),
                    "attention_mask": torch.ones(1, 6, dtype=torch.long),
                }
            ],
            min_length=1,
        ),
        backend=BACKEND.TORCH,
    )
    expected = {
        f"model.layers.{layer}.{projection}"
        for layer in range(2)
        for projection in (
            "self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out",
            "mlp.gate", "mlp.up", "mlp.down",
        )
    }
    packed_names = {
        name for name, module in wrapper.model.named_modules()
        if isinstance(module, packed_type)
    }
    assert packed_names == expected
    assert len(packed_names) == 14
    for index, layer in enumerate(wrapper.model.model.layers):
        assert layer.self_attn.q.node_name == "q"
        assert layer.self_attn.q.node_path == f".text.layer.{index}.attention.q"
        assert type(layer.self_attn.query_gate).__name__ == "QueryGate"
        assert not isinstance(layer.self_attn.query_gate, torch.nn.Linear)
        assert not isinstance(layer.input_layernorm, torch.nn.Linear)
        assert wrapper.awq_fold_declarations(layer) == []

    wrapper.model.to(device)
    with torch.inference_mode():
        reference = wrapper.model(ids, use_cache=False).logits
        generated = wrapper.model.generate(ids, **generation)
        cacheless_generated = wrapper.model.generate(ids, use_cache=False, **generation)
    assert torch.isfinite(reference).all()
    assert generated.shape == dense_generated.shape
    assert torch.equal(generated, cacheless_generated)

    saved = tmp_path / "saved"
    wrapper.save(str(saved))
    assert (saved / "model.safetensors").is_file()
    with safe_open(saved / "model.safetensors", framework="pt") as checkpoint:
        keys = set(checkpoint.keys())
        assert {key for key in keys if key.endswith(".qweight")} == {
            f"{name}.qweight" for name in expected
        }
        assert "model.token_embedding.weight" in keys
        assert "model.gate_projections.0.weight" not in keys
        for index, layer in enumerate(model.model.layers):
            key = f"model.layers.{index}.self_attn.query_gate.weight"
            torch.testing.assert_close(checkpoint.get_tensor(key), layer.self_attn.query_gate.weight, atol=0, rtol=0)
    reloaded = GPTQModel.load(
        str(saved), backend=BACKEND.TORCH, dtype=torch.float16, device=device
    )
    standalone = load_checkpoint(saved, dtype=torch.float16)
    with torch.inference_mode():
        actual = reloaded.model(ids, use_cache=False).logits
        reloaded_generated = reloaded.model.generate(ids, **generation)
        portable = standalone(ids_cpu).logits
    torch.testing.assert_close(actual, reference, atol=0, rtol=0)
    assert torch.equal(reloaded_generated, generated)
    torch.testing.assert_close(portable, reference.cpu(), atol=2e-3, rtol=2e-3)


@torch.inference_mode()
def test_packed_positions_isolate_both_attention_passes(decoder):
    ids = torch.tensor([[4, 5, 6, 7, 8, 9, 10, 11], [8, 3, 4, 2, 6, 7, 9, 1]])
    positions = torch.tensor([[0, 1, 2, 0, 1, 2, 3, 4], [0, 1, 2, 3, 4, 0, 1, 2]])
    packed = decoder(ids, position_ids=positions, use_cache=False).logits
    for row, start in enumerate((3, 5)):
        separate = decoder(ids[row:row + 1, start:], use_cache=False).logits
        torch.testing.assert_close(packed[row:row + 1, start:], separate, atol=2e-6, rtol=2e-6)


@torch.inference_mode()
def test_failed_append_preserves_both_histories_for_retry(decoder):
    ids = torch.tensor([[4, 5, 6, 7, 8, 9, 10]])
    expected = decoder(ids, use_cache=False).logits[:, 5:]
    cache = decoder(ids[:, :5], use_cache=True).cache

    def fail_after_append(*_args):
        assert cache.get_seq_length() == ids.size(1)
        raise RuntimeError("output projection failed")

    hook = decoder.lm_head.register_forward_pre_hook(fail_after_append)
    try:
        with pytest.raises(RuntimeError, match="output projection failed"):
            decoder(ids[:, 5:], cache=cache, use_cache=True)
    finally:
        hook.remove()
    assert cache.get_seq_length() == 5
    retry = decoder(ids[:, 5:], cache=cache, use_cache=True)
    assert retry.cache is cache
    torch.testing.assert_close(retry.logits, expected, atol=2e-6, rtol=2e-6)


def test_standalone_uses_family_norm_default_and_module_paths():
    model = tiny_model()
    config = model.config.to_dict()
    del config["rms_norm_eps"]
    standalone = decoder_class(config)(config).eval()
    standalone.load_state_dict(model.state_dict(), strict=True)
    ids = torch.tensor([[4, 5, 6, 7]])
    with torch.inference_mode():
        expected = model(ids, use_cache=False).logits
        torch.testing.assert_close(standalone(ids).logits, expected, atol=2e-6, rtol=2e-6)
    assert standalone.model.layers[0].self_attn.query_gate.node_path == ".text.layer.0.attention.query_gate"


@pytest.mark.parametrize("theta", [float("nan"), float("inf")])
def test_nonfinite_rotary_base_is_rejected(theta):
    with pytest.raises(ValueError, match="rope_theta"):
        tiny_config(rope_theta=theta)


@pytest.mark.parametrize("assistant", [False, True])
def test_assisted_generation_creates_loop_cache_and_matches_greedy(assistant):
    model = tiny_model()
    ids = torch.tensor([[4, 5, 6, 4, 5, 6]])
    options = {"max_new_tokens": 6, "eos_token_id": None, "do_sample": False}
    expected = model.generate(ids, use_cache=False, **options)
    if assistant:
        draft = tiny_model()
        draft.generation_config.num_assistant_tokens = 2
        draft.generation_config.assistant_confidence_threshold = 0.0
        with torch.no_grad():
            draft.lm_head.weight.neg_()
        options["assistant_model"] = draft
    else:
        options["prompt_lookup_num_tokens"] = 2
    generated = model.generate(ids, return_dict_in_generate=True, **options)
    assert torch.equal(generated.sequences, expected)
    assert isinstance(generated.cache, IQuestLoopCoderCache)
    assert generated.cache.get_seq_length() == expected.size(1) - 1
    assert not generated.cache.is_recording_past(0)


def test_cache_recording_status_and_reset():
    model = tiny_model()
    cache = IQuestLoopCoderCache(model.config)
    cache.activate_past_recording()
    assert cache.is_recording_past(0)
    cache.reset()
    assert not cache.is_recording_past(0)
    with torch.inference_mode():
        model(torch.tensor([[4, 5, 6, 7, 8, 9]]), cache=cache, use_cache=True)
    assert cache.local[1, 0].get_seq_length() == model.config.loop_window_size - 1
