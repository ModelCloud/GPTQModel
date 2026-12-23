# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""PLaMo 3 local port: config, equations, cache, tokenizer and release mapping."""

import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from gptqmodel.models.definitions.plamo3 import Plamo3QModel
from gptqmodel.models.local import LocalModelLoader
from gptqmodel.models.ports.plamo3.configuration_plamo3 import Plamo3Config
from gptqmodel.models.ports.plamo3.modeling_plamo3 import Plamo3ForCausalLM, Plamo3Model
from gptqmodel_torch.tokenization.plamo3 import Plamo3Tokenizer
from tests.port_assets import read_port_asset, read_port_json


PORT = Path(__file__).resolve().parents[1] / "gptqmodel/models/ports" / "plamo3"
PORT_FIXTURES = Path(__file__).resolve().parent / "fixtures/ports/plamo3"


@pytest.fixture(autouse=True)
def bounded_torch_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def tiny_config(**kwargs):
    values = {
        "vocab_size": 32,
        "hidden_size": 64,
        "intermediate_size": 96,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "max_position_embeddings": 64,
        "window_size": 4,
        "sliding_window_pattern": 2,
        "rope_theta": 1000000,
        "rope_local_theta": 10000,
        "rope_scaling_factor": 256.0,
        "initial_context_length": 4096,
        "rms_norm_eps": 1e-6,
        "scale_embedding": True,
        "tie_word_embeddings": False,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "use_cache": True,
        "attn_implementation": "eager",
    }
    values.update(kwargs)
    return Plamo3Config(**values)


def deterministic_tensor(name, shape):
    seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "big") % (2**63)
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=generator, dtype=torch.float32) * 0.1


def fill_deterministic_weights(model):
    with torch.no_grad():
        for name, param in sorted(model.named_parameters()):
            param.copy_(deterministic_tensor(name, tuple(param.shape)))


def tiny_model(**kwargs):
    model = Plamo3ForCausalLM(tiny_config(**kwargs)).eval()
    fill_deterministic_weights(model)
    return model


def runtime_to_reference_name(name):
    name = name.replace("model.token_embedding.", "model.embed_tokens.")
    name = name.replace("model.final_layernorm.", "model.norm.")
    name = name.replace("self_attn.fused_qkv.", "mixer.qkv_proj.")
    name = name.replace("self_attn.out.", "mixer.o_proj.")
    name = name.replace("self_attn.q_norm.", "mixer.q_norm.")
    name = name.replace("self_attn.k_norm.", "mixer.k_norm.")
    name = name.replace("input_layernorm.", "pre_mixer_norm.")
    name = name.replace("post_attention_layernorm.", "post_mixer_norm.")
    name = name.replace("pre_feedforward_layernorm.", "pre_mlp_norm.")
    name = name.replace("post_feedforward_layernorm.", "post_mlp_norm.")
    name = name.replace("mlp.fused_gate_up.", "mlp.gate_up_proj.")
    name = name.replace("mlp.down.", "mlp.down_proj.")
    if name.startswith("model.layers."):
        parts = name.split(".")
        if parts[2].isdigit():
            name = "model.layers.layers." + ".".join(parts[2:])
    return name


def reference_to_runtime_name(name):
    name = name.replace("model.embed_tokens.", "model.token_embedding.")
    name = name.replace("model.norm.", "model.final_layernorm.")
    name = name.replace(".mixer.qkv_proj.", ".self_attn.fused_qkv.")
    name = name.replace(".mixer.o_proj.", ".self_attn.out.")
    name = name.replace(".mixer.q_norm.", ".self_attn.q_norm.")
    name = name.replace(".mixer.k_norm.", ".self_attn.k_norm.")
    replacements = {
        ".pre_mixer_norm.": ".input_layernorm.",
        ".post_mixer_norm.": ".post_attention_layernorm.",
        ".pre_mlp_norm.": ".pre_feedforward_layernorm.",
        ".post_mlp_norm.": ".post_feedforward_layernorm.",
        ".mlp.gate_up_proj.": ".mlp.fused_gate_up.",
        ".mlp.down_proj.": ".mlp.down.",
    }
    for old, new in replacements.items():
        name = name.replace(old, new)
    if name.startswith("model.layers.layers."):
        name = "model.layers." + name[len("model.layers.layers."):]
    return name


def reference_state_for_our_model(model):
    return {runtime_to_reference_name(name): value.detach().clone() for name, value in model.state_dict().items()}


def source_oracle(weights, config, tokens, attention_mask=None):
    """Independent float64 equations for the pinned PLaMo 3 reference."""
    hidden = F.embedding(tokens, weights["model.token_embedding.weight"].double())
    if config.scale_embedding:
        hidden = hidden * (config.hidden_size**0.5)
    batch, length = tokens.shape
    heads, kv_heads, dim = config.attention_heads, config.key_value_heads, config.head_dim
    kv_width = kv_heads * dim
    q_width = heads * dim

    def linear(x, name):
        return F.linear(x, weights[name + ".weight"].double())

    def rms_norm(x, name, offset):
        x_f = x.float()
        normalized = x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + config.rms_norm_eps)
        return (normalized.to(x.dtype).double() * (offset + weights[name].double()))

    def inv_freq(kind):
        params = config.rope_parameters[kind]
        base = params["rope_theta"]
        powers = torch.arange(0, dim, 2, dtype=torch.float64) / dim
        if params.get("rope_type", "default") == "default":
            return 1.0 / (base**powers), 1.0
        factor = params["factor"]
        original = params["original_max_position_embeddings"]
        beta_fast = params.get("beta_fast", 32.0)
        beta_slow = params.get("beta_slow", 1.0)
        half = dim // 2
        def corr(rot):
            return half * torch.log(torch.tensor(original / (rot * 2 * torch.pi))) / torch.log(torch.tensor(base))
        low = float(corr(beta_fast))
        high = float(corr(beta_slow))
        if params.get("truncate", True):
            low, high = int(low // 1), int(-(-high // 1))
        ramp = ((torch.arange(half, dtype=torch.float64) - low) / (high - low)).clamp(0, 1)
        extrapolation = 1.0 / (base ** powers)
        interpolation = extrapolation / factor
        freqs = interpolation * ramp + extrapolation * (1 - ramp)
        concentration = 0.1 * torch.log(torch.tensor(factor)).item() + 1.0
        return freqs, concentration

    for index, layer_type in enumerate(config.layer_types):
        prefix = f"model.layers.{index}."
        residual = hidden
        h = rms_norm(hidden, prefix + "input_layernorm.weight", 1.0)
        packed = linear(h, prefix + "self_attn.fused_qkv")
        q, k, v = packed.split([q_width, kv_width, kv_width], -1)
        q = q.reshape(batch, length, heads, dim)
        k = k.reshape(batch, length, kv_heads, dim)
        v = v.reshape(batch, length, kv_heads, dim)
        q = rms_norm(q, prefix + "self_attn.q_norm.weight", 1.0)
        k = rms_norm(k, prefix + "self_attn.k_norm.weight", 1.0)
        inv, concentration = inv_freq(layer_type)
        positions = torch.arange(length, dtype=torch.float64)
        freqs = torch.einsum("i,j->ij", positions, inv)
        emb = torch.cat((freqs, freqs), -1)
        cos = emb.cos() * concentration
        sin = emb.sin() * concentration

        def rotate(x):
            left, right = x[..., : dim // 2], x[..., dim // 2 :]
            rotated = torch.cat((-right, left), -1)
            return x * cos[None, :, None, :] + rotated * sin[None, :, None, :]

        q, k = rotate(q), rotate(k)
        k = k.repeat_interleave(heads // kv_heads, dim=2)
        v = v.repeat_interleave(heads // kv_heads, dim=2)
        scores = torch.einsum("bqhd,bkhd->bhqk", q, k) / dim**0.5
        row = torch.arange(length)[:, None]
        col = torch.arange(length)[None, :]
        allowed = col <= row
        if layer_type == "sliding_attention":
            allowed &= col > row - config.window_size
        allowed = allowed[None, None].expand(batch, 1, length, length)
        if attention_mask is not None:
            allowed = allowed & attention_mask[:, None, None, :].bool()
        scores = scores.masked_fill(~allowed, -1e9)
        attended = scores.softmax(-1) @ v.transpose(1, 2)
        attended = attended.permute(0, 2, 1, 3).reshape(batch, length, heads * dim)
        attn = linear(attended, prefix + "self_attn.out")
        attn = rms_norm(attn, prefix + "post_attention_layernorm.weight", 0.2)
        hidden = residual + attn

        residual = hidden
        h = rms_norm(hidden, prefix + "pre_feedforward_layernorm.weight", 1.0)
        packed = linear(h, prefix + "mlp.fused_gate_up")
        gate, up = packed.chunk(2, dim=-1)
        mlp = linear(F.silu(gate) * up, prefix + "mlp.down")
        mlp = rms_norm(mlp, prefix + "post_feedforward_layernorm.weight", 1 / (5**1.5))
        hidden = residual + mlp

    hidden = rms_norm(hidden, "model.final_layernorm.weight", 1.0)
    logits = F.linear(hidden, weights["lm_head.weight"].double())
    return logits[..., : config.vocab]


def test_definition_owns_loading_and_never_requires_checkpoint_python():
    assert isinstance(Plamo3QModel.loader, LocalModelLoader)
    assert Plamo3QModel.require_trust_remote_code is False
    assert Plamo3QModel.loader.tokenizer_class == "gptqmodel.models.ports.plamo3.Plamo3Tokenizer"


def test_released_config_parses_and_serializes_released_schema():
    config = Plamo3Config.from_pretrained(PORT_FIXTURES)
    assert config.model_type == "plamo3"
    assert config.layers_hidden == 16 and config.attention_heads == 16 and config.key_value_heads == 1
    assert config.head_dim == 128 and config.window_size == 2048
    assert config.layer_types == [
        "full_attention" if (index + 1) % 8 == 0 else "sliding_attention" for index in range(16)
    ]
    assert config.sliding_window == 2048
    assert config.rope_parameters["full_attention"]["rope_type"] == "yarn"
    assert config.rope_parameters["full_attention"]["truncate"] is False
    assert config.rope_parameters["sliding_attention"] == {"rope_type": "default", "rope_theta": 10000}
    data = config.to_dict()
    assert data["num_hidden_layers"] == 16 and data["num_attention_heads"] == 16
    assert data["num_key_value_heads"] == 1 and data["vocab_size"] == 107520
    assert "sliding_window" not in data and "window_size" in data
    assert data["rope_parameters"]["full_attention"]["truncate"] is False
    scalar = Plamo3Config(
        vocab_size=32, hidden_size=64, intermediate_size=96, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=64, max_position_embeddings=64,
        window_size=4, sliding_window_pattern=2, rope_theta=1000000, rope_local_theta=10000,
        rope_scaling_factor=256.0, initial_context_length=4096,
    )
    assert scalar.rope_parameters == config.rope_parameters


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"num_key_value_heads": 3}, "divisible"),
        ({"num_key_value_heads": 0}, "positive"),
        ({"hidden_size": 0}, "positive"),
        ({"window_size": 0}, "window_size"),
        ({"sliding_window_pattern": 0}, "sliding_window_pattern"),
        ({"head_dim": 0}, "positive"),
        ({"scale_embedding": "yes"}, "scale_embedding"),
        ({"rope_parameters": {"full_attention": {"rope_type": "yarn"}}}, "yarn"),
    ],
)
def test_invalid_configuration_rejected(kwargs, match):
    with pytest.raises(ValueError, match=match):
        tiny_config(**kwargs)


def test_pinned_reference_parity_and_state_digest():
    fixture = read_port_json(PORT / "parity.json")
    model = tiny_model()
    digest = hashlib.sha256()
    for name, value in sorted(reference_state_for_our_model(model).items()):
        digest.update(name.encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.contiguous().numpy().tobytes())
    assert digest.hexdigest() == fixture["state_digest_reference_names"]

    ids = torch.tensor(fixture["input_ids"])
    mask = torch.tensor(fixture["attention_mask"])
    with torch.inference_mode():
        full = model(ids, attention_mask=mask, use_cache=False).logits
        pre = model(ids[:, :5], attention_mask=mask[:, :5], use_cache=True)
        tail = model(ids[:, 5:], attention_mask=mask, cache=pre.cache, use_cache=True)
        long_ids = torch.tensor(fixture["long_input_ids"])
        long_full = model(long_ids, use_cache=False).logits
        long_pre = model(long_ids[:, :6], use_cache=True)
        long_tail = model(long_ids[:, 6:], cache=long_pre.cache, use_cache=True)
    torch.testing.assert_close(full[mask.bool()], torch.tensor(fixture["logits"])[mask.bool()], atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(pre.logits[:, 2:], torch.tensor(fixture["prefix_valid_logits"]), atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(tail.logits, torch.tensor(fixture["tail_logits"]), atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(long_full, torch.tensor(fixture["long_logits"]), atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(long_tail.logits, torch.tensor(fixture["long_tail_logits"]), atol=3e-5, rtol=3e-5)
    # Sliding layers retain window-1 keys; full layers retain all 12.
    assert pre.cache.layers[0].keys.shape[-2] == 3
    assert long_pre.cache.layers[0].keys.shape[-2] == 3
    assert long_pre.cache.layers[1].keys.shape[-2] == 12
    assert long_pre.cache.layers[0].get_seq_length() == 12
    assert long_pre.cache.layers[1].get_seq_length() == 12


@pytest.mark.parametrize("scale_embedding", [False, True])
@pytest.mark.parametrize("tie_word_embeddings", [False, True])
def test_real_decoder_matches_independent_source_equations(scale_embedding, tie_word_embeddings):
    model = tiny_model(scale_embedding=scale_embedding, tie_word_embeddings=tie_word_embeddings)
    if tie_word_embeddings:
        model.lm_head.weight = model.model.token_embedding.weight
    ids = torch.tensor([[3, 4, 5, 6, 7, 8], [8, 7, 6, 5, 4, 3]])
    mask = torch.ones_like(ids)
    mask[1, :2] = 0
    expected = source_oracle(model.state_dict(), model.config, ids, mask)
    with torch.inference_mode():
        actual = model(ids, attention_mask=mask, use_cache=False).logits
    torch.testing.assert_close(actual[mask.bool()].double(), expected[mask.bool()], atol=3e-5, rtol=3e-5)


@pytest.mark.parametrize("tie_word_embeddings", [False, True])
def test_inputs_embeds_labels_and_logits_to_keep(tie_word_embeddings):
    model = tiny_model(tie_word_embeddings=tie_word_embeddings)
    if tie_word_embeddings:
        model.lm_head.weight = model.model.token_embedding.weight
    ids = torch.tensor([[3, 4, 5, 6, 7, 8]])
    with torch.inference_mode():
        embeddings = model.model.token_embedding(ids)
        full = model(ids, use_cache=False).logits
        embedded = model(inputs_embeds=embeddings, use_cache=False).logits
        kept = model(ids, use_cache=False, logits_to_keep=3).logits
        output = model(ids, labels=ids, use_cache=False)
    torch.testing.assert_close(embedded, full, atol=0, rtol=0)
    torch.testing.assert_close(kept, full[:, -3:], atol=1e-5, rtol=1e-5)
    assert output.loss.isfinite()


@torch.inference_mode()
def test_decoder_and_embedding_replacements_preserve_node_paths():
    model = tiny_model()
    ids = torch.tensor([[3, 4, 5]])
    baseline = model(ids, use_cache=False).logits
    assert torch.count_nonzero(baseline) > 0

    decoder = Plamo3Model(model.config).eval()
    decoder.load_state_dict(model.get_decoder().state_dict())
    assert decoder.layers[0].self_attn.fused_qkv.node_path == ".text.layer.0.attention.fused_qkv"
    model.set_decoder(decoder)
    assert model.get_decoder() is decoder
    assert decoder.node_path == ".text"
    torch.testing.assert_close(model(ids, use_cache=False).logits, baseline)

    embedding = torch.nn.Embedding(model.config.vocab, model.config.hidden_size)
    embedding.weight.zero_()
    decoder.set_input_embeddings(embedding)
    assert model.get_input_embeddings() is embedding
    assert embedding.node_name == "token_embedding"
    assert embedding.node_path == ".text.token_embedding"
    torch.testing.assert_close(model(ids, use_cache=False).logits, torch.zeros_like(baseline))


def test_tied_model_calls_replaced_output_head():
    model = tiny_model(tie_word_embeddings=True)
    assert model.lm_head.weight is model.model.token_embedding.weight
    ids = torch.tensor([[3, 4, 5, 6]])
    with torch.inference_mode():
        baseline = model(ids, use_cache=False).logits
    assert torch.count_nonzero(baseline) > 0
    head = torch.nn.Linear(model.config.hidden_size, model.config.vocab, bias=False)
    torch.nn.init.zeros_(head.weight)
    model.set_output_embeddings(head)
    assert model.get_output_embeddings() is head
    assert head.node_path == ".text.lm_head"
    with torch.inference_mode():
        torch.testing.assert_close(model(ids, use_cache=False).logits, torch.zeros_like(baseline))


def test_gradient_checkpointing_disables_cache():
    model = tiny_model()
    ids = torch.tensor([[3, 4, 5, 6]])
    with torch.no_grad():
        prefix = model(ids[:, :2], use_cache=True).cache
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    expected = model(ids, use_cache=False).logits
    output = model(ids, labels=ids, cache=prefix, use_cache=True)
    assert output.cache is None
    assert prefix.get_seq_length() == 2
    torch.testing.assert_close(output.logits, expected, atol=0, rtol=0)
    output.loss.backward()
    assert model.model.layers[0].self_attn.fused_qkv.weight.grad.isfinite().all()


@pytest.mark.parametrize("mask_dtype", [torch.bool, torch.float32])
def test_eager_custom_attention_mask_matches_sdpa(mask_dtype):
    eager = tiny_model(attn_implementation="eager")
    sdpa = tiny_model(attn_implementation="sdpa")
    ids = torch.tensor([[0, 0, 5, 6, 7, 8]])
    positions = torch.arange(ids.size(1))
    distance = positions[:, None] - positions[None, :]
    causal = (distance >= 0) & (positions >= 2)
    masks = {
        "full_attention": causal[None, None],
        "sliding_attention": (causal & (distance < eager.config.window_size))[None, None],
    }
    if mask_dtype == torch.float32:
        masks = {kind: torch.where(mask, 0.0, -torch.inf) for kind, mask in masks.items()}
    with torch.inference_mode():
        expected = sdpa(ids, attention_mask=masks, use_cache=False).logits
        actual = eager(ids, attention_mask=masks, use_cache=False).logits
    assert actual.isfinite().all()
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("implementation", ["eager", "sdpa"])
def test_packed_positions_keep_documents_independent(implementation):
    model = tiny_model(attn_implementation=implementation)
    first = torch.tensor([[3, 4, 5]])
    second = torch.tensor([[6, 7, 8, 9]])
    positions = torch.tensor([[0, 1, 2, 0, 1, 2, 3]])
    with torch.inference_mode():
        packed = model(torch.cat((first, second), dim=1), position_ids=positions, use_cache=False).logits
        separate = torch.cat(
            (model(first, use_cache=False).logits, model(second, use_cache=False).logits), dim=1
        )
    torch.testing.assert_close(packed, separate, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("implementation", ["eager", "sdpa"])
@pytest.mark.parametrize(
    "layout",
    [
        ["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        ["full_attention"] * 4,
        ["sliding_attention"] * 4,
    ],
)
def test_dtype_cache_continuation_generation_and_causality(dtype, implementation, layout):
    model = tiny_model(layer_types=layout, attn_implementation=implementation).to(dtype)
    ids = torch.tensor([[3, 4, 5, 6, 7, 8, 9], [9, 8, 7, 6, 5, 4, 3]])
    with torch.inference_mode():
        full = model(ids, use_cache=False).logits
        cache = None
        pieces = []
        start = 0
        for count in [1, 4, 1, 1]:
            out = model(ids[:, start : start + count], cache=cache, use_cache=True)
            cache = out.cache
            start += count
            assert cache.get_seq_length() == start
            pieces.append(out.logits)
        tolerance = {torch.float32: 2e-5, torch.float16: 0.004, torch.bfloat16: 0.03}[dtype]
        torch.testing.assert_close(torch.cat(pieces, 1), full, atol=tolerance, rtol=tolerance)
        changed = ids.clone()
        changed[:, 4:] = 11
        torch.testing.assert_close(model(changed, use_cache=False).logits[:, :4], full[:, :4], atol=0, rtol=0)
        for beams in [1, 3]:
            cached = model.generate(ids, max_new_tokens=3, do_sample=False, num_beams=beams)
            uncached = model.generate(ids, max_new_tokens=3, do_sample=False, num_beams=beams, use_cache=False)
            assert torch.equal(cached, uncached)


def test_attention_uses_supplied_position_embeddings():
    model = tiny_model()
    attention = model.model.layers[0].self_attn
    hidden = torch.randn(2, 5, model.config.hidden_size)
    positions = torch.arange(5).unsqueeze(0)
    position_embeddings = model.model.rotary_emb(hidden, positions, attention.layer_type)
    with torch.inference_mode():
        _, baseline = attention(hidden, position_embeddings=position_embeddings)
        zero_phase = tuple(torch.zeros_like(table) for table in position_embeddings)
        _, weights = attention(hidden, position_embeddings=zero_phase)
    uniform = torch.full_like(weights, 1.0 / hidden.size(1))
    assert not torch.allclose(baseline, uniform)
    torch.testing.assert_close(weights, uniform)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_attention_uses_precomputed_embeddings_with_root_rotary_on_cpu():
    model = tiny_model().to("cuda")
    attention = model.model.layers[0].self_attn
    hidden = torch.randn(2, 5, model.config.hidden_size, device="cuda")
    positions = torch.arange(5, device="cuda").unsqueeze(0)
    position_embeddings = model.model.rotary_emb(hidden, positions, attention.layer_type)
    with torch.inference_mode():
        expected, _ = attention(hidden, position_embeddings=position_embeddings)
        model.model.rotary_emb.to("cpu")
        actual, _ = attention(hidden, position_embeddings=position_embeddings)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_yarn_truncate_reads_layer_local_parameter():
    from gptqmodel.models.ports.rope_parameters import compute_yarn_parameters

    config = tiny_config()
    continuous, _ = compute_yarn_parameters(config, layer_type="full_attention")
    truncated_config = copy.deepcopy(config)
    truncated_config.rope_parameters["full_attention"]["truncate"] = True
    truncated, _ = compute_yarn_parameters(truncated_config, layer_type="full_attention")
    assert not torch.equal(continuous, truncated)
    assert config.rope_parameters["full_attention"]["truncate"] is False


def test_tokenizer_fixture_cases_decode_and_roundtrip(tmp_path):
    from gptqmodel_torch.tokenization import Tokenicer

    cases = json.loads(read_port_asset(PORT / "tokenizer_cases.json"))
    tokenizer = Plamo3Tokenizer.from_pretrained(PORT_FIXTURES)
    for case in cases:
        assert tokenizer(case["text"], add_special_tokens=False)["input_ids"] == case["ids"]
        assert tokenizer.decode(case["ids"], skip_special_tokens=False) == case["decoded"]
    assert tokenizer.token_to_score("hello") == pytest.approx(-0.1)
    assert tokenizer.token_to_score("missing") is None
    with_special = tokenizer("hello world")["input_ids"]
    assert with_special[0] == tokenizer.bos_token_id and with_special[-1] != tokenizer.eos_token_id
    loaded = Tokenicer.load(str(PORT_FIXTURES), trust_remote_code=False, model_config=tiny_config())
    assert isinstance(loaded, Plamo3Tokenizer)
    assert loaded("hello world", add_special_tokens=False)["input_ids"] == cases[0]["ids"]
    for cycle in range(2):
        saved = tmp_path / f"tok{cycle}"
        loaded.save_pretrained(saved)
        assert json.loads((saved / "tokenizer_config.json").read_text())["add_bos_token"] is True
        assert json.loads((saved / "tokenizer_config.json").read_text())["add_eos_token"] is False
        loaded = Tokenicer.load(str(saved), trust_remote_code=False, model_config=tiny_config())
        assert loaded("hello world", add_special_tokens=False)["input_ids"] == cases[0]["ids"]
        assert loaded.decode(cases[1]["ids"], skip_special_tokens=False) == cases[1]["decoded"]


def test_tokenizer_decodes_added_literals_between_byte_runs():
    from gptqmodel_torch.tokenization import Tokenicer

    tokenizer = Tokenicer.load(str(PORT_FIXTURES), trust_remote_code=False, model_config=tiny_config())
    byte_ids = tokenizer.convert_tokens_to_ids(["<0xC3>", "<0xA9>"])
    assert tokenizer.decode(byte_ids) == "é"
    literals = ["<0x41>literal", "<0xvalue>"]
    assert tokenizer.add_tokens(literals) == len(literals)
    for literal in literals:
        token_id = tokenizer.convert_tokens_to_ids(literal)
        assert tokenizer.decode([*byte_ids, token_id, *byte_ids]) == f"é{literal}é"


def test_standalone_tokenizer_resolves_before_importing_model_ports():
    source = """
import sys
from gptqmodel_torch.tokenization import Tokenicer

assert "gptqmodel" not in sys.modules
tokenizer = Tokenicer.load(
    sys.argv[1], trust_remote_code=False, add_bos_token=False, add_eos_token=True
)
assert tokenizer("hello world")["input_ids"] == [273, 270, 274, 1]
"""
    result = subprocess.run(
        [sys.executable, "-c", source, str(PORT_FIXTURES)], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA attention backends unavailable",
)
@pytest.mark.parametrize("implementation", ["flash_attention_2", "flex_attention"])
def test_optional_cuda_attention_backends_match_eager(implementation):
    from gptqmodel.models.ports.runtime import is_torch_flex_attn_available

    if implementation == "flash_attention_2":
        pytest.importorskip("flash_attn")
    elif not is_torch_flex_attn_available():
        pytest.skip("PyTorch flex attention unavailable")
    assert Plamo3ForCausalLM._supports_flash_attn
    assert Plamo3ForCausalLM._supports_flex_attn
    # 16:1 GQA exercises flex decode with the sparse 128-token block mask.
    overrides = {
        "hidden_size": 1024,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 16,
        "num_key_value_heads": 1,
        "head_dim": 64,
    }
    eager = tiny_model(attn_implementation="eager", **overrides).to(device="cuda", dtype=torch.bfloat16)
    backend = tiny_model(attn_implementation=implementation, **overrides).to(device="cuda", dtype=torch.bfloat16)
    backend.load_state_dict(eager.state_dict())
    ids = torch.tensor([[1, 5, 7, 3, 9, 2, 11, 4, 6, 8, 10, 12]], device="cuda")
    mask = torch.ones_like(ids)
    with torch.inference_mode():
        expected = eager(ids, attention_mask=mask, use_cache=False).logits
        actual = backend(ids, attention_mask=mask, use_cache=False).logits
        expected_generation = eager.generate(
            ids, attention_mask=mask, do_sample=False, max_new_tokens=4
        )
        actual_generation = backend.generate(
            ids, attention_mask=mask, do_sample=False, max_new_tokens=4
        )
    assert actual.isfinite().all()
    assert torch.equal(actual.argmax(-1), expected.argmax(-1))
    assert torch.equal(actual_generation, expected_generation)
    torch.testing.assert_close(actual, expected, atol=0.1, rtol=0.1)


def test_released_checkpoint_rename_roundtrip_and_sentinel_values(tmp_path):
    model = tiny_model()
    state = model.state_dict()
    released = {runtime_to_reference_name(name): value for name, value in state.items()}
    source = tmp_path / "source"
    source.mkdir()
    from safetensors.torch import save_file

    save_file({name: value.contiguous() for name, value in released.items()}, source / "model.safetensors")
    config_dict = model.config.to_dict()
    config_dict["architectures"] = ["Plamo3ForCausalLM"]
    config_dict["auto_map"] = {"AutoModelForCausalLM": "hostile.Model"}
    (source / "config.json").write_text(json.dumps(config_dict))
    for asset in ["tokenizer.jsonl", "tokenizer_config.json", "special_tokens_map.json"]:
        (source / asset).write_bytes((PORT_FIXTURES / asset).read_bytes())
    ids = torch.tensor([[3, 4, 5, 6]])
    with torch.inference_mode():
        expected = model(ids, use_cache=False).logits
    for cycle in range(2):
        loaded, info = Plamo3QModel.loader.from_pretrained(
            source, attn_implementation="eager", output_loading_info=True
        )
        assert not info["missing_keys"] and not info["unexpected_keys"]
        for name, value in state.items():
            torch.testing.assert_close(loaded.state_dict()[name], value, atol=0, rtol=0)
        with torch.inference_mode():
            torch.testing.assert_close(loaded(ids, use_cache=False).logits, expected, atol=0, rtol=0)
        source = tmp_path / f"roundtrip{cycle}"
        loaded.save_pretrained(source)


@pytest.mark.parametrize("trust,bypass", [(False, None), (True, "1")])
def test_public_hostile_load_ignores_checkpoint_python(tmp_path, monkeypatch, trust, bypass):
    from gptqmodel import GPTQModel

    if bypass is None:
        monkeypatch.delenv("GPTQ_BYPASS_SAFETY_CHECKS", raising=False)
    else:
        monkeypatch.setenv("GPTQ_BYPASS_SAFETY_CHECKS", bypass)
    model = tiny_model()
    model.save_pretrained(tmp_path)
    for asset in ["tokenizer.jsonl", "tokenizer_config.json", "special_tokens_map.json"]:
        (tmp_path / asset).write_bytes((PORT_FIXTURES / asset).read_bytes())
    marker = tmp_path / "EXECUTED"
    config = json.loads((tmp_path / "config.json").read_text())
    config["auto_map"] = {"AutoConfig": "hostile.Config", "AutoModelForCausalLM": "hostile.Model"}
    (tmp_path / "config.json").write_text(json.dumps(config))
    tokenizer_config = json.loads((tmp_path / "tokenizer_config.json").read_text())
    tokenizer_config["auto_map"] = {"AutoTokenizer": ["hostile.Tokenizer", "hostile.Tokenizer"]}
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(tokenizer_config))
    (tmp_path / "hostile.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).touch()\nraise RuntimeError('checkpoint python ran')\n"
    )
    loaded = GPTQModel.load(
        str(tmp_path), device="cpu", dtype=torch.float32, trust_remote_code=trust, attn_implementation="eager"
    )
    assert isinstance(loaded, Plamo3QModel)
    assert type(loaded.model) is Plamo3ForCausalLM
    assert loaded.trust_remote_code is False
    assert loaded.tokenizer("hello world", add_special_tokens=False)["input_ids"] == [273, 270, 274]
    assert not marker.exists()
