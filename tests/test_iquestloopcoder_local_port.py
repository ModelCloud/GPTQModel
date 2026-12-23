# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Independent parity and checkpoint-contract tests for iquestloopcoder."""

import json

import pytest
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from gptqmodel.models.definitions.iquestloopcoder import (
    IQuestLoopCoderQModel,
    iquestloopcoder_checkpoint_key_for_load,
    iquestloopcoder_checkpoint_key_for_save,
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
        rows = torch.arange(length)[:, None]
        cols = torch.arange(length)[None, :]
        allowed = (cols <= rows)[None, None].expand(batch, 1, -1, -1)
        if mask is not None:
            allowed = allowed & mask[:, None, None, :].bool()
        scores = (query @ repeated_key.transpose(-1, -2)) / config.head_dim**0.5
        probs = scores.masked_fill(~allowed, torch.finfo(torch.float64).min).softmax(-1)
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
        rows = torch.arange(length)[:, None]
        cols = torch.arange(length)[None, :]
        causal = (cols <= rows)[None, None].expand(batch, 1, -1, -1)
        if mask is not None:
            causal = causal & mask[:, None, None, :].bool()
        local = causal & ((rows - cols) < config.loop_window_size)[None, None]

        def attend(k, v, allowed):
            k = k.repeat_interleave(groups, 1)
            v = v.repeat_interleave(groups, 1)
            scores = (query @ k.transpose(-1, -2)) / config.head_dim**0.5
            probs = scores.masked_fill(~allowed, torch.finfo(torch.float64).min).softmax(-1)
            return probs @ v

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


def test_checkpoint_mapping_both_directions():
    released = {
        "model.embed_tokens.weight": "model.token_embedding.weight",
        "model.layers.7.self_attn.q_proj.weight": "model.layers.7.self_attn.q.weight",
        "model.layers.7.self_attn.k_proj.weight": "model.layers.7.self_attn.k.weight",
        "model.layers.7.self_attn.v_proj.weight": "model.layers.7.self_attn.v.weight",
        "model.layers.7.self_attn.o_proj.weight": "model.layers.7.self_attn.out.weight",
        "model.layers.7.mlp.gate_proj.weight": "model.layers.7.mlp.gate.weight",
        "model.layers.7.mlp.up_proj.weight": "model.layers.7.mlp.up.weight",
        "model.layers.7.mlp.down_proj.weight": "model.layers.7.mlp.down.weight",
        "model.gate_projections.7.weight": "model.layers.7.self_attn.query_gate.weight",
        "model.gate_projections.7.bias": "model.layers.7.self_attn.query_gate.bias",
        "model.norm.weight": "model.norm.weight",
        "lm_head.weight": "lm_head.weight",
    }
    for source, target in released.items():
        assert iquestloopcoder_checkpoint_key_for_load(source) == target
        assert iquestloopcoder_checkpoint_key_for_save(target) == source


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
    released = {
        iquestloopcoder_checkpoint_key_for_save(name): tensor.detach().clone()
        for name, tensor in model.state_dict().items()
    }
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
    released = {
        iquestloopcoder_checkpoint_key_for_save(name): tensor.detach().clone()
        for name, tensor in model.state_dict().items()
    }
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
    assert gate.weight.device.type != "meta"
    assert gate.bias.device.type != "meta"
    wrapper.model.to("cpu")
    with torch.inference_mode():
        logits = wrapper.model(ids, use_cache=False).logits
    assert torch.isfinite(logits).all()


def test_standalone_matches_integrated_and_uses_custom_cache():
    model = tiny_model()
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


def test_looped_capture_records_both_invocations_per_layer():
    from gptqmodel.models.definitions.iquestloopcoder import IQuestLoopCoderQModel
    from gptqmodel.quantization import QuantizeConfig

    model = tiny_model()
    wrapper = IQuestLoopCoderQModel(
        model=model, quantized=False, quantize_config=QuantizeConfig(bits=4, group_size=16)
    )
    ids = torch.tensor([[3, 4, 5, 6]])
    cache = wrapper.build_quantization_input_cache(
        layers=list(model.model.layers),
        calibration_data=[{"input_ids": ids, "attention_mask": torch.ones_like(ids)}],
        use_cache=False,
        layer_names=["model.layers.0", "model.layers.1"],
    )
    assert [len(bucket["layer_inputs"]) for bucket in wrapper._looped_per_layer.values()] == [2, 2]
    assert [kwargs["pass_index"] for kwargs in cache.layer_input_kwargs] == [0, 1]
    assert "replay_global_key_value" in cache.layer_input_kwargs[1]


def test_plain_quantization_keeps_gate_and_norms_dense_and_round_trips(tmp_path):
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    from gptqmodel import BACKEND, CalibrationConfig, GPTQModel
    from gptqmodel.nn_modules.qlinear.torch import TorchLinear
    from gptqmodel.quantization import QuantizeConfig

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

    wrapper = GPTQModel.load(
        str(source),
        quantize_config=QuantizeConfig(
            bits=4, group_size=16, offload_to_disk_path=str(tmp_path / "offload")
        ),
        backend=BACKEND.TORCH,
        dtype=torch.float16,
    )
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
    assert {
        name for name, module in wrapper.model.named_modules()
        if isinstance(module, TorchLinear)
    } == expected
    for layer in wrapper.model.model.layers:
        assert type(layer.self_attn.query_gate).__name__ == "QueryGate"
        assert not isinstance(layer.self_attn.query_gate, torch.nn.Linear)
        assert not isinstance(layer.input_layernorm, torch.nn.Linear)

    wrapper.model.to("cpu")
    ids = torch.tensor([[3, 4, 5, 6]])
    with torch.inference_mode():
        reference = wrapper.model(ids, use_cache=False).logits
    saved = tmp_path / "saved"
    wrapper.save(str(saved))
    reloaded = GPTQModel.load(str(saved), backend=BACKEND.TORCH, dtype=torch.float16)
    with torch.inference_mode():
        actual = reloaded.model(ids, use_cache=False).logits
    torch.testing.assert_close(actual, reference, atol=0, rtol=0)
