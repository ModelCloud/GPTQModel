# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Released InternVL chat layout and packed prepared-media parity."""

import hashlib
import json
from copy import deepcopy

import pytest
import torch

from tests.test_internvl_chat_local_port import tiny_config
from tests.test_standalone_llama import _worker


def _released_experts(state):
    for name, value in state.items():
        owner, _, leaf = name.rpartition(".")
        if owner.endswith(".mlp.experts") and leaf == "gate_up_proj":
            for index, pair in enumerate(value):
                gate, up = pair.chunk(2, dim=0)
                yield f"{owner}.{index}.gate_proj.weight", gate.contiguous()
                yield f"{owner}.{index}.up_proj.weight", up.contiguous()
        elif owner.endswith(".mlp.experts") and leaf == "down_proj":
            for index, weight in enumerate(value):
                yield f"{owner}.{index}.down_proj.weight", weight.contiguous()
        else:
            yield name, value


# Canonical standalone attention slots map onto the reference family's spelling.
_REFERENCE_ATTENTION_SLOTS = {"q": "q_proj", "k": "k_proj", "v": "v_proj", "qkv": "qkv_proj"}


def _reference_module_name(name):
    parent, separator, tail = name.rpartition("self_attn.")
    if not separator:
        return name
    slot, dot, rest = tail.partition(".")
    mapped = _REFERENCE_ATTENTION_SLOTS.get(slot)
    return f"{parent}self_attn.{mapped}{dot}{rest}" if mapped else name


def _packed_oracle_weight(oracle, name):
    if ".mlp.experts." not in name:
        return oracle.get_submodule(_reference_module_name(name)).weight
    owner, _, selector = name.partition(".mlp.experts.")
    index, projection = selector.split(".")
    experts = oracle.get_submodule(owner + ".mlp.experts")
    if projection == "down_proj":
        return experts.down_proj[int(index)]
    return experts.gate_up_proj[int(index)].chunk(2, dim=0)[int(projection == "up_proj")]


@pytest.fixture(scope="module", params=[
    "Qwen2ForCausalLM", "Qwen3ForCausalLM", "Qwen3MoeForCausalLM", "InternLM2ForCausalLM", "Phi3ForCausalLM",
    "LlamaForCausalLM",
])
def legacy_internvl(request, tmp_path_factory):
    from safetensors.torch import save_file

    from gptqmodel.models.ports.internvl_chat.modeling_internvl_chat import InternVLChatModel

    architecture = request.param
    options = {
        "llm": {
            "hidden_size": 32,
            "head_dim": 16,
            "intermediate_size": 32,
            "moe_intermediate_size": 32,
            "num_experts": 2 if architecture == "Qwen3MoeForCausalLM" else 0,
        },
        "vision": {"qk_normalization": architecture == "InternLM2ForCausalLM"},
        "ps_version": "v1" if architecture == "Qwen2ForCausalLM" else "v2",
        "img_context_token_id": 45,
    }
    if architecture == "Phi3ForCausalLM":
        options["llm"]["original_max_position_embeddings"] = 16
        options["llm"]["rope_parameters"] = {
            "rope_type": "longrope", "short_factor": [1.0, 1.2] * 4, "long_factor": [2.0, 2.4] * 4,
            "original_max_position_embeddings": 16, "rope_theta": 10000.0,
        }
    elif architecture == "LlamaForCausalLM":
        options["llm"]["rope_parameters"] = {"rope_type": "dynamic", "factor": 3.0, "rope_theta": 10000.0}
    config = tiny_config(architecture, **options)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(733)
        oracle = InternVLChatModel(config).eval()
    root = tmp_path_factory.mktemp("standalone-internvl-chat")
    source = root / "source"
    source.mkdir()
    payload = config.to_dict()
    payload.pop("img_context_token_id")
    if architecture == "Phi3ForCausalLM":
        rotary = payload["llm_config"].pop("rope_parameters")
        payload["llm_config"]["rope_scaling"] = {
            "type": "su", "short_factor": rotary["short_factor"], "long_factor": rotary["long_factor"],
        }
        payload["llm_config"]["original_max_position_embeddings"] = 16
    payload["auto_map"] = {"AutoModelForCausalLM": "fail.Model"}
    (source / "config.json").write_text(json.dumps(payload))
    (source / "fail.py").write_text("raise AssertionError('checkpoint Python executed')\n")
    save_file(dict(_released_experts(oracle.state_dict())), source / "model.safetensors")
    packed = {}
    for mode in ("convert", "convert_gptq_v2"):
        packed[mode] = root / mode
        _worker(mode, source, "cpu", packed[mode])
    return oracle, packed


@pytest.mark.parametrize("format_", ["convert", "convert_gptq_v2"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required",
))])
@torch.inference_mode()
def test_internvl_chat_packed_media(legacy_internvl, format_, device):
    from gptqmodel_torch import load_checkpoint

    reference, paths = legacy_internvl
    model = load_checkpoint(paths[format_], device=device)
    oracle = deepcopy(reference).to(device)
    for name, projection in model.named_modules():
        if hasattr(projection, "qweight"):
            assert name.startswith("language_model.model.layers.")
            identity = torch.eye(projection.in_features, device=device, dtype=model.dtype)
            _packed_oracle_weight(oracle, name).copy_(projection(identity).T)
    if model.language_model.family in ("phi3", "llama"):
        for offset in (0, 72):
            positions = torch.arange(offset, offset + 8, device=device)[None]
            expected = oracle.language_model.model.rotary_emb(model.get_input_embeddings().weight, positions)
            actual = model.language_model.rotary_embeddings(positions, model.dtype)
            for table, reference_table in zip(actual, expected, strict=True):
                torch.testing.assert_close(table.squeeze(1), reference_table)

    generator = torch.Generator().manual_seed(233)
    tiles = torch.randn((3, 3, 8, 8), generator=generator).to(device)
    media = (tiles, tiles.flip(0))
    ids = torch.tensor([[3, *([45] * 4), 8, *([45] * 4), 6, 11]], device=device)
    flags = torch.tensor([[1], [0], [1]], device=device)
    expected = []
    for pixels in media:
        features = oracle.extract_feature(pixels)
        torch.testing.assert_close(model.get_image_features(pixels), features, atol=2e-5, rtol=2e-4)
        output = oracle(pixel_values=pixels, input_ids=ids, image_flags=flags, use_cache=True)
        direct = model(ids, pixel_values=pixels, image_flags=flags, img_context_token_id=45, use_cache=True)
        torch.testing.assert_close(direct.logits, output.logits, atol=4e-5, rtol=3e-4)
        prefix = model(ids[:, :-2], visual_features=features, image_flags=flags, img_context_token_id=45,
                       use_cache=True)
        suffix = model(ids[:, -2:], cache=prefix.cache, use_cache=True)
        torch.testing.assert_close(suffix.logits, output.logits[:, -2:], atol=4e-5, rtol=3e-4)
        tokens = []
        for _ in range(3):
            token = output.logits[0, -1].argmax().item()
            tokens.append(token)
            output = oracle(input_ids=ids.new_tensor([[token]]), cache=output.cache, use_cache=True)
        expected.append(tokens)

    flat_features = oracle.extract_feature(media[1])[flags[:, 0].bool()].flatten(0, 1)
    processor_inputs = (
        {"pixel_values": media[0], "image_flags": flags, "img_context_token_id": 45},
        {"visual_features": flat_features, "img_context_token_id": 45},
    )
    dispatcher = model.continuous_dispatch(page_size=2)
    calls = []
    hook = model.vision_model.register_forward_hook(lambda *_: calls.append(True))
    observed = [[], []]
    try:
        for step in range(12):
            if step in (0, 1):
                dispatcher.submit(step, ids[0], processor_inputs=processor_inputs[step], max_new_tokens=3)
            for index, token, _ in dispatcher.step():
                observed[index].append(token)
    finally:
        hook.remove()
    assert observed == expected and calls == [True]
    assert not dispatcher._prefix
    with pytest.raises(ValueError, match="one entry per image tile"):
        model(ids, pixel_values=tiles, image_flags=flags[:1], img_context_token_id=45)
    with pytest.raises(ValueError, match="img_context_token_id"):
        model(ids, pixel_values=tiles)


_RELEASED_TEXT = {
    "qwen2": ({
        "hidden_size": 896, "intermediate_size": 4864, "num_hidden_layers": 24,
        "num_attention_heads": 14, "num_key_value_heads": 2, "vocab_size": 151655,
    }, 637, "02c219fee338a9f4e091f755c744718ca17d20c14584839c5b56bda9c76ad777"),
    "qwen3": ({
        "hidden_size": 1024, "intermediate_size": 3072, "num_hidden_layers": 28,
        "num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": 128, "vocab_size": 151936,
    }, 657, "5744d4f655ec2c7aaa04a867532de870de8d2351db4f76b3673e73572376c835"),
    "internlm2": ({
        "hidden_size": 4096, "intermediate_size": 14336, "num_hidden_layers": 32, "bias": False,
        "num_attention_heads": 32, "num_key_value_heads": 8, "vocab_size": 92553,
    }, 573, "e063ecaa7a6ae9444bf49a0c1c286c46476f932570ef0f1466373fe176d9f365"),
    "phi3": ({
        "hidden_size": 3072, "intermediate_size": 8192, "num_hidden_layers": 32,
        "num_attention_heads": 32, "num_key_value_heads": 32, "vocab_size": 32020,
    }, 541, "9356ca9619f3cd77b6e2c25a02f1deec2e4b07e143d445596489f70252330a7f"),
    "qwen3_moe": ({
        "hidden_size": 2048, "intermediate_size": 6144, "num_hidden_layers": 48,
        "num_attention_heads": 32, "num_key_value_heads": 4, "head_dim": 128, "vocab_size": 151936,
        "num_experts": 128, "num_experts_per_tok": 8, "moe_intermediate_size": 768,
    }, 19213, "a2000a25d21df44018866d1c7724c24cecb804ed5439a68711b01483aedc37df"),
}


@pytest.mark.parametrize("text_type", tuple(_RELEASED_TEXT))
def test_internvl_chat_released_headers(text_type):
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.llama import decoder_class

    text, count, digest = _RELEASED_TEXT[text_type]
    config = {
        "model_type": "internvl_chat", "architectures": ["InternVLChatModel"],
        "llm_config": dict(text, model_type=text_type),
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128, "zero_point": True},
    }
    with torch.device("meta"):
        model = decoder_class(config)(config)
    shapes, _ = _source_shapes(model)
    assert len(shapes) == count
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == digest


def test_early_internvl_chat_released_header():
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.internvl_chat import StandaloneInternVLChat

    config = {
        "model_type": "internvl_chat", "ps_version": "v1",
        "vision_config": {
            "hidden_size": 3200, "intermediate_size": 12800, "num_hidden_layers": 45,
            "num_attention_heads": 25, "qkv_bias": False, "qk_normalization": True, "norm_type": "rms_norm",
        },
        "llm_config": {
            "model_type": "llama", "vocab_size": 64007, "hidden_size": 7168, "intermediate_size": 20480,
            "num_hidden_layers": 60, "num_attention_heads": 56, "num_key_value_heads": 8,
            "rope_theta": 5000000, "max_position_embeddings": 4096, "rope_scaling": {"type": "dynamic", "factor": 3.0},
        },
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128, "zero_point": True},
    }
    with torch.device("meta"):
        model = StandaloneInternVLChat(config)
    shapes, _ = _source_shapes(model)
    assert len(shapes) == 1138
    digest = hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == "7e7bb2b59d5d93dcf6a00a37ee1c7b16f193ab0d311436e4b2af0128a9880d73"


class _BatchChatTokenizer:
    """Minimal tokenizer: one token per character, deterministic decoding."""

    pad_token_id = 0

    def __init__(self):
        self.padding_side = "right"

    def convert_tokens_to_ids(self, token):
        return 7 if token == "<IMG_CONTEXT>" else 3

    def __call__(self, queries, return_tensors="pt", padding=True):
        width = max(len(query) for query in queries)
        input_ids = torch.zeros(len(queries), width, dtype=torch.long)
        attention_mask = torch.zeros(len(queries), width, dtype=torch.long)
        for index, query in enumerate(queries):
            input_ids[index, : len(query)] = 1
            attention_mask[index, : len(query)] = 1
        return {"input_ids": input_ids, "attention_mask": attention_mask}

    def batch_decode(self, output, skip_special_tokens=True):
        return [f"answer-{index}" for index in range(output.shape[0])]


def _batch_chat_harness():
    from gptqmodel.models.ports.internvl_chat.modeling_internvl_chat import InternVLChatModel

    class _Harness:
        batch_chat = InternVLChatModel.batch_chat

        def __init__(self):
            self.num_image_token = 1
            self.template = "internvl2_5"
            self.system_message = "system"
            self.device = torch.device("cpu")
            self.img_context_token_id = None
            self.calls = []

        def generate(self, **kwargs):
            self.calls.append(kwargs)
            return torch.zeros(kwargs["input_ids"].shape[0], 1, dtype=torch.long)

    return _Harness()


def test_batch_chat_text_only_answers_every_question():
    """A text-only batch must not need an explicit ``num_patches_list`` (#7820)."""

    harness = _batch_chat_harness()

    responses = harness.batch_chat(
        _BatchChatTokenizer(),
        pixel_values=None,
        questions=["Hello", "Hi"],
        generation_config={},
    )

    assert responses == ["answer-0", "answer-1"]
    assert harness.calls[-1]["pixel_values"] is None
    assert harness.calls[-1]["input_ids"].shape[0] == 2


def test_batch_chat_rejects_a_count_mismatch():
    harness = _batch_chat_harness()

    with pytest.raises(ValueError, match="num_patches_list"):
        harness.batch_chat(
            _BatchChatTokenizer(),
            pixel_values=None,
            questions=["Hello", "Hi"],
            generation_config={},
            num_patches_list=[0],
        )


def test_batch_chat_restores_tokenizer_padding_side():
    """The caller's padding policy must survive a successful batch (#7881)."""

    tokenizer = _BatchChatTokenizer()

    _batch_chat_harness().batch_chat(
        tokenizer,
        pixel_values=None,
        questions=["Hello", "Hi"],
        generation_config={},
    )

    assert tokenizer.padding_side == "right"


def test_batch_chat_restores_tokenizer_padding_side_after_error():
    """A generation failure must not leave the caller's tokenizer left-padded (#7881)."""

    harness = _batch_chat_harness()
    tokenizer = _BatchChatTokenizer()

    def _fail(**kwargs):
        raise RuntimeError("generation failed")

    harness.generate = _fail

    with pytest.raises(RuntimeError, match="generation failed"):
        harness.batch_chat(
            tokenizer,
            pixel_values=None,
            questions=["Hello", "Hi"],
            generation_config={},
        )

    assert tokenizer.padding_side == "right"
