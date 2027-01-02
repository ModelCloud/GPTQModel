# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""LED sparse/global attention, released checkpoint ownership, and packing."""

import hashlib
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from gptqmodel import (
    BACKEND,
    AWQConfig,
    CalibrationConfig,
    DtypeConfig,
    EagerAttn,
    GPTQConfig,
    GPTQModel,
    HubConfig,
    OffloadConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.led import LEDQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.led.attention import LEDAttnMask
from gptqmodel.models.ports.led.checkpoint import checkpoint_key
from gptqmodel.models.ports.led.configuration import LEDConfig
from gptqmodel.models.ports.led.modeling import LEDForConditionalGeneration, LEDForQuestionAnswering
from gptqmodel.weight_loader import safe_open, send_to_device
from tests.tiny_tokenizer import write_tiny_tokenizer


FIXTURE = Path(__file__).parents[1] / "fixtures" / "ports" / "led" / "base_16384_ms2_config.json"
PACKED = {
    "self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "cross_attn.q", "cross_attn.k", "cross_attn.v",
    "cross_attn.out", "mlp.up", "mlp.down",
}
TIED = {"model.encoder.token_embedding.weight", "model.decoder.token_embedding.weight", "lm_head.weight"}


def tiny_config():
    return LEDConfig(
        vocab_size=64, hidden_size=32, encoder_layers=2, decoder_layers=2,
        encoder_attention_heads=4, decoder_attention_heads=4, encoder_ffn_dim=64, decoder_ffn_dim=64,
        max_encoder_position_embeddings=31, max_decoder_position_embeddings=20, attention_window=[4, 8],
        architectures=["LEDForConditionalGeneration"], attn_implementation="eager",
    )


@torch.no_grad()
def test_led_sdpa_prefill_and_cached_decode_attend_to_the_full_source():
    model = LEDForConditionalGeneration(tiny_config()).eval()
    source = torch.tensor([[3, 9, 7, 5, 2, 6, 4, 8]])
    tokens = torch.tensor([[2, 5, 7, 6]])
    memory = model.get_encoder()(source)
    expected = model(encoder_outputs=memory, decoder_input_ids=tokens, use_cache=False).logits
    model.get_decoder().config.resolved_attn = "sdpa"
    actual = model(encoder_outputs=memory, decoder_input_ids=tokens, use_cache=False).logits
    cache = None
    steps = []
    for token in tokens.split(1, dim=1):
        step = model(encoder_outputs=memory, decoder_input_ids=token, use_cache=True, cache=cache)
        steps.append(step.logits)
        cache = step.cache
    torch.testing.assert_close(torch.cat(steps, dim=1), expected)
    torch.testing.assert_close(actual, expected)


def released_name(name):
    replacements = {
        "position_embedding": "embed_positions", "token_embedding_layernorm": "layernorm_embedding",
        "cross_attn_layer_norm": "encoder_attn_layer_norm",
        "final_layernorm": "final_layer_norm",
    }
    destination = ".".join(replacements.get(term, term) for term in name.split("."))
    if destination.startswith("model."):
        destination = "led." + destination.removeprefix("model.")
    destination = destination.replace(".mlp.up.", ".fc1.").replace(".mlp.down.", ".fc2.")
    is_encoder = destination.startswith("led.encoder.")
    for leaf, long_name in {"q": "query", "k": "key", "v": "value"}.items():
        for suffix in ("", "_global"):
            destination = destination.replace(
                f".self_attn.{leaf}{suffix}.",
                f".self_attn.longformer_self_attn.{long_name}{suffix}." if is_encoder else f".self_attn.{leaf}_proj.",
            )
        destination = destination.replace(f".cross_attn.{leaf}.", f".encoder_attn.{leaf}_proj.")
    return (
        destination.replace(".self_attn.out.", ".self_attn.output." if is_encoder else ".self_attn.out_proj.")
        .replace(".cross_attn.out.", ".encoder_attn.out_proj.")
    )


def test_released_led_checkpoint_inventory_and_module_plan():
    config = LEDConfig.from_dict(json.loads(FIXTURE.read_text()))
    with torch.device("meta"):
        model = LEDForConditionalGeneration(config)
    state = model.state_dict()
    rows = sorted([released_name(key), list(value.shape)] for key, value in state.items() if key not in TIED)
    assert len(rows) == 296
    digest = hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()
    assert digest == "f14a3abdad3dd9d4c18456c149bd3a44a456a4861c7ecea9cac11a8f3f0c9340"
    assert {checkpoint_key(name) for name, _ in rows} == set(state) - TIED
    layer = model.model.decoder.layers[0]
    for name in PACKED:
        assert isinstance(layer.get_submodule(name), torch.nn.Linear)
    names = {key.rsplit(".", 1)[0] for key in layer.state_dict()}
    plan = ModulePlan.from_tree(LEDQModel.module_tree)
    assert {name for name in names if plan.find(name).quantize} == PACKED
    assert all("!" in plan.find(name).flags for name in names - PACKED)
    assert names - PACKED == {"self_attn_layer_norm", "cross_attn_layer_norm", "final_layernorm"}


def test_sparse_attention_obeys_global_and_local_visibility():
    torch.manual_seed(17)
    attn = LEDForConditionalGeneration(tiny_config()).eval().get_encoder().layers[1].self_attn
    hidden = torch.randn(3, 13, 32)
    keep = torch.tensor([[1] * 12 + [0], [1] * 7 + [0] * 6, [0] * 13], dtype=torch.bool)
    global_keep = torch.zeros_like(keep)
    global_keep[0, [1, 10]] = True
    mask = LEDAttnMask.build(keep, global_keep, 8)
    transported = send_to_device(mask, "meta")
    assert type(transported) is LEDAttnMask
    assert transported.global_indices.device.type == transported.slots.device.type == "meta"

    actual, local_weights, global_weights = attn(hidden, mask, output_attentions=True)
    expected = torch.zeros_like(hidden)
    width = attn.head_dim

    def heads(linear, value):
        return linear(value).reshape(-1, attn.attn_heads, width)

    for row in range(hidden.size(0)):
        for i in range(hidden.size(1)):
            if not keep[row, i]:
                continue
            if global_keep[row, i]:
                q, k, v = attn.q_global, attn.k_global, attn.v_global
                selected = keep[row]
            else:
                q, k, v = attn.q, attn.k, attn.v
                neighborhood = (torch.arange(hidden.size(1)) - i).abs() <= 4
                selected = keep[row] & (neighborhood | global_keep[row])
            query = heads(q, hidden[row, i])
            keys = heads(k, hidden[row, selected])
            values = heads(v, hidden[row, selected])
            scores = torch.einsum("qhd,khd->qhk", query, keys) / width ** 0.5
            expected[row, i] = torch.einsum("qhk,khd->qhd", scores.softmax(-1), values).flatten()
    torch.testing.assert_close(actual, attn.out(expected), atol=3e-7, rtol=0)
    assert local_weights.shape == (3, 4, 13, 11)
    assert global_weights.shape == (3, 4, 16, 2)
    assert not local_weights[0, :, [1, 10]].count_nonzero()
    assert not local_weights[2].count_nonzero()
    assert not global_weights[0, :, 12:].count_nonzero()


@pytest.mark.parametrize("use_static_cache", [False, True])
def test_left_padded_source_and_global_masks_survive_cached_generation(use_static_cache):
    torch.manual_seed(23)
    model = LEDForConditionalGeneration(tiny_config()).eval()
    tokens = torch.tensor([[0, 7, 8, 9, 2, 1, 1], [1, 1, 0, 17, 19, 20, 2]])
    keep = tokens.ne(1)
    global_mask = torch.zeros_like(keep)
    global_mask[1, [2, 6]] = True
    decoder = torch.tensor([[2, 0, 20], [2, 0, 31]])
    inputs = {"input_ids": tokens, "attention_mask": keep, "global_attention_mask": global_mask, "decoder_input_ids": decoder}
    with torch.inference_mode():
        dense = model(**inputs, output_attentions=True, use_cache=False).logits
        first = model(**{**inputs, "decoder_input_ids": decoder[:, :2]}, use_cache=True)
        continuation = model(
            attention_mask=keep, encoder_outputs=(first.encoder_last_hidden_state,),
            decoder_input_ids=decoder[:, 2:], cache=first.cache, use_cache=True,
        )
        torch.testing.assert_close(continuation.logits, dense[:, -1:], atol=5e-7, rtol=0)
        uncached = model.generate(**inputs, max_new_tokens=4, use_cache=False)
        options = {"cache_implementation": "static"} if use_static_cache else {}
        cached = model.generate(**inputs, max_new_tokens=4, use_cache=True, **options)
    torch.testing.assert_close(cached, uncached, atol=0, rtol=0)
    with pytest.raises(ValueError, match="nonempty"):
        model.get_encoder()(tokens[:, :0])


def save_released_checkpoint(dense, source):
    source.mkdir(parents=True)
    dense.config.save(source)
    write_tiny_tokenizer(source)
    entries = {released_name(key): value.contiguous() for key, value in dense.state_dict().items() if key not in TIED}
    save_file(entries, source / "model.safetensors")


@pytest.mark.parametrize(("quant_type", "device"), [
    (GPTQConfig, "cpu"),
    (AWQConfig, "cpu"),
    pytest.param(GPTQConfig, "cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
def test_released_namespace_quantization_round_trip(tmp_path, quant_type, device):
    torch.manual_seed(29)
    dense = LEDForConditionalGeneration(tiny_config()).eval()
    root = tmp_path / "source"
    folder = "published/variant"
    source = root / folder
    save_released_checkpoint(dense, source)
    eager = LEDQModel.loader.load(source, local_files_only=True, dtype=torch.float32, attn_implementation="eager")
    ids = torch.tensor([[0, 5, 8, 20, 31, 7, 2], [0, 14, 10, 7, 31, 2, 1]])
    keep = ids.ne(1)
    global_mask = torch.zeros_like(keep)
    global_mask[:, 0] = True
    global_mask[0, -2] = True
    labels = torch.tensor([[0, 5, 41, 31, 2], [0, 6, 7, 21, 2]])
    inputs = {"input_ids": ids, "attention_mask": keep, "global_attention_mask": global_mask}
    reference = dense(**inputs, labels=labels)
    torch.testing.assert_close(eager(**inputs, labels=labels).logits, reference.logits, atol=0, rtol=0)
    torch.testing.assert_close(
        reference.loss, F.cross_entropy(reference.logits.flatten(0, 1), labels.flatten()), atol=0, rtol=0,
    )
    quant = quant_type(bits=4, group_size=16, placement=PlacementConfig(device=device), fallback=None, offload=OffloadConfig(enabled=True))
    wrapper = GPTQModel.load(
        root, hub=HubConfig(subfolder=folder, offline=True), quantization=quant, dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH,
    )
    assert wrapper.checkpoint_source.resolve_tensor_source("model.encoder.layers.0.self_attn.k_global", "weight")[0] == (
        "led.encoder.layers.0.self_attn.longformer_self_attn.key_global.weight"
    )
    calibration = [
        {key: tensor[i:i + 1] for key, tensor in dict(inputs, labels=labels).items()}
        for i in range(ids.size(0))
    ]
    wrapper.quantize(CalibrationConfig(dataset=calibration, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    expected = wrapper.generate(**inputs, max_new_tokens=3)
    packed = tmp_path / "packed"
    wrapper.save(packed)
    with safe_open(packed / "model.safetensors", framework="pt") as archive:
        quantized = {key for key in archive.keys() if key.endswith(".qweight")}
    assert quantized == {f"model.decoder.layers.{i}.{name}.qweight" for i in range(2) for name in PACKED}
    restored = GPTQModel.load(packed, placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH, hub=HubConfig(offline=True))
    torch.testing.assert_close(restored.generate(**inputs, max_new_tokens=3), expected, atol=0, rtol=0)
    for name in ("model.encoder.layers.0.self_attn.k_global.weight", "model.encoder.position_embedding.weight"):
        actual = restored.model.state_dict()[name]
        torch.testing.assert_close(actual, dense.state_dict()[name].to(actual), atol=0, rtol=0)
    assert restored.model.get_input_embeddings().weight is restored.model.lm_head.weight


@pytest.mark.parametrize("tied", [True, False])
@torch.no_grad()
def test_led_resize_preserves_logits_and_updates_both_stacks(tied):
    config = tiny_config()
    config.tie_word_embeddings = tied
    model = LEDForConditionalGeneration(config).eval()
    model.final_logits_bias[0, 7] = 0.5
    ids = torch.tensor([[2, 5, 7, 6]])
    expected = model(ids, decoder_input_ids=ids).logits
    for size, padded in [(69, 72), (48, 48)]:
        embeddings = model.resize_token_embeddings(size, pad_to_multiple_of=8, mean_resizing=False)
        assert embeddings.num_embeddings == config.vocab == model.lm_head.out_features == padded
        for stack in (model.get_encoder(), model.get_decoder()):
            assert stack.token_embedding.num_embeddings == stack.config.vocab == padded
        assert (model.lm_head.weight is embeddings.weight) == tied
        assert model.final_logits_bias.shape == (1, padded)
        assert model.final_logits_bias[0, 7] == 0.5
        assert not model.final_logits_bias[:, 64:].any()
        torch.testing.assert_close(model(ids, decoder_input_ids=ids).logits[..., :64], expected[..., :padded])


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_led_span_checkpoint_and_packed_reload(tmp_path, recipe):
    config = tiny_config()
    config.architectures = ["LEDForQuestionAnswering"]
    dense = LEDForQuestionAnswering(config).eval()
    source = tmp_path / "source"
    save_released_checkpoint(dense, source)
    ids = torch.tensor([[0, 5, 8, 20, 31, 7, 2], [0, 14, 10, 7, 31, 2, 1]])
    inputs = {"input_ids": ids, "attention_mask": ids.ne(1), "global_attention_mask": ids.eq(0)}
    cpu = PlacementConfig(device="cpu")
    options = {"backend": BACKEND.TORCH, "hub": HubConfig(offline=True), "attn": EagerAttn(),
               "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = recipe(bits=4, group_size=16, placement=cpu, fallback=None)
    wrapper = GPTQModel.load(source, quantization=quant, **options)
    rows = [{key: value[i:i + 1] for key, value in inputs.items()} for i in range(2)]
    wrapper.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    packed = tmp_path / "packed"
    wrapper.save(packed)
    with safe_open(packed / "model.safetensors", framework="pt") as archive:
        quantized = {key for key in archive.keys() if key.endswith(".qweight")}
    assert quantized == {f"model.decoder.layers.{i}.{name}.qweight" for i in range(2) for name in PACKED}
    restored = GPTQModel.load(packed, placement=cpu, **options)
    assert type(restored.model) is LEDForQuestionAnswering
    assert restored.model.model.decoder.config.resolved_attn == "eager"
    assert restored.model.model.shared.weight is restored.model.model.decoder.token_embedding.weight
    torch.testing.assert_close(restored.model.qa_outputs.weight, dense.qa_outputs.weight.bfloat16(), rtol=0, atol=0)
    with torch.inference_mode():
        expected = wrapper.model(**inputs, use_cache=False)
        actual = restored.model(**inputs, use_cache=False)
        torch.testing.assert_close(dict(actual), dict(expected), rtol=0, atol=0)


@torch.inference_mode()
def test_led_span_scores_and_loss():
    reference = pytest.importorskip("transformers", minversion="5.26.0")
    config = tiny_config()
    model = LEDForQuestionAnswering(config).eval()
    oracle = reference.LEDForQuestionAnswering(reference.LEDConfig(
        vocab_size=64, d_model=32, encoder_layers=2, decoder_layers=2, encoder_attention_heads=4,
        decoder_attention_heads=4, encoder_ffn_dim=64, decoder_ffn_dim=64, max_encoder_position_embeddings=31,
        max_decoder_position_embeddings=20, attention_window=[4, 8], attn_implementation="eager",
    )).eval()
    model.load_state_dict({checkpoint_key(k): v for k, v in oracle.state_dict().items()})
    ids = torch.tensor([[0, 5, 8, 20, 31, 7, 2], [0, 14, 10, 7, 31, 2, 1]])
    inputs = {"input_ids": ids, "attention_mask": ids.ne(1), "global_attention_mask": ids.eq(0),
              "start_positions": torch.tensor([2, 1]), "end_positions": torch.tensor([4, 3])}
    expected = oracle(**inputs)
    actual = model(**inputs)
    for key in ("start_logits", "end_logits", "loss"):
        torch.testing.assert_close(actual[key], expected[key])
