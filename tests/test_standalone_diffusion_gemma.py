# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from safetensors.torch import load_file

from gptqmodel_torch import load_checkpoint
from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint
from gptqmodel_torch.diffusion_dispatch import BlockDiffusionCache
from gptqmodel_torch.dispatch import _ExactPrefillIndex
from tests.test_diffusion_gemma_support import _tiny_config
from tests.test_standalone_beam import unpack_weights
from tests.test_torch_diffusion_dispatch import _drain


_CALIBRATION_ROWS = [[4, 5, 6, 7, 8, 9, 10, 11, 12], [7, 4, 3, 15, 6, 16, 9, 1]]

@pytest.fixture(scope="module")
def release_layout(tmp_path_factory):
    from gptqmodel.models.ports.native.diffusion_gemma.configuration_diffusion_gemma import DiffusionGemmaConfig
    from gptqmodel.models.ports.native.diffusion_gemma.modeling_diffusion_gemma import DiffusionGemmaForBlockDiffusion

    config = _tiny_config().to_dict()
    config["text_config"].update(
        hidden_size=32, intermediate_size=48, moe_intermediate_size=16,
        num_experts=3, top_k_experts=2,
    )
    config["text_config"]["per_layer_config"]["1"] = {
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16, "intermediate_size": 32,
    }
    config = DiffusionGemmaConfig.from_dict(config)
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(955)
        reference = DiffusionGemmaForBlockDiffusion(config).eval()
        for key, parameter in reference.named_parameters():
            if "norm.weight" in key or key.endswith(("router.scale", "router.per_expert_scale")):
                parameter.uniform_(0.65, 1.35)
            else:
                parameter.normal_(std=0.12)
        for i, (encoder, decoder) in enumerate(zip(reference.model.encoder.language_model.layers, reference.model.decoder.layers)):
            encoder.layer_scalar.fill_(0.91 + i * 0.05)
            decoder.layer_scalar.fill_(0.99 + i * 0.12)
    source = tmp_path_factory.mktemp("diffusion-gemma-bf16")
    reference.save_pretrained(source)
    physical = load_file(source / "model.safetensors")
    assert "model.decoder.layers.1.experts.gate_up_proj" in physical
    assert "model.decoder.layers.1.self_attn.v_proj.weight" not in physical
    assert "model.encoder.language_model.layers.1.input_layernorm.weight" not in physical
    assert "model.encoder.language_model.layers.1.layer_scalar" in physical
    return source, config


def _oracle(packed, checkpoint_format, config):
    from gptqmodel.models.ports.native.diffusion_gemma.modeling_diffusion_gemma import DiffusionGemmaForBlockDiffusion

    reference = DiffusionGemmaForBlockDiffusion(config).eval()
    dense = unpack_weights(dict(checkpoint_tensors(packed)), checkpoint_format, 16, torch.float32)
    for i in range(config.text_config.num_hidden_layers):
        bank = f"model.decoder.layers.{i}.experts"
        gate_up, down = [], []
        for j in range(config.text_config.num_experts):
            owner = f"{bank}.{j}"
            gate_up.append(torch.cat([dense.pop(f"{owner}.{key}.weight") for key in ("gate_proj", "up_proj")]))
            down.append(dense.pop(f"{owner}.down_proj.weight"))
        dense[f"{bank}.gate_up_proj"] = torch.stack(gate_up)
        dense[f"{bank}.down_proj"] = torch.stack(down)
    for name, value in tuple(dense.items()):
        if name.startswith("model.decoder.") and "self_conditioning" not in name and not name.endswith(".layer_scalar"):
            dense[name.replace("model.decoder.", "model.encoder.language_model.", 1)] = value
    dense["lm_head.weight"] = dense["model.decoder.embed_tokens.weight"]
    reference.load_state_dict(dense)
    return reference


@pytest.mark.parametrize(
    ("checkpoint_format", "calibrated"), [("gemm", False), ("gptq_v2", False), ("gptq_v2", True)],
    ids=["awq-weight-only", "gptq-weight-only", "gptq-calibrated"],
)
@torch.inference_mode()
def test_packed_model_matches_encoder_canvas_and_native_sampler(release_layout, tmp_path, checkpoint_format, calibrated):
    source, config = release_layout
    calibration = _CALIBRATION_ROWS if calibrated else None
    packed = quantize_checkpoint(
        source, tmp_path / checkpoint_format, group_size=16, checkpoint_format=checkpoint_format,
        calibration_data=calibration, desc_act=calibrated,
    )
    model = load_checkpoint(packed, dtype=torch.float32)
    reference = _oracle(packed, checkpoint_format, config)
    assert model.lm_head.weight is model.token_embedding.weight
    assert model.text_backbone.self_conditioning.gate_proj.out_features == 48
    if calibrated:
        source_weights = load_file(source / "model.safetensors")
        gate = model.text_backbone.self_conditioning.gate_proj
        torch.testing.assert_close(
            gate.weight, source_weights["model.decoder.self_conditioning.gate_proj.weight"], atol=0, rtol=0,
        )
        attention = model.text_backbone.layers[0].self_attn
        assert not torch.equal(attention.q_proj.g_idx, torch.arange(32, dtype=torch.int32) // 16)
    ids = torch.tensor([[4, 5, 6, 7, 8, 9, 10, 11, 12], [12, 11, 10, 9, 8, 7, 6, 5, 4]])
    cache = BlockDiffusionCache(model.text_config, 14, 2)
    control = BlockDiffusionCache(config.text_config, 14, 2)
    hidden = model.encode(ids, cache)
    expected_hidden = reference.model.encoder(input_ids=ids, cache=control).last_hidden_state
    torch.testing.assert_close(hidden, expected_hidden, atol=2e-6, rtol=2e-5)
    assert cache.layers[0].keys.shape == (2, 1, 7, 8)
    assert cache.layers[1].keys.shape == (2, 1, 9, 16)
    for a, b in zip(cache.layers, control.layers, strict=True):
        torch.testing.assert_close(a.keys, b.keys, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(a.values, b.values, atol=2e-6, rtol=2e-5)
    committed = [(layer.keys.clone(), layer.values.clone()) for layer in cache.layers]
    canvas = torch.tensor([[12, 13, 14, 15], [16, 17, 18, 19]])
    logits = None
    for shift in range(2):
        inputs = {"self_conditioning_logits": logits, "self_conditioning_mask": torch.tensor([True, False])}
        expected_logits = reference(decoder_input_ids=canvas + shift, cache=control, **inputs).logits
        logits = model(canvas + shift, cache, **inputs)
        torch.testing.assert_close(logits, expected_logits, atol=2e-6, rtol=2e-5)
    for layer, (keys, values) in zip(cache.layers, committed, strict=True):
        assert layer.seen == ids.size(1)
        torch.testing.assert_close(layer.keys, keys, atol=0, rtol=0)
        torch.testing.assert_close(layer.values, values, atol=0, rtol=0)
    options = {"max_denoising_steps": 3}
    torch.manual_seed(953)
    expected = reference.generate(ids, max_new_tokens=5, eos_token_id=None, return_dict_in_generate=False, **options)
    torch.manual_seed(953)
    assert torch.equal(model.generate(ids, max_new_tokens=5, eos_token_id=None, **options), expected)
    dispatcher = model.continuous_dispatch(page_size=2, generation_kwargs=options)
    for i, row in enumerate(ids):
        dispatcher.submit(i, row, max_new_tokens=5)
    torch.manual_seed(953)
    events = _drain(dispatcher, 2)
    for i in range(2):
        assert [token for request, token, _ in events if request == i] == expected[i, 9:14].tolist()
    assert dispatcher.step() == []


@torch.inference_mode()
def test_prepared_images_match_native_bidirectional_encoding(release_layout, tmp_path):
    source, config = release_layout
    packed = quantize_checkpoint(source, tmp_path / "gemm", group_size=16)
    model = load_checkpoint(packed, dtype=torch.float32)
    reference = _oracle(packed, "gemm", config)
    ids = torch.tensor([[4, 61, 60, 60, 62, 5]])
    patches = torch.linspace(0.0, 1.0, 24).reshape(1, 2, 12)
    coordinates = torch.tensor([[[0, 0], [1, 0]]])
    media = {
        "pixel_values": patches,
        "image_position_ids": coordinates,
        "mm_token_type_ids": torch.tensor([[0, 0, 1, 1, 0, 0]]),
    }
    cache = BlockDiffusionCache(model.text_config, 12, 2)
    control = BlockDiffusionCache(config.text_config, 12, 2)
    hidden = model.encode(ids, cache, **media)
    expected = reference.model.encoder(input_ids=ids, cache=control, **media).last_hidden_state
    torch.testing.assert_close(hidden, expected, atol=2e-6, rtol=2e-5)
    for a, b in zip(cache.layers, control.layers, strict=True):
        torch.testing.assert_close(a.keys, b.keys, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(a.values, b.values, atol=2e-6, rtol=2e-5)
    options = {"max_denoising_steps": 2, "max_new_tokens": 5, "eos_token_id": None}
    torch.manual_seed(97)
    expected = reference.generate(ids, return_dict_in_generate=False, **media, **options)
    torch.manual_seed(97)
    assert torch.equal(model.generate(ids, **media, **options), expected)
    dispatcher = model.continuous_dispatch(generation_kwargs={"max_denoising_steps": 2})
    dispatcher.submit("image", ids[0], max_new_tokens=5, processor_inputs=media)
    patches.zero_()
    torch.manual_seed(97)
    events = _drain(dispatcher, 1)
    assert [token for _, token, _ in events] == expected[0, 6:11].tolist()

@pytest.mark.parametrize("calibrated", [False, True], ids=["awq-weight-only", "gptq-calibrated"])
def test_radix_reuses_only_complete_text_pages(release_layout, tmp_path, monkeypatch, calibrated):
    source, _ = release_layout
    packed = quantize_checkpoint(
        source, tmp_path / "packed", group_size=16, checkpoint_format="gptq_v2" if calibrated else "gemm",
        calibration_data=_CALIBRATION_ROWS if calibrated else None, desc_act=calibrated,
    )
    model = load_checkpoint(packed, dtype=torch.float32)
    options = {"max_denoising_steps": 2}
    dispatch = model.continuous_dispatch(page_size=2, max_prefix_pages=5, generation_kwargs=options)
    control = model.continuous_dispatch(page_size=2, max_prefix_pages=0, generation_kwargs=options)
    committed = []
    encode = model.encode

    def trace(ids, cache, **kwargs):
        committed.append((cache.get_seq_length(), ids.size(1), ids.size(0)))
        return encode(ids, cache, **kwargs)

    monkeypatch.setattr(model, "encode", trace)
    prompt = [4, 5, 6, 7, 8, 9, 10, 11]
    prompts = [prompt, prompt[:-2] + [12, 13], [14, 15] + prompt[2:]]

    def run(engine, rows, budget):
        torch.manual_seed(77)
        for i, row in enumerate(rows):
            engine.submit(i, row, max_new_tokens=budget)
        return _drain(engine, len(rows))

    first = run(dispatch, [prompt], 1)
    assert committed == [(0, 8, 1)]
    assert len(dispatch._prefix) == 4
    committed.clear()
    assert run(dispatch, [prompt], 5) == run(control, [prompt], 5)
    assert committed == [(8, 4, 1), (0, 8, 1), (8, 4, 1)]
    committed.clear()
    assert run(dispatch, prompts[:2], 3) == run(control, prompts[:2], 3)
    assert committed == [(6, 2, 2), (0, 8, 2)]
    committed.clear()
    assert run(dispatch, prompts[2:], 1) == run(control, prompts[2:], 1)
    assert committed == [(0, 8, 1), (0, 8, 1)]
    assert len(first) == 1
    assert len(dispatch._prefix) <= 5

    ids = [4, 61, 60, 60, 62, 5]
    run(dispatch, [ids], 1)
    committed.clear()
    media = {
        "pixel_values": torch.linspace(0.0, 1.0, 24).reshape(1, 2, 12),
        "image_position_ids": torch.tensor([[[0, 0], [1, 0]]]),
        "mm_token_type_ids": torch.tensor([[0, 0, 1, 1, 0, 0]]),
    }
    for engine in (dispatch, control):
        engine.submit("image", ids, max_new_tokens=1, processor_inputs=media)
    torch.manual_seed(79)
    actual = _drain(dispatch, 1)
    torch.manual_seed(79)
    assert actual == _drain(control, 1)
    assert committed == [(0, 6, 1), (0, 6, 1)]

@pytest.mark.parametrize(("device", "dtype"), [
    ("cpu", torch.float32),
    pytest.param("cuda", torch.bfloat16, marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
    pytest.param("cuda", torch.float16, marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
def test_exact_prompt_cache_preserves_bulk_prefill_across_cohorts(release_layout, tmp_path, monkeypatch, device, dtype):
    source, _ = release_layout
    packed = quantize_checkpoint(source, tmp_path / "gemm", group_size=16)
    model = load_checkpoint(packed, device=device, dtype=dtype)
    options = {"max_denoising_steps": 2}
    hot = model.continuous_dispatch(page_size=2, max_prefix_pages=16, generation_kwargs=options)
    cold = model.continuous_dispatch(page_size=2, max_prefix_pages=0, generation_kwargs=options)
    if device == "cpu":
        hot._prefix = _ExactPrefillIndex(16)
    assert isinstance(hot._prefix, _ExactPrefillIndex)
    passes = []
    encode = model.encode

    def trace(ids, cache, **kwargs):
        passes.append((cache.get_seq_length(), tuple(ids.shape)))
        return encode(ids, cache, **kwargs)

    monkeypatch.setattr(model, "encode", trace)
    prompt = [4, 5, 6, 7, 8, 9, 10]
    other = prompt[:-1] + [11]

    def run(engine, rows, budget):
        torch.manual_seed(86)
        for i, row in enumerate(rows):
            engine.submit(i, row, max_new_tokens=budget)
        return _drain(engine, len(rows))

    run(hot, [prompt], 1)
    assert passes == [(0, (1, 7))]
    passes.clear()
    assert run(hot, [prompt], 5) == run(cold, [prompt], 5)
    assert passes == [(7, (1, 4)), (0, (1, 7)), (7, (1, 4))]
    passes.clear()
    assert run(hot, [other], 3) == run(cold, [other], 3)
    assert passes == [(0, (1, 7)), (0, (1, 7))]
    passes.clear()
    assert run(hot, [prompt, other], 3) == run(cold, [prompt, other], 3)
    assert passes == [(0, (2, 7)), (0, (2, 7))]
    passes.clear()
    assert run(hot, [prompt, other], 5) == run(cold, [prompt, other], 5)
    assert passes == [(7, (2, 4)), (0, (2, 7)), (7, (2, 4))]
    passes.clear()
    assert run(hot, [other, prompt], 3) == run(cold, [other, prompt], 3)
    assert passes == [(0, (2, 7)), (0, (2, 7))]
    assert hot._prefix.page_count <= 16

    passes.clear()
    hot.submit("long", prompt, max_new_tokens=5)
    assert hot.step() == []
    hot.submit("short", [13, 14], max_new_tokens=2)
    assert hot.step() == []
    assert passes == [(0, (1, 7)), (0, (1, 2))]
    assert hot.cancel("long")
    assert [name for name, _, _ in _drain(hot, 1)] == ["short", "short"]
