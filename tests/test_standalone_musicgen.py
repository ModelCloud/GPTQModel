# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import torch
from datashoal import SafeTensors

from gptqmodel import SaveConfig, ShardConfig
from gptqmodel_torch import BatchingConfig
from tests.test_musicgen_dispatch import _model
from tests.test_standalone_beam import unpack_weights


@pytest.mark.parametrize("melody,fmt,channels", [(False, "gemm", 2), (True, "gptq_v2", 1)])
@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
)])
@torch.inference_mode()
def test_packed_musicgen_conditioning_and_dispatch(tmp_path, melody, fmt, channels, device):
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import (
        checkpoint_tensors,
        quantize_checkpoint,
        quantize_musicgen_decoder_checkpoint,
    )
    from gptqmodel_torch.musicgen_inputs import musicgen_positions

    torch.manual_seed(44)
    reference = _model(melody, channels)
    source = tmp_path / "source"
    if melody:
        reference.save(source, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="32KB")))
        convert = quantize_checkpoint
    else:
        source.mkdir()
        config = {
            "model_type": "musicgen",
            "architectures": ["MusicgenForConditionalGeneration"],
            "decoder": reference.config.to_dict(),
        }
        (source / "config.json").write_text(json.dumps(config))
        table = musicgen_positions(torch.empty(1, config["decoder"]["max_position_embeddings"], 32), 0)
        tensors = {"decoder." + name: tensor for name, tensor in reference.state_dict().items()}
        tensors.update({"decoder.model.decoder.embed_positions.weights": table, "audio_encoder.weight": torch.ones(1)})
        SafeTensors.save(source / "model.safetensors", tensors)
        convert = quantize_musicgen_decoder_checkpoint
    packed = convert(source, tmp_path / "packed", group_size=16, checkpoint_format=fmt)
    raw = dict(checkpoint_tensors(packed))
    if not melody:
        torch.testing.assert_close(raw.pop("model.decoder.embed_positions.weights"), table, atol=0, rtol=0)
    reference.load_state_dict(unpack_weights(raw, fmt, 16, torch.float32))
    reference.to(device)
    model = load_checkpoint(packed, device=device)
    assert any(key.endswith("cross_attn.k.qweight") for key in raw) is (not melody)
    prompt = torch.tensor([[32, 11], [32, 7], [32, 9], [32, 12]], device=device)
    source = torch.randn(2, 3, 32, device=device)
    mask = torch.tensor([[1, 1, 0]], device=device).expand(2, -1)
    args = {"encoder_hidden_states": source, "encoder_attention_mask": mask}
    inputs = {**args, "input_ids": prompt.repeat(2, 1), "use_cache": True}
    expected, actual = reference(**inputs), model(**inputs)
    torch.testing.assert_close(actual.logits, expected.logits, atol=3e-5, rtol=2e-4)
    more = {**inputs, "input_ids": prompt[:, -1:].repeat(2, 1)}
    if melody:
        more.pop("encoder_hidden_states")
        more.pop("encoder_attention_mask")
        more["attention_mask"] = torch.cat((mask, torch.ones(2, 3, device=device)), dim=1)
    want = reference(**more, cache=expected.cache).logits
    have = model(**more, cache=actual.cache).logits
    torch.testing.assert_close(have, want, atol=3e-5, rtol=2e-4)

    start = torch.full((8, 1), 32, device=device)
    masked_start = {**args, "input_ids": start, "attention_mask": torch.zeros_like(start)}
    torch.testing.assert_close(model(**masked_start).logits, reference(**masked_start).logits,
                               atol=3e-5, rtol=2e-4)
    if not melody:
        masked_source = {**inputs, "encoder_attention_mask": torch.zeros_like(mask)}
        torch.testing.assert_close(model(**masked_source).logits, reference(**masked_source).logits,
                                   atol=3e-5, rtol=2e-4)

    second = {**args, "encoder_hidden_states": source.flip(1)}
    prompts = [prompt, prompt.flip(0), prompt[:, :1]]
    sources = [args, second, args]
    expected = [reference.generate(
        row, **options, do_sample=False, guidance_scale=2, max_new_tokens=9,
    ) for row, options in zip(prompts, sources, strict=True)]
    dispatcher = model.continuous_dispatch(batching=BatchingConfig(max_batch_size=3), page_size=2, generation_kwargs={"guidance_scale": 2})
    futures = [dispatcher.submit(i, prompts[i], max_new_tokens=9, processor_inputs=sources[i]) for i in (0, 1)]
    dispatcher.step()
    futures.append(dispatcher.submit(2, prompts[2], max_new_tokens=9, processor_inputs=sources[2]))
    for _ in range(30):
        dispatcher.step()
        if all(future.done() for future in futures):
            break
    for future, target in zip(futures, expected, strict=True):
        assert torch.equal(future.result(timeout=1), target)
    assert torch.equal(model.generate(prompt, **args, guidance_scale=2, max_new_tokens=9), expected[0])

    # Delayed codebook columns and padding together identify a reusable page.
    prefix = torch.cat((prompt, torch.full((4, 4), 20, device=device)), dim=1)
    warm = model.continuous_dispatch(page_size=2)
    warm.submit("prime", prefix, max_new_tokens=9)
    warm.step()
    assert len(warm._prefix) == 2
    assert warm.cancel("prime")
    forwards = []
    revised = prefix.clone()
    revised[0, -1] = 21

    def capture(_module, _args, kwargs):
        forwards.append((kwargs["cache"].get_seq_length(), kwargs["input_ids"].size(1)))

    expected_warm = model.generate(revised, max_new_tokens=8)
    with model.register_forward_pre_hook(capture, with_kwargs=True):
        reused = warm.submit("reuse", revised, max_new_tokens=8)
        for _ in range(8):
            warm.step()
        assert forwards[0] == (4, 2)
        assert torch.equal(reused.result(timeout=1), expected_warm)
        forwards.clear()
        changed_mask = torch.ones((1, prefix.size(1)), device=device)
        warm.submit("different mask", prefix, max_new_tokens=8, attention_mask=changed_mask)
        warm.step()
        assert forwards[0] == (0, prefix.size(1))


@pytest.mark.parametrize("melody", [False, True])
@torch.inference_mode()
def test_sequential_musicgen_calibration(tmp_path, melody):
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.calibration import _inverse_factor, _quantize_projection
    from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_musicgen_decoder_checkpoint

    torch.manual_seed(41)
    reference = _model(melody)
    source = tmp_path / "source"
    reference.save(source, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="32KB")))
    samples = [
        {"input_ids": torch.randint(32, (4, 6)), "encoder_hidden_states": torch.randn(1, 3, 32)},
        {"input_ids": torch.randint(32, (2, 4, 7)), "encoder_hidden_states": torch.randn(2, 5, 32)},
    ]
    projection = "self_attn.q" if melody else "cross_attn.k"
    key = "model.decoder.layers.0." + projection
    original = reference.get_submodule(key)
    observations = []
    with original.register_forward_pre_hook(lambda _, args: observations.append(args[0].reshape(-1, 32))):
        for sample in samples:
            tokens = sample["input_ids"].flatten(0, -2)
            reference(tokens, encoder_hidden_states=sample["encoder_hidden_states"])
    features = torch.cat(observations)
    assert features.size(0) == (33 if melody else 13)
    fit = _inverse_factor(features.T @ features / features.size(0), 0.01, True)
    expected = _quantize_projection(original.weight, *fit, 16, "gptq_v2")
    packed = quantize_musicgen_decoder_checkpoint(
        src=source, dst=tmp_path / "packed", group_size=16, checkpoint_format="gptq_v2", calibration_data=samples, desc_act=True,
    )
    tensors = dict(checkpoint_tensors(packed))
    for suffix, values in expected.items():
        torch.testing.assert_close(tensors[f"{key}.{suffix}"], values, rtol=0, atol=0)
    reference.load_state_dict(unpack_weights(tensors, "gptq_v2", 16, torch.float32))
    model = load_checkpoint(packed)
    settings = tmp_path / "settings"
    settings.mkdir()
    (settings / "generation_config.json").write_text(json.dumps({"guidance_scale": 2.75}))
    model.load_generation_settings(src=settings)
    assert model.generation_config.guidance_scale == 2.75
    for sample in samples:
        ids = sample["input_ids"].flatten(0, -2)
        condition = sample["encoder_hidden_states"]
        result = model(ids, encoder_hidden_states=condition, use_cache=True)
        target = reference(ids, encoder_hidden_states=condition, use_cache=True)
        torch.testing.assert_close(result.logits, target.logits, atol=3e-5, rtol=2e-4)

    malformed = tmp_path / "malformed"
    with pytest.raises(ValueError, match="must be finite"):
        quantize_musicgen_decoder_checkpoint(
            source, malformed, group_size=16, checkpoint_format="gptq_v2",
            calibration_data=[{**samples[0], "encoder_hidden_states": torch.full((1, 1, 32), torch.nan)}],
        )
    assert not malformed.exists()
