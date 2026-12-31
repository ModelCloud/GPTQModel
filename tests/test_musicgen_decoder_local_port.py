# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
import transformers

from gptqmodel import OffloadConfig
from gptqmodel.models.ports import musicgen


def _canonical_state(model):
    from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key

    return {canonicalize_checkpoint_key(name): value for name, value in model.state_dict().items()}


def tiny_reference(melody):
    cls = "MusicgenMelody" if melody else "Musicgen"
    config = getattr(transformers, cls + "DecoderConfig")(
        vocab_size=32, hidden_size=32, ffn_dim=64, num_attention_heads=4,
        num_hidden_layers=2, num_codebooks=2, pad_token_id=32, bos_token_id=32,
        attn_implementation="eager",
    )
    return getattr(transformers, cls + "ForCausalLM")(config).eval()


@pytest.mark.parametrize("melody", [False, True])
def test_conditioned_codebook_cache(melody, tmp_path):
    torch.manual_seed(317)
    reference = tiny_reference(melody)
    reference.save_pretrained(tmp_path)
    local = getattr(musicgen, type(reference).__name__).load(tmp_path, attn_implementation="eager")
    local.load_state_dict(_canonical_state(reference), strict=True)

    assert set(local.state_dict()) == set(_canonical_state(reference))
    codes = torch.randint(0, 32, (4, 5))
    context = torch.randn((2, 3, 32))
    kw = {"encoder_hidden_states": context, "encoder_attention_mask": torch.tensor([[1, 1, 1], [0, 1, 1]])}
    with torch.inference_mode():
        expected, actual = reference(codes, **kw), local(codes, **kw)
        torch.testing.assert_close(actual.logits, expected.logits, atol=2e-6, rtol=1e-5)
        cached_kw = {} if melody else kw
        expected = reference(codes[:, -1:], cache=expected.cache, **cached_kw)
        actual = local(codes[:, -1:], cache=actual.cache, **cached_kw)
        torch.testing.assert_close(actual.logits, expected.logits, atol=2e-6, rtol=1e-5)


@pytest.mark.parametrize("melody", [False, True])
def test_parallel_codebook_delay_pattern_and_generation(melody, tmp_path):
    torch.manual_seed(553)
    reference = tiny_reference(melody)
    reference.save_pretrained(tmp_path)
    local = getattr(musicgen, type(reference).__name__).load(tmp_path, attn_implementation="eager")
    local.load_state_dict(_canonical_state(reference), strict=True)
    prompt = torch.full((2, 1), 32)
    torch.testing.assert_close(local.build_delay_pattern_mask(prompt, 32, 8),
                               reference.build_delay_pattern_mask(prompt, 32, 8))
    kwargs = {"decoder_start_token_id": 32, "num_return_sequences": 1, "num_beams": 1,
              "do_sample": False, "max_new_tokens": 7}
    torch.testing.assert_close(local.generate(prompt, **kwargs), reference.generate(prompt, **kwargs))


@pytest.mark.parametrize("melody", [False, True])
@pytest.mark.parametrize("awq", [False, True])
def test_conditioned_public_4bit_round_trip(melody, awq, tmp_path):

    from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, EagerAttn, GPTQModel, PlacementConfig
    from gptqmodel.nn_modules.qlinear import BaseQuantLinear
    from gptqmodel.quantization.config import AWQConfig, GPTQConfig
    from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key

    reference = tiny_reference(melody)
    src = tmp_path / "source"
    reference.save_pretrained(src)
    quant = AWQConfig if awq else GPTQConfig
    wrapper = GPTQModel.load(str(src), quantization=quant(placement=PlacementConfig(device="cpu"), bits=4, group_size=16,
                                                             offload=OffloadConfig(path=str(tmp_path / 'offload'))),
                             backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.float16), attn=EagerAttn())
    torch.manual_seed(24)
    samples = [{"input_ids": torch.randint(0, 32, (2, 8)), "encoder_hidden_states": torch.randn(1, 4, 32).half()}
               for _ in range(2)]
    wrapper.quantize(CalibrationConfig(dataset=samples), backend=BACKEND.TORCH)
    expected = {
        canonicalize_checkpoint_key(name)
        for name, m in reference.named_modules()
        if ".layers." in name and isinstance(m, torch.nn.Linear)
    }
    assert expected == {name for name, m in wrapper.model.named_modules() if isinstance(m, BaseQuantLinear)}
    with torch.inference_mode():
        before = wrapper.model(**samples[0]).logits
    assert torch.isfinite(before).all()
    packed = tmp_path / "packed"
    wrapper.save(str(packed))
    restored = GPTQModel.load(str(packed), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float16),
                              attn=EagerAttn())
    with torch.inference_mode():
        torch.testing.assert_close(before, restored.model(**samples[0]).logits, atol=0, rtol=0)


@pytest.mark.parametrize("family", ["musicgen", "musicgen_melody", "moshi"])
@pytest.mark.parametrize("sharded", [False, True])
def test_extract_decoder_from_composite_archive(tmp_path, family, sharded):
    import json

    from safetensors.torch import save_file

    from gptqmodel.models.ports.moshi import MoshiForCausalLM
    from scripts.extract_audio_decoder import extract

    if family == "moshi":
        config = transformers.MoshiConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                                          num_key_value_heads=2, ffn_dim=64, vocab_size=32)
        reference = transformers.MoshiForCausalLM(config)
        raw = config.to_dict()
        raw["architectures"] = ["MoshiForConditionalGeneration"]
        port = MoshiForCausalLM
    else:
        reference = tiny_reference(family == "musicgen_melody")
        raw = {"model_type": family, "decoder": reference.config.to_dict()}
        port = getattr(musicgen, type(reference).__name__)
    src = tmp_path / "composite"
    src.mkdir()
    (src / "config.json").write_text(json.dumps(raw))
    weights = {"decoder." + k: v for k, v in reference.state_dict().items()}
    weights["audio_encoder.layer.weight"] = torch.rand(3, 5)
    if family != "moshi":
        weights["decoder.model.decoder.embed_positions.weights"] = reference.model.decoder.embed_positions.weights
    if sharded:
        weight_map = {}
        for i in range(2):
            names = sorted(weights)[i::2]
            shard = f"model-{i + 1:05d}-of-00002.safetensors"
            save_file({name: weights[name] for name in names}, src / shard)
            weight_map.update(dict.fromkeys(names, shard))
        (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    else:
        save_file(weights, src / "model.safetensors")
    dst = tmp_path / "standalone"
    extract(src, dst)
    local = port.load(dst)

    reference_state = _canonical_state(reference)
    if family == "moshi":
        from gptqmodel.models.definitions.moshi import MoshiQModel

        reference_state = {
            MoshiQModel.checkpoint_key_for_load(name): value for name, value in reference_state.items()
        }
    local.load_state_dict(reference_state, strict=True)
    assert set(local.state_dict()) == set(reference_state)
    for name, value in reference_state.items():
        torch.testing.assert_close(local.state_dict()[name], value, atol=0, rtol=0)


def test_musicgen_conditional_and_unconditional_guidance(tmp_path):
    torch.manual_seed(19)
    reference = tiny_reference(False)
    reference.save_pretrained(tmp_path)
    local = musicgen.MusicgenForCausalLM.load(tmp_path, attn_implementation="eager")
    local.load_state_dict(_canonical_state(reference), strict=True)
    prompt = torch.full((2, 1), 32)
    generation = {"decoder_start_token_id": 32, "num_return_sequences": 1, "num_beams": 1,
                  "do_sample": False, "max_new_tokens": 7, "guidance_scale": 3.0,
                  "encoder_hidden_states": torch.randn(2, 4, 32)}
    # The reference standalone decoder needs distinct caches for the audio
    # sequence and the conditioning sequence during guided generation.
    cache = transformers.EncoderDecoderCache(transformers.DynamicCache(config=reference.config),
                                             transformers.DynamicCache(config=reference.config))
    torch.testing.assert_close(local.generate(prompt, **generation), reference.generate(prompt, cache=cache, **generation))
