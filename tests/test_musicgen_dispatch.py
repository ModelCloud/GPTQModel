# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from gptqmodel.models.ports import musicgen
from gptqmodel_torch import BatchConfig
from gptqmodel_torch.musicgen_dispatch import MusicgenBatcher, MusicgenDispatch


def _model(melody, channels=1):
    prefix = "MusicgenMelody" if melody else "Musicgen"
    config = getattr(musicgen, prefix + "DecoderConfig")(
        vocab_size=32,
        hidden_size=32,
        ffn_dim=48,
        num_attention_heads=4,
        num_hidden_layers=2,
        num_codebooks=4,
        audio_channels=channels,
        pad_token_id=32,
        bos_token_id=32,
        attn_implementation="eager",
    )
    return getattr(musicgen, prefix + "ForCausalLM")(config).eval()


@pytest.mark.parametrize("melody", [False, True])
@pytest.mark.parametrize("guidance", [1.0, 2.0])
@pytest.mark.parametrize("channels", [1, 2])
def test_interleaved_codebooks_match_native_generate(melody, guidance, channels):
    torch.manual_seed(731)
    model = _model(melody, channels)
    runner = MusicgenDispatch(model, batching=BatchConfig(batch=3), page_size=2, generation_kwargs={"guidance_scale": guidance})
    prompts = [torch.cat((torch.full((4, 1), 32), torch.randint(0, 32, (4, length))), 1) for length in (1, 1, 2)]
    branches = 2 if guidance > 1 else 1
    sources = [
        {
            "encoder_hidden_states": torch.randn(branches, 3, 32),
            "encoder_attention_mask": torch.tensor([[1, 1, 0]]).expand(branches, -1),
        }
        for _ in prompts
    ]
    expected = [
        model.generate(
            ids, **source, guidance_scale=guidance, max_new_tokens=budget, do_sample=False, decoder_start_token_id=32
        )
        for ids, source, budget in zip(prompts, sources, (8, 9, 7))
    ]
    observed = []

    def record(module, args, kwargs):
        cache = kwargs["cache"]
        observed.append(
            (len(cache.self_attention_cache.requests), cache.get_seq_length(), kwargs["input_ids"].size(1))
        )

    hook = model.register_forward_pre_hook(record, with_kwargs=True)
    futures = [runner.submit(i, prompts[i], max_new_tokens=8 + i, processor_inputs=sources[i]) for i in (0, 1)]
    runner.step()
    futures.append(runner.submit(2, prompts[2], max_new_tokens=7, processor_inputs=sources[2]))
    cancelled = runner.submit(3, prompts[0], max_new_tokens=9, processor_inputs=sources[0])
    assert runner.cancel(3) and cancelled.cancelled()
    for _ in range(30):
        runner.step()
        if all(future.done() for future in futures):
            break
    hook.remove()
    for future, wanted in zip(futures, expected):
        torch.testing.assert_close(future.result(timeout=1), wanted, atol=0, rtol=0)
    assert observed[0] == (2 * branches, 0, 2)
    assert any(rows == branches and past > 0 and width == 1 for rows, past, width in observed)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
def test_musicgen_worker_returns_audio_frames(device):
    model = _model(False).to(device)
    ids = torch.full((4, 1), 32, device=device)
    from gptqmodel.models.definitions.musicgen import MusicgenQModel

    wrapper = MusicgenQModel.__new__(MusicgenQModel)
    torch.nn.Module.__init__(wrapper)
    wrapper.model = model
    with wrapper.continuous_batcher() as batcher:
        actual = batcher.submit(ids, max_new_tokens=8).result(timeout=10)
    torch.testing.assert_close(
        actual, model.generate(ids, max_new_tokens=8, do_sample=False, decoder_start_token_id=32)
    )


def test_musicgen_eos_is_applied_to_each_codebook():
    model = _model(False)
    for head in model.lm_heads:
        head.weight.data.zero_()
    ids = torch.full((4, 1), 32)
    expected = model.generate(ids, max_new_tokens=3, eos_token_id=0, do_sample=False, decoder_start_token_id=32)
    with MusicgenBatcher(MusicgenDispatch(model)) as batcher:
        actual = batcher.submit(ids, max_new_tokens=3, eos_token_ids=[0]).result(timeout=10)
    assert actual.shape == (1, 4, 1)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("melody", [False, True])
def test_codebook_dispatch_uses_head_conditioning(melody):
    from gptqmodel_torch.audio_traits import AudioGeneration

    model = _model(melody)
    model.config.model_type = "musicgen_decoder" if melody else "musicgen_melody_decoder"
    expected = AudioGeneration.MELODY_CODEBOOK if melody else AudioGeneration.CODEBOOK
    assert MusicgenDispatch(model).kind is expected


def test_codebook_name_does_not_qualify_backbone():
    with pytest.raises(ValueError, match="MusicgenDispatch"):
        MusicgenDispatch(_model(False).model)
