# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager

import pytest
import torch

from gptqmodel.models.ports.native.diffusion_gemma.configuration_diffusion_gemma import DiffusionGemmaConfig
from gptqmodel.models.ports.native.diffusion_gemma.modeling_diffusion_gemma import DiffusionGemmaForBlockDiffusion
from gptqmodel_torch.diffusion_dispatch import BlockDiffusionCache, DiffusionDispatch
from tests.test_diffusion_gemma_support import _tiny_config
from tests.test_dream_local_port import DreamModel
from tests.test_dream_local_port import tiny_config as dream_config
from tests.test_llada2_local_port import tiny_model as llada_model


def _gemma():
    config = DiffusionGemmaConfig.from_dict(_tiny_config().to_dict())
    model = DiffusionGemmaForBlockDiffusion(config).eval()
    return model


def _drain(dispatcher, count):
    events = []
    for _ in range(32):
        events.extend(dispatcher.step())
        if sum(done for _, _, done in events) == count:
            return events
    raise AssertionError("dispatcher did not finish")


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
def test_gemma_commits_only_encoder_kv_and_matches_native_sample(device):
    model = _gemma().to(device)
    for stack in (model.model.encoder.language_model, model.model.decoder):
        assert all(layer.mlp.gate.out_features == 24 for layer in stack.layers)
    ids = torch.tensor([[4, 5, 6, 7, 8, 9, 10, 11, 12], [12, 11, 10, 9, 8, 7, 6, 5, 4]], device=device)
    options = {"max_denoising_steps": 2}
    torch.manual_seed(27)
    expected = model.generate(ids, max_new_tokens=5, eos_token_id=None, return_dict_in_generate=False, **options)
    calls = []
    inside_reader = False

    @contextmanager
    def reader():
        nonlocal inside_reader
        assert not inside_reader
        inside_reader = True
        try:
            yield
        finally:
            inside_reader = False

    def record_encoder(_, args, kwargs):
        assert inside_reader and isinstance(kwargs["cache"], BlockDiffusionCache)
        calls.append(("encoder", kwargs["input_ids"].shape, kwargs["cache"].get_seq_length()))

    def record_decoder(_, args, kwargs):
        assert inside_reader
        cache = kwargs["cache"]
        assert cache.layers[0].keys.size(2) == 7
        assert cache.layers[1].keys.size(2) == cache.get_seq_length()
        calls.append(("decoder", args[0].shape, kwargs["cache"].get_seq_length()))

    encoder = model.model.encoder.register_forward_pre_hook(record_encoder, with_kwargs=True)
    decoder = model.model.decoder.register_forward_pre_hook(record_decoder, with_kwargs=True)
    try:
        dispatcher = DiffusionDispatch(model, generation_kwargs=options, page_size=2, forward_context=reader)
        for i, row in enumerate(ids):
            dispatcher.submit(i, row, max_new_tokens=5)
        torch.manual_seed(27)
        events = _drain(dispatcher, 2)
    finally:
        encoder.remove()
        decoder.remove()
    for i in range(2):
        assert [token for key, token, _ in events if key == i] == expected[i, 9:14].tolist()
    assert calls == [
        ("encoder", (2, 9), 0),
        ("decoder", (2, 4), 9),
        ("decoder", (2, 4), 9),
        ("encoder", (2, 4), 9),
        ("decoder", (2, 4), 13),
        ("decoder", (2, 4), 13),
    ]
    assert not dispatcher.step()


@pytest.mark.parametrize("family", ["dream", "2.0", "2.0-mini-preview", "2.0-flash-preview", "2.0-cap", "2.1", "2.2"])
def test_native_bidirectional_refinement_returns_only_generated_tokens(family):
    ids = torch.tensor([[2, 3]])
    if family == "dream":
        model = DreamModel(dream_config()).eval()
        options = {"steps": 2, "temperature": 0.0}
        torch.manual_seed(28)
        expected = model.generate(ids, max_new_tokens=3, **options)[:, 2:]
    else:
        model = llada_model(family)
        options = {"steps": 2, "block_length": 2, "mask_id": 35, "top_k": 1}
        torch.manual_seed(28)
        expected = model.generate(ids, gen_length=3, eos_id=None, eos_early_stop=False, **options)
        if family == "2.0-mini-preview":
            expected = expected[:, 2:]
    model.config.model_type = "unrelated_checkpoint_alias"
    dispatcher = DiffusionDispatch(model, generation_kwargs=options)
    dispatcher.submit("request", ids[0], max_new_tokens=3)
    torch.manual_seed(28)
    events = _drain(dispatcher, 1)
    assert [token for _, token, _ in events] == expected[0].tolist()
    assert [done for _, _, done in events] == [False, False, True]


def test_cancel_discards_draft_and_reused_id_starts_with_empty_cache():
    model = _gemma()
    dispatcher = DiffusionDispatch(model, generation_kwargs={"max_denoising_steps": 2})
    dispatcher.submit("same", [4, 5], max_new_tokens=3)
    assert dispatcher.step() == []
    assert dispatcher.cancel("same")
    assert not dispatcher.cancel("same")
    dispatcher.submit("same", [7], max_new_tokens=1)
    assert dispatcher.step() == []
    assert len(_drain(dispatcher, 1)) == 1


def test_sampler_requires_explicit_traits_even_for_recognized_metadata():
    from types import SimpleNamespace

    from gptqmodel_torch.diffusion_dispatch import supports_diffusion_dispatch

    model = SimpleNamespace(config={"model_type": "dream"}, diffusion_generate=lambda: None)
    assert not supports_diffusion_dispatch(model)
    model.diffusion_traits = "dream"
    with pytest.raises(TypeError, match="DiffusionTraits"):
        supports_diffusion_dispatch(model)


@pytest.mark.parametrize("incremental", [False, True])
def test_sequence_protocol_uses_declared_step_ownership(incremental):
    from gptqmodel_torch.diffusion_dispatch import _native_refinement
    from gptqmodel_torch.diffusion_traits import DiffusionTraits, Sampling

    class SequenceSampler:
        diffusion_traits = DiffusionTraits(Sampling.SEQUENCE, incremental)

        def dispatch_refinement(self, ids, budget, options):
            yield ids.new_full((1, budget), 2)

        def diffusion_generate(self, ids, max_new_tokens):
            return torch.cat([ids, ids.new_full((1, max_new_tokens), 3)], dim=1)

    steps = _native_refinement(SequenceSampler(), torch.tensor([[4]]), 1, set(), {}, 8, None)
    assert next(steps).item() == (2 if incremental else 3)
