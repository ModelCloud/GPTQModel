# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path

import pytest
import torch

from gptqmodel.models.dispatch import resolve_dispatch_model
from gptqmodel_torch import BatchConfig, KVCacheConfig, RadixConfig
from gptqmodel_torch.conditional_dispatch import ConditionalDispatchAdapter
from gptqmodel_torch.dispatch import ContinuousDispatch


def _dispatch(model):
    adapter = resolve_dispatch_model(model)
    assert adapter is not None
    return ContinuousDispatch(
        adapter,
        device=model.device,
        dtype=model.dtype,
        vocab_size=model.config.get_text_config(decoder=True).vocab_size,
        conditional=ConditionalDispatchAdapter(model, model.device),
        model_masks=adapter.model_masks,
        layer_count=model.config.get_text_config(decoder=True).num_hidden_layers,
        kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig(max_pages=8)),
        batching=BatchConfig(batch=2),

    )


@torch.inference_mode()
@pytest.mark.parametrize("fused", [False, True])
def test_moshi_temporal_generation_with_text_or_fused_embeddings(fused):
    from gptqmodel.models.ports.moshi import MoshiConfig, MoshiForCausalLM

    torch.manual_seed(32)
    config = MoshiConfig(
        vocab_size=32,
        hidden_size=32,
        ffn_dim=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        attn_implementation="eager",
    )
    model = MoshiForCausalLM(config).eval()
    dispatcher = _dispatch(model)
    ids = torch.tensor([[3, 7, 9]])
    expected = []
    for i in range(2):
        tokens = ids + (0 if fused else i)
        extra = {"inputs_embeds": torch.randn(1, 3, 32)} if fused else {}
        oracle = model.generate(input_ids=tokens, **extra, max_new_tokens=4, do_sample=False, eos_token_id=None)
        expected.append(oracle[0, -4:].tolist())
        dispatcher.submit(i, tokens[0], max_new_tokens=4, processor_inputs=extra or None)
    observed = [[], []]
    for _ in range(8):
        for i, token, _done in dispatcher.step():
            observed[i].append(token)
    assert observed == expected
    assert observed[0] != observed[1]


@torch.inference_mode()
@pytest.mark.parametrize("family", ["qwen2_audio", "omniasr", "lfm3_omni"])
def test_audio_conditioned_text_generation_matches_native(family):
    torch.manual_seed(33)
    if family == "qwen2_audio":
        from gptqmodel.models.ports.native.qwen2_audio.configuration_qwen2_audio import Qwen2AudioConfig
        from gptqmodel.models.ports.native.qwen2_audio.modeling_qwen2_audio import Qwen2AudioForConditionalGeneration

        spec = json.loads((Path(__file__).parent / "fixtures/ports/native_parity/qwen2_audio.json").read_text())
        model = Qwen2AudioForConditionalGeneration.build(
            Qwen2AudioConfig.from_dict(spec["config"]), attn_implementation="eager"
        ).eval()
        inputs = [
            {"input_features": torch.randn(1, 80, 60), "feature_attention_mask": torch.ones(1, 60).long()}
            for _ in range(2)
        ]
        ids = torch.tensor([[3] + [model.config.audio_token_id] * 15 + [8]])
        encoder = model.model.audio_tower
    elif family == "omniasr":
        from test_omniasr_local_port import speech_spec, waveforms

        from gptqmodel.models.ports import omniasr

        model = omniasr.OmniASRForConditionalGeneration(
            omniasr.OmniASRConfig(**speech_spec(), attn_implementation="eager")
        ).eval()
        signal, mask = waveforms()
        inputs = [{"input_values": sign * signal[:1], "padding_mask": mask[:1]} for sign in (1, -1)]
        ids = torch.tensor([[3, 29, 29, 29, 5]])
        encoder = model.model.audio_tower
    else:
        from test_lfm3_omni_local_port import tiny_model

        model = tiny_model()

        def prefer_audio_start(_module, _args, scores):
            scores[..., model.config.audio_start_token_id] = torch.finfo(scores.dtype).max
            return scores

        model.lm_head.register_forward_hook(prefer_audio_start)
        inputs = [
            {"input_features": torch.randn(1, 8, 17), "feature_attention_mask": torch.ones(1, 17).long()}
            for _ in range(2)
        ]
        ids = torch.tensor([[1, 50, 50, 50, 3]])
        encoder = model.model.audio_encoder
    oracle_args = {"generation_mode": "text"} if family == "lfm3_omni" else {"eos_token_id": None}
    expected = []
    for extra in inputs:
        output = model.generate(ids, **extra, **oracle_args, max_new_tokens=3, do_sample=False)
        sequences = output if torch.is_tensor(output) else output.sequences
        expected.append(sequences[0, ids.size(1) :].tolist())
    if family == "lfm3_omni":
        model.config.model_type = "renamed_speech_model"
    dispatcher = _dispatch(model)
    seen = []
    hook = encoder.register_forward_hook(lambda *_args: seen.append(True))
    observed = [[], []]
    try:
        for i, extra in enumerate(inputs):
            dispatcher.submit(i, ids[0], max_new_tokens=3, processor_inputs=extra)
        for _ in range(8):
            for i, token, _done in dispatcher.step():
                observed[i].append(token)
    finally:
        hook.remove()
    assert observed == expected
    assert len(seen) == 2


@torch.inference_mode()
@pytest.mark.parametrize(
    "family, frames", [("voxtral", 30), ("glmasr", 16), ("qwen2_5_omni", 7), ("qwen3_omni_moe", 4)]
)
def test_native_audio_towers_and_paged_conditioned_decode(family, frames):
    from importlib import import_module

    torch.manual_seed(41)
    base = f"gptqmodel.models.ports.native.{family}"
    spec = json.loads((Path(__file__).parent / f"fixtures/ports/native_parity/{family}.json").read_text())
    configs = import_module(f"{base}.{spec['config_module']}")
    module, name = spec["model_classes"][-1]
    models = import_module(f"{base}.{module}")
    is_omni = "omni" in family
    if is_omni:
        config_cls = getattr(configs, spec["config_class"].replace("Thinker", ""))
        model_cls = getattr(models, name.replace("Thinker", ""))
        config = config_cls(thinker_config=spec["config"], enable_audio_output=False)
    else:
        config_cls = getattr(configs, spec["config_class"])
        model_cls = getattr(models, name)
        config = config_cls.from_dict(spec["config"])
    model = model_cls.build(config, attn_implementation="eager").eval()
    if is_omni:
        model.config.model_type = "renamed_audio_wrapper"
    dispatcher = _dispatch(model)
    audio_id = (model.thinker if is_omni else model).config.audio_token_id
    prefix = [10, 4] if is_omni else [10]
    suffix = [5, 17] if is_omni else [17]
    ids = torch.tensor([prefix + [audio_id] * frames + suffix])
    mel, width = spec["float_inputs"]["input_features"]["shape"][-2:]
    expected = []
    for i in range(2):
        features = {"input_features": torch.randn(1, mel, width)}
        if is_omni or family == "glmasr":
            features["feature_attention_mask" if is_omni else "input_features_mask"] = torch.ones(1, width).long()
        options = {"generation_mode": "text"} if is_omni else {}
        output = model.generate(ids, **features, **options, do_sample=False, max_new_tokens=3, eos_token_id=None)
        expected.append(output[0, -3:].tolist())
        dispatcher.submit(i, ids[0], processor_inputs=features, max_new_tokens=3)
    observed = [[], []]
    for _ in range(6):
        for i, token, _done in dispatcher.step():
            observed[i].append(token)
    assert observed == expected
