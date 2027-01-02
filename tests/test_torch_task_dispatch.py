# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Drive the visual and transducer task boundaries in a Torch-only interpreter."""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from gptqmodel_torch import KVCacheConfig, RadixConfig


class _VisualModel(nn.Module):
    def __init__(self, family, version):
        super().__init__()
        self.config = SimpleNamespace(
            model_type=family,
            ovis_version=version,
            is_encoder_decoder=False,
            llm_config=SimpleNamespace(pad_token_id=0),
        )
        from gptqmodel_torch.visual_prompt import VisualPreparation

        self.visual_preparation = {
            "llava_qwen2": VisualPreparation.IMAGE_TOKEN_EXPANSION,
            "ovis": VisualPreparation.LEFT_PADDED_MERGE,
            "ovis2_5": VisualPreparation.IMAGE_VIDEO_GRID_MERGE,
            "ovis2_6_moe": VisualPreparation.GRID_MERGE,
            "ovis2_6_next": VisualPreparation.GRID_MERGE,
        }[family]
        self.visual_media_tokens = (-300, -301, -302, -303, -304, -305) if version == "1.6" else (-200,)
        self.prefills = 0

    @property
    def llm(self):
        return self

    def merge_multimodal(self, ids, mask=None, **kwargs):
        self.prefills += 1
        embeds = kwargs["pixel_values"].reshape(1, 1, 1).expand(1, ids.size(1), 1)
        return (None, embeds, None, mask) if self.config.model_type == "ovis" else embeds

    def prepare_inputs_labels_for_multimodal(self, ids, positions, mask, cache, labels, images, sizes):
        self.prefills += 1
        return None, positions, mask, None, images.reshape(1, 1, 1).expand(1, ids.size(1), 1), None

    def _prepare_position_ids_for_generation(self, ids, values):
        return torch.arange(ids.size(1))[None]

    def prepare_inputs_for_generation(self, ids, **kwargs):
        return {"input_ids": ids, "inputs_embeds": kwargs.get("inputs_embeds")}

    def forward(self, input_ids, inputs_embeds, return_dict):
        token = inputs_embeds[..., 0].long() if inputs_embeds is not None else input_ids + 1
        return SimpleNamespace(logits=nn.functional.one_hot(token, 8).float())

    def _update_model_kwargs_for_generation(self, output, values):
        return {}


def _visual_case(family, version, tokens):
    from gptqmodel_torch.conditional_dispatch import ConditionalDispatchAdapter
    from gptqmodel_torch.dispatch import ContinuousDispatch

    model = _VisualModel(family, version)
    adapter = ConditionalDispatchAdapter(model, "cpu")
    assert adapter.media_tokens == set(tokens)
    engine = ContinuousDispatch(
        model, conditional=adapter, device="cpu", dtype=torch.float32, vocab_size=8, kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig())
    )
    feature = "images" if family == "llava_qwen2" else "pixel_values"
    engine.submit("image", [1, *tokens], processor_inputs={feature: torch.tensor(3)}, max_new_tokens=2)
    assert engine.step() == [("image", 3, False)]
    assert engine.step() == [("image", 4, True)]
    assert model.prefills == 1


class _Transducer(nn.Module):
    def __init__(self, kind):
        super().__init__()
        from gptqmodel_torch.audio_traits import AudioGeneration

        self.audio_generation = (AudioGeneration.TRANSDUCER if kind == "parakeet_rnnt"
                                 else AudioGeneration.DURATION_TRANSDUCER)
        self.encoder = nn.Linear(1, 1)
        self.config = SimpleNamespace(model_type=kind, vocab_size=3, blank_token_id=0, pad_token_id=0)
        self.generation_config = SimpleNamespace(max_new_tokens=2, eos_token_id=None, decoder_start_token_id=0)
        self.max_symbols_per_step = 1

    def get_audio_features(self, features, attention_mask, output_attention_mask):
        return SimpleNamespace(pooler_output=features, attention_mask=attention_mask)

    def decoder(self, ids, cache):
        signal = ids.float().unsqueeze(-1)
        state = signal.transpose(0, 1)
        cache.update(signal, state, state)
        return signal

    def joint(self, decoder, frames):
        winner = frames.long().flatten()
        tokens = nn.functional.one_hot(winner, 3)
        if self.config.model_type == "parakeet_tdt":
            tokens = torch.cat((tokens, torch.ones_like(tokens[:, :1])), dim=-1)
        return tokens[:, None, None].float()


def _speech_case(family):
    from gptqmodel_torch.speech_dispatch import SpeechDispatch, TranscriptionOutput

    engine = SpeechDispatch(_Transducer(family).eval())
    future = engine.submit("speech", input_features=torch.ones(1, 3, 1))
    assert engine.step() == []
    assert engine.step() == []
    [(key, result, done)] = engine.step()
    assert done and key == "speech" and result is future.result()
    assert isinstance(result, TranscriptionOutput)
    assert list(result) == ["sequences", "durations"]
    assert result["sequences"] is result[0] is result.sequences
    assert result["durations"] is result[1] is result.durations
    assert result.to_tuple() == result[:]
    assert result.sequences.tolist() == [[0, 1, 1]]
    assert result.durations.tolist() == ([[0, 1, 1]] if family == "parakeet_rnnt" else [[0, 0, 0]])


def test_complete_visual_and_speech_dispatch_without_model_dependencies():
    subprocess.run(
        [sys.executable, "-m", "tests.test_torch_task_dispatch"], cwd=Path(__file__).resolve().parents[1], check=True
    )


if __name__ == "__main__":

    class BlockModelDependencies:
        def find_spec(self, fullname, path=None, target=None):
            if fullname.partition(".")[0] in {"gptqmodel", "transformers"}:
                raise AssertionError(fullname)

    assert not {"gptqmodel", "transformers"}.intersection(sys.modules)
    sys.meta_path.insert(0, BlockModelDependencies())
    _visual_case("llava_qwen2", None, [-200])
    _visual_case("ovis", "1.5", [-200])
    _visual_case("ovis", "1.6", [-300, -301, -302, -303, -304, -305])
    for family in ("ovis2_5", "ovis2_6_moe", "ovis2_6_next"):
        _visual_case(family, None, [-300, -301, -302, -303, -304])
    for family in ("parakeet_rnnt", "parakeet_tdt"):
        _speech_case(family)
