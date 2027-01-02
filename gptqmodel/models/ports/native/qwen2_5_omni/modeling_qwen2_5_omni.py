# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qwen2.5 Omni text and speech generation."""

import torch

from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.text_traits import PAGED_TEXT

from .....utils.hub import cached_file
from ...runtime import GenerationMixin
from .._qwen_omni_generation import OmniGeneration
from .base import Qwen2_5OmniModelBase, Qwen2_5OmniModelBaseForConditionalGeneration
from .configuration_qwen2_5_omni import (  # noqa: F401 (configuration exports)
    Qwen2_5OmniAudioEncoderConfig,
    Qwen2_5OmniBigVGANConfig,
    Qwen2_5OmniConfig,
    Qwen2_5OmniDiTConfig,
    Qwen2_5OmniTalkerConfig,
    Qwen2_5OmniTextConfig,
    Qwen2_5OmniThinkerConfig,
    Qwen2_5OmniToken2WavConfig,
    Qwen2_5OmniVisionEncoderConfig,
)
from .talker import Qwen2_5OmniTalkerForConditionalGeneration, Qwen2_5OmniTalkerModel
from .thinker import (  # noqa: F401 (encoder exports)
    Qwen2_5OmniAudioEncoder,
    Qwen2_5OmniThinkerForConditionalGeneration,
    Qwen2_5OmniThinkerModel,
    Qwen2_5OmniThinkerTextModel,
    Qwen2_5OmniVisionEncoder,
)
from .token2wav import Qwen2_5OmniToken2WavBigVGANModel, Qwen2_5OmniToken2WavDiTModel, Qwen2_5OmniToken2WavModel


class Qwen2_5OmniForConditionalGeneration(OmniGeneration, Qwen2_5OmniModelBase, GenerationMixin):
    # ``enable_talker`` builds the DiT/vocoder and calls ``self.token2wav.float()``
    # exactly as upstream Transformers does; keep it fp32 under every half dtype
    # (issue #6199).
    forward_traits = ForwardTraits(inputs_embeds=True)
    text_traits = PAGED_TEXT
    strict_fp32_patterns = ["token2wav"]

    config_class = Qwen2_5OmniConfig
    thinker_class = Qwen2_5OmniThinkerForConditionalGeneration
    talker_class = Qwen2_5OmniTalkerForConditionalGeneration
    wave_class = Qwen2_5OmniToken2WavModel
    wave_name = "token2wav"

    def __init__(self, config):
        super().__init__(config)
        self.speaker_map = {}

    def load_speakers(self, src):
        self.speaker_map.update(torch.load(src, map_location="cpu", weights_only=True))

    @classmethod
    def load(cls, src, *args, auth: str | None = None, **kwargs):
        result = super().load(src, *args, auth=auth, **kwargs)
        path = cached_file(
            src,
            "spk_dict.pt",
            token=auth,
            _raise_exceptions_for_missing_entries=False,
            **{
                key: kwargs[key]
                for key in ("revision", "cache_dir", "local_files_only", "force_download", "subfolder")
                if key in kwargs
            },
        )
        if path:
            model = result[0] if kwargs.get("output_loading_info") else result
            model.load_speakers(src=path)
        return result

    @torch.no_grad()
    def generate(
        self,
        input_ids=None,
        speaker="Chelsie",
        use_audio_in_video=False,
        thinker_max_new_tokens=1024,
        talker_max_new_tokens=4096,
        talker_do_sample=True,
        talker_top_k=40,
        talker_top_p=0.8,
        talker_temperature=0.9,
        talker_eos_token_id=None,
        talker_repetition_penalty=1.05,
        **kwargs,
    ):
        speech = kwargs.pop("generation_mode", None) != "text"
        if speech and not self.has_talker:
            raise ValueError("Speech generation requires an enabled talker.")
        thinker = dict(max_new_tokens=thinker_max_new_tokens, use_audio_in_video=use_audio_in_video)
        talker = dict(
            max_new_tokens=talker_max_new_tokens,
            do_sample=talker_do_sample,
            top_k=talker_top_k,
            top_p=talker_top_p,
            temperature=talker_temperature,
            repetition_penalty=talker_repetition_penalty,
            use_audio_in_video=use_audio_in_video,
        )
        wave = {}
        self.generation_args(kwargs, thinker, talker, wave)
        if not speech:
            return self.thinker.generate(input_ids=input_ids, **thinker)
        voice = self.speaker_map[speaker]
        out = self.thinker.generate(
            input_ids=input_ids, **thinker, output_hidden_states=True, return_dict_in_generate=True
        )
        tokens = self.config.talker_config.speech_tokens
        if talker_eos_token_id is None:
            talker_eos_token_id = (tokens.codec_pad, tokens.codec_end)
        talker["eos_token_id"] = talker_eos_token_id
        hidden = [step[0] + step[-1] for step in out.hidden_states]
        embed = self.thinker.get_input_embeddings()
        specials = input_ids.new_tensor([voice["bos_token"], tokens.text_end, tokens.text_pad])
        bos, eos, pad = embed(specials)[None].split(1, dim=1)
        text_ids = torch.cat(
            (input_ids, specials[:1][None], out.sequences[:, input_ids.size(1) : input_ids.size(1) + 1]), dim=1
        )
        codec = torch.full_like(text_ids, tokens.codec_mask)
        codec[:, -2:] = codec.new_tensor([tokens.codec_pad, tokens.codec_start])
        prompt = torch.cat((hidden[0], bos, hidden[1]), dim=1)
        trailing = torch.cat((*hidden[2:], eos, pad), dim=1)
        mask = thinker.get("attention_mask")
        if mask is not None:
            talker["attention_mask"] = torch.cat((mask, torch.ones_like(codec[:, -2:])), dim=1)
        codes = self.talker.generate(
            input_ids=codec,
            input_text_ids=text_ids,
            inputs_embeds=prompt,
            thinker_reply_part=trailing,
            pad_token_id=tokens.codec_pad,
            **talker,
        )
        codes = codes[:, codec.size(1) :]
        stop_ids = torch.as_tensor(talker_eos_token_id, device=codes.device)
        if codes.numel() and torch.isin(codes[:, -1], stop_ids).all():
            codes = codes[:, :-1]
        wav = self.token2wav(
            codes,
            conditioning=voice["cond"].to(device=codes.device, dtype=self.token2wav.dtype),
            reference_mel=voice["ref_mel"].to(device=codes.device, dtype=self.token2wav.dtype),
            **wave,
        )
        return out.sequences, wav


__all__ = [
    "Qwen2_5OmniForConditionalGeneration",
    "Qwen2_5OmniThinkerTextModel",
    "Qwen2_5OmniThinkerModel",
    "Qwen2_5OmniThinkerForConditionalGeneration",
    "Qwen2_5OmniTalkerModel",
    "Qwen2_5OmniTalkerForConditionalGeneration",
    "Qwen2_5OmniToken2WavDiTModel",
    "Qwen2_5OmniToken2WavBigVGANModel",
    "Qwen2_5OmniToken2WavModel",
    "Qwen2_5OmniModelBase",
    "Qwen2_5OmniModelBaseForConditionalGeneration",
]
