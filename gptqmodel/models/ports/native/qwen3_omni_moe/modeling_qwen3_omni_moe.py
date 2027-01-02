# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qwen3 Omni text, multilayer speech codes and waveform generation."""

import torch

from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...runtime import GenerationMixin
from .._qwen_omni_generation import OmniGeneration
from .base import (
    Qwen3OmniMoeModelBase,
    Qwen3OmniMoeModelBaseForConditionalGeneration,
    Qwen3OmniMoeThinkerTextModelBase,
)
from .code2wav import Qwen3OmniMoeCode2Wav, Qwen3OmniMoeCode2WavDecoderBlock, Qwen3OmniMoeCode2WavTransformerModel
from .configuration_qwen3_omni_moe import (  # noqa: F401 (configuration exports)
    Qwen3OmniMoeAudioEncoderConfig,
    Qwen3OmniMoeCode2WavConfig,
    Qwen3OmniMoeConfig,
    Qwen3OmniMoeTalkerCodePredictorConfig,
    Qwen3OmniMoeTalkerConfig,
    Qwen3OmniMoeTalkerTextConfig,
    Qwen3OmniMoeTextConfig,
    Qwen3OmniMoeThinkerConfig,
    Qwen3OmniMoeVisionEncoderConfig,
)
from .talker import (
    Qwen3OmniMoeTalkerCodePredictorModel,
    Qwen3OmniMoeTalkerCodePredictorModelForConditionalGeneration,
    Qwen3OmniMoeTalkerForConditionalGeneration,
    Qwen3OmniMoeTalkerModel,
)
from .thinker import (  # noqa: F401 (encoder exports)
    Qwen3OmniMoeAudioEncoder,
    Qwen3OmniMoeThinkerForConditionalGeneration,
    Qwen3OmniMoeThinkerModel,
    Qwen3OmniMoeThinkerTextModel,
    Qwen3OmniMoeVisionEncoder,
)


class Qwen3OmniMoeForConditionalGeneration(OmniGeneration, Qwen3OmniMoeModelBase, GenerationMixin):
    forward_traits = ForwardTraits(inputs_embeds=True)
    text_traits = PAGED_TEXT
    config_class = Qwen3OmniMoeConfig
    thinker_class = Qwen3OmniMoeThinkerForConditionalGeneration
    talker_class = Qwen3OmniMoeTalkerForConditionalGeneration
    wave_class = Qwen3OmniMoeCode2Wav
    wave_name = "code2wav"

    supports_experts = True

    def _get_talker_user_parts(
        self, im_start_index, segment_end_index, multimodal_mask, thinker_hidden, thinker_embed
    ):
        region = slice(im_start_index, segment_end_index)
        return torch.where(
            multimodal_mask[:, region, None],
            self.talker.hidden_projection(thinker_hidden[:, region]),
            self.talker.text_projection(thinker_embed[:, region]),
        )

    def _get_talker_assistant_parts(
        self, im_start_index, segment_end_index, speaker_id, thinker_embed, tts_pad_embed, tts_bos_embed, tts_eos_embed
    ):
        cfg = self.config.talker_config
        text = self.talker.text_projection(thinker_embed[:, im_start_index:segment_end_index])
        codec_ids = torch.tensor(
            [
                [
                    cfg.codec_nothink_id,
                    cfg.codec_think_bos_id,
                    cfg.codec_think_eos_id,
                    speaker_id,
                    cfg.codec_pad_id,
                    cfg.codec_bos_id,
                ]
            ],
            device=text.device,
        )
        voice = self.talker.get_input_embeddings()(codec_ids)
        prefix = torch.cat((tts_pad_embed.expand(-1, 4, -1), tts_bos_embed, text[:, 3:4]), dim=1)
        prompt = torch.cat((text[:, :3], prefix + voice), dim=1)
        ids = codec_ids.new_full(prompt.shape[:2], self.config.tts_pad_token_id)
        return prompt, ids, torch.cat((text[:, 4:], tts_eos_embed), dim=1)

    @torch.no_grad()
    def generate(
        self,
        input_ids=None,
        speaker="Ethan",
        use_audio_in_video=False,
        return_audio=None,
        thinker_max_new_tokens=1024,
        thinker_eos_token_id=151645,
        talker_max_new_tokens=4096,
        talker_do_sample=True,
        talker_top_k=50,
        talker_top_p=1.0,
        talker_temperature=0.9,
        talker_repetition_penalty=1.05,
        generation_mode=None,
        **kwargs,
    ):
        speech = self.has_talker if return_audio is None else return_audio
        if generation_mode is not None:
            speech = generation_mode != "text"
        if speech and not self.has_talker:
            raise ValueError("Speech generation requires an enabled talker.")
        cfg = self.config.talker_config
        thinker = dict(
            max_new_tokens=thinker_max_new_tokens,
            eos_token_id=thinker_eos_token_id,
            use_audio_in_video=use_audio_in_video,
        )
        talker = dict(
            max_new_tokens=talker_max_new_tokens,
            do_sample=talker_do_sample,
            top_k=talker_top_k,
            top_p=talker_top_p,
            temperature=talker_temperature,
            repetition_penalty=talker_repetition_penalty,
            eos_token_id=cfg.codec_eos_token_id,
        )
        wave = {}
        self.generation_args(kwargs, thinker, talker, wave)
        if not speech:
            return self.thinker.generate(input_ids=input_ids, **thinker)
        if input_ids.size(0) != 1:
            raise ValueError("Speech generation currently supports one conversation at a time.")
        if speaker.lower() not in cfg.speaker_id:
            raise NotImplementedError(f"Speaker {speaker} not implemented")
        voice = cfg.speaker_id[speaker.lower()]
        result = self.thinker.generate(
            input_ids=input_ids, output_hidden_states=True, return_dict_in_generate=True, **thinker
        )
        ids = result.sequences
        config = self.config
        embed = torch.cat([step[0] for step in result.hidden_states], dim=1)
        hidden = torch.cat([step[cfg.accept_hidden_layer] for step in result.hidden_states], dim=1)
        thinker_cfg = self.config.thinker_config
        media = (
            (ids == thinker_cfg.image_token_id)
            | (ids == thinker_cfg.video_token_id)
            | (ids == thinker_cfg.audio_token_id)
        )
        specials = input_ids.new_tensor([[config.tts_pad_token_id, config.tts_bos_token_id, config.tts_eos_token_id]])
        pad, bos, eos = self.talker.text_projection(self.thinker.get_input_embeddings()(specials)).split(1, dim=1)
        starts = (input_ids[0] == config.im_start_token_id).nonzero().flatten().tolist()
        parts, id_parts = [], []
        context = self._get_talker_user_parts(0, input_ids.size(1), media, hidden, embed)
        for start, end in zip(starts, starts[1:] + [ids.size(1)]):
            role = input_ids[0, start + 1].item()
            if role == config.user_token_id:
                parts.append(context[:, start:end])
                id_parts.append(ids[:, start:end])
            elif role == config.assistant_token_id and start == starts[-1]:
                prefix, prefix_ids, trailing = self._get_talker_assistant_parts(
                    start, end, voice, embed, pad, bos, eos
                )
                parts.append(prefix)
                id_parts.append(prefix_ids)
        talker_ids = torch.cat(id_parts, dim=1)
        vocab = cfg.text_config.vocab
        talker.setdefault(
            "suppress_tokens", [idx for idx in range(vocab - 1024, vocab) if idx != cfg.codec_eos_token_id]
        )
        codes = self.talker.generate(
            inputs_embeds=torch.cat(parts, dim=1),
            trailing_text_hidden=trailing,
            tts_pad_embed=pad,
            talker_input_ids=talker_ids,
            attention_mask=torch.ones_like(talker_ids),
            return_dict_in_generate=True,
            output_hidden_states=True,
            **talker,
        )
        frames = torch.stack([step[1] for step in codes.hidden_states if step[1] is not None], dim=-1)
        return ids, self.code2wav.chunked_decode(frames, **wave)


__all__ = [
    "Qwen3OmniMoeForConditionalGeneration",
    "Qwen3OmniMoeThinkerTextModel",
    "Qwen3OmniMoeThinkerModel",
    "Qwen3OmniMoeThinkerForConditionalGeneration",
    "Qwen3OmniMoeTalkerForConditionalGeneration",
    "Qwen3OmniMoeModelBase",
    "Qwen3OmniMoeModelBaseForConditionalGeneration",
    "Qwen3OmniMoeTalkerModel",
    "Qwen3OmniMoeThinkerTextModelBase",
    "Qwen3OmniMoeCode2Wav",
    "Qwen3OmniMoeCode2WavDecoderBlock",
    "Qwen3OmniMoeCode2WavTransformerModel",
    "Qwen3OmniMoeTalkerCodePredictorModel",
    "Qwen3OmniMoeTalkerCodePredictorModelForConditionalGeneration",
]
