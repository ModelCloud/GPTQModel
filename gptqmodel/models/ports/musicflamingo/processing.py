# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..audioflamingo3.processing import AudioFlamingo3Processor


class MusicFlamingoProcessor(AudioFlamingo3Processor):
    text_kwargs = {"padding": True}

    def __init__(
        self, feature_extractor, tokenizer, chat_template=None, audio_token="<sound>",
        audio_bos_token="<|sound_bos|>", audio_eos_token="<|sound_eos|>", max_audio_len=1200,
        default_transcription_prompt="Transcribe the input speech.",
    ):
        super().__init__(
            feature_extractor, tokenizer, chat_template=chat_template, audio_token=audio_token,
            max_audio_len=max_audio_len, default_transcription_prompt=default_transcription_prompt,
        )
        self.audio_bos_token = audio_bos_token
        self.audio_eos_token = audio_eos_token
        self.audio_bos_token_id = tokenizer.convert_tokens_to_ids(audio_bos_token)
        self.audio_eos_token_id = tokenizer.convert_tokens_to_ids(audio_eos_token)
        self.audio_token_ids = [self.audio_token_id, self.audio_bos_token_id, self.audio_eos_token_id]
        if len(set(self.audio_token_ids)) != 3 or any(
            token_id is None or token_id == tokenizer.unk_token_id for token_id in self.audio_token_ids
        ):
            raise ValueError("The Music Flamingo tokenizer requires distinct audio content and boundary markers")

    def _expand_audio_placeholder(self, length):
        return self.audio_bos_token + super()._expand_audio_placeholder(length) + self.audio_eos_token
