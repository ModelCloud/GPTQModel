# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Top-level embedding, model lifecycle and generation argument routing for Qwen Omni."""
from gptqmodel_torch.media_config import ConditionalInputTraits


class OmniGeneration:
    conditional_input_traits = ConditionalInputTraits(decoder_path="thinker", text_decoder_path="thinker")

    def __init__(self, config):
        super().__init__(config)
        self.thinker = self.thinker_class(config.thinker_config)
        self.has_talker = False
        if config.enable_audio_output:
            self.enable_talker()
        self.post_init()

    def enable_talker(self):
        self.talker = self.talker_class(self.config.talker_config)
        setattr(self, self.wave_name, self.wave_class(self.config.waveform_config))
        self.has_talker = True

    def disable_talker(self):
        if self.has_talker:
            del self.talker
            delattr(self, self.wave_name)
        self.has_talker = False

    def get_input_embeddings(self):
        return self.thinker.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.thinker.set_input_embeddings(value)

    def get_output_embeddings(self):
        return self.thinker.get_output_embeddings()

    def set_output_embeddings(self, value):
        self.thinker.set_output_embeddings(value)

    def forward(self, input_ids=None, **kwargs):
        return self.thinker(input_ids=input_ids, **kwargs)

    @staticmethod
    def generation_args(kwargs, thinker, talker, wave):
        for key, value in kwargs.items():
            for prefix, target in (
                ("thinker_", thinker),
                ("talker_", talker),
                ("token2wav_", wave),
                ("code2wav_", wave),
            ):
                if key.startswith(prefix):
                    target[key[len(prefix) :]] = value
                    break
            else:
                thinker[key] = value
                if key in ("image_grid_thw", "video_grid_thw", "video_second_per_grid", "audio_feature_lengths"):
                    talker[key] = value
