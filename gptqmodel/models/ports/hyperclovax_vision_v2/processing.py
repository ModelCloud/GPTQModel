# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""HyperCLOVAX video timing on the existing native Qwen visual preprocessing."""

import json

from ..native.qwen2_vl.processing_qwen2_vl import Qwen2VLProcessor


class HyperCLOVAXVisionV2Processor(Qwen2VLProcessor):
    image_processor_class = "Qwen2VLImageProcessor"
    video_processor_class = "Qwen2VLVideoProcessor"
    return_mm_token_type_ids = False
    video_duration_token = "<|video_duration|>"

    @property
    def model_input_names(self):
        return [name for name in super().model_input_names if name != "mm_token_type_ids"]

    def _process_videos(self, videos, **kwargs):
        batch, replacements = super()._process_videos(videos, **{**kwargs, "return_metadata": True})
        durations = []
        for metadata in batch["video_metadata"]:
            duration = metadata.duration
            if duration is None:
                duration = metadata.total_num_frames / (metadata.fps or 24)
            durations.append(json.dumps(round(float(duration), 2)))
        return batch, list(zip(replacements, durations, strict=True))

    def get_text_with_replacements(self, text, images_replacements=(), videos_replacements=(), audio_replacements=()):
        if not videos_replacements:
            return super().get_text_with_replacements(text, images_replacements, (), audio_replacements)
        # Attach the duration to its own video placeholder, including when an
        # earlier video supplied an explicit duration through the chat template.
        clips = iter(videos_replacements)
        expanded = []
        updated = []
        for row in text:
            parts = row.split(self.video_token)
            for index, prefix in enumerate(parts[:-1]):
                replacement, duration = next(clips)
                parts[index] = prefix.replace(self.video_duration_token, duration, 1)
                expanded.append(replacement)
            updated.append(self.video_token.join(parts))
        return super().get_text_with_replacements(updated, images_replacements, expanded, audio_replacements)
