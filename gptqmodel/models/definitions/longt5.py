# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Load LongT5 encoders and quantize their shared T5 decoder architecture."""

from ..local import DecoderCheckpointLoader, _checkpoint_keys
from ..ports.t5.checkpoint import checkpoint_key
from .t5 import T5QModel


class LongT5CheckpointLoader(DecoderCheckpointLoader):
    def load_config(self, src, **kwargs):
        config = super().load_config(src, **kwargs)
        if not config.tie_word_embeddings and kwargs.get("gguf_file") is None:
            keys = _checkpoint_keys(src, subfolder=kwargs.get("subfolder"))
            # Legacy LongT5 exports can omit the output head independently of its logit scaling.
            if "shared.weight" in keys and not any(name.startswith("lm_head.") for name in keys):
                config.tie_word_embeddings = True
        return config


class LongT5QModel(T5QModel):
    loader = LongT5CheckpointLoader(
        config_class="gptqmodel.models.ports.longt5.configuration.LongT5Config",
        model_class="gptqmodel.models.ports.longt5.modeling.LongT5ForConditionalGeneration",
        checkpoint_key_for_load=checkpoint_key,
    )
