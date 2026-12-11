# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Normalize framework config objects at the native model constructor boundary."""

from functools import wraps

from transformers.configuration_utils import PreTrainedConfig
from transformers.modeling_utils import PreTrainedModel

from .configuration import ModelingConfig


class TypedPreTrainedModel(PreTrainedModel):
    # Canonical input embedding module name (see MODELING_VOCABULARY.md).
    _input_embed_layer = "token_embedding"

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        init = cls.__dict__.get("__init__")
        if init is None:
            return

        @wraps(init)
        def init_with_native_config(self, *args, **options):
            config = args[0] if args else options.get("config")
            if isinstance(config, PreTrainedConfig) and not isinstance(config, ModelingConfig):
                family = type(self).config_class
                if family is not None and issubclass(family, ModelingConfig):
                    config = family.from_framework_config(config)
                    if args:
                        args = (config, *args[1:])
                    else:
                        options["config"] = config
            init(self, *args, **options)

        cls.__init__ = init_with_native_config
