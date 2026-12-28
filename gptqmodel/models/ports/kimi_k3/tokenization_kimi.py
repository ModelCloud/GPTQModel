# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from tokenicer.compat.models.kimi_k3_tokenization_kimi import (
    KimiLinearTokenizer as KimiLinearTokenizer,
)
from tokenicer.compat.models.kimi_k3_tokenization_kimi import (
    TikTokenTokenizer as TikTokenTokenizer,
)


class KimiTokenizerFactory:
    @classmethod
    def load(cls, src, **kwargs):
        from gptqmodel.utils.checkpoint_paths import native_load_options

        from .configuration_kimi_k3 import KimiConfigFactory, KimiLinearConfig

        kwargs.pop("trust_remote_code", None)
        kwargs.pop("code_revision", None)
        config_kwargs = {
            key: value
            for key, value in kwargs.items()
            if key
            in {
                "revision",
                "cache_dir",
                "subfolder",
                "token",
                "local_files_only",
                "force_download",
            }
        }
        config = KimiConfigFactory.load(src, **native_load_options(config_kwargs))
        if isinstance(config, KimiLinearConfig):
            return TikTokenTokenizer.load(src, **kwargs)
        return KimiLinearTokenizer.load(src, **kwargs)
