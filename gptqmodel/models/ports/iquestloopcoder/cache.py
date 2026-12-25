# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Loop-aware cache used by the integrated IQuest looped Coder decoder."""

from __future__ import annotations

from gptqmodel_torch.iquestloopcoder_ops import IQuestLoopGeometry, LoopCache

from ..runtime import Cache


def loop_geometry_from_config(config):
    return IQuestLoopGeometry(
        layers=config.layers_hidden,
        passes=config.loop_num,
        window=config.loop_window_size,
        heads=config.attention_heads,
        kv_heads=config.key_value_heads,
        head_dim=config.head_dim,
    )


class IQuestLoopCoderCache(LoopCache, Cache):
    """Integrated cache with global first-pass and per-pass local histories."""

    def __init__(self, config, *, expose_empty_local=False):
        LoopCache.__init__(
            self,
            loop_geometry_from_config(config),
            expose_empty_local=expose_empty_local,
        )

    def validate_config(self, config):
        self.validate_geometry(loop_geometry_from_config(config))


__all__ = ["IQuestLoopCoderCache"]
