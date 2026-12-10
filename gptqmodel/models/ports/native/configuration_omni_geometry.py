# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0


def _merge_size(config):
    owner = getattr(config, "vision_config", config)
    return getattr(owner, "spatial_merge_size", 2)


class OmniSpatialConfig:
    spatial_merge_size = 2

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if "vision_config" in kwargs:
            self.spatial_merge_size = _merge_size(self)

    @property
    def generation_spatial_merge_size(self):
        return self.spatial_merge_size


class OmniThinkerSpatialConfig(OmniSpatialConfig):
    @property
    def generation_spatial_merge_size(self):
        return self.vision_config.spatial_merge_size


def generation_spatial_merge_size(config):
    if isinstance(config, OmniSpatialConfig):
        return config.generation_spatial_merge_size
    return _merge_size(config)
