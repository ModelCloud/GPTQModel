# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Pack PP-DocLayoutV2 projections using the shared intra-scale encoder plan."""

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.pp_doclayout_v2.checkpoint import checkpoint_key
from .d_fine import DFineQModel


class PPDocLayoutV2QModel(DFineQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.pp_doclayout_v2.configuration.PPDocLayoutV2Config",
        model_class="gptqmodel.models.ports.pp_doclayout_v2.modeling.PPDocLayoutV2ForObjectDetection",
        processor_class="gptqmodel.models.ports.pp_doclayout_v2.processing.PPDocLayoutV2Processor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)


def feature_key(name):
    return checkpoint_key("model." + name.removeprefix("model."))


class PPDocLayoutV2FeaturesQModel(PPDocLayoutV2QModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = replace(
        PPDocLayoutV2QModel.loader,
        model_class="gptqmodel.models.ports.pp_doclayout_v2.modeling.PPDocLayoutV2Model",
        checkpoint_key_for_load=feature_key,
    )
    checkpoint_key_for_load = staticmethod(feature_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
