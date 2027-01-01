# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Pack PP-DocLayoutV4 projections using the shared intra-scale encoder plan."""

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.pp_doclayout_v4.checkpoint import checkpoint_key, feature_key
from .d_fine import DFineQModel


class PPDocLayoutV4QModel(DFineQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.pp_doclayout_v4.configuration.PPDocLayoutV4Config",
        model_class="gptqmodel.models.ports.pp_doclayout_v4.modeling.PPDocLayoutV4ForObjectDetection",
        processor_class="gptqmodel.models.ports.pp_doclayout_v4.processing.PPDocLayoutV4Processor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)


class PPDocLayoutV4FeaturesQModel(PPDocLayoutV4QModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = replace(
        PPDocLayoutV4QModel.loader,
        model_class="gptqmodel.models.ports.pp_doclayout_v4.modeling.PPDocLayoutV4Model",
        checkpoint_key_for_load=feature_key,
    )
    checkpoint_key_for_load = staticmethod(feature_key)
    checkpoint_key_for_lazy_load = staticmethod(feature_key)
