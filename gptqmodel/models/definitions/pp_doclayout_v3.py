# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Pack PP-DocLayoutV3 projections using the shared intra-scale encoder plan."""

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.pp_doclayout_v3.checkpoint import checkpoint_key
from .d_fine import DFineQModel


class PPDocLayoutV3QModel(DFineQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.pp_doclayout_v3.configuration.PPDocLayoutV3Config",
        model_class="gptqmodel.models.ports.pp_doclayout_v3.modeling.PPDocLayoutV3ForObjectDetection",
        processor_class="gptqmodel.models.ports.pp_doclayout_v3.processing.PPDocLayoutV3Processor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)


def feature_key(name):
    return checkpoint_key("model." + name.removeprefix("model."))


class PPDocLayoutV3FeaturesQModel(PPDocLayoutV3QModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = replace(
        PPDocLayoutV3QModel.loader,
        model_class="gptqmodel.models.ports.pp_doclayout_v3.modeling.PPDocLayoutV3Model",
        checkpoint_key_for_load=feature_key,
    )
    checkpoint_key_for_load = staticmethod(feature_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
