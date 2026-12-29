# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..local import DecoderCheckpointLoader
from ..ports.vit_msn.checkpoint import checkpoint_key
from .vit_msn import ViTMSNQModel


class IJepaQModel(ViTMSNQModel):
    loader = DecoderCheckpointLoader(
        config_class="gptqmodel.models.ports.ijepa.configuration.IJepaConfig",
        model_class="gptqmodel.models.ports.ijepa.modeling.IJepaModel",
        processor_class="gptqmodel.models.ports.vit.processing.ViTProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
