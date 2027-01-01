# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..d_fine.checkpoint import checkpoint_key as dfine_key


def checkpoint_key(name):
    if name.startswith("model.conv_encoder.encoder_input_proj."):
        return name.replace("conv_encoder.", "", 1).replace(".conv.", ".0.").replace(".norm.", ".1.")
    return dfine_key(name.replace("model.conv_encoder.model.", "model.backbone.model.", 1))


def feature_key(name):
    return checkpoint_key("model." + name.removeprefix("model."))
