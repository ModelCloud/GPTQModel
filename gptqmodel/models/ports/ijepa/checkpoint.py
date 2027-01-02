# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..vit_msn.checkpoint import checkpoint_key as encoder_key


def classifier_key(name):
    return encoder_key(name.removeprefix("ijepa."))
