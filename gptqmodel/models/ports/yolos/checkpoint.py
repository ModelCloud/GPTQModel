# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..vit_msn.checkpoint import checkpoint_key


def feature_key(name):
    return checkpoint_key(name.removeprefix("vit."))
