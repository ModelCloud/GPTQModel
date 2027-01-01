# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..owlvit.checkpoint import checkpoint_key as owlvit_key


def checkpoint_key(name):
    if name.startswith("owlv2."):
        name = "owlvit." + name.removeprefix("owlv2.")
    return owlvit_key(name)


def encoder_checkpoint_key(name):
    return owlvit_key(name.removeprefix("owlv2."))
