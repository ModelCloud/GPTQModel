# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Resolve the released ViP-LLaVA names against the native module tree."""

def checkpoint_key(name):
    from ..llava_next.modeling import checkpoint_key as llava_checkpoint_key

    name = llava_checkpoint_key(name)
    return name.replace("model.multi_modal_projector.projector_layernorm.",
                        "model.multi_modal_projector.input_layernorm.")
