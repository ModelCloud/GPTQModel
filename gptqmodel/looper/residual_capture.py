# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Capture the additive inputs of native affine residual paths."""

import math
from threading import local

from torch import nn

from gptqmodel_torch.conv1d import Conv1D


NATIVE_RESIDUAL_STATE_KEY = "native_residual"
RESIDUAL_PATH_STATE_KEY = "lpcd_residual_path"


def resolve_residual_path(named_module):
    """Resolve the live layer's contract for one eligible projection."""
    if not isinstance(named_module.module, (nn.Linear, Conv1D)):
        return None
    layer = named_module.state.get("layer_module")
    declarations = getattr(getattr(layer, "forward", None), "lpcd_residual_paths", None)
    if declarations is None or layer.training:
        return None
    path = declarations(layer).get(named_module.name)
    if path is None or path.multiplier == 0 or path.post_norm is not None:
        return None
    if not math.isfinite(path.multiplier):
        raise ValueError(f"LPCD residual multiplier is non-finite for {named_module.full_name!r}.")
    return path


class ResidualCapture:
    def __init__(self):
        self._rows = local()

    def install(self, layer, handles, targets):
        sources = dict.fromkeys(source for path in targets for source in path.sources)
        if not sources:
            return

        def save(source, value):
            if not hasattr(self._rows, "values"):
                self._rows.values = {}
            self._rows.values[source] = value.detach()

        def record_input(source):
            def hook(_module, args, kwargs):
                save(source, args[0] if args else kwargs["hidden_states"])
            return hook

        def record_output(source):
            def hook(_module, _args, output):
                save(source, output[0] if isinstance(output, tuple) else output)
            return hook

        def release(_module, _args, _output):
            self._rows.__dict__.clear()

        handles.append(layer.register_forward_hook(release, always_call=True))
        for source in sources:
            module = layer.get_submodule(source.module) if source.module else layer
            if source.output:
                handles.append(module.register_forward_hook(record_output(source)))
            else:
                handles.append(module.register_forward_pre_hook(record_input(source), with_kwargs=True))

    def take(self, path):
        values = getattr(self._rows, "values", {})
        residual = values[path.sources[0]]
        for source in path.sources[1:]:
            residual = residual + values[source]
        return residual
