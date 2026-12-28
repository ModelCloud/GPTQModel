# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Capture the additive inputs of the residual paths supported by LPCD."""

from threading import local

from ..quantization.config import LPCD_RESIDUAL_TARGETS


NATIVE_RESIDUAL_STATE_KEY = "native_residual"


class ResidualCapture:
    def __init__(self):
        self._rows = local()

    def install(self, layer, handles, targets):
        if not targets:
            return
        from ..models.ports.native.llama.modeling_llama import LlamaDecoderLayer
        from ..models.ports.native.qwen3.modeling_qwen3 import Qwen3DecoderLayer

        if type(layer) not in (LlamaDecoderLayer, Qwen3DecoderLayer):
            raise ValueError("Residual LPCD requires a native Llama or Qwen3 decoder layer.")

        def record(target):
            def hook(_module, args, kwargs):
                value = args[0] if args else kwargs["hidden_states"]
                setattr(self._rows, target, value.detach())
            return hook

        def release(_module, _args, _output):
            self._rows.__dict__.clear()

        handles.append(layer.register_forward_hook(release, always_call=True))
        for name in targets:
            norm_path = LPCD_RESIDUAL_TARGETS[name]
            source = layer if norm_path is None else layer.get_submodule(norm_path)
            handles.append(source.register_forward_pre_hook(record(name), with_kwargs=True))

    def take(self, name):
        return self._rows.__dict__.pop(name)
