# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Full-forward calibration capture for looped / recurrent decoders.

HRM-Text, Ouro and Nanbeige 4.2 run the same physical decoder layers several
times per forward. The default capture aborts the forward at the first layer,
so a layer's processor only ever saw loop 0's input; the Hessian was therefore
accumulated from one of N distinct input distributions (issue #4093 item 6,
same class as #4055 for HRM-Text).

This mixin materializes the complete model, runs one full forward per
calibration sample with a pre-hook on every physical layer, and replays every
invocation to the layer currently being quantized.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence

import torch

from ..looper.input_cache import InputCache
from ..utils.inspect import bound_forward_argument
from ..utils.looper_helpers import copy_capture_example, normalize_device_like
from ..utils.model import get_module, move_to, nested_move_to
from ..utils.torch import CPU


class LoopedLayerCaptureMixin:
    """Serve every invocation of a layer that a looped decoder reuses."""

    _looped_per_layer: Optional[Dict[int, Dict[str, List[Any]]]] = None
    _looped_input_caches: Optional[List[InputCache]] = None
    looped_attention_masks_are_read_only = False
    looped_capture_device: Optional[str] = None

    def capture_looped_layer_invocation_inputs(
        self,
        module: torch.nn.Module,
        args: tuple,
        kwargs: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Return model-specific positional inputs to replay for one invocation.

        The generic capture records ``hidden_states`` and keyword arguments. A
        decoder that also passes tensors positionally (for example a residual
        bank or per-loop messages) returns them here under the keyword names
        its layer forward accepts. They are stored with the invocation and
        handed back through ``prepare_layer_replay_kwargs``.
        """

        del module, args, kwargs
        return {}

    def _materialize_looped_capture_model(self, layers, layer_names, device):
        """Materialize the complete recurrent model for one calibration pass.

        The real forward runs every layer on every loop, so all layers must be
        executable at once. The standard capture stage only materializes the
        first layer because it aborts the forward there; that is exactly why it
        cannot see the later invocations.
        """

        for module_name in self.get_base_modules(self.model):
            module = get_module(self.model, module_name)
            if module is not None:
                self.shell_module_materialize(
                    target_submodule=module,
                    device=device,
                    module_path=module_name,
                )

        for module_name in self.get_modules_with_direct_meta_tensors(self.model):
            module = get_module(self.model, module_name)
            if module is not None:
                self.shell_direct_meta_materialize(
                    target_submodule=module,
                    device=device,
                    module_path=module_name,
                )

        for layer, layer_name in zip(layers, layer_names):
            self.shell_module_materialize(
                target_submodule=layer,
                device=device,
                module_path=layer_name,
            )

        # The capture forward runs to the causal head, not just layer zero.
        # Without this the head stays on CPU and the logits matmul fails on a
        # GPU capture with "mat2 is on cpu".
        head = get_module(self.model, self.lm_head)
        if head is not None:
            self.shell_module_materialize(
                target_submodule=head,
                device=device,
                module_path=self.lm_head,
            )

    def _capture_looped_layer_invocations(self, layers, layer_names, calibration_data, device):
        """Record the input of every layer invocation for every calibration sample.

        A recurrent layer is executed several times with different states; the
        flattened layer chain only sees the first invocation. Feeding every
        invocation back to the layer's processor accumulates the Hessian over
        the true input distribution instead of one loop.
        """

        del layer_names
        per_layer = {
            id(layer): {
                "layer_inputs": [],
                "layer_input_kwargs": [],
                "position_ids": [],
                "attention_masks": [],
            }
            for layer in layers
        }
        handles = []
        # Capture order is the cache order the replay stage uses. A definition
        # may need it to key per-batch replay state that must not follow the
        # (possibly interleaved) replay submission order.
        self._looped_capture_batch_index = None
        host_masks = {}

        def capture_attention_mask(mask):
            if mask is None:
                return None
            if mask.device.type == "cpu":
                return mask.detach()
            if mask.is_inference() and not self.looped_attention_masks_are_read_only:
                return move_to(mask.detach(), device=CPU)

            version = None if mask.is_inference() else mask._version
            key = (id(mask), version)
            if key not in host_masks:
                # Keep the source alive until the batch ends so storage or
                # interpreter identity cannot be recycled within the memo.
                host_masks[key] = (mask, move_to(mask.detach(), device=CPU))
            return host_masks[key][1]

        def make_hook(layer):
            def hook(module, args, kwargs):
                hidden_states = args[0] if args else kwargs.get("hidden_states")
                if not torch.is_tensor(hidden_states):
                    raise TypeError(
                        "Looped-decoder calibration hook expected a hidden-states tensor"
                    )

                bucket = per_layer[id(layer)]
                bucket["layer_inputs"].append(
                    [move_to(hidden_states.detach(), device=CPU)]
                )

                # A looped family may pass its mask positionally; bind the
                # layer's own signature instead of trusting kwargs alone.
                attention_mask = bound_forward_argument(
                    module, args, kwargs, "attention_mask"
                )
                bucket["attention_masks"].append(capture_attention_mask(attention_mask))
                position_ids = bound_forward_argument(
                    module, args, kwargs, "position_ids"
                )
                bucket["position_ids"].append(
                    None
                    if position_ids is None
                    else move_to(position_ids.detach(), device=CPU)
                )

                replay_kwargs = {}
                for key, value in kwargs.items():
                    if key in ("hidden_states", "attention_mask", "position_ids"):
                        continue
                    if key in ("cache", "past_key_values", "past_key_value"):
                        continue
                    replay_kwargs[key] = nested_move_to(value, device=CPU)
                extra_inputs = self.capture_looped_layer_invocation_inputs(
                    module, args, kwargs
                )
                for key, value in extra_inputs.items():
                    replay_kwargs[key] = nested_move_to(value, device=CPU)
                bucket["layer_input_kwargs"].append(replay_kwargs)

            return hook

        for layer in layers:
            handles.append(
                layer.register_forward_pre_hook(make_hook(layer), with_kwargs=True)
            )
        try:
            for batch_index, example in enumerate(calibration_data):
                example = self.move_input_capture_example(copy_capture_example(example), device)
                self._looped_capture_batch_index = batch_index
                try:
                    self.model(**example, use_cache=False)
                finally:
                    self._looped_capture_batch_index = None
                    host_masks.clear()
        finally:
            for handle in handles:
                handle.remove()

        return per_layer

    def build_quantization_input_cache(
        self,
        *,
        layers: Sequence[torch.nn.Module],
        calibration_data: Iterable[Dict[str, Any]],
        use_cache: bool,
        layer_names: Optional[List[str]] = None,
    ):
        """Serve every layer's true looped invocations instead of one chain pass."""

        if use_cache:
            raise ValueError("Looped-decoder calibration input capture does not use a cache")
        if not layers:
            return None
        if layer_names is None:
            layer_names = [None] * len(layers)

        device = normalize_device_like(self.looped_capture_device)
        if device is None:
            device = normalize_device_like(self.quantize_config.device) or torch.device("cpu")
        self._materialize_looped_capture_model(layers, layer_names, device)
        per_layer = self._capture_looped_layer_invocations(
            layers, layer_names, calibration_data, device
        )
        for layer in layers:
            bucket = per_layer[id(layer)]
            if not bucket["layer_inputs"]:
                raise RuntimeError(
                    "Looped-decoder calibration captured no invocation for a decoder layer"
                )

        self._looped_per_layer = per_layer
        cache = InputCache([], [], [], [], src_inputs=[])
        # Each processor captures its own calibration set. Keep this capture on
        # its own cache: a later capture must not redirect this processor, and
        # one processor's post-quant replay releases the lists it was served.
        cache.looped_per_layer = per_layer
        # Seed the cache with the first layer's invocations so a caller that
        # reads it before `pre_quantize` still sees real inputs.
        first = next(iter(per_layer.values()))
        cache.layer_inputs = first["layer_inputs"]
        cache.layer_input_kwargs = first["layer_input_kwargs"]
        cache.position_ids = first["position_ids"]
        cache.attention_masks = first["attention_masks"]
        cache.src_inputs = []
        # The replay loop normally bounds itself by the calibration batch count.
        # A looped decoder has more invocations than batches, so publish the
        # largest bucket and let the looper size the replay from it.
        cache.captured_batch_count = max(
            len(bucket["layer_inputs"]) for bucket in per_layer.values()
        )
        self._looped_input_caches = getattr(self, "_looped_input_caches", []) or []
        self._looped_input_caches.append(cache)
        return cache

    def pre_quantize(
        self,
        module: torch.nn.Module,
        module_path: Optional[str] = None,
    ) -> torch.nn.Module:
        """Point each capture's cache at its own invocations of the layer being quantized."""

        for cache in getattr(self, "_looped_input_caches", ()) or ():
            bucket = cache.looped_per_layer.get(id(module))
            if bucket is not None:
                cache.layer_inputs = bucket["layer_inputs"]
                cache.layer_input_kwargs = bucket["layer_input_kwargs"]
                cache.position_ids = bucket["position_ids"]
                cache.attention_masks = bucket["attention_masks"]
                cache.src_inputs = []
        return super().pre_quantize(module, module_path=module_path)

    def after_quantize(self) -> None:
        """Release the looped calibration captures after the loop completes."""

        self._looped_per_layer = None
        self._looped_input_caches = []
        return super().after_quantize()
