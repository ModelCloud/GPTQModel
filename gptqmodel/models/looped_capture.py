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

Every captured invocation is one :class:`~gptqmodel.looper.replay_records.ReplayRecord`
owned by a single run-scoped :class:`~gptqmodel.looper.replay_records.ReplayRecordOwner`.
The record identity ``(run, calibration_batch, physical_layer, visit)`` travels
with the payload into replay, so the executor, a definition's replay hook and a
definition's head hook no longer reconstruct the association from private
kwargs or positional counters.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence

import torch

from ..looper.input_cache import InputCache
from ..looper.replay_records import (
    ReplayRecord,
    ReplayRecordOwner,
    ReplayRecordSequence,
)
from ..utils.inspect import bound_forward_argument
from ..utils.looper_helpers import normalize_device_like
from ..utils.model import get_module, move_to, nested_move_to
from ..utils.torch import CPU


class LoopedLayerCaptureMixin:
    """Serve every invocation of a layer that a looped decoder reuses."""

    _looped_per_layer: Optional[Dict[int, Dict[str, List[Any]]]] = None
    _looped_input_caches: Optional[List[InputCache]] = None
    _looped_replay_owner: Optional[ReplayRecordOwner] = None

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
        owner = self._looped_replay_owner
        if owner is None:
            raise RuntimeError(
                "Looped-decoder capture has no replay-record owner for this run."
            )
        handles = []
        # The capture batch is local to this run. It is not published on the
        # model because replay workers run concurrently and must never infer an
        # identity from shared state.
        capture_state: Dict[str, Optional[int]] = {
            "batch_index": None,
            "batch_count": 0,
        }

        def make_hook(layer, physical_layer):
            def hook(module, args, kwargs):
                hidden_states = args[0] if args else kwargs.get("hidden_states")
                if not torch.is_tensor(hidden_states):
                    raise TypeError(
                        "Looped-decoder calibration hook expected a hidden-states tensor"
                    )

                hidden_inputs = [move_to(hidden_states.detach(), device=CPU)]

                # A looped family may pass its mask positionally; bind the
                # layer's own signature instead of trusting kwargs alone.
                attention_mask = bound_forward_argument(
                    module, args, kwargs, "attention_mask"
                )
                attention_mask = (
                    None
                    if attention_mask is None
                    else move_to(attention_mask.detach(), device=CPU)
                )
                position_ids = bound_forward_argument(
                    module, args, kwargs, "position_ids"
                )
                position_ids = (
                    None
                    if position_ids is None
                    else move_to(position_ids.detach(), device=CPU)
                )

                replay_kwargs = {}
                for key, value in kwargs.items():
                    if key in ("hidden_states", "attention_mask", "position_ids"):
                        continue
                    if key in ("past_key_values", "past_key_value"):
                        continue
                    replay_kwargs[key] = nested_move_to(value, device=CPU)
                # Architecture positional state is a stored capture payload:
                # move it with the same rule as the replay kwargs so the
                # record never retains a capture-device tensor. The moved
                # values feed both views, so the record stays device
                # consistent with the hidden inputs it is concatenated with.
                extra_inputs = nested_move_to(
                    self.capture_looped_layer_invocation_inputs(
                        module, args, kwargs
                    ),
                    device=CPU,
                )
                for key, value in extra_inputs.items():
                    replay_kwargs[key] = value

                batch_index = capture_state["batch_index"]
                if batch_index is None:
                    raise RuntimeError(
                        "Looped-decoder calibration hook ran outside a captured "
                        "calibration batch; invocation identity is undefined."
                    )
                owner.begin_record(
                    calibration_batch=batch_index,
                    physical_layer=physical_layer,
                    hidden_inputs=hidden_inputs,
                    layer_input_kwargs=replay_kwargs,
                    position_ids=position_ids,
                    attention_mask=attention_mask,
                    # The definition hook owns architecture positional state.
                    # It stays in the replay kwargs too until every consumer
                    # reads it from the record (bounded migration adapter).
                    positional_state=dict(extra_inputs),
                )

            return hook

        for physical_layer, layer in enumerate(layers):
            handles.append(
                layer.register_forward_pre_hook(
                    make_hook(layer, physical_layer), with_kwargs=True
                )
            )
        try:
            for batch_index, example in enumerate(calibration_data):
                example = self.move_input_capture_example(example, device)
                capture_state["batch_index"] = batch_index
                capture_state["batch_count"] = batch_index + 1
                try:
                    self.model(**example, use_cache=False)
                finally:
                    capture_state["batch_index"] = None
        finally:
            for handle in handles:
                handle.remove()

        per_layer = {}
        for physical_layer, layer in enumerate(layers):
            records = owner.records_for_layer(physical_layer)
            if not records:
                raise RuntimeError(
                    "Looped-decoder calibration captured no invocation for a "
                    f"decoder layer (physical layer {physical_layer})."
                )
            per_layer[id(layer)] = self._replay_record_view(records, owner)
        return per_layer, capture_state.get("batch_count", 0)

    @staticmethod
    def _replay_record_view(
        records: Sequence[ReplayRecord],
        owner: ReplayRecordOwner,
    ) -> Dict[str, Any]:
        """Expose one layer's records through the historical per-layer keys."""

        return {
            "layer_inputs": ReplayRecordSequence(records, "hidden_inputs", owner),
            "layer_input_kwargs": ReplayRecordSequence(
                records, "layer_input_kwargs", owner
            ),
            "position_ids": ReplayRecordSequence(records, "position_ids", owner),
            "attention_masks": ReplayRecordSequence(
                records, "attention_mask", owner
            ),
            "records": tuple(records),
        }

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

        # Every capture owns its records. A second calibrated processor builds
        # its own cache without releasing the first processor's cache: the
        # caches are alive side by side until `after_quantize`/failed-run
        # cleanup. A failed capture releases its own owner in the handler
        # below; stale state from a prior *run* is released by the looper's
        # run cleanup, not by the next processor's capture.
        device = normalize_device_like(self.quantize_config.device) or torch.device("cpu")
        self._materialize_looped_capture_model(layers, layer_names, device)
        owner = ReplayRecordOwner(final_layer_index=len(layers) - 1)
        self._looped_replay_owner = owner
        try:
            per_layer, batch_count = self._capture_looped_layer_invocations(
                layers, layer_names, calibration_data, device
            )
        except BaseException:
            owner.release()
            self._looped_replay_owner = None
            self._looped_per_layer = None
            # Keep prior processors' caches tracked: their captures are
            # independent of this failed one and still need run cleanup.
            raise

        self._looped_per_layer = per_layer
        cache = InputCache([], [], [], [], src_inputs=[])
        # Seed the cache with the first layer's invocations so a caller that
        # reads it before `pre_quantize` still sees real inputs.
        first = next(iter(per_layer.values()))
        cache.layer_inputs = first["layer_inputs"]
        cache.layer_input_kwargs = first["layer_input_kwargs"]
        cache.position_ids = first["position_ids"]
        cache.attention_masks = first["attention_masks"]
        cache.src_inputs = []
        # Batch count and per-layer invocation count are different quantities.
        # `captured_batch_count` is the number of distinct calibration samples;
        # `captured_replay_count` is how many replay slots the largest layer
        # visit produced. The looper bounds replay by the latter.
        cache.captured_batch_count = int(batch_count)
        cache.captured_replay_count = max(
            len(bucket["layer_inputs"]) for bucket in per_layer.values()
        )
        cache.replay_owner = owner
        # Per-cache per-layer view. `pre_quantize` refreshes each cache from
        # its own capture, never from the most recent processor's records.
        cache.looped_per_layer = per_layer
        self._looped_input_caches = getattr(self, "_looped_input_caches", []) or []
        self._looped_input_caches.append(cache)
        return cache

    def pre_quantize(
        self,
        module: torch.nn.Module,
        module_path: Optional[str] = None,
    ) -> torch.nn.Module:
        """Point every live cache at its own invocations of this layer.

        A run may hold one cache per calibrated processor. Each cache is
        refreshed from the capture that produced it, so a later processor's
        records never replace an earlier processor's payloads.
        """

        for cache in getattr(self, "_looped_input_caches", ()) or ():
            per_layer = getattr(cache, "looped_per_layer", None)
            bucket = per_layer.get(id(module)) if per_layer is not None else None
            if bucket is not None:
                cache.layer_inputs = bucket["layer_inputs"]
                cache.layer_input_kwargs = bucket["layer_input_kwargs"]
                cache.position_ids = bucket["position_ids"]
                cache.attention_masks = bucket["attention_masks"]
                cache.src_inputs = []
        return super().pre_quantize(module, module_path=module_path)

    def after_quantize(self) -> None:
        """Release the looped calibration captures after the loop completes."""

        self.release_looped_capture()
        return super().after_quantize()

    def release_looped_capture(self) -> None:
        """Release every record owned by every live capture of this run.

        Called by the success path (`after_quantize`), by the looper's failed
        run cleanup, and when a caller replaces a capture wholesale. Releasing
        drops payload tensors and makes every identity from those captures
        unselectable. A second processor's capture does not call this: its
        cache must stay alive alongside the first processor's cache.
        """

        owners = []
        owner = getattr(self, "_looped_replay_owner", None)
        if owner is not None:
            owners.append(owner)
        for cache in getattr(self, "_looped_input_caches", ()) or ():
            cache_owner = getattr(cache, "replay_owner", None)
            if cache_owner is not None and all(
                cache_owner is not existing for existing in owners
            ):
                owners.append(cache_owner)
            cache.looped_per_layer = None
        for owner in owners:
            owner.release()
        self._looped_replay_owner = None
        self._looped_per_layer = None
        self._looped_input_caches = []
