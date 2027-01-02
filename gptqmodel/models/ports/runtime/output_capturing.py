# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned lazy capture of extra forward outputs.

``capture_outputs`` installs forward hooks on the submodules a model declares in
``_can_record_outputs`` and injects ``hidden_states``, ``attentions`` and the
other ``output_*`` fields into the returned dataclass. This used to come from
``transformers.utils.output_capturing``; owning it keeps the modeling path free
of the framework's version gates and lets the registry reach the package model
base.
"""

from __future__ import annotations

import inspect
import threading
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    import torch
    from torch import nn

    from .model_base import ModelBase


def _is_compiling() -> bool:
    """``torch.compiler.is_compiling`` where available, else ``False``."""
    try:
        import torch

        return torch.compiler.is_compiling()
    except Exception:
        return False


class _CanRecordRegistry(dict):
    """The ``_can_record_outputs`` of each model class, keyed by class name."""

    def __setitem__(self, model: ModelBase, can_record_outputs: dict | None) -> None:
        super().__setitem__(str(model.__class__), can_record_outputs)

    def get(self, model: ModelBase) -> dict:
        """The ``_can_record_outputs`` registered for ``model``'s class, or ``{}``."""
        return super().get(str(model.__class__)) or {}


_CAN_RECORD_REGISTRY = _CanRecordRegistry()


@dataclass
class OutputRecorder:
    """Configuration for recording outputs from a model via hooks.

    Attributes:
        target_class (Type): The class (e.g., nn.Module) to which the hook will be attached.
        index (Optional[int]): If the output is a tuple/list, optionally record only at a specific index.
        layer_name (Optional[str]): Name of the submodule to target (if needed), e.g., "transformer.layer.3.attn".
        class_name (Optional[str]): Name of the class to which the hook will be attached. Could be the suffix of class name in some cases.
        capture_initial_hidden_state  (bool): Whether to prepend the first module's input as the initial hidden state.
        num_hidden_layers_key (str): The config attribute holding the number of layers captured, used to resolve negative
            `output_hidden_states` indices.
    """

    target_class: type[nn.Module]
    index: int = 0
    layer_name: str | None = None
    class_name: str | None = None
    capture_initial_hidden_state: bool = True
    num_hidden_layers_key: str = "num_hidden_layers"


class CompileableContextVar:
    """A ``ContextVar`` that falls back to a plain global under ``torch.compile``.

    Dynamo cannot trace ``ContextVar.get``, so once compilation is detected the
    value is stored on the instance instead. Access is then not thread-safe.
    """

    def __init__(self, name):
        self.context_var = ContextVar(name, default=None)
        self.global_var = None
        self.compiling = False

    def get(self):
        # Set was called before and compilation was already detected
        if self.compiling:
            return self.global_var
        return self.context_var.get()

    def set(self, value):
        if _is_compiling():
            self.global_var = value
            self.compiling = True
            return None
        return self.context_var.set(value)

    def reset(self, token):
        if self.compiling or token is None:
            self.global_var = None
            self.compiling = False
        else:
            self.context_var.reset(token)


# Thread/context-safe global variable
_active_collector = CompileableContextVar("output_collector")


def install_output_capturing_hook(
    module: nn.Module, key: str, index: int, capture_initial_hidden_state: bool = True
) -> None:
    """Install the forward hook that captures the output described by ``key`` and ``index``."""

    def append_hidden_state(collected_outputs: dict, hidden_state: torch.Tensor) -> None:
        """Append to ``hidden_states``, or ``None`` when the requested indices do not select it."""
        hidden_states = collected_outputs["hidden_states"]
        selection = collected_outputs.get("_hidden_states_layers")
        hidden_states.append(hidden_state if selection is None or len(hidden_states) in selection else None)

    def output_capturing_hook(module, args, output):
        # Get the current thread-local collector
        collected_outputs = _active_collector.get()
        # If it's None or not a key we want to capture, simply return, the hook is inactive
        if collected_outputs is None or key not in collected_outputs.keys():
            return

        if key == "hidden_states":
            # Historically, the first hidden_states output is the input of layer 0 (or inputs_embeds), so the
            # hidden_states output has length `num_hidden_layers + 1`
            if capture_initial_hidden_state and len(collected_outputs[key]) == 0:
                append_hidden_state(collected_outputs, args[0])
            hidden_state = output if not isinstance(output, tuple) else output[index]
            if hidden_state is not None:
                append_hidden_state(collected_outputs, hidden_state)
            return

        if not isinstance(output, tuple):
            collected_outputs[key].append(output)
        elif output[index] is not None:
            collected_outputs[key].append(output[index])

    module.register_forward_hook(output_capturing_hook)


def recursively_install_hooks(
    parent_module: nn.Module, module_name: str, capture_tasks: list[tuple[str, OutputRecorder]]
) -> None:
    """Install the capture hooks on ``parent_module`` and, recursively, its children.

    Recursion respects each submodel's own ``capture_tasks``: once a submodel
    (a package ``ModelBase``) is reached, its children are handled from its
    own declarations, while unrelated branches keep the incoming tasks.
    """
    from .model_base import ModelBase

    # First dispatch to children if needed
    for name, module in parent_module.named_children():
        # Keep dispatching the same `capture_tasks`
        if not isinstance(module, ModelBase):
            recursively_install_hooks(module, f"{module_name}.{name}", capture_tasks)
        # New Submodel: we need to dispatch its own `capture_tasks`
        else:
            install_all_output_capturing_hooks(module, prefix=f"{module_name}.{name}")

    # Potentially install the hook on current `parent_module`
    for key, specs in capture_tasks:
        # Check if the spec matches the target class
        match_target_class = specs.target_class is not None and isinstance(parent_module, specs.target_class)
        # This check is for multimodals where only backbone layer suffix is available
        match_class_name = specs.class_name is not None and module_name.endswith(specs.class_name)

        if match_target_class or match_class_name:
            # If the spec has a specified layer name, check it
            if specs.layer_name is not None:
                # Format the target layer name to have one dot on both sides
                target_layer_name = specs.layer_name.strip(".")
                target_layer_name = "." + target_layer_name + "."
                # Match it against the module name (with a trailing dot to match in case the target is trailing)
                matches = target_layer_name in module_name + "."
                if not matches:
                    continue

            install_output_capturing_hook(parent_module, key, specs.index, specs.capture_initial_hidden_state)


def install_all_output_capturing_hooks(model: ModelBase, prefix: str | None = None) -> None:
    """Install the output recording hooks on every module of ``model``.

    This dispatches each submodel's ``_can_record_outputs`` correctly for
    composite models.
    """
    capture_flags = _CAN_RECORD_REGISTRY.get(model)

    capture_tasks = []
    for key, layer_specs in capture_flags.items():
        if not isinstance(layer_specs, list):
            layer_specs = [layer_specs]
        for specs in layer_specs:
            if not isinstance(specs, OutputRecorder):
                index = 0 if "hidden_states" in key else 1
                class_name = None if not isinstance(specs, str) else specs
                target_class = specs if not isinstance(specs, str) else None
                specs = OutputRecorder(target_class=target_class, index=index, class_name=class_name)
            capture_tasks.append((key, specs))

    # Install the hooks
    prefix = prefix if prefix is not None else ""
    recursively_install_hooks(model, prefix, capture_tasks)
    # Mark the model as already hooked
    setattr(model, "_output_capturing_hooks_installed", True)


# We need this to make sure we don't have race conditions when installing hooks, resulting in them being installed
# several times
_hook_installation_lock = threading.Lock()


def maybe_install_capturing_hooks(model: ModelBase) -> None:
    """Install the capture hooks on ``model`` once, thread-safely."""
    # First check
    if getattr(model, "_output_capturing_hooks_installed", False):
        return

    with _hook_installation_lock:
        # Second check, in case several threads entered this function concurrently and did not return on the
        # previous check
        if getattr(model, "_output_capturing_hooks_installed", False):
            return
        # This will install the hooks and mark the model as hooked
        install_all_output_capturing_hooks(model)


def selected_hidden_states(output_hidden_states: bool | int | list[int] | None) -> list[int] | None:
    """The hidden state indices ``output_hidden_states`` selects, or ``None`` if it is a flag."""
    if isinstance(output_hidden_states, bool) or output_hidden_states is None:
        return None
    if isinstance(output_hidden_states, int):
        return [output_hidden_states]
    return list(output_hidden_states)


def resolve_hidden_states_indices(
    model: ModelBase, selected: list[int], num_hidden_states: int | None = None
) -> set[int]:
    """Resolve negative indices in ``selected`` against the number of returned hidden states.

    Unless given as ``num_hidden_states``, that is ``config.num_hidden_layers`` (or
    the recorder's ``num_hidden_layers_key``), plus one if the initial hidden
    state is captured. Out-of-range indices are dropped, as they select nothing.
    """
    if num_hidden_states is None:
        specs = _CAN_RECORD_REGISTRY.get(model).get("hidden_states")
        num_hidden_layers_key = getattr(specs, "num_hidden_layers_key", "num_hidden_layers")
        num_layers = getattr(model.config, num_hidden_layers_key, None)
        if num_layers is None:
            if any(i < 0 for i in selected):
                raise ValueError(
                    f"{model.__class__.__name__} cannot select hidden states with negative indices {selected} because "
                    f"its config does not define `{num_hidden_layers_key}`."
                )
            return set(selected)
        num_hidden_states = num_layers + int(getattr(specs, "capture_initial_hidden_state", True))
    return {i % num_hidden_states for i in selected if -num_hidden_states <= i < num_hidden_states}


def public_hidden_states(model, states, request):
    """Select public outputs from a full capture needed internally by the head."""
    indices = selected_hidden_states(request)
    if indices is None:
        return states if request else None
    keep = resolve_hidden_states_indices(model, indices, len(states))
    return tuple(state for index, state in enumerate(states) if index in keep)


def select_hidden_states(selection: str | Callable[[ModelBase], int | list[int]]):
    """Capture only the hidden states selected by an argument (or a callable).

    Decorates methods that forward to submodels so the ``output_hidden_states``
    those submodels see is the subset actually used, unless the caller already
    requested hidden states.
    """

    def wrapped_fn(func):
        signature = inspect.signature(func)

        @wraps(func)
        def wrapper(self, *args, **kwargs):
            if not kwargs.get("output_hidden_states"):
                if isinstance(selection, str):
                    arguments = signature.bind(self, *args, **kwargs)
                    arguments.apply_defaults()
                    kwargs["output_hidden_states"] = arguments.arguments[selection]
                else:
                    kwargs["output_hidden_states"] = selection(self)
            return func(self, *args, **kwargs)

        return wrapper

    return wrapped_fn


def capture_outputs(func=None, *, tie_last_hidden_states=True):
    """Intercept specific layer outputs through lazily installed hooks.

    The hooks are installed once, the first time an ``output_*`` kwarg or config
    flag requests a capture. Capture is context/thread safe, except under
    ``torch.compile`` where dynamo cannot trace ``ContextVar.get``.

    Args:
        tie_last_hidden_states (`bool`, *optional*, defaults to `True`):
            Whether to overwrite `out.hidden_states[-1]` with `out.last_hidden_state`. This can be disabled when the hidden
            state before the final normalization or mixing operation is needed (e.g. CLIP, SigLIP or HC-based MTP).
            This default can be overridden by `config.tie_last_hidden_states` or a forward kwarg of the same name, with
            the forward kwarg taking precedence.
    """

    def wrapped_fn(func):
        @wraps(func)
        def wrapper(self, *args, **kwargs):
            # Pop it so that internal modules always return a dict even if False is requested
            return_dict = kwargs.pop("return_dict", getattr(self.config, "return_dict", True))
            tie_last = kwargs.pop("tie_last_hidden_states", None)

            capturable_flags = _CAN_RECORD_REGISTRY.get(self)
            recordable_keys = {
                f"output_{k}": kwargs.get(f"output_{k}", getattr(self.config, f"output_{k}", False))
                for k in capturable_flags
            }
            # For BC as cross-attentions used to be captured with `output_attentions`
            if "cross_attentions" in capturable_flags:
                recordable_keys["output_cross_attentions"] = kwargs.get(
                    "output_attentions", getattr(self.config, "output_attentions", False)
                )
            # The sam model variants need this annoying exception as well...
            if "mask_decoder_attentions" in capturable_flags:
                recordable_keys["output_mask_decoder_attentions"] = kwargs.get(
                    "output_attentions", getattr(self.config, "output_attentions", False)
                )

            collected_outputs = {k.replace("output_", ""): [] for k, v in recordable_keys.items() if v}
            # `output_hidden_states` may select hidden states by index (or indices), in which case only those are kept. The
            # indices are the ones that would select them from all the hidden states, so they may be negative
            selected = selected_hidden_states(recordable_keys.get("output_hidden_states"))
            if selected is not None:
                collected_outputs.setdefault("hidden_states", [])
                collected_outputs["_hidden_states_layers"] = resolve_hidden_states_indices(self, selected)
            # Make sure hooks are installed if we need to collect outputs
            if len(collected_outputs) > 0:
                maybe_install_capturing_hooks(self)
            # Let's activate the output collector hooks if needed!
            output_token = _active_collector.set(collected_outputs)

            # Run the forward
            try:
                outputs = func(self, *args, **kwargs)
            # Reset the states
            finally:
                _active_collector.reset(output_token)

            collected_outputs.pop("_hidden_states_layers", None)
            # Inject collected outputs into model output (return everything as tuples for BC)
            for key in collected_outputs:
                if key == "hidden_states":
                    if tie_last is None:
                        tie_last = getattr(self.config, "tie_last_hidden_states", None)
                    tie_last = tie_last_hidden_states if tie_last is None else tie_last
                    if not tie_last or not collected_outputs[key] or collected_outputs[key][-1] is None:
                        pass
                    elif hasattr(outputs, "vision_hidden_states"):
                        collected_outputs[key] = collected_outputs[key][:-1]
                        collected_outputs[key].append(outputs.vision_hidden_states)
                    elif hasattr(outputs, "last_hidden_state"):
                        collected_outputs[key] = collected_outputs[key][:-1]
                        collected_outputs[key].append(outputs.last_hidden_state)

                outputs[key] = tuple(collected_outputs[key])

            if return_dict is False:
                outputs = outputs.to_tuple()

            return outputs

        return wrapper

    if func is not None:
        return wrapped_fn(func)
    return wrapped_fn


__all__ = [
    "OutputRecorder",
    "capture_outputs",
    "install_all_output_capturing_hooks",
    "maybe_install_capturing_hooks",
    "recursively_install_hooks",
    "install_output_capturing_hook",
    "resolve_hidden_states_indices",
    "select_hidden_states",
    "selected_hidden_states",
]
