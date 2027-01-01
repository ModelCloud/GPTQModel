# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native inference routing. Plans contain no modules or tensor references."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True, slots=True)
class OptimizationConfig:
    fusion: bool = False
    compile_prefill: bool = False
    compile_decode: bool = False
    backend: str = "inductor"
    mode: str | None = None
    fullgraph: bool = False
    stream_workspace_bytes: int | None = None
    trace_fusion: bool = False

    def __post_init__(self):
        for name in ("fusion", "compile_prefill", "compile_decode", "fullgraph", "trace_fusion"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be bool")
        if self.trace_fusion and not self.fusion:
            raise ValueError("trace_fusion requires fusion")
        if self.stream_workspace_bytes is not None and (
            type(self.stream_workspace_bytes) is not int or self.stream_workspace_bytes <= 0
        ):
            raise ValueError("stream_workspace_bytes must be a positive integer")
        if not isinstance(self.backend, str) or not self.backend:
            raise ValueError("Expected a compile backend name")
        if self.mode is not None and not isinstance(self.mode, str):
            raise TypeError("mode must be a string or None")


@dataclass(frozen=True, slots=True)
class KernelRoute:
    name: str
    count: int
    auto_compile: bool
    graph_capture: bool
    eager_reason: str | None
    fusion_layout: str | None


@dataclass(frozen=True, slots=True)
class ExecutionRoutes:
    prefill: str
    decode: str
    forward: str
    fusion_groups: int
    fused_calls: int
    kernels: tuple[KernelRoute, ...]

    def to_dict(self):
        return asdict(self)

    def print(self):
        for key, value in self.to_dict().items():
            print(f"{key}: {value}")


def invalidate_generation(model):
    for field in ("_compiled_call", "_last_compile_config", "_prefill_compile_cache"):
        vars(model).pop(field, None)


def describe(wrapper, modules):
    from ..kernel_capabilities import KERNEL_FEATURE
    from ..nn_modules.qlinear._compile_support import compile_policy_reason, supports_compiled_generation
    from .fusion_kernels import kernel_spec

    model = wrapper.model
    groups = getattr(getattr(wrapper, "_fusion_plan", None), "groups", ())
    active = [g for g in groups if g.active]
    counts = {}
    layouts = {}
    for module in modules:
        cls = type(module)
        if cls not in counts:
            layouts[cls] = getattr(kernel_spec(module), "layout", None)
        counts[cls] = counts.get(cls, 0) + 1
    kernels = tuple(
        KernelRoute(
            cls.__name__,
            count,
            supports_compiled_generation(cls),
            KERNEL_FEATURE.GRAPH_CAPTURE in getattr(cls, "SUPPORTS", ()),
            compile_policy_reason(cls),
            layouts[cls],
        )
        for cls, count in counts.items()
    )
    policy = getattr(model, "_execution_policy", None)
    proxy = getattr(vars(model).get("forward"), "_compiled", None)
    installed = "eager" if proxy is None else compile_status(proxy)
    native = "fusion eligible" if active else "eager"

    def route(request, call):
        if installed == "installed":
            return "model compile installed (fusion bypassed)" if active else "model compile installed"
        if call is not None and compile_status(call) == "fallback":
            return f"fallback to {native}"
        if request:
            if active and policy and policy.trace_fusion:
                return "compile with guarded INT4 fusion"
            state = "installed" if call is not None else "requested"
            return f"compile {state} (fusion bypassed when tracing)" if active else f"compile {state}"
        return native

    prefill = getattr(model, "_prefill_compile_cache", (None, None))[1]
    decode = getattr(model, "_compiled_call", None)
    return ExecutionRoutes(
        route(policy and policy.compile_prefill, prefill),
        route(policy.compile_decode, decode)
        if policy
        else (
            "auto (cache dependent)"
            if not active and proxy is None and all(k.auto_compile for k in kernels)
            else route(False, decode)
        ),
        installed,
        len(active),
        sum(g.calls for g in active),
        kernels,
    )


def compile_status(call):
    if getattr(call, "__self__", None) is not None and getattr(call, "__name__", "") == "__call__":
        return "fallback"
    return "fallback" if getattr(call, "_gptq_compile_state", {}).get("fallback") else "installed"
