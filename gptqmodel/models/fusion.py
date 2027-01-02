# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Post-quantization projection fusion, selected exclusively from ModulePlan.

The original registered leaves remain the checkpoint owners. A parent invocation
consumes split outputs directly; only concatenated *packed* operands may be cached.
"""

from __future__ import annotations

import ast
import copy
import gc
import inspect
import textwrap
import threading
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache, update_wrapper
from types import CellType, FunctionType, MethodType
from weakref import WeakKeyDictionary

import torch

from ..nn_modules.qlinear import _check_forward_dtype
from ..nn_modules.qlinear._projection_op import (
    COMPILED_PROJECTIONS,
    HAS_NATIVE_PROJECTION,
    STRIPE_TRAITS,
    StripeLaunch,
)
from ..nn_modules.qlinear._runtime_cache import tensor_cache_key
from ..utils.marlin import marlin_pad_dim, replace_parameter
from ..utils.model import get_layers_with_prefixes
from ..utils.torch import dynamo_is_compiling
from ._const import EXPERT_INDEX_PLACEHOLDER
from .fusable import require_fusable_config
from .fusion_kernels import kernel_spec
from .ports.residual_paths import GQALayout, lpcd_gqa
from .ports.runtime.decorators import forward_wrapper_callback


_continuous_projection = ContextVar("continuous_projection", default=None)


# Dynamo caches guards by code object. Keep the two phase entry points independent.
def _prefill_rows(op, rows, tensors):
    return op(rows, tensors)


def _decode_rows(op, rows, tensors):
    return op(rows, tensors)


class ContinuousProjections:
    """Per-dispatch phase graphs. Keep mutable paged KV state outside the compiled region."""

    decode_traits = STRIPE_TRAITS

    def __init__(self, policy):
        self.policy = policy
        self.graphs = {}
        self.native_calls = 0
        self.captures = 0
        self.replays = 0
        self.regions = WeakKeyDictionary()
        self.capture_stream = None
        self.whole_decode = False
        self.prefill_width = None
        self.prefill_workspaces = {}
        self.prefill_regions = WeakKeyDictionary()
        self.scratch = {}

    def prompt(self, group, x):
        from gptqmodel_torch.graph_workspace import BufferSpec, GraphTraits, GraphWorkspace

        from ..nn_modules.qlinear._projection_op import _Unavailable

        signature = (x.device, x.dtype, x.shape, group.widths)
        entry = self.prefill_regions.get(group)
        if entry is None or entry[0] != signature or not entry[1].guard():
            launch = group._trace_projection(x, bind=True)
            if launch is None:
                return None
            with torch.cuda.device(x.device):
                workspace = self.prefill_workspaces.get(signature)
                if workspace is None:
                    workspace = GraphWorkspace(
                        x.device,
                        GraphTraits(device_lengths=False, device_page_table=False, writes_kv=False, output_borrowed=False),
                        source=BufferSpec(tuple(x.shape), x.dtype),
                        result=BufferSpec((*x.shape[:-1], launch.n), x.dtype),
                    )
                    self.prefill_workspaces[signature] = workspace
                source = workspace.buffers["source"]
                source.copy_(x)
                try:
                    graph = workspace.capture(lambda: launch.prefill_into(source, workspace.buffers["result"]))
                except _Unavailable:
                    return None
                self.prefill_regions[group] = entry = (signature, launch, graph)
        workspace = self.prefill_workspaces[signature]
        workspace.buffers["source"].copy_(x)
        return workspace.replay(entry[2], "result").split(group.widths, dim=-1)

    def native(self, launch, x, prefill):
        self.native_calls += 1
        if self.whole_decode or self.policy.mode != "reduce-overhead" or torch.cuda.is_current_stream_capturing():
            return launch(x)
        # Native dispatch serializes steps on one stream. Copy results out before
        # the next layer reuses these buffers, including across phase boundaries.
        stream = torch.cuda.current_stream(x.device)
        buckets = self.regions.setdefault(launch, {})
        key = (prefill, x.shape)
        entry = buckets.get(key)
        if entry is None:
            if self.capture_stream is None:
                self.capture_stream = torch.cuda.Stream(device=x.device)

            # NVRTC and CUDA module loading must finish before stream capture.
            shape = (x.shape, x.device, x.dtype, launch.n, launch.down.n if launch.down else None)
            if shape not in self.scratch:
                self.scratch[shape] = (torch.empty_like(x), launch.buffers(x))
            static, buffers = self.scratch[shape]
            launch(x, buffers)
            graph = torch.cuda.CUDAGraph()
            self.capture_stream.wait_stream(stream)
            with torch.cuda.stream(self.capture_stream):
                graph.capture_begin(capture_error_mode="thread_local")
                try:
                    output = launch(static, buffers)
                finally:
                    graph.capture_end()
            stream.wait_stream(self.capture_stream)
            self.captures += 1
            buckets[key] = entry = (static, graph, output)
        static, graph, output = entry
        static.copy_(x)
        graph.replay()
        self.replays += 1
        return output.clone()

    @contextmanager
    def __call__(self, prefill, max_rows):
        enabled = self.policy.compile_prefill if prefill else self.policy.compile_decode
        token = _continuous_projection.set((self, prefill, max_rows) if enabled else None)
        try:
            yield
        finally:
            _continuous_projection.reset(token)

    def project(self, op, x, operands, prefill, max_rows):
        # Only M varies with active requests. Keep K, packed widths and strides static.
        flat = x.view(-1, x.shape[-1])
        if self.whole_decode or flat.shape[0] > max_rows:
            return op(x, operands)
        dynamic = max_rows > 2 and flat.shape[0] > 1
        if dynamic:
            torch._dynamo.mark_dynamic(flat, 0, min=2, max=max_rows)
        key = (prefill, op, dynamic)
        if key not in self.graphs:
            self.graphs[key] = torch.compile(
                _prefill_rows if prefill else _decode_rows, backend=self.policy.backend, mode=self.policy.mode,
                fullgraph=True, dynamic=None if dynamic else False,
            )
        result = self.graphs[key](op, flat, operands)
        return result.view(*x.shape[:-1], result.shape[-1])


_FIELDS = (
    "bits", "requested_group_size", "group_size", "sym", "desc_act", "pack_dtype",
    "backend", "format", "_qzeros_format", "compute_dtype", "in_features",
    "fp32", "weight_type", "is_k_full", "_marlin_tile_padding",
)
_TENSORS = ("qweight", "qzeros", "scales", "bias")
_SHARED_OPERANDS = (("qweight", 1), ("qzeros", 1), ("scales", 1), ("bias", 0))



def _set_operand(module, name, tensor):
    """Retain the checkpoint registration kind when rebinding packed storage."""
    if name in module._parameters:
        tensor = torch.nn.Parameter(tensor, requires_grad=module._parameters[name].requires_grad)
    setattr(module, name, tensor)


def _retired_guard():
    return False


class _Published:
    """One coherent fusion publication plus its live reader lease count.

    ``_FusionGroup`` swaps this record atomically and only mutates the record's
    fields through the compatibility properties. A retired record keeps its
    operands and guard intact until the last caller that leased it finishes.
    """

    __slots__ = ("guard", "forward", "packed", "key", "input_dtype", "input_device",
                 "widths", "activation_dtype", "users", "retired", "released")

    def __init__(self, *, guard, forward, packed, key, input_dtype, input_device,
                 widths, activation_dtype):
        self.guard = guard
        self.forward = forward
        self.packed = packed
        self.key = key
        self.input_dtype = input_dtype
        self.input_device = input_device
        self.widths = widths
        self.activation_dtype = activation_dtype
        self.users = 0
        self.retired = False
        self.released = False


@lru_cache(maxsize=32)
def _parent_template(forward, names):
    """Find the parent body and rewrite only its declared projection calls."""
    original = forward
    wrappers = []
    while True:
        callback = forward_wrapper_callback(original)
        if callback is None:
            break
        inner = getattr(original, "__wrapped__", None)
        cells = dict(zip(original.__code__.co_freevars, original.__closure__ or ()))
        cell = cells.get(callback)
        # The wrapper must dispatch to the advertised function.
        if not isinstance(inner, FunctionType) or cell is None or cell.cell_contents is not inner:
            return None
        wrappers.append((original, callback))
        original = inner
    if original.__closure__ or hasattr(original, "__wrapped__"):
        return None
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
    except (OSError, TypeError, SyntaxError):
        return None
    node = tree.body[0]
    if not isinstance(node, ast.FunctionDef) or len(node.args.args) < 2:
        return None
    if node.decorator_list:
        if len(node.decorator_list) != 1:
            return None
        decorator = node.decorator_list[0]
        # Native GQA declarations attach layout metadata without wrapping the forward.
        declares_gqa = (
            isinstance(decorator, ast.Call)
            and isinstance(decorator.func, ast.Name)
            and original.__globals__.get(decorator.func.id) is lpcd_gqa
            and isinstance(getattr(original, "lpcd_gqa", None), GQALayout)
        )
        if not declares_gqa and (not wrappers or wrappers[-1][1] != "func"):
            return None
    if any(isinstance(n, ast.Name) and n.id.startswith("__gptq_") for n in ast.walk(node)):
        return None
    if any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n is not node for n in ast.walk(node)):
        return None
    owner, input_name = node.args.args[0].arg, node.args.args[1].arg
    if any(isinstance(n, ast.Name) and n.id == input_name and isinstance(n.ctx, (ast.Store, ast.Del))
           for n in ast.walk(node)):
        return None
    if any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
           and isinstance(n.func.value, ast.Name) and n.func.value.id == input_name
           and n.func.attr.endswith("_") for n in ast.walk(node)):
        return None

    def projection(call):
        return (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                and isinstance(call.func.value, ast.Name) and call.func.value.id == owner
                and call.func.attr in names)

    # Declared roles identify the live parent, regardless of its Python class.
    # Preserve the native preamble, including cache/indexer updates. Reject
    # additional input consumers between projections, where fusion would move
    # a later projection ahead of a potentially mutating callback.
    calls = [child for child in ast.walk(node) if projection(child)]
    if not calls:
        return None
    first = min((call.lineno, call.col_offset) for call in calls)
    last = max((call.lineno, call.col_offset) for call in calls)
    first_statement = next(index for index, statement in enumerate(node.body)
                           if statement.lineno <= first[0] <= statement.end_lineno)
    insertion = (node.body[first_statement].lineno, node.body[first_statement].col_offset)
    original_continuation = copy.deepcopy(node.body[first_statement:])
    parents = {child: parent for parent in ast.walk(node) for child in ast.iter_child_nodes(parent)}
    for use in ast.walk(node):
        if (not isinstance(use, ast.Name) or use.id != input_name or not isinstance(use.ctx, ast.Load)
                or (use.lineno, use.col_offset) > last):
            continue
        parent = parents[use]
        if projection(parent) and parent.args == [use] and not parent.keywords:
            continue
        if isinstance(parent, ast.Call) and (parent.lineno, parent.col_offset) < insertion:
            continue
        if isinstance(parent, ast.Attribute) and parent.value is use:
            if parent.attr in ("shape", "dtype", "device", "ndim"):
                continue
            outer = parents.get(parent)
            if (parent.attr in ("size", "dim", "numel") and isinstance(outer, ast.Call)
                    and outer.func is parent and not outer.keywords):
                try:
                    if all(isinstance(ast.literal_eval(arg), int) for arg in outer.args):
                        continue
                except (ValueError, TypeError):
                    # A dynamic argument is not proven constant metadata access.
                    return None
        return None
    counts = [0] * len(names)
    valid = True

    class Projections(ast.NodeTransformer):
        conditional = 0

        def generic_visit(self, child):
            guarded = isinstance(child, (ast.If, ast.IfExp, ast.BoolOp, ast.For, ast.AsyncFor, ast.While,
                                         ast.Try, getattr(ast, "TryStar", ast.Try), ast.Match,
                                         ast.With, ast.AsyncWith, ast.comprehension,
                                         ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp,
                                         ast.GeneratorExp))
            self.conditional += guarded
            result = super().generic_visit(child)
            self.conditional -= guarded
            return result

        def visit_Call(self, call):
            nonlocal valid
            target = call.func
            if (isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name)
                    and target.value.id == owner and target.attr in names):
                index = names.index(target.attr)
                if (self.conditional or len(call.args) != 1 or call.keywords or not isinstance(call.args[0], ast.Name)
                        or call.args[0].id != input_name):
                    valid = False
                    return call
                counts[index] += 1
                return ast.copy_location(ast.Subscript(
                    value=ast.Name(id="__gptq_outputs", ctx=ast.Load()),
                    slice=ast.Constant(index), ctx=ast.Load()), call)
            return self.generic_visit(call)

    node = Projections().visit(node)
    if not valid or counts != [1] * len(names):
        return None
    if any(isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
           and n.value.id == owner and n.attr in names for n in ast.walk(node)):
        return None  # An additional weight/metadata use needs a separate proof.
    args = [ast.Name(id=a.arg, ctx=ast.Load()) for a in (*node.args.posonlyargs, *node.args.args)[1:]]
    if node.args.vararg:
        args.append(ast.Starred(value=ast.Name(id=node.args.vararg.arg, ctx=ast.Load()), ctx=ast.Load()))
    keywords = [ast.keyword(arg=a.arg, value=ast.Name(id=a.arg, ctx=ast.Load())) for a in node.args.kwonlyargs]
    if node.args.kwarg:
        keywords.append(ast.keyword(arg=None, value=ast.Name(id=node.args.kwarg.arg, ctx=ast.Load())))
    entry = ast.parse("if __gptq_group_state['parent_forward'] is not __gptq_native_forward:\n    return None").body[0]
    entry.body[0].value = ast.Call(func=ast.Name(id="__gptq_fallback", ctx=ast.Load()), args=args, keywords=keywords)
    prelude = ast.parse(f"__gptq_outputs = __gptq_execute({input_name})\nif __gptq_outputs is None:\n    pass").body
    # A fallback continues after the already-executed preamble. Calling the
    # entire original forward here would run its side effects twice.
    prelude[1].body = original_continuation
    prelude[1].orelse = node.body[first_statement:]
    if getattr(original, "gated_projection_tail", ())[:2] == names:
        prelude[0].value.keywords.append(ast.keyword(arg="region", value=ast.Constant(True)))
        prelude.insert(1, ast.parse("if __gptq_is_tensor(__gptq_outputs): return __gptq_outputs").body[0])
    node.body = [entry, *node.body[:first_statement], *prelude]
    node.name = "__gptq_direct_forward"
    node.decorator_list = []
    # Resolve annotations lazily, as upstream modules using future annotations do.
    import __future__

    namespace = original.__globals__.copy()
    exec(compile(ast.fix_missing_locations(tree), original.__code__.co_filename,
                 "exec", flags=__future__.annotations.compiler_flag), namespace)
    return original, namespace[node.name].__code__, tuple(wrappers)


def _mutation_guard(parent, modules, names, packed=None, *, fields=_FIELDS, tensors=_TENSORS,
                    axes=_SHARED_OPERANDS, mappings=(), native=False):
    """Compile direct dictionary bindings and tensor version/storage checks.

    The guard creates no metadata tuples and performs no nn.Module attribute
    searches. Inference tensors keep the explicit-clear contract for writes
    without a version counter, as in other packed operand caches.
    """
    namespace = {}
    checks = []
    versioned = set()

    def bind(value):
        key = f"v{len(namespace)}"
        namespace[key] = value
        return key

    parent_state = bind(vars(parent))
    children = bind(parent._modules)
    checks.append(f"{parent_state}['_modules'] is {children}")
    checks.append(f"{parent_state}.get('_placement_hook') is None")
    for name, module in zip(names, modules):
        state = bind(vars(module))
        if "_adapter_binding" in vars(module):
            checks.append(f"{state}.get('_adapter_binding') is {bind(module._adapter_binding)}")
        else:
            checks.append(f"'_adapter_binding' not in {state}")
        if "_adapter_binding" not in vars(module) and module.adapter is not None:
            # LoRA can align A/B on first use. Check their current eligibility
            # without retaining the pre-alignment tensors.
            adapter_ref = bind(module.adapter)
            checks.append(f"{bind(_frozen_lora)}({adapter_ref})")
        checks.append(f"{children}.get({name!r}) is {bind(module)}")
        for field in (*fields, "out_features", "adapter", "online_full_had", "online_partial_had", "training", "forward"):
            value = vars(module).get(field)
            if isinstance(value, (dict, list)):
                checks.append(f"{state}.get({field!r}) == {bind(copy.deepcopy(value))}")
            else:
                checks.append(f"{state}.get({field!r}) is {bind(value)}")
        checks.extend((f"not {state}['_forward_hooks']", f"not {state}['_forward_pre_hooks']",
                       f"not {state}['_backward_hooks']", f"not {state}['_backward_pre_hooks']",
                       f"{state}.get('_placement_hook') is None"))
        for mapping_name in ("_parameters", "_buffers"):
            checks.append(f"{state}[{mapping_name!r}] is {bind(vars(module)[mapping_name])}")
        for mapping_name in mappings:
            mapping = vars(module).get(mapping_name)
            checks.append(f"{state}.get({mapping_name!r}) is {bind(mapping)}")
            if mapping is not None:
                for key, value in mapping.items():
                    checks.append(f"{bind(mapping)}.get({key!r}) is {bind(value)}")
        for tensor_name in tensors:
            mapping = module._parameters if tensor_name in module._parameters else module._buffers if tensor_name in module._buffers else vars(module)
            tensor = mapping.get(tensor_name)
            ref = bind(tensor)
            checks.append(f"{bind(mapping)}.get({tensor_name!r}) is {ref}")
            if not isinstance(tensor, torch.Tensor):
                continue
            if not tensor.is_inference():
                # _share_operands constructs sibling views with the packed
                # tensor's version counter. One check covers writes through
                # every slice; all binding/storage/metadata checks stay per leaf.
                version = (getattr(packed, tensor_name) if packed is not None and tensor.numel()
                           and tensor_name in dict(axes) else tensor)
                if id(version) not in versioned:
                    checks.append(f"{bind(version)}._version == {version._version}")
                    versioned.add(id(version))
            checks.extend((f"{ref}.data_ptr() == {tensor.data_ptr()}",
                           f"{ref}.dtype is {bind(tensor.dtype)}",
                           f"{ref}.device == {bind(tensor.device)}",
                           f"{ref}.shape == {tuple(tensor.shape)!r}"))
            if native:
                checks.extend((f"{ref}.stride() == {tensor.stride()!r}", f"not {ref}.is_neg()"))
            if tensor.is_floating_point():
                checks.append(f"not {ref}.requires_grad")
    # Native scratch is written by kernels, so its version is deliberately not
    # checked. Rebinding/resizing/moving it must still retire the descriptor.
    if packed is not None and isinstance(getattr(packed, "workspace", None), torch.Tensor):
        workspace = packed.workspace
        ref = bind(workspace)
        mapping = packed._buffers if "workspace" in packed._buffers else vars(packed)
        checks.extend((f"{bind(mapping)}.get('workspace') is {ref}",
                       f"{ref}.data_ptr() == {workspace.data_ptr()}",
                       f"{ref}.shape == {tuple(workspace.shape)!r}",
                       f"{ref}.dtype is {bind(workspace.dtype)}",
                       f"{ref}.device == {bind(workspace.device)}",
                       f"{ref}.is_contiguous()"))
    exec("def valid():\n    return " + " and ".join(checks), namespace)
    # Avoid a function -> globals -> function cycle retaining old operand views
    # after invalidation; packed GPU storage must be released immediately.
    return namespace.pop("valid")


@dataclass(frozen=True)
class FusionDecision:
    family: str
    parent: str
    paths: tuple[str, ...]
    reason: str = ""
    profile_origins: tuple[str, ...] = ()
    policy: str = "default: enabled"

    @property
    def enabled(self):
        return not self.reason


def _effective_config(config, path):
    values = copy.deepcopy(config.to_dict())
    values.pop("dynamic", None)
    override = config.dynamic_get(path)
    if override is False:
        return None

    def merge(base, patch):
        for key, value in patch.items():
            if isinstance(value, dict) and isinstance(base.get(key), dict):
                merge(base[key], value)
            else:
                base[key] = value

    merge(values, override or {})
    return values


def _frozen_lora(adapter):
    return all(isinstance(t, torch.Tensor) and not t.is_meta and not t.requires_grad
               for t in (adapter.lora_A, adapter.lora_B))


class _ProjectionLora:
    """Share a wide GPTQ base GEMM while keeping each projection's own LoRA."""

    def __init__(self, modules):
        self.adapters = tuple(module.adapter for module in modules)
        self.widths = tuple(module.out_features for module in modules)

    def apply(self, x, out):
        # TorchLinear asks for a wide accumulator whenever an adapter follows.
        # Narrow only after applying each update, including unfolded scales.
        # Never concatenate A or B: ranks can differ and the source owns them.
        parts = out.split(self.widths, dim=-1)
        return torch.cat([
            adapter.apply(x=x, out=part).to(x.dtype)
            for adapter, part in zip(self.adapters, parts, strict=True)
        ], dim=-1)


class _ScopedProjectionLora(_ProjectionLora):
    """Resolve the executing context on every call, never cache a selection."""

    def __init__(self, modules):
        self.modules = tuple(modules)
        self.widths = tuple(module.out_features for module in modules)

    @property
    def adapters(self):
        return tuple(module.adapter for module in self.modules)


def _eligible_selection(modules):
    from ..adapter.adapter import Lora
    from ..adapter.manager import _WeightedLora

    for module in modules:
        adapter = module.adapter
        if type(adapter) is _WeightedLora:
            # The manager validates coefficients and fixes summation order.
            # Recheck every live operand: one term may have become trainable
            # since the request snapshot was captured.
            if not adapter.terms or any(
                type(term) is not Lora or not _frozen_lora(term) for term, _ in adapter.terms
            ):
                return False
        elif type(adapter) is not Lora or not _frozen_lora(adapter):
            return False
    return True


def _incompatible(modules, family=None):
    from ..adapter.adapter import Lora

    first = modules[0]
    spec = kernel_spec(first)
    if spec is None or any(type(m) is not type(first) for m in modules):
        return "executor requires identical kernels with an explicit native fusion layout"
    binding = vars(first).get("_adapter_binding")
    if family == "expert_gate_up" and binding is None and first.adapter is None:
        return "expert gate/up fusion requires frozen Torch GPTQ LoRA"
    if spec.layout == "packed_fp8" and any(getattr(m, "_require_activation_stream", False) for m in modules):
        return "encoded W4A activation streams require a separate parent executor"
    if spec.layout == "marlin" and (first.bits != 4 or first.requested_group_size != 128 or not first.sym or first.desc_act):
        return "Marlin fusion requires symmetric INT4, group 128, no activation order"
    if first.bits not in (2, 4, 8):
        return "executor requires 2, 4 or 8-bit word-aligned storage"
    if first.pack_dtype != spec.pack_dtype:
        return f"executor requires {str(spec.pack_dtype).removeprefix('torch.')} packed words"
    if spec.equal_qkv_widths and len(modules) == 3 and len({m.out_features for m in modules}) > 1:
        # The packed weights concatenate exactly, but changing this GEMM's N
        # changes CUDA reduction rounding. Real Llama 3.2 1B exceeded the logits
        # drift gate; keep its separate QKV calls until a validated executor exists.
        return "AWQ GQA QKV fusion requires a numerically validated executor"
    fields = (*_FIELDS, *spec.fields)
    signature = tuple(getattr(first, field, None) for field in fields)
    for module in modules:
        if signature != tuple(getattr(module, field, None) for field in fields):
            return "quantized kernel settings differ"
        if getattr(module.forward, "__func__", None) is not type(module).forward:
            return "projection forward is outside the validated kernel executor"
        if module.online_full_had or module.online_partial_had:
            return "online rotation is not supported by this executor"
        if binding is not None or "_adapter_binding" in vars(module):
            if (family != "expert_gate_up" or not spec.projection_lora or binding is None
                    or vars(module).get("_adapter_binding") is not binding or "adapter" in vars(module)):
                return "request-scoped adapters require matching routed expert bindings"
        elif (module.adapter is None) != (first.adapter is None):
            return "partial adapter coverage requires independent projections"
        elif module.adapter is not None:
            adapter = module.adapter
            if not spec.projection_lora or type(adapter) is not Lora:
                return "only static Torch GPTQ LoRA projections can share an executor"
            if not _frozen_lora(adapter):
                return "LoRA operands must be materialized and frozen"
        if (module._forward_hooks or module._forward_pre_hooks or module._backward_hooks
                or module._backward_pre_hooks or hasattr(module, "_placement_hook")):
            return "projection has runtime hooks"
        if module.out_features * module.bits % module.pack_dtype_bits:
            return "projection output is not packed-word aligned"
        for name in (spec.weight_name, spec.zero_name, spec.scale_name):
            if name is None:
                continue
            tensor = getattr(module, name, None)
            reference = getattr(first, name, None)
            if not isinstance(tensor, torch.Tensor) or tensor.device.type == "meta":
                return "quantized operands are not materialized"
            if tensor.device != reference.device or tensor.dtype != reference.dtype or tensor.device != getattr(module, spec.weight_name).device:
                return "operand devices or dtypes differ"
            if tensor.requires_grad:
                return "trainable quantized operands"
        if not spec.cpu and spec.layout not in ("allspark", "int8") and module.scales.dtype not in module.CONSTRAINTS.dtypes:
            return "operand dtype is unsupported by the executor"
        if (module.bias is None) != (first.bias is None):
            return "bias layouts differ"
        if module.bias is not None and (
            module.bias.device != getattr(first, spec.scale_name).device or module.bias.dtype != first.bias.dtype
            or module.bias.requires_grad
        ):
            return "bias device, dtype or gradient policy differs"
        reason = spec.operand_error(module, first)
        if reason:
            return reason
    if len({id(m) for m in modules}) != len(modules):
        return "projections alias the same module"
    return ""


class _FusionGroup:
    def __init__(self, decision, parent, modules, activation_dtype=None):
        self.decision = decision
        self.parent = parent
        self.modules = modules
        self.kernel = kernel_spec(modules[0])
        self.activation_dtype = activation_dtype
        self.fields = (*_FIELDS, *self.kernel.fields, *self.kernel.private_fields)
        self.tensors = tuple(dict.fromkeys((*_TENSORS, *self.kernel.extra_tensors)))
        self.axes = self.kernel.axes
        self.originals = [m.forward for m in modules]
        self.original_clears = [getattr(m, "clear_weight_cache", None) for m in modules]
        self.parent_forward = parent.forward
        self.native_forward = self.parent_forward
        self.names = tuple(path.rsplit(".", 1)[-1] for path in decision.paths)
        self.widths = tuple(module.out_features for module in modules)
        self._lock = threading.RLock()
        self._published = None
        self.parent_state = vars(parent)
        self.active = False
        self.installed_forward = None
        self.installed_clears = []
        self.calls = 0
        self.trace_fusion = False
        self._stripe = None

    # The published record is the execution contract. These properties keep the
    # historical attribute surface for tests, benchmarks and callers that read
    # or (in cold-path tooling) rebind the current guard/forward.
    @property
    def guard(self):
        state = self._published
        return None if state is None else state.guard

    @guard.setter
    def guard(self, value):
        state = self._published
        if state is None:
            raise AttributeError("guard is only assignable while a fusion state is published")
        state.guard = value

    @property
    def packed_forward(self):
        state = self._published
        return None if state is None else state.forward

    @packed_forward.setter
    def packed_forward(self, value):
        state = self._published
        if state is None:
            raise AttributeError("packed_forward is only assignable while a fusion state is published")
        state.forward = value

    @property
    def packed(self):
        state = self._published
        return None if state is None else state.packed

    @property
    def packed_key(self):
        state = self._published
        return None if state is None else state.key

    @packed_key.setter
    def packed_key(self, value):
        state = self._published
        if state is None:
            raise AttributeError("packed_key is only assignable while a fusion state is published")
        state.key = value

    @property
    def input_dtype(self):
        state = self._published
        return None if state is None else state.input_dtype

    @property
    def input_device(self):
        state = self._published
        return None if state is None else state.input_device

    def _key(self):
        return (id(getattr(self.parent, "_placement_hook", None)), tuple(
            (tuple(copy.deepcopy(value) if isinstance(value, (dict, list)) else value
                   for value in (getattr(m, field, None) for field in self.fields)), m.training, m.out_features,
             id(vars(m).get("_adapter_binding", vars(m).get("adapter"))), m.online_full_had, m.online_partial_had,
             tuple(m._forward_hooks), tuple(m._forward_pre_hooks), id(getattr(m, "_placement_hook", None)),
             tuple(tensor_cache_key(getattr(m, name, None)) for name in self.tensors))
            for m in self.modules
        ))

    def _share_operands(self, fused):
        for name, dim in self.axes:
            tensor = getattr(fused, name)
            if tensor is None or not tensor.numel():
                continue
            sizes = [getattr(module, name).shape[dim] for module in self.modules]
            for module, view in zip(self.modules, tensor.split(sizes, dim=dim)):
                _set_operand(module, name, view)
                if name == "bias" and hasattr(module, "_marlin_bias_padding"):
                    # Fused views are already padded and permuted.
                    module._marlin_bias_padding = (view.numel(), view.numel())
        suppress_restore = self.kernel.cpu
        try:
            if suppress_restore:
                for module in self.modules:
                    module._suspend_fused_train_restore = True
                    # The source operands are now views of the fused
                    # allocation. Its cache rebuild must not re-point
                    # ``qzeros`` at a private ``scales_and_zeros`` copy.
                    module._fused_operands_shared = True
            if self.kernel.layout != "exllamav2":
                for clear in self.original_clears:
                    if clear is not None:
                        clear()
            for module in self.modules:
                self.kernel.rebind(module)
        finally:
            if suppress_restore:
                for module in self.modules:
                    module.__dict__.pop("_suspend_fused_train_restore", None)
                    module.__dict__.pop("_fused_operands_shared", None)
        # Sources and the executor now consume the fused views. A native
        # descriptor's per-call operand snapshot would still own the replaced
        # standalone allocations; keep the descriptors, release the snapshots.
        self.kernel.release_operand_snapshots((*self.modules, fused))
        return fused

    @torch.inference_mode(False)
    @torch.no_grad()
    def _operand(self, key):
        # Inference tensors use the kernels' explicit clear_weight_cache contract
        # for writes without version counters (installed on every source below).
        state = self._published
        if state is not None and key == state.key:
            return state.packed
        first = self.modules[0]
        if self.kernel.layout != "marlin" and not self.kernel.rebuild_from_buffers:
            fused = self.kernel.combine(self.modules)
            self._share_operands(fused)
            return fused
        if self.kernel.layout == "marlin":
            # Marlin permutes within aligned N=64 tiles. Concatenating whole
            # tiles preserves the native weight/scale/zero-point permutations.
            # Clone the finalized shell, never run post_init/repack a second time.
            fused = copy.copy(first)
            fused._parameters = first._parameters.copy()
            fused._buffers = first._buffers.copy()
            fused._modules = first._modules.copy()
            fused._forward_hooks = first._forward_hooks.copy()
            fused._forward_pre_hooks = first._forward_pre_hooks.copy()
            fused.__dict__.pop("forward", None)
            fused.__dict__.pop("clear_weight_cache", None)
            fused.out_features = sum(m.out_features for m in self.modules)
            for name in ("qweight", "scales"):
                replace_parameter(fused, name, torch.cat([getattr(m, name) for m in self.modules], dim=1))
            if first.qzeros.numel():
                replace_parameter(fused, "qzeros", torch.cat([m.qzeros for m in self.modules], dim=1))
            if first.bias is not None:
                # Every source bias is stored in checkpoint order and padded to
                # its own aligned N width when its launch operand is derived.
                # Pad each term before concatenating so the fused executor
                # permutes one already-padded vector; ``_kernel_bias`` then sees
                # ``numel() == padded`` and does not pad a second time.
                fused.bias = torch.cat([
                    marlin_pad_dim(
                        m.bias.reshape(-1),
                        m.out_features,
                        getattr(m, "_marlin_bias_padding", (m.out_features, m.out_features))[1],
                    )
                    for m in self.modules
                ])
                fused._marlin_bias_padding = (fused.bias.numel(), fused.bias.numel())
            # Marlin's reduction barriers require zero-initialized scratch.
            fused.workspace = torch.zeros_like(first.workspace)
            self._share_operands(fused)
            return fused
        kwargs = {
            "bits": first.bits, "group_size": first.requested_group_size, "sym": first.sym,
            "desc_act": first.desc_act, "in_features": first.in_features,
            "out_features": sum(m.out_features for m in self.modules), "bias": first.bias is not None,
            "pack_dtype": first.pack_dtype, "register_buffers": False, "dtype": first.scales.dtype,
            "backend": first.backend,
        }
        buffers = {
            name: None if getattr(first, name) is None else torch.cat(
                [getattr(module, name) for module in self.modules], dim=axis,
            )
            for name, axis in self.axes
        }
        fused = first._build_fused_linear(kwargs, buffers)
        if self.kernel.projection_lora:
            if "_adapter_binding" in vars(first):
                fused.adapter = _ScopedProjectionLora(self.modules)
            elif first.adapter is not None:
                fused.adapter = _ProjectionLora(self.modules)
        fused.training = False
        self._share_operands(fused)
        return fused

    def _retire(self, state):
        """Release a record's storage; caller holds ``self._lock`` and ``users == 0``."""
        if state.released:
            return
        state.released = True
        if state.guard is not None:
            # Free-threaded Python may defer destroying a function even after
            # its final reference is dropped. Release generated operand bindings
            # explicitly; retained callers see a safely retired guard.
            state.guard.__code__ = _retired_guard.__code__
            state.guard.__globals__.clear()
        state.guard = None
        state.forward = None
        packed = state.packed
        state.packed = None
        if packed is not None:
            clear = getattr(packed, "clear_weight_cache", None)
            if clear is not None:
                clear()
            # nn.Module hooks can form cycles. Drop storage bindings eagerly
            # rather than waiting for cyclic GC to release a retired executor.
            packed._parameters.clear()
            packed._buffers.clear()
            packed._modules.clear()
            packed.__dict__.pop("workspace", None)
            self.kernel.release(packed)
        # Completed Dynamo traces can leave unreachable LazyCache cycles with
        # borrowed packed inputs. Collect at this cold storage-lifecycle boundary
        # so retired allocations do not wait for the next automatic GC cycle.
        if any(hasattr(getattr(module, "dequantize_weight", None), "_torchdynamo_orig_callable")
               for module in self.modules):
            gc.collect()

    def _invalidate_locked(self):
        self._stripe = None
        state = self._published
        if state is None:
            return
        self._published = None
        state.retired = True
        if state.users == 0:
            self._retire(state)

    def invalidate(self):
        """Retire the published record without mutating storage in flight."""
        with self._lock:
            self._invalidate_locked()

    def _lease(self):
        with self._lock:
            state = self._published
            if state is not None:
                state.users += 1
            return state

    def _release(self, state):
        with self._lock:
            state.users -= 1
            if state.retired and state.users == 0:
                self._retire(state)

    def snapshot_reason(self):
        """Explain current module-level blockers without refreshing or leasing packed storage."""
        with self._lock:
            if self.parent.training:
                return "parent is training"
            if self.parent_forward is not self.native_forward:
                return "parent forward changed"
            if torch.nn.modules.module._global_forward_pre_hooks or torch.nn.modules.module._global_forward_hooks:
                return "global forward hooks are installed"
            if not self.active:
                return "fusion group is inactive"
            for name, module in zip(self.names, self.modules):
                if self.parent._modules.get(name) is not module:
                    return "projection was replaced"
                if module.training:
                    return "projection is training"
                if "_adapter_binding" in vars(module):
                    if self.decision.family != "expert_gate_up" or not _eligible_selection(self.modules):
                        return "projection has a scoped adapter binding without a supported selection"
                if module._forward_hooks or module._forward_pre_hooks or hasattr(module, "_placement_hook"):
                    return "projection has runtime hooks"
            return None

    def _refresh(self, activation_dtype=None):
        """Cold path: validate the live owners, rebuild operands and descriptors."""
        with self._lock:
            if not self.active:
                self._invalidate_locked()
                return False
            if (any(self.parent._modules.get(name) is not module for name, module in zip(self.names, self.modules))
                    or any(module.training for module in self.modules) or hasattr(self.parent, "_placement_hook")
                    or _incompatible(self.modules, self.decision.family)):
                self._invalidate_locked()
                return False
            activation_dtype = activation_dtype or self.activation_dtype
            # A sibling cold path may have published the record this caller
            # needs while it waited for the lock. Reuse it instead of rebuilding
            # the same operands and rebinding every source leaf again.
            state = self._published
            if (state is not None and state.activation_dtype == activation_dtype
                    and state.guard is not None and state.guard()):
                return True
            self.kernel.prepare(self.modules, activation_dtype)
            if _incompatible(self.modules, self.decision.family):
                self._invalidate_locked()
                return False
            if self.kernel.combined_shape_error(self.modules, activation_dtype):
                self._invalidate_locked()
                return False
            # A failed guard may concern executor-owned scratch rather than
            # source tensors. Rebuild even when the checkpoint key itself did
            # not change.
            self._invalidate_locked()
            key = self._key()
            packed = self._operand(key)
            guard = _mutation_guard(self.parent, self.modules, self.names, packed,
                                    fields=self.fields, tensors=self.tensors, axes=self.axes,
                                    mappings=self.kernel.private_mappings)
            self.activation_dtype = activation_dtype
            self.widths = tuple(module.out_features for module in self.modules)
            self._published = _Published(
                guard=guard,
                forward=packed.forward,
                packed=packed,
                key=key,
                input_dtype=activation_dtype or self.kernel.input_dtype(self.modules[0]),
                input_device=getattr(self.modules[0], self.kernel.scale_name).device,
                widths=self.widths,
                activation_dtype=activation_dtype,
            )
            return True

    def _trace_projection(self, x, continuous=None, *, bind=False, down_name=None):
        spec = self.kernel
        modules, names, widths = self.modules, self.names, self.widths
        if down_name is not None:
            down = getattr(self.parent, down_name)
            if kernel_spec(down) is not spec or down.in_features != x.shape[-1]:
                return None
            down._ensure_decode_caches()
            modules, names, widths = (down,), (down_name,), (down.out_features,)
        bits = modules[0].bits
        if not self.trace_fusion or bits not in spec.compiled_projection_bits or (bind and bits != 4):
            return None
        lanes = 32 // bits
        if (torch.is_grad_enabled()
                or x.dtype not in (torch.float16, torch.bfloat16) or not x.is_cuda
                or not HAS_NATIVE_PROJECTION or torch.cuda.get_device_capability(x.device)[0] < 8
                or not x.is_contiguous() or (down_name is None and len(modules) not in (2, 3))
                or x.numel() == 0 or x.shape[-1] % lanes or x.numel() >= 2**31
                or x.numel() // x.shape[-1] > 65535 * 16
                or max(x.shape[-1], x.numel() // x.shape[-1]) * sum(widths) >= 2**31):
            return None
        operands = []
        scale_dtype = getattr(modules[0], spec.scale_name).dtype
        if scale_dtype not in (torch.float16, torch.bfloat16):
            return None
        # A zero-length operand preserves the graph signature without allocating
        # an output-width vector or executing a bias addition.
        no_bias = x.new_empty(0) if modules[0].bias is None else None
        for name, module in zip(names, modules):
            index = getattr(module, spec.shared_input_index, None)
            weight = getattr(module, spec.weight_name)
            zeros = getattr(module, spec.zero_name)
            scales = getattr(module, spec.scale_name)
            if (getattr(self.parent, name) is not module or module.training or module.bits != bits
                    or not isinstance(index, torch.Tensor)
                    or module.in_features != x.shape[-1] or module.adapter is not None
                    or hasattr(module, "_adapter_binding") or hasattr(module, "_placement_hook")
                    or module._forward_hooks or module._forward_pre_hooks or module._backward_hooks
                    or module._backward_pre_hooks or module.online_full_had or module.online_partial_had
                    or module._streaming_enabled or module.gptq_signed_scales
                    or "forward" in module.__dict__
                    or module.out_features != widths[len(operands) // 5]
                    or weight.shape != (module.in_features // lanes, module.out_features)
                    or zeros.shape != (scales.shape[0], module.out_features // lanes)
                    or scales.shape[1] != module.out_features
                    or scales.dtype != scale_dtype or (module.bias is None) != (no_bias is not None)
                    or (module.bias is not None and (module.bias.dtype != x.dtype
                        or module.bias.shape != (module.out_features,) or not module.bias.is_contiguous()))
                    or index.shape != (module.in_features,) or not index.is_contiguous()
                    or index.dtype != torch.int32 or weight.dtype != torch.int32
                    or zeros.dtype != torch.int32 or module.out_features % lanes
                    or not (module._decode_fit_cache or {}).get(x.dtype, False)):
                return None
            tensors = (weight, zeros, scales, index.to(x.device), module.bias if no_bias is None else no_bias)
            if any(t.device != x.device for t in tensors):
                return None
            if any(t.stride(1) != 1 or t.stride(0) * t.shape[0] >= 2**31 for t in tensors[:3]):
                return None
            if bind and any(t.is_neg() for t in tensors):
                return None
            operands.extend(tensors)
        for module in modules:
            _check_forward_dtype(module, (x,), {})
        if bind:
            guard = _mutation_guard(
                self.parent, modules, names, fields=(*self.fields, "_streaming_enabled",
                    "_gptq_signed_scales", "_decode_fit_cache", "_forward_dtype_lock"),
                tensors=tuple(dict.fromkeys((*self.tensors, spec.shared_input_index))),
                mappings=self.kernel.private_mappings, native=True,
            )
            return StripeLaunch(x, operands, guard)
        op = COMPILED_PROJECTIONS[bits]
        if continuous is not None:
            runner, prefill, max_rows = continuous
            return runner.project(op, x, operands, prefill, max_rows).split(widths, dim=-1)
        return op(x, operands).split(widths, dim=-1)

    def _bind_region(self, x, region):
        launch = self._trace_projection(x, bind=True)
        if launch is None or not region or self.widths[0] != self.widths[1]:
            return launch
        _, _, activation, down = self.native_forward.gated_projection_tail
        act = getattr(self.parent, activation)
        if (type(act) is not torch.nn.SiLU or act.inplace or "forward" in vars(act)
                or act._forward_hooks or act._forward_pre_hooks or act._backward_hooks or act._backward_pre_hooks):
            return launch
        tail = self._trace_projection(x.new_empty((1, self.widths[0])), bind=True, down_name=down)
        if tail is not None:
            launch.bind_down(tail)
            guard = launch.guard
            children = self.parent._modules
            launch.guard = lambda: (
                guard() and tail.guard() and children.get(activation) is act and not act.inplace
                and "forward" not in vars(act) and not act._forward_hooks and not act._forward_pre_hooks
                and not act._backward_hooks and not act._backward_pre_hooks
            )
        return launch

    def execute(self, x, *, region=False):
        if (not self.active or self.parent_state["training"] or x.requires_grad
                or self.parent_forward is not self.native_forward
                or torch.nn.modules.module._global_forward_pre_hooks
                or torch.nn.modules.module._global_forward_hooks):
            return None
        if dynamo_is_compiling():
            return self._trace_projection(x)
        if self.trace_fusion and (continuous := _continuous_projection.get()) is not None:
            runner, prefill, limit = continuous
            traits = runner.decode_traits
            if (prefill and runner.prefill_width is not None and limit > traits.max_rows and x.is_cuda and x.is_contiguous()
                    and not x.is_neg() and not torch.is_grad_enabled() and x.shape[-1] >= traits.min_input_width
                    and x.numel() // x.shape[-1] == limit == runner.prefill_width
                    and not torch.cuda.is_current_stream_capturing()):
                with self._lock:
                    result = runner.prompt(self, x)
                if result is not None:
                    return result
            if (runner.policy.backend == "inductor" and runner.policy.mode in (None, "default", "reduce-overhead")
                    and x.is_cuda and x.is_contiguous() and not x.is_neg() and not torch.is_grad_enabled()
                    and x.shape[-1] >= traits.min_input_width
                    and 0 < x.numel() // x.shape[-1] <= min(traits.max_rows, limit)):
                # Whole-forward capture already covers the activation and down
                # projection. Preserve their original BF16 reduction order.
                if runner.whole_decode:
                    region = False
                with self._lock:
                    launch = self._stripe
                    # A local reference leases all pointer owners through the launch.
                    if launch is None or (not region and launch.down is not None) or not launch.guard():
                        launch = self._stripe = self._bind_region(x, region)
                if launch is not None and (x.device, x.dtype, x.shape[-1]) == (launch.device, launch.dtype, launch.k):
                    with torch.cuda.device(x.device):
                        output = runner.native(launch, x, prefill)
                        return output if launch.down is not None else output.split(self.widths, dim=-1)
                result = None
            else:
                result = self._trace_projection(x, continuous)
            if result is not None:
                return result
        # Base, partial and segmented requests take the native path. Never
        # publish request-local adapters in the shared executor.
        if (self.decision.family == "expert_gate_up" and "_adapter_binding" in vars(self.modules[0])
                and not _eligible_selection(self.modules)):
            return None
        # The fused executor stands in for the source projections, so it
        # carries their forward dtype lock (contracts/kernel/forward-dtype.md).
        # Check before any refresh: a second dtype must raise, not rebuild.
        for module in self.modules:
            _check_forward_dtype(module, (x,), {})
        # Lease one coherent record. A cache clear or refresh can retire it at
        # any point, but retirement is deferred until this caller releases it,
        # so the local forward and its operand storage stay valid.
        state = self._lease()
        if state is None:
            if not self._refresh(x.dtype):
                return None
            state = self._lease()
            if state is None:
                return None
        try:
            guard = state.guard
            if guard is None or not guard():
                self._release(state)
                state = None
                if not self._refresh(x.dtype):
                    return None
                state = self._lease()
                if state is None or state.guard is None or not state.guard():
                    return None
            if x.dtype != state.input_dtype or x.device != state.input_device:
                return None
            output = state.forward(x)
            self.calls += 1
            return output.split(state.widths, dim=-1)
        finally:
            if state is not None:
                self._release(state)

    def _fallback(self, *args, **kwargs):
        return self.parent_forward(*args, **kwargs)

    def install(self):
        forward = self.parent.forward
        if self.installed_forward is not None:
            return self.active and forward is self.installed_forward
        # The live forward can change between planning and installation.
        if not isinstance(forward, MethodType) or forward != self.native_forward:
            return False
        template = _parent_template(forward.__func__, self.names)
        if template is None:
            return False
        original, code, wrappers = template
        namespace = original.__globals__.copy()
        namespace.update(__gptq_execute=self.execute, __gptq_is_tensor=torch.is_tensor, __gptq_fallback=self._fallback,
                         __gptq_group_state=vars(self), __gptq_native_forward=self.native_forward)
        # Dynamo caches transformed bytecode per code object and, on a graph
        # break, writes its resume helpers into the frame's globals. Every
        # group has its own namespace, so a shared template code object would
        # reuse layer 0's resume functions with layers 1..N's globals and raise
        # `NameError: name '__resume_at_...' is not defined` (#6196). Give each
        # installed group its own code object so the cache and its helpers stay
        # with the globals they were traced against.
        direct = FunctionType(code.replace(), namespace, original.__name__, original.__defaults__)
        direct.__kwdefaults__ = original.__kwdefaults__
        direct.__annotations__ = original.__annotations__.copy()
        if hasattr(original, "lpcd_gqa"):
            direct.lpcd_gqa = original.lpcd_gqa
        direct.__doc__ = original.__doc__
        direct.__qualname__ = original.__qualname__
        for wrapper, callback in reversed(wrappers):
            # Preserve wrapper behavior and give this group its own function cell.
            closure = tuple(
                CellType(direct) if name == callback else cell
                for name, cell in zip(wrapper.__code__.co_freevars, wrapper.__closure__)
            )
            wrapped = FunctionType(wrapper.__code__, wrapper.__globals__, wrapper.__name__, wrapper.__defaults__, closure)
            wrapped.__kwdefaults__ = wrapper.__kwdefaults__
            update_wrapper(wrapped, wrapper)
            wrapped.__wrapped__ = direct
            direct = wrapped
        self.installed_forward = MethodType(direct, self.parent)
        self.parent.forward = self.installed_forward
        self.active = True
        self.installed_clears = []
        for module, original_clear in zip(self.modules, self.original_clears):
            def clear_weight_cache(_module=module, _original_clear=original_clear):
                self.invalidate()
                if self.kernel.layout == "exllamav2":
                    from ..nn_modules.qlinear._runtime_cache import tensor_cache_key

                    old = getattr(_module, "_q_handle_key", None)
                    current = tuple(tensor_cache_key(getattr(_module, name))
                                    for name in ("qweight", "qzeros", "scales"))
                    # In-place writes retain the borrowed native layout; a
                    # device/dtype/storage move needs a descriptor on the new
                    # tensors before direct source execution can resume.
                    if old is not None and any(
                        old_key is None or any(old_key[i] != now[i] for i in (0, 2, 3, 4, 5))
                        for old_key, now in zip(old, current)
                    ):
                        if _original_clear is not None:
                            _original_clear()
                        _module._fusion_native_view = False
                    return
                for sibling_clear in self.original_clears:
                    if sibling_clear is not None:
                        sibling_clear()
            module.clear_weight_cache = clear_weight_cache
            self.installed_clears.append(clear_weight_cache)
        # Build before serving tokens. Training/offloaded/partial models keep
        # the original path until their operands become eligible.
        self._refresh()
        return True

    def remove(self):
        with self._lock:
            self._remove_locked()

    def _remove_locked(self):
        self.active = False
        if self.installed_forward is None and self._published is None:
            return
        if self.installed_forward is not None and self.parent.forward is self.installed_forward:
            self.parent.forward = self.native_forward
        for module, clear, installed in zip(self.modules, self.original_clears, self.installed_clears):
            vars(module).pop("_trace_group_indices", None)
            if vars(module).get("clear_weight_cache") is not installed:
                continue
            if clear is None:
                module.__dict__.pop("clear_weight_cache", None)
            else:
                module.clear_weight_cache = clear
        # Separate kernels regain independent contiguous checkpoint operands.
        # Cloning also releases an entire fused allocation held by small views.
        with torch.inference_mode(False), torch.no_grad():
            for module in self.modules:
                for name, _dim in self.axes:
                    tensor = getattr(module, name)
                    if tensor is not None and tensor.numel():
                        _set_operand(module, name, tensor.clone(memory_format=torch.contiguous_format))
                if hasattr(module, "_marlin_bias_padding"):
                    # The fused split view is already padded; report it so the
                    # standalone derivation reuses the padding instead of
                    # doubling it. The permutation is re-applied either way.
                    module._marlin_bias_padding = (module.bias.numel(), module.bias.numel())
                # An export may have restored the checkpoint layout while the
                # group was still installed. Rebuilding a CPU runtime descriptor
                # from checkpoint-shaped operands would reinterpret GPTQ codes as
                # int4pack storage; the next forward re-finalizes instead.
                if self.kernel.cpu and not self.kernel.runtime_ready(module):
                    continue
                self.kernel.rebind(module)
            if self.kernel.layout != "exllamav2":
                for clear in self.original_clears:
                    if clear is not None:
                        clear()
        self._invalidate_locked()
        # Keep the installation recorded until cleanup succeeds so a retry
        # can finish restoring source operands after cache invalidation.
        self.installed_forward = None
        self.installed_clears = []


def _projection_targets(plan, layer, template, profiles):
    """Expand only explicitly declared expert profiles on routed module lists."""
    if not template:
        return
    if EXPERT_INDEX_PLACEHOLDER not in template:
        if not plan.is_moe(template):
            for profile in profiles:
                if profile.name != "expert_gate_up":
                    yield template, profile
        return
    container, _, leaf = template.rpartition(".")
    if leaf != EXPERT_INDEX_PLACEHOLDER or not plan.is_moe(template):
        return
    for profile in profiles:
        if profile.name != "expert_gate_up" or profile.roles != ("gate", "up"):
            continue
        try:
            bank = layer.get_submodule(container)
        except AttributeError:
            continue
        if isinstance(bank, torch.nn.ModuleList):
            for index in range(len(bank)):
                yield f"{container}.{index}", profile


class FusionPlanner:
    """Inspectable decisions and optional execution for a quantized wrapper."""

    def __init__(self, model, overrides=None):
        self.decisions = []
        self.groups = []
        if not model.quantized:
            raise RuntimeError("Fusion requires a post-quantized model")
        self.config = require_fusable_config(type(model), getattr(model.model.config, "model_type", None))
        if not isinstance(model.model, torch.nn.Module):
            return
        if overrides is not None and not isinstance(overrides, Mapping):
            raise TypeError("Fusion overrides must be a mapping")
        if any(type(value) is not bool for value in (overrides or {}).values()):
            raise TypeError("Fusion overrides must map family or parent paths to bool")
        plan = model.module_plan()
        profiles = self.config.profiles_for(getattr(model.model.config, "model_type", None))
        claimed_parents = {}
        layers, layer_names = get_layers_with_prefixes(model.model, model.extract_layers_node())
        if not layers:
            raise ValueError("No declared decoder layers resolved for fusion")
        for ordinal, (layer_name, layer) in enumerate(zip(layer_names, layers)):
            index = layer_name.rsplit(".", 1)[-1]
            layer_index = int(index) if index.isdecimal() else ordinal
            for template in dict.fromkeys(spec.parent for spec in plan.specs if spec.roles):
                for parent, profile in _projection_targets(plan, layer, template, profiles):
                    family, roles = profile.name, profile.roles
                    candidates = [
                        tuple(f"{parent}.{leaf}" for leaf in plan.child_roles(template, role))
                        for role in roles
                    ]
                    if not any(candidates):
                        continue
                    full_parent = f"{layer_name}.{parent}"
                    paths = tuple(paths[0] for paths in candidates if len(paths) == 1)
                    reason = ""
                    enabled, policy = self.config.policy_for(
                        family, layer_index, parent=parent, full_parent=full_parent, overrides=overrides)
                    if not enabled:
                        reason = "disabled by fusion override"
                    elif any(len(paths) != 1 for paths in candidates) or len(set(paths)) != len(roles):
                        reason = "requires exactly one distinct declared projection per role"
                    elif any(not plan.find(path).quantize for path in paths):
                        reason = "projection is excluded or capture-only"
                    try:
                        owner = layer.get_submodule(parent)
                        modules = [layer.get_submodule(path) for path in paths]
                    except AttributeError:
                        reason = reason or "declared projections are absent on this layer"
                        modules = []
                    if not reason:
                        configs = [_effective_config(model.quantize_config, f"{layer_name}.{p}") for p in paths]
                        if configs[0] is None or any(c != configs[0] for c in configs[1:]):
                            reason = "effective quantization configurations differ or exclude a projection"
                        elif hasattr(owner, "_placement_hook"):
                            reason = "parent has offload hooks"
                        else:
                            reason = _incompatible(modules, family)
                            if not reason:
                                reason = kernel_spec(modules[0]).combined_shape_error(
                                    modules, getattr(model.model, "dtype", None))
                            forward = owner.forward
                            if not reason and (
                                getattr(forward, "__func__", None) is not type(owner).forward
                                or _parent_template(forward.__func__, tuple(path.rsplit(".", 1)[-1] for path in paths)) is None
                            ):
                                reason = "native forward cannot be safely rewritten from declared projection calls"
                    decision = FusionDecision(family, full_parent, paths, reason,
                                              self.config.profile_origins(family), policy)
                    self.decisions.append(decision)
                    if decision.enabled:
                        if id(owner) in claimed_parents:
                            raise ValueError(f"Multiple fusion profiles match {full_parent}: "
                                             f"{claimed_parents[id(owner)]!r} and {family!r}; "
                                             "declare only one profile per parent")
                        claimed_parents[id(owner)] = family
                        self.groups.append(_FusionGroup(decision, owner, modules,
                                                        activation_dtype=getattr(model.model, "dtype", None)))
    def apply(self):
        installed = []
        try:
            for group in self.groups:
                installed.append(group)
                group.install()
        except Exception:
            for group in reversed(installed):
                group.remove()
            raise
        return self

    def remove(self):
        for group in reversed(self.groups):
            group.remove()

    def to_dict(self):
        return {"fusable": self.config.to_dict(),
                "groups": [{"family": d.family, "parent": d.parent, "paths": list(d.paths),
                                "enabled": d.enabled, "reason": d.reason,
                                "profile_origins": list(d.profile_origins), "policy": d.policy} for d in self.decisions],
                "fused_calls": sum(g.calls for g in self.groups)}

    def render(self):
        lines = [f"FusionPlanner: {len(self.groups)} eligible / {len(self.decisions)} declared groups"]
        for decision in self.decisions:
            status = "eligible" if decision.enabled else f"skip: {decision.reason}"
            lines.append(f"  {decision.parent} [{decision.family}] [{status}]"
                         f" [from: {', '.join(decision.profile_origins)}; {decision.policy}]")
        return "\n".join(lines)

    def print(self, *, file=None):
        print(self.render(), file=file)
