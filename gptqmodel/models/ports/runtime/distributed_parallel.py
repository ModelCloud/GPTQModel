# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned tensor-parallel and expert-parallel styles.

Adapted from ``transformers.distributed.parallel_utils``,
``transformers.distributed.tensor_parallel`` and
``transformers.distributed.expert_parallel`` (Apache-2.0, Copyright 2026
The HuggingFace Team). Applying a TP/EP plan shards parameters and installs
forward transforms on the model without importing the framework's distributed
modules.
"""

from __future__ import annotations

import contextlib
from typing import NamedTuple

import pcre
import torch

from .generic import GeneralInterface
from .import_utils import is_torch_distributed_available
from .logging import get_logger


logger = get_logger(__name__)


def _get_torch_distributed_rank() -> int:
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return 0
    return torch.distributed.get_rank()


def _warning_once_on_rank_zero(message: str) -> None:
    """Log a warning once per process, on rank 0 only."""
    if _get_torch_distributed_rank() == 0:
        logger.warning_once(message)


class ParallelInterface(GeneralInterface):
    """Registry of the named parallel styles: TP styles and EP styles."""

    _global_mapping = {}


ALL_PARALLEL_STYLES: ParallelInterface = ParallelInterface()


def replace_layer_number_by_wildcard(name: str) -> str:
    """Replace ``.0.`` style layer indices with ``.*.`` wildcards."""
    return pcre.sub(r"\.\d+(\.|$)", lambda match: ".*" + match.group(1), name)


def _get_parameter_plan(parameter_name: str, plan: dict[str, str], is_weight: bool = True) -> str | None:
    if parameter_name in plan:
        return plan[parameter_name]
    if is_weight and "." in parameter_name and (owner := parameter_name.rpartition(".")[0]) in plan:
        return plan[owner]
    generic_param_name = replace_layer_number_by_wildcard(parameter_name)
    if generic_param_name in plan:
        return plan[generic_param_name]
    if is_weight and "." in generic_param_name and (module_name := generic_param_name.rsplit(".", 1)[0]) in plan:
        return plan[module_name]
    return None


@contextlib.contextmanager
def _use_local_dtensor_params(module):
    # Kernels such as DeepGEMM require local tensors rather than DTensors.
    # Temporarily convert DTensors to local tensors for forward() and restore after.
    originals = {name: param for name, param in module.named_parameters(recurse=False) if isinstance(param, DTensor)}
    local_params = {name: param.to_local() for name, param in originals.items()}
    module._parameters.update(local_params)
    try:
        yield
    finally:
        for name, original in originals.items():
            current = module._parameters[name]

            if current is local_params[name]:
                module._parameters[name] = original

            # Some kernels such as Megamoe change FP4 weights and scale factors during forward,
            # creating a new Parameter, so do not restore the original DTensor.
            elif current is not None and not isinstance(current, DTensor):
                replacement = DTensor.from_local(
                    current,
                    original.device_mesh,
                    original.placements,
                    run_check=False,
                )
                module._parameters[name] = torch.nn.Parameter(
                    replacement,
                    requires_grad=current.requires_grad,
                )


if is_torch_distributed_available():
    import torch.distributed as dist
    from torch.distributed import all_gather_into_tensor, all_to_all_single, get_process_group_ranks
    from torch.distributed._functional_collectives import all_to_all_single_autograd, wait_tensor
    from torch.distributed.tensor import DTensor, Partial, Replicate, Shard, distribute_tensor
    from torch.distributed.tensor.placement_types import _StridedShard

    class _AllReduceForward(torch.autograd.Function):
        """Allreduce-sum forward, identity backward."""

        @staticmethod
        def forward(ctx, tensor, process_group):
            if dist.get_world_size(process_group) > 1:
                dist.all_reduce(tensor, group=process_group)
            return tensor

        @staticmethod
        def backward(ctx, grad):
            return grad, None

    class _AllReduceBackward(torch.autograd.Function):
        """Identity forward, allreduce-sum backward.

        Used for MoE routing weights: the forward value is replicated (same on all
        ranks), but the backward gradient is partial (each rank has 1/tp_size from
        its expert shard). We need to sum the partial gradients without dividing by
        world_size, which is what DTensor's Replicate backward does incorrectly.

        ``apply`` returns ``tensor`` as is when no gradient can flow: at inference the per-call overhead of an
        ``autograd.Function`` compounds across layers, e.g. in eager decode.
        """

        @classmethod
        def apply(cls, tensor, process_group):
            if torch.is_grad_enabled() and tensor.requires_grad:
                return super().apply(tensor, process_group)
            return tensor

        @staticmethod
        def forward(ctx, tensor, process_group):
            ctx.process_group = process_group
            return tensor

        @staticmethod
        def backward(ctx, grad):
            grad = grad.contiguous()
            dist.all_reduce(grad, group=ctx.process_group)
            return grad, None

    class _ScaleBackward(torch.autograd.Function):
        """Identity forward, gradient multiplied by ``scale`` in backward."""

        @staticmethod
        def forward(ctx, tensor, scale):
            ctx.scale = scale
            return tensor.view_as(tensor)

        @staticmethod
        def backward(ctx, grad):
            return grad * ctx.scale, None

    class _WaitTensor(torch.autograd.Function):
        """Wait on a functional collective's result, identity backward."""

        @staticmethod
        def forward(ctx, tensor):
            return wait_tensor(tensor)

        @staticmethod
        def backward(ctx, grad):
            return grad


def verify_tp_plan(expected_keys: list[str], tp_plan: dict[str, str] | None):
    """Verify the TP plan of the model, logging unsharded layers and unused rules."""
    if tp_plan is None:
        return

    generic_keys = {replace_layer_number_by_wildcard(key) for key in expected_keys}
    unsharded_layers = set(generic_keys)
    unused_rules = tp_plan.copy()

    for key in generic_keys:
        param_name = key.rsplit(".", 1)[0] if "." in key else key
        generic_param_name = pcre.sub(r"\d+", "*", param_name)

        if generic_param_name in tp_plan:
            unused_rules.pop(generic_param_name, None)
            unsharded_layers.discard(key)
        elif "." in generic_param_name and (parent_param_name := generic_param_name.rsplit(".", 1)[0]) in tp_plan:
            unused_rules.pop(parent_param_name, None)
            unsharded_layers.discard(key)

    if len(unused_rules) > 0:
        logger.warning(f"The following TP rules were not applied on any of the layers: {unused_rules}")
    if len(unsharded_layers) > 0:
        logger.warning(f"The following layers were not sharded: {', '.join(unsharded_layers)}")


def _kv_heads_are_sharded(tp_plan: dict[str, str]) -> bool:
    """Split KV heads only when both projections remain local to the rank."""
    for key, style in tp_plan.items():
        parent, _, projection = key.rpartition(".")
        if style != "colwise" or parent.rpartition(".")[-1] not in {"self_attn", "attn", "global_attn", "mixer"}:
            continue
        if projection in {"fused_qkv", "qkv_proj", "query_key_value"}:
            return True
        if projection in {"k", "k_proj"}:
            value = "v" if projection == "k" else "v_proj"
            if tp_plan.get(f"{parent}.{value}") == "colwise":
                return True
    return False


def get_kv_heads_per_rank(
    tp_plan: dict[str, str], kv_heads: int | list[int], tp_size: int, *, num_layers: int | None = None,
) -> int | list[int] | None:
    """Resolve each layer independently, including concrete overrides of wildcard rules."""
    if tp_size == 1 or not tp_plan:
        return kv_heads
    scalar = isinstance(kv_heads, int)
    if scalar and num_layers is None:
        if not _kv_heads_are_sharded(tp_plan):
            return kv_heads
        return kv_heads // tp_size if kv_heads % tp_size == 0 else None
    counts = [kv_heads] * num_layers if scalar else kv_heads
    shared = {}
    specific = {}
    for path, style in tp_plan.items():
        parts = path.split(".")
        for position, part in enumerate(parts):
            if part == "*" or part.isdigit():
                if part.isdigit():
                    parts[position] = "*"
                    specific.setdefault(int(part), {})[".".join(parts)] = style
                else:
                    shared[path] = style
                break
        else:
            shared[path] = style
    local = []
    for index, count in enumerate(counts):
        sharded = _kv_heads_are_sharded(shared | specific.get(index, {}))
        if sharded and count % tp_size:
            return None
        local.append(count // tp_size if sharded else count)
    return local[0] if scalar and len(set(local)) == 1 else local


class TensorParallelLayer:
    def should_use_local_tensors(self, module):
        """Whether this module's forward requires local inputs and parameters."""
        return False

    def validate_param(self, module, param, mesh, parameter_name=None):
        """Validate a parameter before applying this TP style."""
        pass

    def shard_param(self, module, param, mesh, *, config=None, mesh_manager=None):
        """Wrap ONE parameter as a DTensor placeholder. Default: no-op."""
        pass

    def transform_inputs_pre_forward(self, module, args, kwargs, mesh):
        return args, kwargs

    def context_around_forward(self, module, mesh):
        if self.should_use_local_tensors(module):
            return _use_local_dtensor_params(module)
        return contextlib.nullcontext()

    def transform_output_post_forward(self, module, output, mesh, config=None):
        return output

    @staticmethod
    def _from_local_last_dim_shard(local, mesh, size):
        """Create a ``DTensor`` for a tensor sharded across its last dimension."""
        shape = (*local.shape[:-1], size)
        return DTensor.from_local(
            local, mesh, [Shard(-1)], run_check=False, shape=shape, stride=torch.empty(shape, device="meta").stride()
        )

    def install_forward(self, module, mesh, *, config=None, mesh_manager=None):
        """Install pre / around / post transforms by replacing module.forward."""
        original_forward = module.forward

        def tp_forward(*args, **kwargs):
            args, kwargs = self.transform_inputs_pre_forward(module, args, kwargs, mesh)
            with self.context_around_forward(module, mesh):
                output = original_forward(*args, **kwargs)
            return self.transform_output_post_forward(module, output, mesh, config=config)

        module.forward = tp_forward
        return module


class ColwiseParallel(TensorParallelLayer):
    """Column-wise for linear layers: weight & bias → Shard(0); input replicated, output Shard(-1).

    The output width (``out_features``) need not divide by the TP size: the last rank then holds a shorter slice."""

    def __init__(self, *, input_layouts=None, output_layouts=None, use_local_output: bool = True):
        self.input_layouts = input_layouts or Replicate()
        self.output_layouts = output_layouts if output_layouts is not None else Shard(-1)
        self.use_local_output = use_local_output

    def should_use_local_tensors(self, module):
        use_local_quantized_path = getattr(module, "_hf_quantized_needs_local_tp", False)
        uses_local_inference_kernel = isinstance(module, torch.nn.Linear) and not torch.is_grad_enabled()
        return use_local_quantized_path or uses_local_inference_kernel

    def install_forward(self, module, mesh, *, config=None, mesh_manager=None):
        if not hasattr(module, "out_features"):
            raise ValueError(f"{type(module).__name__} has no `out_features`: colwise shards linear layers.")
        return super().install_forward(module, mesh, config=config, mesh_manager=mesh_manager)

    def shard_param(self, module, param, mesh, *, config=None, mesh_manager=None):
        meta = module._parameters.get(param)
        if meta is None:
            return
        placement = Shard(meta.ndim - 2)
        module._parameters[param] = torch.nn.Parameter(
            distribute_tensor(meta, mesh, [placement], src_data_rank=None),
            requires_grad=meta.requires_grad,
        )

    def transform_inputs_pre_forward(self, module, args, kwargs, mesh):
        input_tensor = args[0]
        is_local_input = not isinstance(input_tensor, DTensor)

        # regular Linear inference fast path: the input is already replicated, the
        # local weight owns a shard of the output features, and no backward is needed.
        if is_local_input and isinstance(module, torch.nn.Linear) and not torch.is_grad_enabled():
            return args, kwargs

        # Plain-local quantized fast path. The input is already replicated, so avoid
        # wrapping it as a DTensor. If its gradient is needed, synchronize the partial
        # input-gradient contributions explicitly.
        if is_local_input and getattr(module, "_hf_quantized_needs_local_tp", False):
            process_group = mesh.get_group() if mesh.ndim == 1 else mesh.get_group("tp")
            input_tensor = _AllReduceBackward.apply(input_tensor, process_group)
            return (input_tensor,) + args[1:], kwargs

        # DTensor path: handle regular training and layout redistribution.
        if is_local_input:
            input_tensor = DTensor.from_local(input_tensor, mesh, [self.input_layouts], run_check=False)
        if input_tensor.placements != (Replicate(),):
            input_tensor = input_tensor.redistribute(placements=[Replicate()])
        if self.should_use_local_tensors(module):
            input_tensor = input_tensor.to_local(grad_placements=[Partial()])
        return (input_tensor,) + args[1:], kwargs

    def transform_output_post_forward(self, module, output, mesh, config=None):
        # The local forward produced this rank's shard of the output features (last dim).
        output_is_local_shard = (
            not isinstance(output, DTensor)
            and isinstance(self.output_layouts, Shard)
            and self.output_layouts.dim in (-1, output.dim() - 1)
        )
        if self.should_use_local_tensors(module) and self.use_local_output and output_is_local_shard:
            return output
        if not isinstance(output, DTensor):
            # `out_features`, not the weight's shape: a packed or quantized weight doesn't show the full width
            output = self._from_local_last_dim_shard(output, mesh, module.out_features)
        if output.placements != (self.output_layouts,):
            output = output.redistribute(placements=[self.output_layouts])
        return output.to_local() if self.use_local_output else output


class UnitColwiseParallel(ColwiseParallel):
    """Column-wise that keeps at least one unit per rank, designed for Q/K/V projections."""

    def shard_param(self, module, param, mesh, *, config=None, mesh_manager=None):
        meta = module._parameters.get(param)
        if meta is None:
            return
        weight = module._parameters["weight"]
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        module._unit_mesh = mesh_manager.get_unit_mesh(weight.shape[0] // head_dim)
        module._parameters[param] = torch.nn.Parameter(
            distribute_tensor(meta, module._unit_mesh, [Shard(meta.ndim - 2), Replicate()], src_data_rank=None),
            requires_grad=meta.requires_grad,
        )

    def transform_inputs_pre_forward(self, module, args, kwargs, mesh):
        # The inputs are on a different mesh. We HAVE to swap the meshes as cross mesh comms
        # do not work. Swapping meshes is metadata only while the tensor is replicated, so gather first.
        input_tensor = args[0]
        if isinstance(input_tensor, DTensor):
            replicated = [Replicate()] * input_tensor.device_mesh.ndim
            if input_tensor.placements != tuple(replicated):
                input_tensor = input_tensor.redistribute(placements=replicated)
            input_tensor = input_tensor.to_local()
        if not self.should_use_local_tensors(module):
            # The input is replicated on every rank by construction, no need to check it.
            input_tensor = DTensor.from_local(
                input_tensor, module._unit_mesh, [Replicate(), Replicate()], run_check=False
            )
        return (input_tensor,) + args[1:], kwargs

    def transform_output_post_forward(self, module, output, mesh, config=None):
        # Training path: already on the unit mesh as [Shard(-1), Replicate()], don't move it to the TP mesh.
        if isinstance(output, DTensor):
            local = output.to_local()
            if module._unit_mesh.size(1) > 1:
                # A replicated head only gets the gradient of the query heads on its rank (GQA): sum the replicas'.
                # `UnitRowwiseParallel` scales them so query heads replicated on several ranks aren't counted twice.
                local = _AllReduceBackward.apply(local, module._unit_mesh.get_group(1))
            if self.use_local_output:
                return local
            return DTensor.from_local(local, module._unit_mesh, output.placements, run_check=False)
        # Inference path: the local kernel output is this rank's heads, the parent handles it.
        return super().transform_output_post_forward(module, output, mesh)


class RowwiseParallel(TensorParallelLayer):
    """Row-wise for linear layers: weight → Shard(1), bias → Replicate; input sharded on the last dim.

    The module forward produces a Partial output which the boundary redistribute reduces to
    output_layouts (Replicate → allreduce, Shard(1) → reduce-scatter). The input width (``in_features``) need not
    divide by the TP size.
    """

    def __init__(self, *, input_layouts=None, output_layouts=None, use_local_output: bool = True):
        self.input_layouts = input_layouts or Shard(-1)
        self.output_layouts = output_layouts or Replicate()
        self.use_local_output = use_local_output

    def should_use_local_tensors(self, module):
        use_local_quantized_path = getattr(module, "_hf_quantized_needs_local_tp", False)
        uses_local_inference_kernel = isinstance(module, torch.nn.Linear) and not torch.is_grad_enabled()
        return use_local_quantized_path or uses_local_inference_kernel

    def shard_param(self, module, param, mesh, *, config=None, mesh_manager=None):
        meta = module._parameters.get(param)
        if meta is None:
            return
        # bias is replicated (added after the row-reduce); weight shards on input dim (-1)
        placement = Replicate() if param == "bias" else Shard(-1)
        module._parameters[param] = torch.nn.Parameter(
            distribute_tensor(meta, mesh, [placement], src_data_rank=None),
            requires_grad=meta.requires_grad,
        )

    def install_forward(self, module, mesh, *, config=None, mesh_manager=None):
        if not hasattr(module, "in_features"):
            raise ValueError(f"{type(module).__name__} has no `in_features`: rowwise shards linear layers.")
        return super().install_forward(module, mesh, config=config, mesh_manager=mesh_manager)

    def transform_inputs_pre_forward(self, module, args, kwargs, mesh):
        desired = Shard(-1)
        input_tensor = args[0]
        # A local kernel can use a plain input when the previous layer already split it.
        input_has_desired_layout = self.input_layouts == desired
        if (
            self.should_use_local_tensors(module)
            and input_has_desired_layout
            and not isinstance(input_tensor, DTensor)
        ):
            return args, kwargs
        if not isinstance(input_tensor, DTensor):
            if isinstance(self.input_layouts, Shard):
                # the input is this rank's slice of the module's declared `in_features`
                input_tensor = self._from_local_last_dim_shard(input_tensor, mesh, module.in_features)
            else:
                input_tensor = DTensor.from_local(input_tensor, mesh, [self.input_layouts], run_check=False)
        if input_tensor.placements != (desired,):
            input_tensor = input_tensor.redistribute(placements=[desired])
        if self.should_use_local_tensors(module):
            input_tensor = input_tensor.to_local()
        return (input_tensor,) + args[1:], kwargs

    @contextlib.contextmanager
    def context_around_forward(self, module, mesh):
        if not self.should_use_local_tensors(module):
            yield
        else:
            # A rowwise local forward must produce only its partial matmul. If we don't hide
            # the bias, we will be adding the bias x world_size times which is not correct.
            # We should add it once after the all_reduce (redistribute).
            bias = module._parameters.get("bias")
            if bias is not None:
                module._parameters["bias"] = None
            try:
                with _use_local_dtensor_params(module):
                    yield
            finally:
                if bias is not None:
                    module._parameters["bias"] = bias

    def transform_output_post_forward(self, module, output, mesh, config=None):
        use_local_inference_path = (
            isinstance(module, torch.nn.Linear)
            and not isinstance(output, DTensor)
            and isinstance(self.output_layouts, Replicate)
            and not output.requires_grad
        )
        if use_local_inference_path:
            process_group = mesh.get_group() if mesh.ndim == 1 else mesh.get_group("tp")
            dist.all_reduce(output, group=process_group)
            if (bias := module._parameters.get("bias")) is not None:
                output = output + (bias.to_local() if isinstance(bias, DTensor) else bias)
        else:
            # Dtensor tracks whether the result is partial, sharded, or replicated.
            if not isinstance(output, DTensor):
                output = DTensor.from_local(output, mesh, [Partial()], run_check=False)
            if output.placements != (self.output_layouts,):
                output = output.redistribute(placements=[self.output_layouts])
            if self.should_use_local_tensors(module) and (bias := module._parameters.get("bias")) is not None:
                output = output + bias
            if self.use_local_output:
                output = output.to_local()

        return output


class UnitRowwiseParallel(RowwiseParallel):
    """Row-wise for the attention output projection: weight split by head like ``UnitColwiseParallel``."""

    def shard_param(self, module, param, mesh, *, config=None, mesh_manager=None):
        meta = module._parameters.get(param)
        if meta is None:
            return
        weight = module._parameters["weight"]
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        module._unit_mesh = mesh_manager.get_unit_mesh(weight.shape[-1] // head_dim)
        # bias is added once after the reduce, so it stays replicated
        placements = [Replicate(), Replicate()] if param == "bias" else [Shard(meta.ndim - 1), Replicate()]
        module._parameters[param] = torch.nn.Parameter(
            distribute_tensor(meta, module._unit_mesh, placements, src_data_rank=None),
            requires_grad=meta.requires_grad,
        )

    def transform_inputs_pre_forward(self, module, args, kwargs, mesh):
        input_tensor = args[0]
        if isinstance(input_tensor, DTensor):
            input_tensor = input_tensor.to_local()
        if not self.should_use_local_tensors(module):
            if (replicas := module._unit_mesh.size(1)) > 1:
                # Scale gradients by 1/replicas; UnitColwiseParallel all-reduces them back.
                input_tensor = _ScaleBackward.apply(input_tensor, 1 / replicas)
            input_tensor = DTensor.from_local(
                input_tensor, module._unit_mesh, [Shard(-1), Replicate()], run_check=False
            )
        return (input_tensor,) + args[1:], kwargs

    def transform_output_post_forward(self, module, output, mesh, config=None):
        # Reduce over the unit axis only: reducing over the whole TP mesh, like the parent, would also sum the replicas.
        if not isinstance(output, DTensor):
            # Inference path: local all-reduce over this rank's unit group, then add the bias once.
            if module._unit_mesh.size(0) > 1:
                dist.all_reduce(output, group=module._unit_mesh.get_group(0))
            if (bias := module._parameters.get("bias")) is not None:
                output = output + (bias.to_local() if isinstance(bias, DTensor) else bias)
            if not self.use_local_output:
                output = DTensor.from_local(output, mesh, [Replicate()], run_check=False)
            return output
        # Training path: resolve the Partial (and its backward) while the unit axis still exists,
        # then move the replicated result back to the TP mesh (metadata only).
        local = output.redistribute(placements=[Replicate(), Replicate()]).to_local()
        return local if self.use_local_output else DTensor.from_local(local, mesh, [Replicate()], run_check=False)


class EmbeddingParallel(TensorParallelLayer):
    """Embedding with the token ids replicated on every rank.

    ``shard_dim=0`` is vocab-parallel: each rank holds a slice of the vocabulary, and the ranks' partial lookups
    are summed. ``shard_dim=1`` shards the hidden dim: each rank looks up a slice of every vector, and the slices
    are gathered. The sharded dim need not divide by the TP size.
    """

    def __init__(self, *, shard_dim: int = 0, use_local_output: bool = True):
        self.shard_dim = shard_dim
        self.use_local_output = use_local_output

    def should_use_local_tensors(self, module):
        return getattr(module, "_hf_quantized_needs_local_tp", False)

    def shard_param(self, module, param, mesh, *, config=None, mesh_manager=None):
        meta = module._parameters.get(param)
        if meta is None:
            return
        module._parameters[param] = torch.nn.Parameter(
            distribute_tensor(meta, mesh, [Shard(self.shard_dim)], src_data_rank=None),
            requires_grad=meta.requires_grad,
        )

    def transform_inputs_pre_forward(self, module, args, kwargs, mesh):
        input_tensor = args[0]
        if self.should_use_local_tensors(module) and not isinstance(input_tensor, DTensor):
            return args, kwargs
        if not isinstance(input_tensor, DTensor):
            input_tensor = DTensor.from_local(input_tensor, mesh, [Replicate()], run_check=False)
        elif input_tensor.placements != (Replicate(),):
            input_tensor = input_tensor.redistribute(placements=[Replicate()])
        if self.should_use_local_tensors(module):
            input_tensor = input_tensor.to_local()
        return (input_tensor,) + args[1:], kwargs

    def transform_output_post_forward(self, module, output, mesh, config=None):
        if not isinstance(output, DTensor):
            if self.shard_dim == 0:
                output = DTensor.from_local(output, mesh, [Partial()], run_check=False)
            else:
                output = self._from_local_last_dim_shard(output, mesh, module.embedding_dim)
        if output.placements != (Replicate(),):
            output = output.redistribute(placements=[Replicate()])
        return output.to_local() if self.use_local_output else output


class ReplicatedWithGradAllReduce(TensorParallelLayer):
    """Replicated parameter whose gradient is partial."""

    def install_forward(self, module, mesh, *, config=None, mesh_manager=None):
        # Module-level backward hooks create graph breaks when using torch.compile but not with parameter-level
        # hooks. We can't add them during setup time as the parameters are empty placeholders that are going to be
        # replaced with the loaded weights, discarding all previously attached hooks. So they are attached only on
        # first forward pass. A dict tracks what's already hooked.
        is_already_hooked: dict[str, torch.nn.Parameter] = {}

        def _all_reduce_grad(param):
            dist.all_reduce(param.grad, group=mesh.get_group())

        def tp_forward_pre_hook(module, args):
            if torch.is_grad_enabled():
                for name, param in module.named_parameters(recurse=False):
                    if param.requires_grad and is_already_hooked.get(name) is not param:
                        param.register_post_accumulate_grad_hook(_all_reduce_grad)
                        is_already_hooked[name] = param

        # A forward pre-hook rather than a wrapper around `module.forward`: it stays in place when `forward` is
        # replaced after loading, which is what kernels do
        module.register_forward_pre_hook(tp_forward_pre_hook)
        return module


class AllReduceParallel(TensorParallelLayer):
    """All-reduce a module's partial forward output across the TP mesh."""

    def transform_output_post_forward(self, module, output, mesh, config=None):
        if output is None:
            return None
        if not isinstance(output, DTensor):
            output = DTensor.from_local(output, mesh, [Partial()], run_check=False)
        if output.placements != (Replicate(),):
            output = output.redistribute(placements=[Replicate()])
        return output.to_local()


class MlaKvAProjParallel(TensorParallelLayer):
    """For MLA attention: all-reduce the rope slice of ``kv_a_proj_with_mqa`` output."""

    def transform_output_post_forward(self, module, output, mesh, config=None):
        if not hasattr(config, "qk_rope_head_dim"):
            raise AttributeError(
                f"Config for {type(module).__name__} does not have `qk_rope_head_dim`. "
                "MlaKvAProjParallel requires `qk_rope_head_dim` to be defined in the model config. "
                "Please add it to the model's config or update the TP plan mapping."
            )
        rope_dim = config.qk_rope_head_dim
        pass_output, rope_output = output.split([output.shape[-1] - rope_dim, rope_dim], dim=-1)
        rope_output = _AllReduceBackward.apply(rope_output, mesh.get_group())
        return torch.cat([pass_output, rope_output], dim=-1)


class SequenceParallel(TensorParallelLayer):
    def __init__(self, *, sequence_dim: int = 1, use_local_output: bool = True):
        self.sequence_dim = sequence_dim
        self.use_local_output = use_local_output

    def install_forward(self, module, mesh, *, config=None, mesh_manager=None):
        # Replicate the module's params (LayerNorm/RMSNorm ones-init → from_local is safe).
        for p_name, p in list(module.named_parameters(recurse=False)):
            module.register_parameter(
                p_name, torch.nn.Parameter(DTensor.from_local(p, mesh, [Replicate()], run_check=False))
            )
        return super().install_forward(module, mesh, config=config, mesh_manager=mesh_manager)

    def transform_inputs_pre_forward(self, module, args, kwargs, mesh):
        sequence_layout = Shard(self.sequence_dim)
        input_tensor = args[0]
        if not isinstance(input_tensor, DTensor):
            input_tensor = DTensor.from_local(input_tensor, mesh, [sequence_layout], run_check=False)
        elif input_tensor.placements != (sequence_layout,):
            input_tensor = input_tensor.redistribute(placements=[sequence_layout])
        return (input_tensor,) + args[1:], kwargs

    def transform_output_post_forward(self, module, output, mesh, config=None):
        if isinstance(output, DTensor):
            return output.to_local() if self.use_local_output else output
        return output


class PackedColwiseParallel(TensorParallelLayer):
    """Column-wise parallel style for fused linear weights packed along the output dimension."""

    def __init__(
        self,
        *,
        use_local_output: bool = True,
        split_factor: int = 2,
    ):
        self.input_layouts = (Replicate(),)
        self.use_local_output = use_local_output
        self.split_factor = split_factor
        # Same as ColwiseParallel: replicated input, output-dim sharded weight, so the input
        # gradient is partial.
        self.input_grad_placements = [Partial()]

    def should_use_local_tensors(self, module):
        return True

    def _packed_output_shard_dim(self, param_ndim: int) -> int:
        """Dimension holding packed gate/up features: dim 0 for 2D Linear, dim 1 for 3D MoE experts."""
        if param_ndim == 1:
            return -1
        return param_ndim - 2

    def shard_param(self, module, param, mesh, *, config=None, mesh_manager=None):
        meta = module._parameters.get(param)
        if meta is None:
            return
        shard_dim = self._packed_output_shard_dim(meta.ndim)
        # Wrap as a DTensor placeholder. Runs on meta — distribute_tensor builds metadata only.
        if meta.ndim == 1:
            placement = Shard(shard_dim)
        else:
            placement = _StridedShard(dim=shard_dim, split_factor=self.split_factor)
        module._parameters[param] = torch.nn.Parameter(
            distribute_tensor(meta, mesh, [placement], src_data_rank=None),
            requires_grad=meta.requires_grad,
        )

    def transform_inputs_pre_forward(self, module, args, kwargs, mesh):
        input_tensor = args[0]
        # Ensure the input is a Replicate DTensor on the TP mesh.
        if not isinstance(input_tensor, DTensor):
            input_tensor = DTensor.from_local(input_tensor, mesh, self.input_layouts, run_check=False)
        elif input_tensor.placements != self.input_layouts:
            input_tensor = input_tensor.redistribute(placements=self.input_layouts)

        # The packed kernels run on local tensors, so Dtensor cannot infer the layout of the
        # gradient produced by the kernel. The kernel sees replicated input + partial weights
        # which means input gradient will be partial as well
        input_tensor = input_tensor.to_local(grad_placements=[Partial()])
        return (input_tensor,) + args[1:], kwargs

    def transform_output_post_forward(self, module, output, mesh, config=None):
        if output is None or self.use_local_output:
            return output
        return DTensor.from_local(
            output, mesh, (_StridedShard(dim=-1, split_factor=self.split_factor),), run_check=False
        )


class PackedRowwiseParallel(TensorParallelLayer):
    """Parameter style for fused weights packed along the final dimension."""

    def __init__(self, *, split_factor: int = 2):
        self.split_factor = split_factor

    def shard_param(self, module, param, mesh, *, config=None, mesh_manager=None):
        meta = module._parameters.get(param)
        if meta is None:
            return
        placement = Replicate() if meta.ndim == 1 else _StridedShard(dim=-1, split_factor=self.split_factor)
        module._parameters[param] = torch.nn.Parameter(
            distribute_tensor(meta, mesh, [placement], src_data_rank=None),
            requires_grad=meta.requires_grad,
        )


class MoeExpertsParallel(TensorParallelLayer):
    def should_use_local_tensors(self, module):
        return True

    def transform_inputs_pre_forward(self, module, args, kwargs, mesh):
        hidden_states, *routing_args = args
        tp_group = mesh.get_group() if mesh.ndim == 1 else mesh.get_group("tp")
        if isinstance(hidden_states, DTensor):
            hidden_states = hidden_states.to_local()
        hidden_states = _AllReduceBackward.apply(hidden_states, tp_group)

        if len(routing_args) >= 2:
            top_k_index, top_k_weights, *extra_args = routing_args
            if isinstance(top_k_weights, DTensor):
                top_k_weights = top_k_weights.to_local()
            top_k_weights = _AllReduceBackward.apply(top_k_weights, tp_group)
            routing_args = [top_k_index, top_k_weights, *extra_args]

        return (hidden_states, *routing_args), kwargs

    def transform_output_post_forward(self, module, output, mesh, config=None):
        if output is None:
            return None
        # each rank ran its shard of every expert: sum the partial outputs
        process_group = mesh.get_group() if mesh.ndim == 1 else mesh.get_group("tp")
        return _AllReduceForward.apply(output, process_group)


class LocalParamsParallel(TensorParallelLayer):
    """Runs the module's forward with its own sharded parameters as local tensors."""

    def should_use_local_tensors(self, module):
        return True


if is_torch_distributed_available():
    ALL_PARALLEL_STYLES.register("embedding_rowwise", EmbeddingParallel(shard_dim=0))
    ALL_PARALLEL_STYLES.register("embedding_colwise", EmbeddingParallel(shard_dim=1))
    ALL_PARALLEL_STYLES.register(
        "colwise_gather_output", ColwiseParallel(input_layouts=Replicate(), output_layouts=Replicate())
    )
    ALL_PARALLEL_STYLES.register("colwise_rep", ColwiseParallel(input_layouts=Replicate(), output_layouts=Replicate()))
    ALL_PARALLEL_STYLES.register("colwise", ColwiseParallel(input_layouts=Replicate(), output_layouts=Shard(-1)))
    ALL_PARALLEL_STYLES.register(
        "unit_colwise", UnitColwiseParallel(input_layouts=Replicate(), output_layouts=Shard(-1))
    )
    ALL_PARALLEL_STYLES.register("rowwise", RowwiseParallel(input_layouts=Shard(-1), output_layouts=Replicate()))
    ALL_PARALLEL_STYLES.register(
        "unit_rowwise", UnitRowwiseParallel(input_layouts=Shard(-1), output_layouts=Replicate())
    )
    ALL_PARALLEL_STYLES.register(
        "rowwise_split_input", RowwiseParallel(input_layouts=Replicate(), output_layouts=Replicate())
    )
    ALL_PARALLEL_STYLES.register("rowwise_rep", RowwiseParallel(input_layouts=Replicate(), output_layouts=Replicate()))
    ALL_PARALLEL_STYLES.register("packed_colwise", PackedColwiseParallel())
    ALL_PARALLEL_STYLES.register("packed_rowwise", PackedRowwiseParallel())
    ALL_PARALLEL_STYLES.register("sequence_parallel", SequenceParallel(use_local_output=True))
    ALL_PARALLEL_STYLES.register("replicated_with_grad_allreduce", ReplicatedWithGradAllReduce())
    ALL_PARALLEL_STYLES.register("mla_kv_a_proj", MlaKvAProjParallel())
    ALL_PARALLEL_STYLES.register("all_reduce", AllReduceParallel())
    ALL_PARALLEL_STYLES.register("moe_tp_experts", MoeExpertsParallel())
    ALL_PARALLEL_STYLES.register("local_params", LocalParamsParallel())
    # Every rank keeps the full param, e.g. a per-tensor quantization scale
    ALL_PARALLEL_STYLES.register("replicate", TensorParallelLayer())


def apply_tensor_parallelism(model, tp_mesh, tp_plan: dict[str, str]):
    """Apply parameter sharding and forward hooks on the TP mesh."""
    modules = dict(model.named_modules())
    parameters = dict(model.named_parameters(remove_duplicate=False))

    if "moe_tp_experts" in tp_plan.values():
        _warning_once_on_rank_zero(
            "The `moe_tp_experts` parallel style has been deprecated (removal in v5.28.0). "
            "Use expert parallelism with `ep_dispatch_experts` and `grouped_gemm` instead. "
            "Most MoE models already define this as their default `ep_plan`, so an explicit "
            "plan is usually unnecessary. To preserve the previous masking and all-reduce behavior, use "
            '`DistributedConfig(ep_implementation="all_reduce")`.'
        )

    config = model.config.get_text_config()
    mesh_manager = model._mesh_manager
    for name, style_name in tp_plan.items():
        style = ALL_PARALLEL_STYLES[style_name]
        is_param = name in parameters
        module_name, _, param_name = name.rpartition(".") if is_param else (name, "", "")
        module = modules[module_name]
        if is_param:
            style.validate_param(module, param_name, tp_mesh, parameter_name=name)
            style.shard_param(module, param_name, tp_mesh, config=config, mesh_manager=mesh_manager)
        else:
            style.install_forward(module, tp_mesh, config=config, mesh_manager=mesh_manager)
        module._is_hooked = True

    return model


def gather_state_dict_for_save(
    state_dict: dict[str, torch.Tensor],
    _tp_plan: dict[str, str],
    _device_mesh,
    _tp_size: int,
) -> dict[str, torch.Tensor]:
    """Gather TP-sharded ``DTensor`` parameters to full CPU tensors for checkpoint saving."""
    gathered = {}
    for key, tensor in state_dict.items():
        if isinstance(tensor, torch.Tensor):
            if isinstance(tensor, DTensor):
                tensor = tensor.full_tensor()
            gathered[key] = tensor.detach().cpu().contiguous()
        else:
            gathered[key] = tensor
    return gathered


class ExpertParallelLayer:
    """Base class of the expert-parallel styles, with the same hooks as ``TensorParallelLayer``."""

    def should_use_local_tensors(self, module):
        """Whether this module's forward requires local inputs and parameters."""
        return False

    def validate_param(self, module, param, mesh, parameter_name=None):
        """Validate a parameter before applying this EP style."""
        pass

    def shard_param(self, module, param, mesh):
        """Wrap ONE parameter as a DTensor placeholder. Default: no-op."""
        pass

    def transform_inputs_pre_forward(self, module, args, kwargs, mesh):
        return args, kwargs

    def context_around_forward(self, module, mesh):
        if self.should_use_local_tensors(module):
            return _use_local_dtensor_params(module)
        return contextlib.nullcontext()

    def transform_output_post_forward(self, module, output, mesh):
        return output

    def install_forward(self, module, mesh):
        """Install pre / around / post transforms by replacing module.forward."""
        original_forward = module.forward

        def ep_forward(*args, **kwargs):
            args, kwargs = self.transform_inputs_pre_forward(module, args, kwargs, mesh)
            with self.context_around_forward(module, mesh):
                output = original_forward(*args, **kwargs)
            return self.transform_output_post_forward(module, output, mesh)

        module.forward = ep_forward
        return module


class MoEParamShard(ExpertParallelLayer):
    """Param-only EP style for MoE expert weights (``grouped_gemm``)."""

    def __init__(self, placement, *, shards_expert_dim: bool = False):
        self.placement = placement
        self.shards_expert_dim = shards_expert_dim

    def shard_param(self, module, param, mesh):
        meta = module._parameters.get(param)
        if meta is None:
            return
        if self.shards_expert_dim and hasattr(module, "num_experts"):
            global_num_experts = meta.shape[0]
            expert_parallel_size = mesh.size()
            if global_num_experts % expert_parallel_size != 0:
                raise ValueError(
                    f"Cannot evenly shard {global_num_experts} experts across "
                    f"{expert_parallel_size} expert-parallel ranks."
                )
            module.num_experts = global_num_experts // expert_parallel_size
            # The experts forward masks sentinel rows only when its experts are actually split.
            module._is_expert_parallel = True
        module._parameters[param] = torch.nn.Parameter(
            distribute_tensor(meta, mesh, [self.placement], src_data_rank=None),
            requires_grad=meta.requires_grad,
        )


class EPImplementation:
    """How the experts of an ``ep_dispatch_experts`` module get their tokens."""

    # Set by implementations that only run when every rank of the EP group holds the same batch, e.g. `AllReduceEP`.
    needs_shared_batch = False

    def __init__(self, experts, ep_mesh, tp_mesh):
        self.experts_forward = experts.forward  # the experts' own forward, on local expert ids
        self.num_local_experts = experts.num_experts
        self.ep_mesh = ep_mesh
        self.tp_mesh = tp_mesh
        # Every rank of the EP group holds the same batch when the EP group is the TP group.
        tp_ranks, ep_ranks = (get_process_group_ranks(mesh.get_group()) for mesh in (tp_mesh, ep_mesh))
        self.shares_batch = tp_ranks == ep_ranks
        if self.needs_shared_batch and not self.shares_batch:
            raise ValueError(
                f"{type(self).__name__} needs every rank of the expert group to hold the same batch (`ep_size == tp_size`)."
            )

    def __call__(self, hidden_states, top_k_index, top_k_weights):
        raise NotImplementedError


class _AllToAllState(NamedTuple):
    top_k_weights: torch.Tensor
    order: torch.Tensor
    send_sizes: list[int]
    recv_sizes: list[int]
    num_tokens: int


class AllToAllEP(EPImplementation):
    """Dispatch tokens to the expert-owning ranks with all-to-all and combine the outputs back."""

    def __call__(self, hidden_states, top_k_index, top_k_weights):
        tokens, expert_ids, weights, state = self._dispatch_tokens(hidden_states, top_k_index, top_k_weights)
        if tokens.shape[0] == 0:
            # Keep the empty rows connected to backward, so the reverse exchange and FSDP's reduction still run.
            expert_output = self.experts_forward(
                tokens.sum(dim=0, keepdim=True), expert_ids.new_zeros((1, 1)), weights.new_ones((1, 1))
            )[:0]
        else:
            expert_output = self.experts_forward(tokens, expert_ids, weights)
        return self._combine_tokens(expert_output, state)

    def _dispatch_tokens(self, hidden_states, top_k_index, top_k_weights):
        """Each (token, expert) pair to the expert's rank: rows this rank's experts run on, local ids, weights, and
        what ``_combine_tokens`` needs to bring the results back."""
        num_tokens = hidden_states.size(0)
        if self.tp_mesh.size() > 1:
            # Replicate -> Shard(0) is a local chunk (no communication); its backward all-gathers the row gradients.
            hidden_states, top_k_index, top_k_weights = (
                DTensor.from_local(t, self.tp_mesh, [Replicate()], run_check=False)
                .redistribute(self.tp_mesh, [Shard(0)])
                .to_local()
                for t in (hidden_states, top_k_index, top_k_weights)
            )
        ep_group, ep_size = self.ep_mesh.get_group(), self.ep_mesh.size()
        num_top_k = top_k_index.size(-1)

        # Sorting the selected pairs by expert groups them by owner rank, since each rank owns a contiguous range of
        # experts, and the per-expert counts tell every receiver which expert each token it gets is for. The split
        # sizes are the one host sync of the layer.
        expert_ids = top_k_index.reshape(-1)
        order = torch.argsort(expert_ids)
        send_tokens = hidden_states[order // num_top_k]
        send_counts = torch.zeros(self.num_local_experts * ep_size, dtype=torch.long, device=hidden_states.device)
        send_counts = send_counts.scatter_add_(0, expert_ids, torch.ones_like(expert_ids))
        send_counts = send_counts.view(ep_size, self.num_local_experts)
        recv_counts = torch.empty_like(send_counts)
        all_to_all_single(recv_counts, send_counts, group=ep_group)
        send_sizes, recv_sizes = torch.stack([send_counts.sum(dim=1), recv_counts.sum(dim=1)]).tolist()
        recv_tokens = all_to_all_single_autograd(send_tokens, recv_sizes, send_sizes, ep_group)
        # hand the experts the received rows, not the all-to-all's pending result (whose pointer is null until
        # waited on): https://github.com/huggingface/transformers/pull/49421
        recv_tokens = _WaitTensor.apply(recv_tokens)
        recv_expert_ids = torch.arange(self.num_local_experts, device=hidden_states.device).repeat(ep_size)
        recv_expert_ids = recv_expert_ids.repeat_interleave(recv_counts.reshape(-1), output_size=sum(recv_sizes))
        recv_expert_ids = recv_expert_ids.unsqueeze(-1)
        # Experts run top-1 with unit weights; the routing weights are applied in `_combine_tokens`, on the sender.
        recv_weights = torch.ones_like(recv_expert_ids, dtype=recv_tokens.dtype)
        state = _AllToAllState(top_k_weights, order, send_sizes, recv_sizes, num_tokens)
        return recv_tokens, recv_expert_ids, recv_weights, state

    def _combine_tokens(self, expert_output, state):
        """The expert outputs back to the ranks that sent the tokens, weighted and summed per token."""
        hidden_dim = expert_output.size(-1)
        recv_out = all_to_all_single_autograd(
            expert_output, state.send_sizes, state.recv_sizes, self.ep_mesh.get_group()
        )
        # Restore the original (token, top-k slot) order, then apply routing weights.
        token_outputs = torch.empty_like(recv_out)
        token_outputs[state.order] = recv_out
        token_outputs = token_outputs.view(*state.top_k_weights.shape, hidden_dim)
        # Keep FP32 routing through the reduction and restore the expert dtype before gathering.
        output = (token_outputs * state.top_k_weights.unsqueeze(-1)).sum(dim=1).to(expert_output.dtype)
        if self.tp_mesh.size() == 1:
            return output
        # Shard(0) -> Replicate is one all-gather of the row slices, uneven or empty ones too.
        output = DTensor.from_local(
            output.contiguous(),
            self.tp_mesh,
            [Shard(0)],
            shape=(state.num_tokens, hidden_dim),
            stride=(hidden_dim, 1),
        )
        return output.full_tensor()


class AllReduceEP(EPImplementation):
    """EP implementation for a shared batch: each rank masks off-rank routes and all-reduces the output."""

    needs_shared_batch = True

    def __call__(self, hidden_states, top_k_index, top_k_weights):
        ep_group = self.ep_mesh.get_group()
        # Each rank backpropagates through its own experts only, so the gradients of the shared inputs it computes are
        # partial: sum them over the group (the forward all-reduce has an identity backward).
        hidden_states = _AllReduceBackward.apply(hidden_states, ep_group)
        top_k_weights = _AllReduceBackward.apply(top_k_weights, ep_group)
        off_rank = (top_k_index // self.num_local_experts) != self.ep_mesh.get_local_rank()
        local_index = torch.where(off_rank, self.num_local_experts, top_k_index % self.num_local_experts)
        expert_output = self.experts_forward(hidden_states, local_index, top_k_weights.masked_fill(off_rank, 0.0))
        return _AllReduceForward.apply(expert_output, ep_group)


def _uses_megamoe(experts) -> bool:
    """Mega MoE experts exchange the tokens inside their kernel, so only ``MegaMoeEP`` can run them."""
    return getattr(getattr(experts, "config", None), "resolved_experts", None) == "deepgemm_megamoe"


class AutoEP(EPImplementation):
    """Default EP dispatch: MegaMoeEP, AllReduceEP at inference on a shared batch, else AllToAllEP."""

    def __init__(self, experts, ep_mesh, tp_mesh):
        super().__init__(experts, ep_mesh, tp_mesh)
        self.all_to_all = AllToAllEP(experts, ep_mesh, tp_mesh)
        self.all_reduce = AllReduceEP(experts, ep_mesh, tp_mesh) if self.shares_batch else None
        self.megamoe = MegaMoeEP(experts, ep_mesh, tp_mesh) if _uses_megamoe(experts) else None

    def __call__(self, hidden_states, top_k_index, top_k_weights):
        if self.megamoe is not None:
            return self.megamoe(hidden_states, top_k_index, top_k_weights)
        if self.all_reduce is not None and not (torch.is_grad_enabled() and hidden_states.requires_grad):
            return self.all_reduce(hidden_states, top_k_index, top_k_weights)
        return self.all_to_all(hidden_states, top_k_index, top_k_weights)


class MegaMoeEP(EPImplementation):
    """DeepGEMM Mega MoE inference path: each rank runs an equal slice of the shared batch."""

    needs_shared_batch = True

    def __call__(self, hidden_states, top_k_index, top_k_weights):
        ep_group, ep_size, ep_rank = self.ep_mesh.get_group(), self.ep_mesh.size(), self.ep_mesh.get_local_rank()
        num_tokens = hidden_states.size(0)
        # equal slices so the outputs gather evenly; a slice running past the batch is padded with skipped slots
        # (expert id -1, weight 0), only on the ranks it reaches
        rows_per_rank = max(1, -(-num_tokens // ep_size))
        rows = slice(ep_rank * rows_per_rank, (ep_rank + 1) * rows_per_rank)
        hidden_states, top_k_index, top_k_weights = hidden_states[rows], top_k_index[rows], top_k_weights[rows]
        padding = rows_per_rank - hidden_states.size(0)
        if padding:
            hidden_states = torch.nn.functional.pad(hidden_states, (0, 0, 0, padding))
            top_k_index = torch.nn.functional.pad(top_k_index, (0, 0, 0, padding), value=-1)
            top_k_weights = torch.nn.functional.pad(top_k_weights, (0, 0, 0, padding))

        local_output = self.experts_forward(hidden_states, top_k_index, top_k_weights, process_group=ep_group)
        output = local_output.new_empty(rows_per_rank * ep_size, local_output.size(-1))
        all_gather_into_tensor(output, local_output.contiguous(), group=ep_group)
        return output[:num_tokens].to(hidden_states.dtype)


class EPImplementationInterface(GeneralInterface):
    """Registry of the ``EPImplementation``s ``DistributedConfig.ep_implementation`` names."""

    _global_mapping = {
        "auto": AutoEP,
        "all_to_all": AllToAllEP,
        "all_reduce": AllReduceEP,
        "deepgemm_megamoe": MegaMoeEP,
    }


class EpDispatchExpertsParallel(ExpertParallelLayer):
    """Whole experts per rank (``Shard(0)`` on the EP mesh), dispatched via ``EPImplementationInterface``."""

    def should_use_local_tensors(self, module):
        return True

    def install_forward(self, module, ep_mesh, *, tp_mesh, ep_implementation="auto"):
        """``tp_mesh`` is the group of ranks holding the same batch (size 1 without TP)."""
        if _uses_megamoe(module) and ep_implementation not in ("auto", "deepgemm_megamoe"):
            raise ValueError(
                f'`experts_implementation="deepgemm_megamoe"` runs with `ep_implementation="auto"` or '
                f'`"deepgemm_megamoe"`, got `ep_implementation={ep_implementation!r}`.'
            )
        implementations = EPImplementationInterface()
        if ep_implementation not in implementations:
            raise ValueError(
                f"`ep_implementation={ep_implementation!r}` names no registered implementation: use one of "
                f"{', '.join(repr(name) for name in implementations)}, or register an `EPImplementation` "
                "with `EPImplementationInterface.register`."
            )
        implementation = implementations[ep_implementation](module, ep_mesh, tp_mesh)

        def ep_forward(hidden_states, top_k_index, top_k_weights):
            if isinstance(hidden_states, DTensor):
                hidden_states = hidden_states.to_local()
            if isinstance(top_k_weights, DTensor):
                top_k_weights = top_k_weights.to_local()
            with self.context_around_forward(module, ep_mesh):
                output = implementation(hidden_states, top_k_index, top_k_weights)
            return output.to(hidden_states.dtype)

        module.forward = ep_forward
        return module


if is_torch_distributed_available():
    ALL_PARALLEL_STYLES.register("grouped_gemm", MoEParamShard(Shard(0), shards_expert_dim=True))
    ALL_PARALLEL_STYLES.register("ep_dispatch_experts", EpDispatchExpertsParallel())


def apply_expert_parallelism(
    model,
    ep_mesh,
    tp_mesh,
    plan: dict[str, str],
    ep_implementation: str = "auto",
):
    """Shard experts on EP; ``ep_dispatch_experts`` modules reach them through the selected implementation."""
    modules = dict(model.named_modules())
    parameters = dict(model.named_parameters())

    for name, style_name in plan.items():
        style = ALL_PARALLEL_STYLES[style_name]
        if name in parameters:
            module_name, _, param_name = name.rpartition(".")
            module = modules[module_name]
            style.validate_param(module, param_name, ep_mesh, parameter_name=name)
            style.shard_param(module, param_name, ep_mesh)
        else:
            module = modules[name]
            # Dispatch hooks need both meshes to redistribute tokens between TP and EP ranks.
            if style_name == "ep_dispatch_experts":
                style.install_forward(module, ep_mesh=ep_mesh, tp_mesh=tp_mesh, ep_implementation=ep_implementation)
            else:
                style.install_forward(module, ep_mesh)
        module._is_hooked = True

    return model


__all__ = [
    "ALL_PARALLEL_STYLES",
    "EPImplementation",
    "EPImplementationInterface",
    "EpDispatchExpertsParallel",
    "ExpertParallelLayer",
    "ParallelInterface",
    "TensorParallelLayer",
    "apply_expert_parallelism",
    "apply_tensor_parallelism",
    "gather_state_dict_for_save",
    "get_kv_heads_per_rank",
    "replace_layer_number_by_wildcard",
    "verify_tp_plan",
]
