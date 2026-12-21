import os
import types


os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
# The allocator default belongs to ``gptqmodel/_alloc_conf.py``, which is
# backend-aware and defers to the caller; pinning it here forced
# ``expandable_segments`` on ROCm and overrode the caller (#4821).

import time

import pytest
import torch
from parameterized import parameterized
from pytest import MonkeyPatch
from torch import nn

from gptqmodel.looper.awq_processor import (
    AWQProcessor,
    _awq_symmetric_scale_limit,
    _AWQLayerState,
    _AWQScaleGroupError,
)
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.models.base import generate_node_for_awq_scaling
from gptqmodel.models.definitions.minimax_m2 import MiniMaxM2GPTQ
from gptqmodel.models.definitions.mixtral import MixtralQModel
from gptqmodel.models.definitions.qwen3 import Qwen3QModel
from gptqmodel.models.definitions.qwen3_moe import Qwen3MoeQModel
from gptqmodel.models.definitions.qwen3_next import Qwen3NextGPTQ
from gptqmodel.quantization.awq.search import weight_mean
from gptqmodel.quantization.config import FORMAT, METHOD, AWQConfig, CalibrationConfig, QuantizeConfig


QWEN3_HIDDEN_SIZE = 3584

pytestmark = [pytest.mark.cpu, pytest.mark.gpu]


def _compute_legacy_w_mean(layers, group_size):
    weights = [layer.weight.detach().to(torch.float32).cpu() for layer in layers]
    weight = torch.cat(weights, dim=0)
    org_shape = weight.shape
    weight = weight.view(-1, group_size)
    w_scale = weight.abs() / (weight.abs().amax(dim=1, keepdim=True) + 1e-6)
    w_scale = w_scale.view(org_shape)
    return w_scale.mean(0)

def _compute_fast_w_mean(layers, group_size):
    return weight_mean([layer.weight for layer in layers], group_size)


def _compute_fast_w_mean_multi(layer_groups, group_size):
    return weight_mean(
        [layer.weight for layers in layer_groups for layer in layers],
        group_size,
    ).cpu()


class _DummyQwen3SelfAttention(nn.Module):
    def __init__(self, hidden_size: int, device: str, dtype: torch.dtype) -> None:
        super().__init__()
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False, device=device, dtype=dtype)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False, device=device, dtype=dtype)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False, device=device, dtype=dtype)

    def forward(self, x):
        return self.q_proj(x) + self.k_proj(x) + self.v_proj(x)


class _DummyQwen3MoeExpert(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(4, 2, bias=False)
        self.up_proj = nn.Linear(4, 2, bias=False)
        self.down_proj = nn.Linear(2, 4, bias=False)


class _DummyQwen3MoeLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.input_layernorm = nn.LayerNorm(4)
        self.self_attn = nn.Module()
        self.self_attn.q_norm = nn.LayerNorm(4)
        self.self_attn.k_norm = nn.LayerNorm(4)
        self.self_attn.q_proj = nn.Linear(4, 4, bias=False)
        self.self_attn.k_proj = nn.Linear(4, 4, bias=False)
        self.self_attn.v_proj = nn.Linear(4, 4, bias=False)
        self.self_attn.o_proj = nn.Linear(4, 4, bias=False)
        self.post_attention_layernorm = nn.LayerNorm(4)
        self.mlp = nn.Module()
        self.mlp.gate = nn.Linear(4, 2, bias=False)
        self.mlp.experts = nn.ModuleList([_DummyQwen3MoeExpert(), _DummyQwen3MoeExpert()])


class _ZeroLinear(nn.Linear):
    def forward(self, x, *args, **kwargs):
        return torch.zeros(
            x.shape[:-1] + (self.out_features,),
            device=x.device,
            dtype=x.dtype,
        )


class _NaNLinear(nn.Linear):
    def forward(self, x, *args, **kwargs):
        return torch.full(
            x.shape[:-1] + (self.out_features,),
            float("nan"),
            device=x.device,
            dtype=x.dtype,
        )


class _ParallelLinears(nn.Module):
    def __init__(self, in_features, out_features, *, count, device, dtype):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                nn.Linear(
                    in_features,
                    out_features,
                    bias=False,
                    device=device,
                    dtype=dtype,
                )
                for _ in range(count)
            ]
        )

    def forward(self, x):
        output = self.layers[0](x)
        for layer in self.layers[1:]:
            output = output + layer(x)
        return output


class _TestAWQProcessor(AWQProcessor):
    def __init__(self, qcfg: QuantizeConfig):
        super().__init__(
            tokenizer=None,
            qcfg=qcfg,
            calibration=CalibrationConfig(),
            gptq_model=types.SimpleNamespace(
                rotary_embedding=None,
            ),
            model=None,
            calculate_w_wq_diff=False,
        )

    def _module_forward(self, x: torch.Tensor, module: torch.nn.Module, module_kwargs):
        return module(x)


def _oracle_round_quotient(
    numerator: torch.Tensor,
    divisor: torch.Tensor,
) -> torch.Tensor:
    """Round a quotient without an FP32 division creating a false half-step."""

    dtype = torch.promote_types(
        torch.promote_types(numerator.dtype, divisor.dtype), torch.float32
    )
    if numerator.dtype == torch.float32 or divisor.dtype == torch.float32:
        quotient = numerator.to(torch.float64) / divisor.to(torch.float64)
    else:
        quotient = numerator.to(dtype) / divisor.to(dtype)
    return quotient.round().to(dtype)


def _oracle_pseudo_quantize_tensor_(
    weight: torch.Tensor,
    *,
    bits: int,
    group_size: int,
    sym: bool,
) -> None:
    """Independent Torch implementation of the AWQ pseudo-quantizer.

    Mirrors the checkpoint grid contract: zero-inclusive asymmetric bounds,
    wide endpoint arithmetic, the FP16 storage floor for GEMM scales, and
    quotient rounding before any narrowing.
    """

    org_shape = weight.shape
    if group_size > 0:
        view = weight.view(-1, group_size)
    else:
        view = weight.reshape(org_shape[0], -1)

    scale_floor = (
        torch.finfo(torch.float16).smallest_normal * torch.finfo(torch.float16).eps
    )
    if sym:
        max_val = view.abs().amax(dim=1, keepdim=True)
        max_int = 2 ** (bits - 1) - 1
        scales = (max_val / max_int).clamp(min=scale_floor)
        view.copy_(_oracle_round_quotient(view, scales) * scales)
    else:
        zero = torch.zeros_like(view[:, :1])
        maximum = torch.maximum(view.amax(dim=1, keepdim=True), zero)
        minimum = torch.minimum(view.amin(dim=1, keepdim=True), zero)
        max_int = 2**bits - 1
        min_int = 0
        wide = torch.float64 if view.dtype == torch.float32 else torch.float32
        span = maximum.to(wide) - minimum.to(wide)
        scales = (span / max_int).clamp(min=scale_floor).to(view.dtype)
        zeros = (-_oracle_round_quotient(minimum, scales)).clamp(min_int, max_int)
        codes = (_oracle_round_quotient(view, scales) + zeros).clamp(min_int, max_int)
        view.copy_((codes - zeros) * scales)


def _host_awq_best_scale(
    processor: AWQProcessor,
    x: torch.Tensor,
    w_mean: torch.Tensor,
    x_mean: torch.Tensor,
    module2inspect: torch.nn.Module,
    linears2scale: list[nn.Linear],
    fp16_output: torch.Tensor,
    *,
    chunked: bool,
    replay_batch_size: int,
) -> tuple[int, torch.Tensor, float, list[torch.Tensor]]:
    """Independent host-loop selection over FP64 replay losses."""

    device = next(module2inspect.parameters()).device
    x_mean = x_mean.view(-1).to(device)
    w_mean = w_mean.view(-1).to(device)
    prev_scale = getattr(processor._scale_context, "prev_scale", None)
    if prev_scale is not None:
        w_mean = w_mean * float(prev_scale)

    masters = {
        linear: linear.weight.detach().clone()
        for linear in linears2scale
    }
    best_ratio = -1
    best_scales = None
    best_error = float("inf")
    candidates = []

    try:
        for ratio_index in range(20):
            ratio = ratio_index / 20
            wide_x = x_mean.to(torch.float64)
            if processor.duo_scaling:
                dtype = torch.result_type(x_mean, w_mean)
                scales = (
                    wide_x.pow(ratio) / (w_mean.to(torch.float64).pow(1 - ratio) + 1e-4)
                ).clamp(min=1e-4)
            else:
                dtype = x_mean.dtype
                scales = wide_x.pow(ratio).clamp(min=1e-4).view(-1)
            scales = scales / (scales.max() * scales.min()).sqrt()
            scales = scales.to(dtype)
            scales = torch.where(
                torch.isfinite(scales) & (scales > 0),
                scales,
                torch.ones_like(scales),
            )
            scales_view = scales.view(1, -1).to(device)
            candidates.append(scales.clone())

            for linear in linears2scale:
                torch.mul(masters[linear], scales_view, out=linear.weight)
                _oracle_pseudo_quantize_tensor_(
                    linear.weight,
                    bits=processor.qcfg.bits,
                    group_size=processor.qcfg.group_size,
                    sym=processor.qcfg.sym,
                )
                linear.weight.div_(scales_view)

            if chunked:
                total = None
                total_elements = 0
                for reference_chunk, int_w_output in zip(
                    processor._iter_reference_output_chunks(x, fp16_output),
                    processor._iter_prepared_forward_outputs(
                        x,
                        module2inspect,
                        {},
                        batch_size=replay_batch_size,
                    ),
                ):
                    int_w_output = int_w_output.clip(
                        torch.finfo(int_w_output.dtype).min,
                        torch.finfo(int_w_output.dtype).max,
                    )
                    reference_chunk = reference_chunk.to(
                        device=int_w_output.device,
                        dtype=int_w_output.dtype,
                    )
                    diff = reference_chunk.double() - int_w_output.double()
                    chunk_sq = diff.square().sum()
                    total = chunk_sq if total is None else total + chunk_sq
                    total_elements += diff.numel()
                loss = (0.0 if total is None else total.item()) / max(total_elements, 1)
            else:
                int_w_output = processor._module_forward(
                    x,
                    module2inspect,
                    {},
                )
                int_w_output = int_w_output.clip(
                    torch.finfo(int_w_output.dtype).min,
                    torch.finfo(int_w_output.dtype).max,
                )
                fp16_flat = fp16_output.view(-1)
                int_w_flat = int_w_output.view(-1)
                num_elements = fp16_flat.size(0)
                chunk_size = processor.max_chunk_memory // (
                    fp16_output.element_size() * 2
                )
                chunk_size = min(chunk_size, num_elements)
                loss = 0.0
                for fp16_chunk, int_w_chunk in zip(
                    torch.split(fp16_flat, chunk_size),
                    torch.split(int_w_flat, chunk_size),
                ):
                    loss += (
                        (fp16_chunk.to(device).double() - int_w_chunk.to(device).double())
                        .square()
                        .sum()
                        .item()
                    )
                loss /= num_elements

            if loss < best_error:
                best_error = loss
                best_ratio = ratio_index
                best_scales = scales.clone()
    finally:
        for linear in linears2scale:
            linear.weight.copy_(masters[linear])

    return (
        best_ratio,
        best_scales.detach().cpu(),
        best_error,
        [candidate.detach().cpu() for candidate in candidates],
    )


class _ScalarReadRecorder(torch.utils._python_dispatch.TorchDispatchMode):
    def __init__(self) -> None:
        self.scalar_reads = 0
        self.scalar_read_devices: list[torch.device] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if str(func).startswith("aten._local_scalar_dense"):
            self.scalar_reads += 1
            self.scalar_read_devices.append(args[0].device)
        return func(*args, **(kwargs or {}))


def _make_scale_search_processor(*, sym: bool, chunked: bool) -> _TestAWQProcessor:
    processor = _TestAWQProcessor(
        AWQConfig(
            format=FORMAT.GEMM,
            group_size=4,
            bits=4,
            sym=sym,
            scale_search_chunked_activations=chunked,
        )
    )
    processor._quant_batch_size = 2
    # Keep the master weights on the module device while forcing the eager scorer
    # to split the twenty-element output into multiple chunks.
    processor.max_chunk_memory = 128
    return processor


def test_awq_record_input_feature_preserves_sample_axis_for_2d_inputs():
    processor = _TestAWQProcessor(QuantizeConfig(quant_method=METHOD.AWQ, format=FORMAT.GEMM, group_size=128))
    state = _AWQLayerState(modules={"self_attn.q_proj": object()})

    processor.tasks["self_attn.q_proj"] = {"inputs": []}
    processor._record_input_feature("self_attn.q_proj", torch.randn(16, QWEN3_HIDDEN_SIZE))
    processor._record_input_feature("self_attn.q_proj", torch.randn(16, QWEN3_HIDDEN_SIZE))

    features = processor._layer_input_features(state)

    assert features["self_attn.q_proj"].shape == (2, 16, QWEN3_HIDDEN_SIZE)


def test_public_moe_model_policies_enable_pointwise_roots_and_children():
    cases = [
        (MixtralQModel, "mlp", "mlp.experts.0.gate_proj"),
        (Qwen3MoeQModel, "mlp", "mlp.experts.0.gate_proj"),
        (Qwen3NextGPTQ, "mlp", "mlp.shared_expert.down_proj"),
        (MiniMaxM2GPTQ, "mlp", "mlp.experts.0.gate_proj"),
    ]

    for model_cls, root_name, child_name in cases:
        root_policy = model_cls.awq_input_feature_aggregation(root_name)
        child_policy = model_cls.awq_input_feature_aggregation(child_name)

        assert root_policy == {
            "mode": "token_rows",
            "capture_root": True,
        }
        assert child_policy == {
            "mode": "token_rows",
        }
        # Dense modules also default to token rows: variable-length calibration
        # used to collapse them to the latest (shortest) sample (#4063).
        assert model_cls.awq_input_feature_aggregation("self_attn.q_proj") == {
            "mode": "token_rows",
        }

    assert Qwen3QModel.awq_input_feature_aggregation("mlp.gate_proj") == {
        "mode": "token_rows",
    }


def test_qwen3_moe_awq_scaling_node_preserves_root_feature_name():
    qmodel = Qwen3MoeQModel.__new__(Qwen3MoeQModel)
    nn.Module.__init__(qmodel)
    qmodel.__dict__["model"] = types.SimpleNamespace(
        config=types.SimpleNamespace(num_experts=2),
    )
    layer = _DummyQwen3MoeLayer()
    root_feature = torch.full((1, 3, 4), -999.0)
    features = {
        "self_attn.q_proj": torch.randn(1, 3, 4),
        "self_attn.k_proj": torch.randn(1, 3, 4),
        "self_attn.v_proj": torch.randn(1, 3, 4),
        "self_attn.o_proj": torch.randn(1, 3, 4),
        "mlp": root_feature,
    }
    for expert_index in range(2):
        prefix = f"mlp.experts.{expert_index}"
        features[f"{prefix}.gate_proj"] = torch.randn(1, 3, 4)
        features[f"{prefix}.up_proj"] = torch.randn(1, 3, 4)
        features[f"{prefix}.down_proj"] = torch.randn(1, 3, 2)

    nodes = qmodel.awq_get_modules_for_scaling(layer, features, {})
    gate_up_node = next(node for node in nodes if len(node["layers"]) == 4)

    assert gate_up_node["inp"] is root_feature
    assert gate_up_node["_input_feature_name"] == "mlp"


def test_awq_capture_applies_padding_mask_to_root_and_flattened_expert_inputs():
    processor = _TestAWQProcessor(QuantizeConfig(quant_method=METHOD.AWQ, format=FORMAT.GEMM, group_size=128))
    processor.gptq_model.awq_input_feature_aggregation = lambda name: (
        {"mode": "token_rows", "max_tokens": 16, "capture_root": True}
        if name == "mlp"
        else None
    )
    expert_name = "mlp.experts.0.gate_proj"
    processor.tasks[expert_name] = {"inputs": [], "batch_indices": []}
    processor._mask_tls = types.SimpleNamespace(
        value=torch.tensor(
            [
                [True, True, False],
                [True, False, False],
            ]
        )
    )
    processor._set_current_batch_index(0)

    feature = torch.arange(12, dtype=torch.float32).reshape(2, 3, 2)
    expected = feature.reshape(-1, 2)[processor._mask_tls.value.reshape(-1)].unsqueeze(0)

    processor.record_moe_root_input_feature("mlp", feature)
    processor.pre_process_fwd_hook(expert_name)(
        nn.Identity(),
        (feature.reshape(-1, 2),),
        None,
    )
    processor._set_current_batch_index(None)

    assert torch.equal(processor.tasks["mlp"]["inputs"][0], expected)
    assert torch.equal(processor.tasks[expert_name]["inputs"][0], expected)


def test_awq_layer_input_features_aligns_variable_length_fallback_with_cached_kwargs():
    processor = _TestAWQProcessor(QuantizeConfig(quant_method=METHOD.AWQ, format=FORMAT.GEMM, group_size=128))
    state = _AWQLayerState(modules={"self_attn.q_proj": object()})

    processor.inputs_cache = types.SimpleNamespace(
        attention_masks=[
            torch.ones(1, 1, 423, 423),
            torch.ones(1, 1, 36, 36),
        ],
        position_ids=[
            torch.arange(423).unsqueeze(0),
            torch.arange(36).unsqueeze(0),
        ],
        layer_input_kwargs=[{}, {}],
    )
    processor._module_forward_kwargs = {"attention_mask": processor.inputs_cache.attention_masks[-1]}
    processor.tasks["self_attn.q_proj"] = {
        "inputs": [
            torch.randn(1, 423, QWEN3_HIDDEN_SIZE),
            torch.randn(1, 36, QWEN3_HIDDEN_SIZE),
        ],
        "batch_indices": [0, 1],
    }

    features = processor._layer_input_features(state)

    assert features["self_attn.q_proj"].shape == (1, 36, QWEN3_HIDDEN_SIZE)
    assert processor._awq_feature_kwargs["self_attn.q_proj"]["attention_mask"].shape == (1, 1, 36, 36)
    assert processor._awq_feature_kwargs["self_attn.q_proj"]["position_ids"].shape == (1, 36)
    assert processor._feature_stats["self_attn.q_proj"]["mode"] == "latest_batch"
    assert processor._feature_stats["self_attn.q_proj"]["raw_tokens"] == 459
    assert processor._feature_stats["self_attn.q_proj"]["retained_tokens"] == 36


def test_awq_layer_input_features_packs_variable_pointwise_token_rows():
    processor = _TestAWQProcessor(QuantizeConfig(quant_method=METHOD.AWQ, format=FORMAT.GEMM, group_size=128))
    state = _AWQLayerState(modules={"mlp.experts.0.gate_proj": object()})
    processor.gptq_model.awq_input_feature_aggregation = lambda name: (
        {"mode": "token_rows", "max_tokens": 8}
        if name == "mlp.experts.0.gate_proj"
        else None
    )
    processor.tasks["mlp.experts.0.gate_proj"] = {
        "inputs": [
            torch.full((1, 4, 4), 30.0),
            torch.full((1, 2, 4), 10.0),
            torch.full((1, 3, 4), 20.0),
        ],
        "batch_indices": [2, 0, 1],
    }

    features = processor._layer_input_features(state)
    packed = features["mlp.experts.0.gate_proj"]

    assert packed.shape == (1, 8, 4)
    assert torch.equal(
        torch.unique(packed[0, :, 0]),
        torch.tensor([10.0, 20.0, 30.0]),
    )
    assert processor._awq_feature_kwargs["mlp.experts.0.gate_proj"] == {}
    assert processor._feature_stats["mlp.experts.0.gate_proj"] == {
        "mode": "token_rows",
        "raw_tokens": 9,
        "retained_tokens": 8,
        "batches": 3,
        "max_tokens": 8,
    }


def test_awq_layer_input_features_derives_token_budget_from_observed_batches():
    processor = _TestAWQProcessor(QuantizeConfig(quant_method=METHOD.AWQ, format=FORMAT.GEMM, group_size=128))
    module_name = "mlp.experts.0.gate_proj"
    state = _AWQLayerState(modules={module_name: object()})
    processor.gptq_model.awq_input_feature_aggregation = lambda name: (
        {"mode": "token_rows"} if name == module_name else None
    )
    processor.tasks[module_name] = {
        "inputs": [
            torch.full((1, 3, 4), 10.0),
            torch.full((1, 9, 4), 20.0),
            torch.full((1, 5, 4), 30.0),
        ],
        "batch_indices": [0, 1, 2],
    }

    features = processor._layer_input_features(state)

    assert features[module_name].shape == (1, 9, 4)
    assert torch.equal(
        torch.unique(features[module_name][0, :, 0]),
        torch.tensor([10.0, 20.0, 30.0]),
    )
    assert processor._feature_stats[module_name] == {
        "mode": "token_rows",
        "raw_tokens": 17,
        "retained_tokens": 9,
        "batches": 3,
        "max_tokens": 9,
    }


def test_awq_pack_token_rows_reserves_a_row_from_every_batch():
    tensors = [
        torch.full((1, 5, 4), 10.0),
        torch.full((1, 1, 4), 20.0),
        torch.full((1, 5, 4), 30.0),
    ]

    packed, raw_tokens = AWQProcessor._pack_token_rows(tensors, max_tokens=4)

    assert raw_tokens == 11
    assert packed.shape == (1, 4, 4)
    # The single-row middle batch must not be skipped by uniform sampling.
    assert torch.equal(
        torch.unique(packed[0, :, 0]),
        torch.tensor([10.0, 20.0, 30.0]),
    )

    repacked, _ = AWQProcessor._pack_token_rows(tensors, max_tokens=4)
    assert torch.equal(packed, repacked)

    # Budget smaller than the batch count: one leading row from evenly
    # spaced batches, deterministically.
    tiny, tiny_raw = AWQProcessor._pack_token_rows(tensors, max_tokens=2)
    assert tiny_raw == 11
    assert tiny.shape == (1, 2, 4)
    assert torch.equal(tiny[0, :, 0], torch.tensor([10.0, 30.0]))


def test_awq_pack_token_rows_never_underfills_budget():
    """Exhaustive small-scale grid: retained rows must equal min(total, budget).

    Guards the single-pass distribution flaw where saturated short batches
    stranded leftover budget (e.g. lengths [1, 1, 1, 5] with max_tokens=7
    previously returned 6 rows).
    """

    import itertools

    hidden = 2
    for batch_count in range(1, 5):
        for lengths in itertools.product(range(1, 5), repeat=batch_count):
            tensors = [
                torch.full((1, length, hidden), float(i + 1))
                for i, length in enumerate(lengths)
            ]
            total = sum(lengths)
            for max_tokens in range(1, total + 2):
                packed, raw = AWQProcessor._pack_token_rows(
                    tensors, max_tokens=max_tokens
                )
                assert raw == total
                expected = min(total, max_tokens)
                assert packed.shape == (1, expected, hidden), (
                    lengths,
                    max_tokens,
                    packed.shape,
                )
                if max_tokens >= batch_count:
                    values = set(packed[0, :, 0].tolist())
                    assert values == {float(i + 1) for i in range(batch_count)}, (
                        lengths,
                        max_tokens,
                    )


def test_awq_pack_token_rows_ignores_empty_captures_during_quota_allocation():
    empty = torch.empty(1, 0, 4)
    populated = torch.tensor(
        [[[10.0, 10.0, 10.0, 10.0], [20.0, 20.0, 20.0, 20.0]]]
    )

    packed, raw = AWQProcessor._pack_token_rows(
        [empty, populated, empty],
        max_tokens=1,
    )

    assert raw == 2
    assert packed.shape == (1, 1, 4)
    # A single-row quota keeps the batch's first row when it is the only one.
    assert torch.equal(packed[0, 0], populated[0, 0])

    all_empty, all_empty_raw = AWQProcessor._pack_token_rows(
        [empty, empty],
        max_tokens=4,
    )
    assert all_empty_raw == 0
    assert all_empty.shape == (1, 0, 4)


def test_awq_token_row_budget_tracks_largest_batch_and_preserves_batch_coverage():
    largest_batch_bound = [
        torch.zeros(1, 3, 4),
        torch.zeros(1, 9, 4),
        torch.zeros(1, 5, 4),
    ]
    batch_coverage_bound = [torch.zeros(1, 1, 4) for _ in range(6)]

    assert AWQProcessor._token_row_budget(largest_batch_bound) == 9
    assert AWQProcessor._token_row_budget(batch_coverage_bound) == 6
    assert AWQProcessor._token_row_budget([torch.zeros(1, 0, 4)]) == 0


def test_awq_token_rows_replay_mask_stays_inside_each_document():
    """Packed token rows must not attend across calibration documents (#4091/#4095).

    ``token_rows`` concatenates rows sampled from several documents into one
    ``[1, tokens, hidden]`` replay tensor. Replaying that with
    ``attention_mask=None`` let document A attend to document B and dropped the
    mask argument entirely for models that require it. The rebuilt mask must be
    block-diagonal per document, keep every row's original position, and match
    the model's own causal relation inside a document.
    """

    processor = _TestAWQProcessor(
        QuantizeConfig(quant_method=METHOD.AWQ, format=FORMAT.GEMM, group_size=128)
    )
    module_name = "self_attn.q_proj"
    state = _AWQLayerState(modules={module_name: object()})
    processor.gptq_model.awq_input_feature_aggregation = lambda name: (
        {"mode": "token_rows"} if name == module_name else None
    )

    seq_len = 4
    masked = torch.finfo(torch.float16).min
    # One calibration batch with two right-padded documents: 3 and 2 real tokens.
    batch_mask = torch.full((2, 1, seq_len, seq_len), masked, dtype=torch.float16)
    for row, length in enumerate((3, 2)):
        for position in range(length):
            batch_mask[row, 0, position, : position + 1] = 0.0
    position_ids = torch.arange(seq_len).unsqueeze(0).expand(2, -1)

    processor.inputs_cache = types.SimpleNamespace(
        attention_masks=[batch_mask],
        position_ids=[position_ids],
        layer_input_kwargs=[{}],
    )
    processor.tasks[module_name] = {
        "inputs": [torch.arange(5 * 4, dtype=torch.float32).reshape(1, 5, 4)],
        "batch_indices": [0],
    }

    features = processor._layer_input_features(state)
    assert features[module_name].shape == (1, 5, 4)

    replay = processor._awq_feature_kwargs[module_name]
    attention_mask = replay["attention_mask"]
    assert attention_mask.shape == (1, 1, 5, 5)
    assert torch.equal(replay["position_ids"], torch.tensor([[0, 1, 2, 0, 1]]))

    grid = ((0, 0), (0, 1), (0, 2), (1, 0), (1, 1))
    expected = torch.zeros(5, 5, dtype=torch.bool)
    for query, (document, position) in enumerate(grid):
        for key, (key_document, key_position) in enumerate(grid):
            expected[query, key] = document == key_document and key_position <= position
    allowed = attention_mask[0, 0] >= 0
    assert torch.equal(allowed, expected)
    # Document A may not read document B and vice versa.
    assert not allowed[:3, 3:].any()
    assert not allowed[3:, :3].any()
    # The captured mask was additive, so the replay stays additive (a float
    # grid in the activation dtype, not a bool keep mask).
    assert attention_mask.dtype.is_floating_point
    assert attention_mask.dtype == features[module_name].dtype


def test_awq_token_rows_replay_preserves_a_masked_fill_bool_mask():
    """A bool mask whose True marks *masked* keys must stay bool (#4121 item 1).

    TeleChat2's attention calls ``masked_fill(attn, attention_mask, min)`` with
    a ``torch.ones(S, S).triu(1)`` bool mask, and its AWQ hook only supplies
    that mask when ``attention_mask is None``. Turning the captured grid into an
    additive float mask therefore crashed with
    ``masked_fill_ only supports boolean masks``.
    """

    processor = _TestAWQProcessor(
        QuantizeConfig(quant_method=METHOD.AWQ, format=FORMAT.GEMM, group_size=128)
    )
    module_name = "self_attn.query"
    state = _AWQLayerState(modules={module_name: object()})
    processor.gptq_model.awq_input_feature_aggregation = lambda name: (
        {"mode": "token_rows", "max_tokens": 6} if name == module_name else None
    )
    seq_len = 6
    processor.inputs_cache = types.SimpleNamespace(
        attention_masks=[
            torch.ones(seq_len, seq_len, dtype=torch.bool).triu(1).reshape(1, 1, seq_len, seq_len)
        ],
        position_ids=[torch.arange(seq_len).unsqueeze(0)],
        layer_input_kwargs=[{}],
    )
    processor.tasks[module_name] = {
        "inputs": [torch.arange(seq_len * 4, dtype=torch.float32).reshape(1, seq_len, 4)],
        "batch_indices": [0],
    }

    processor._layer_input_features(state)

    replay = processor._awq_feature_kwargs[module_name]
    attention_mask = replay["attention_mask"]
    assert attention_mask.dtype == torch.bool
    assert attention_mask.shape == (1, 1, seq_len, seq_len)
    # Same polarity as the captured mask: True marks a masked key.
    assert torch.equal(
        attention_mask[0, 0],
        torch.ones(seq_len, seq_len, dtype=torch.bool).triu(1),
    )
    assert torch.equal(replay["position_ids"], torch.arange(seq_len).unsqueeze(0))


def test_awq_token_rows_replay_recovers_real_padded_hf_masks():
    """Real right-padded HF bool masks must still recover the document grid.

    Issue #4125 item 4: a real Hugging Face bool mask keeps padding *keys*
    masked, but a padding *query* row still sees the real keys. Deriving the
    keep mask with ``any(dim=-1)`` therefore counted every padding row as a
    real token, the ``!= row_count`` check failed, and the replay fell back to
    one causal sequence across the whole batch. The diagonal is the fix: a real
    token always attends to itself.
    """

    processor = _TestAWQProcessor(
        QuantizeConfig(quant_method=METHOD.AWQ, format=FORMAT.GEMM, group_size=128)
    )
    module_name = "self_attn.q_proj"
    state = _AWQLayerState(modules={module_name: object()})
    processor.gptq_model.awq_input_feature_aggregation = lambda name: (
        {"mode": "token_rows", "max_tokens": 8} if name == module_name else None
    )

    padded_len = 8
    real_lengths = (5, 3)

    # One calibration batch with two right-padded documents. Unlike the
    # hand-built mask above, a padding *query* row still sees the real keys,
    # which is what Hugging Face actually produces.
    mask = torch.zeros(2, padded_len, padded_len, dtype=torch.bool)
    for row, real_len in enumerate(real_lengths):
        for query in range(padded_len):
            for key in range(padded_len):
                mask[row, query, key] = key <= query and key < real_len

    processor.inputs_cache = types.SimpleNamespace(
        attention_masks=[mask.reshape(2, 1, padded_len, padded_len)],
        position_ids=[torch.arange(padded_len).unsqueeze(0).expand(2, -1)],
        layer_input_kwargs=[{}],
    )
    processor.tasks[module_name] = {
        "inputs": [torch.zeros(1, sum(real_lengths), 4)],
        "batch_indices": [0],
    }

    features = processor._layer_input_features(state)
    assert features[module_name].shape == (1, 8, 4)

    replay = processor._awq_feature_kwargs[module_name]
    attention_mask = replay["attention_mask"]
    # Original per-document offsets, not one synthetic range. This is the
    # structure the `any(dim=-1)` keep mask lost on a real padded batch.
    assert torch.equal(replay["position_ids"], torch.tensor([[0, 1, 2, 3, 4, 0, 1, 2]]))

    allowed = attention_mask[0, 0]
    if allowed.dtype != torch.bool:
        allowed = allowed >= 0
    expected = torch.zeros(8, 8, dtype=torch.bool)
    expected[:5, :5] = torch.tril(torch.ones(5, 5, dtype=torch.bool))
    expected[5:, 5:] = torch.tril(torch.ones(3, 3, dtype=torch.bool))
    assert torch.equal(allowed, expected)
    # The second document may not read the first; the old fallback did, and it
    # also reported synthetic positions 0..7 instead of the per-document ones.
    assert not allowed[5:, :5].any()
    assert not allowed[:5, 5:].any()
    # The captured mask was a bool keep grid, so the replay stays bool.
    assert attention_mask.dtype == torch.bool
    assert attention_mask.shape == (1, 1, 8, 8)


def test_awq_token_row_source_structure_recovers_an_all_zero_additive_mask():
    """An all-zero additive mask attends to every key, not none of them (#4187).

    Additive attention masks are summed into the logits: ``0`` is neutral and
    only a negative entry suppresses a key. An unpadded ``batch_size > 1``
    capture therefore stores an all-zero ``[B, 1, S, S]`` mask. The old
    ``(m > 0)`` branch read that as "everything masked", so the diagonal keep
    mask was all ``False``, the ``row_count`` check failed, and the replay
    silently fell back to one causal sequence across every packed document.
    """

    batch, seq_len = 2, 3
    mask = torch.zeros(batch, 1, seq_len, seq_len, dtype=torch.float16)

    structure = AWQProcessor._token_row_source_structure(mask, batch * seq_len)

    assert structure is not None
    documents, positions, allowed, form = structure
    assert form == AWQProcessor._MASK_FORM_ADDITIVE
    assert documents.tolist() == [0, 0, 0, 1, 1, 1]
    assert positions.tolist() == [0, 1, 2, 0, 1, 2]
    # Every real token attended to itself, so every row is retained and the
    # captured all-attended relation survives normalization.
    assert allowed.shape == (batch * seq_len, batch * seq_len)
    assert allowed.all()


def test_awq_token_rows_replay_unpadded_additive_mask_is_block_diagonal():
    """An unpadded ``bs > 1`` additive capture must replay per document (#4187).

    With no padding the captured ``[B, 1, S, S]`` additive mask is all zeros.
    Reading it as fully masked returned ``None`` from
    ``_token_row_source_structure`` and the replay fell back to one causal
    sequence over all ``B*S`` rows, letting document 1 attend to document 0.
    """

    processor = _TestAWQProcessor(
        QuantizeConfig(quant_method=METHOD.AWQ, format=FORMAT.GEMM, group_size=128)
    )
    module_name = "self_attn.q_proj"
    state = _AWQLayerState(modules={module_name: object()})
    processor.gptq_model.awq_input_feature_aggregation = lambda name: (
        {"mode": "token_rows", "max_tokens": 6} if name == module_name else None
    )

    batch, seq_len = 2, 3
    # Unpadded calibration batch: every document has seq_len real tokens, so
    # the additive mask has no negative entries at all.
    batch_mask = torch.zeros(batch, 1, seq_len, seq_len, dtype=torch.float16)
    processor.inputs_cache = types.SimpleNamespace(
        attention_masks=[batch_mask],
        position_ids=[torch.arange(seq_len).unsqueeze(0).expand(batch, -1)],
        layer_input_kwargs=[{}],
    )
    processor.tasks[module_name] = {
        "inputs": [
            torch.arange(batch * seq_len * 4, dtype=torch.float32).reshape(
                1, batch * seq_len, 4
            )
        ],
        "batch_indices": [0],
    }

    features = processor._layer_input_features(state)
    assert features[module_name].shape == (1, batch * seq_len, 4)

    replay = processor._awq_feature_kwargs[module_name]
    attention_mask = replay["attention_mask"]
    assert attention_mask.shape == (1, 1, batch * seq_len, batch * seq_len)
    assert attention_mask.dtype.is_floating_point

    allowed = attention_mask[0, 0] >= 0
    # The captured grid has no suppression at all, so every retained row keeps
    # its own document's full relation; causality stays inside the attention
    # implementation for this captured form. Cross-document cells must be the
    # only thing the replay adds.
    expected = torch.zeros(batch * seq_len, batch * seq_len, dtype=torch.bool)
    expected[:seq_len, :seq_len] = True
    expected[seq_len:, seq_len:] = True
    assert torch.equal(allowed, expected)
    # Document 1 may not read document 0, and vice versa. The broken fallback
    # produced exactly one causal block spanning the whole packed batch.
    assert not allowed[:seq_len, seq_len:].any()
    assert not allowed[seq_len:, :seq_len].any()
    assert not torch.equal(
        allowed,
        torch.tril(torch.ones(batch * seq_len, batch * seq_len, dtype=torch.bool)),
    )
    assert torch.equal(
        replay["position_ids"],
        torch.tensor([[0, 1, 2, 0, 1, 2]]),
    )


def test_awq_token_row_source_structure_keeps_padded_additive_and_bool_forms():
    """The working mask forms must keep recovering the document grid (#4187).

    Guards the two conventions this fix must not trade away: an additive mask
    that suppresses padding keys with ``finfo.min``, and bool grids in both
    polarities (``True`` = attended for SDPA, ``True`` = masked for
    ``masked_fill``).
    """

    def block_causal(kept_documents, kept_positions):
        same_document = kept_documents.unsqueeze(1) == kept_documents.unsqueeze(0)
        causal = kept_positions.unsqueeze(1) >= kept_positions.unsqueeze(0)
        return same_document & causal

    padded_len = 4
    padded_additive = torch.full(
        (2, 1, padded_len, padded_len),
        torch.finfo(torch.float16).min,
        dtype=torch.float16,
    )
    for row, length in enumerate((3, 2)):
        for query in range(length):
            padded_additive[row, 0, query, : query + 1] = 0.0

    structure = AWQProcessor._token_row_source_structure(padded_additive, 5)
    assert structure is not None
    documents, positions, allowed, form = structure
    assert form == AWQProcessor._MASK_FORM_ADDITIVE
    assert documents.tolist() == [0, 0, 0, 1, 1]
    assert positions.tolist() == [0, 1, 2, 0, 1]
    assert torch.equal(
        allowed & block_causal(documents, positions), block_causal(documents, positions)
    )

    bool_seq_len = 3
    bool_keep = torch.zeros(2, 1, bool_seq_len, bool_seq_len, dtype=torch.bool)
    for row in range(2):
        for query in range(bool_seq_len):
            bool_keep[row, 0, query, : query + 1] = True

    for mask, expected_form in (
        (bool_keep, AWQProcessor._MASK_FORM_BOOL_KEEP),
        (~bool_keep, AWQProcessor._MASK_FORM_BOOL_MASKED),
    ):
        structure = AWQProcessor._token_row_source_structure(mask, 6)
        assert structure is not None
        documents, positions, allowed, form = structure
        assert form == expected_form
        assert documents.tolist() == [0, 0, 0, 1, 1, 1]
        assert positions.tolist() == [0, 1, 2, 0, 1, 2]
        assert torch.equal(
            allowed & block_causal(documents, positions), block_causal(documents, positions)
        )


def test_awq_token_row_source_structure_recovers_a_0_1_keep_grid():
    """An integer 0/1 keep grid is not an additive mask (#4187).

    LLaDA2 expands its tokenizer mask with ``tril * padding`` into an integer
    ``[B, 1, S, S]`` grid where ``1`` marks an attended key. Reading it as an
    additive mask would count padding queries as real and fall back, so it is
    classified as the ``positive = attended`` form instead.
    """

    padded_len = 4
    mask = torch.zeros(2, 1, padded_len, padded_len, dtype=torch.int64)
    for row, length in enumerate((3, 2)):
        for query in range(padded_len):
            for key in range(padded_len):
                mask[row, 0, query, key] = int(key <= query and key < length)

    structure = AWQProcessor._token_row_source_structure(mask, 5)
    assert structure is not None
    documents, positions, allowed, form = structure
    assert form == AWQProcessor._MASK_FORM_POSITIVE_KEEP
    assert documents.tolist() == [0, 0, 0, 1, 1]
    assert positions.tolist() == [0, 1, 2, 0, 1]
    expected = torch.zeros(5, 5, dtype=torch.bool)
    expected[:3, :3] = torch.tril(torch.ones(3, 3, dtype=torch.bool))
    expected[3:, 3:] = torch.tril(torch.ones(2, 2, dtype=torch.bool))
    same_document = documents.unsqueeze(1) == documents.unsqueeze(0)
    assert torch.equal(allowed & same_document, expected)


def test_awq_token_rows_replay_preserves_a_0_1_keep_grid():
    """The rebuilt replay must stay a multiplicative 0/1 keep grid (#4187)."""

    processor = _TestAWQProcessor(
        QuantizeConfig(quant_method=METHOD.AWQ, format=FORMAT.GEMM, group_size=128)
    )
    module_name = "self_attn.q_proj"
    state = _AWQLayerState(modules={module_name: object()})
    processor.gptq_model.awq_input_feature_aggregation = lambda name: (
        {"mode": "token_rows", "max_tokens": 5} if name == module_name else None
    )

    padded_len = 4
    mask = torch.zeros(2, 1, padded_len, padded_len, dtype=torch.int64)
    for row, length in enumerate((3, 2)):
        for query in range(padded_len):
            for key in range(padded_len):
                mask[row, 0, query, key] = int(key <= query and key < length)
    processor.inputs_cache = types.SimpleNamespace(
        attention_masks=[mask],
        position_ids=[torch.arange(padded_len).unsqueeze(0).expand(2, -1)],
        layer_input_kwargs=[{}],
    )
    processor.tasks[module_name] = {
        "inputs": [torch.zeros(1, 5, 4)],
        "batch_indices": [0],
    }

    processor._layer_input_features(state)

    replay = processor._awq_feature_kwargs[module_name]
    attention_mask = replay["attention_mask"]
    assert attention_mask.dtype == torch.int64
    assert attention_mask.shape == (1, 1, 5, 5)
    expected = torch.zeros(5, 5, dtype=torch.int64)
    expected[:3, :3] = torch.tril(torch.ones(3, 3, dtype=torch.int64))
    expected[3:, 3:] = torch.tril(torch.ones(2, 2, dtype=torch.int64))
    assert torch.equal(attention_mask[0, 0], expected)
    assert torch.equal(replay["position_ids"], torch.tensor([[0, 1, 2, 0, 1]]))


def test_awq_token_rows_replay_keeps_a_2d_mask_two_dimensional():
    """A 2-D captured mask (FlashAttention) must not be replaced by a 4-D mask."""

    processor = _TestAWQProcessor(
        QuantizeConfig(quant_method=METHOD.AWQ, format=FORMAT.GEMM, group_size=128)
    )
    module_name = "self_attn.q_proj"
    state = _AWQLayerState(modules={module_name: object()})
    processor.gptq_model.awq_input_feature_aggregation = lambda name: (
        {"mode": "token_rows"} if name == module_name else None
    )
    processor.inputs_cache = types.SimpleNamespace(
        attention_masks=[torch.ones(1, 5, dtype=torch.bool)],
        position_ids=[torch.arange(5).unsqueeze(0)],
        layer_input_kwargs=[{}],
    )
    processor.tasks[module_name] = {
        "inputs": [torch.arange(5 * 4, dtype=torch.float32).reshape(1, 5, 4)],
        "batch_indices": [0],
    }

    processor._layer_input_features(state)

    replay = processor._awq_feature_kwargs[module_name]
    assert replay["attention_mask"].shape == (1, 5)
    assert replay["attention_mask"].dtype == torch.bool
    assert torch.equal(replay["position_ids"], torch.tensor([[0, 1, 2, 3, 4]]))


def _planar_replay_for_two_documents(accepts_grid: bool):
    """Replay two unpadded documents captured as planar ``[1, seq]`` masks."""

    processor = _TestAWQProcessor(
        QuantizeConfig(quant_method=METHOD.AWQ, format=FORMAT.GEMM, group_size=128)
    )
    processor.gptq_model.awq_replay_accepts_attention_grid = accepts_grid
    module_name = "self_attn"
    state = _AWQLayerState(modules={module_name: object()})
    processor.gptq_model.awq_input_feature_aggregation = lambda name: (
        {"mode": "token_rows"} if name == module_name else None
    )
    processor.inputs_cache = types.SimpleNamespace(
        attention_masks=[
            torch.ones(1, 3, dtype=torch.long),
            torch.ones(1, 2, dtype=torch.long),
        ],
        position_ids=[None, None],
        layer_input_kwargs=[{}, {}],
    )
    processor.tasks[module_name] = {
        "inputs": [torch.zeros(1, 3, 4), torch.zeros(1, 2, 4)],
        "batch_indices": [0, 1],
        "batch_row_counts": [3, 2],
        "provenance": [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)],
    }
    processor._layer_input_features(state)
    return processor._awq_feature_kwargs[module_name]


def test_awq_planar_replay_keeps_packed_documents_apart_when_the_layer_accepts_a_grid():
    """A planar mask family that accepts a grid must not merge its documents.

    Qwen-1 hands every decoder layer a planar ``[batch, seq]`` padding mask and
    builds causality inside the attention. The token-row replay therefore used
    to emit an all-ones planar mask, so tokens from a later calibration
    document attended every earlier document. ``QWenAttention`` accepts an
    explicit ``[1, 1, T, T]`` keep grid, so the replay must keep the
    block-diagonal structure instead.
    """

    replay = _planar_replay_for_two_documents(accepts_grid=True)
    attention_mask = replay["attention_mask"]

    assert attention_mask.shape == (1, 1, 5, 5)
    assert attention_mask.dtype == torch.bool
    expected = torch.zeros(5, 5, dtype=torch.bool)
    expected[:3, :3] = torch.tril(torch.ones(3, 3, dtype=torch.bool))
    expected[3:, 3:] = torch.tril(torch.ones(2, 2, dtype=torch.bool))
    assert torch.equal(attention_mask[0, 0], expected)
    # The bug this guards against: one causal span across both documents.
    assert not torch.equal(attention_mask[0, 0], torch.tril(torch.ones(5, 5, dtype=torch.bool)))
    assert torch.equal(replay["position_ids"], torch.tensor([[0, 1, 2, 0, 1]]))


def test_awq_planar_replay_stays_two_dimensional_for_flash_attention():
    """A family that consumes a planar keep mask must keep the planar form."""

    replay = _planar_replay_for_two_documents(accepts_grid=False)
    attention_mask = replay["attention_mask"]

    assert attention_mask.shape == (1, 5)
    assert attention_mask.dtype == torch.bool
    assert bool(attention_mask.all())
    assert torch.equal(replay["position_ids"], torch.tensor([[0, 1, 2, 0, 1]]))


def test_awq_quant_log_nsamples_changes_only_for_token_row_aggregation():
    processor = _TestAWQProcessor(QuantizeConfig(quant_method=METHOD.AWQ, format=FORMAT.GEMM, group_size=128))
    processor._nsamples_total = 459

    assert processor._feature_nsamples_for_log(
        {"mode": "latest_batch", "raw_tokens": 459, "retained_tokens": 36}
    ) == 459
    assert processor._feature_nsamples_for_log(
        {"mode": "batch", "raw_tokens": 459, "retained_tokens": 459}
    ) == 459
    assert processor._feature_nsamples_for_log(
        {"mode": "token_rows", "raw_tokens": 459, "retained_tokens": 128}
    ) == 128


def test_awq_fallback_uses_raw_token_row_coverage_but_retained_latest_batch_rows():
    processor = _TestAWQProcessor(QuantizeConfig(quant_method=METHOD.AWQ, format=FORMAT.GEMM, group_size=128))
    module_name = "mlp.gate_proj"
    input_feat = {module_name: torch.ones(1, 36, 4)}
    processor._nsamples_total = 459
    processor.fallback = {"threshold": 100}

    processor._feature_stats = {
        module_name: {
            "mode": "latest_batch",
            "raw_tokens": 459,
            "retained_tokens": 36,
        }
    }
    assert processor._should_fallback_group([module_name], input_feat) is True

    processor._feature_stats[module_name]["mode"] = "token_rows"
    assert processor._should_fallback_group([module_name], input_feat) is False


def test_awq_fallback_group_checks_each_layer_independently():
    """A starved sibling must not borrow coverage from the rest of the group."""

    processor = _TestAWQProcessor(QuantizeConfig(quant_method=METHOD.AWQ, format=FORMAT.GEMM, group_size=128))
    names = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]
    input_feat = {name: torch.ones(1, 10, 4) for name in names}
    processor._nsamples_total = 1000
    processor.fallback = {"threshold": "50%"}
    processor._feature_stats = {
        "self_attn.q_proj": {"mode": "latest_batch", "raw_tokens": 1000, "retained_tokens": 600},
        "self_attn.k_proj": {"mode": "latest_batch", "raw_tokens": 1000, "retained_tokens": 600},
        "self_attn.v_proj": {"mode": "latest_batch", "raw_tokens": 1000, "retained_tokens": 10},
    }

    # Summed coverage is 1210 >= 500, but v_proj alone captured 1% of the corpus.
    assert processor._should_fallback_group(names, input_feat) is True

    processor._feature_stats["self_attn.v_proj"]["retained_tokens"] = 600
    assert processor._should_fallback_group(names, input_feat) is False


def test_awq_dense_variable_length_packs_every_batch_by_default():
    """Default policy must keep samples from all captures, not only the last."""

    processor = _TestAWQProcessor(QuantizeConfig(quant_method=METHOD.AWQ, format=FORMAT.GEMM, group_size=128))
    processor.gptq_model.awq_input_feature_aggregation = Qwen3QModel.awq_input_feature_aggregation
    module_name = "self_attn.q_proj"
    state = _AWQLayerState(modules={module_name: object()})
    processor.tasks[module_name] = {
        "inputs": [
            torch.full((1, 423, 4), 10.0),
            torch.full((1, 36, 4), 20.0),
        ],
        "batch_indices": [0, 1],
    }

    features = processor._layer_input_features(state)

    assert processor._feature_stats[module_name]["mode"] == "token_rows"
    assert processor._feature_stats[module_name]["raw_tokens"] == 459
    # One largest-batch equivalent: max(423, 2 batches) = 423 rows, not the
    # 36-row latest (shortest) capture the old fallback kept.
    assert processor._feature_stats[module_name]["retained_tokens"] == 423
    assert features[module_name].shape == (1, 423, 4)
    assert set(features[module_name][0, :, 0].tolist()) == {10.0, 20.0}
    assert processor._awq_feature_kwargs[module_name] == {}


def test_awq_previous_subset_scale_is_cached_per_subset_identity():
    """Every module in a stage shares one previous subset; compute its scale once."""

    processor = _TestAWQProcessor(
        QuantizeConfig(
            quant_method=METHOD.AWQ,
            format=FORMAT.GEMM,
            group_size=4,
        )
    )
    state = _AWQLayerState()
    subset = {
        "a": NamedModule(
            nn.Linear(4, 4, bias=False),
            name="a",
            full_name="model.layers.0.a",
            layer_index=0,
        ),
        "b": NamedModule(
            nn.Linear(4, 4, bias=False),
            name="b",
            full_name="model.layers.0.b",
            layer_index=0,
        ),
    }

    calls = []
    capture = processor._capture_previous_subset_scale

    def counting_capture(previous_subset):
        calls.append(previous_subset)
        return capture(previous_subset)

    processor._capture_previous_subset_scale = counting_capture

    assert processor._previous_subset_scale(state, None) is None
    assert processor._previous_subset_scale(state, {}) is None
    assert calls == []

    first = processor._previous_subset_scale(state, subset)
    second = processor._previous_subset_scale(state, subset)
    assert first == second
    assert len(calls) == 1

    # A different mapping object starts a new stage even when it wraps the same
    # modules, so the hint is keyed by identity rather than by contents.
    replacement = dict(subset)
    third = processor._previous_subset_scale(state, replacement)
    assert third == first
    assert len(calls) == 2


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_awq_previous_subset_scale_matches_per_module_means(device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")

    processor = _TestAWQProcessor(
        QuantizeConfig(quant_method=METHOD.AWQ, format=FORMAT.GEMM, group_size=4)
    )
    torch.manual_seed(0)
    subset = {}
    for index, (out_features, in_features) in enumerate(((3, 5), (7, 5), (2, 5))):
        layer = nn.Linear(
            in_features,
            out_features,
            bias=False,
            device=device,
            dtype=dtype,
        )
        subset[f"module_{index}"] = NamedModule(
            layer,
            name=f"module_{index}",
            full_name=f"model.layers.0.module_{index}",
            layer_index=0,
        )

    expected = sum(
        float(named_module.module.weight.detach().abs().mean().item())
        for named_module in subset.values()
    ) / len(subset)

    actual = processor._capture_previous_subset_scale(subset)

    assert actual == expected


def test_awq_previous_subset_scale_supports_mixed_devices():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")

    processor = _TestAWQProcessor(
        QuantizeConfig(quant_method=METHOD.AWQ, format=FORMAT.GEMM, group_size=4)
    )
    subset = {}
    for index, device in enumerate(("cpu", "cuda")):
        layer = nn.Linear(5, 3, bias=False, device=device, dtype=torch.float32)
        subset[f"module_{index}"] = NamedModule(
            layer,
            name=f"module_{index}",
            full_name=f"model.layers.0.module_{index}",
            layer_index=0,
        )

    expected = sum(
        float(named_module.module.weight.detach().abs().mean().item())
        for named_module in subset.values()
    ) / len(subset)

    assert processor._capture_previous_subset_scale(subset) == expected


@pytest.mark.parametrize("completion_path", ["no_config", "no_valid_groups"])
def test_awq_early_layer_completion_releases_all_feature_state(completion_path):
    processor = _TestAWQProcessor(
        QuantizeConfig(
            quant_method=METHOD.AWQ,
            format=FORMAT.GEMM,
            group_size=4,
        )
    )
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.proj = nn.Linear(4, 4, bias=False)
    named_proj = NamedModule(
        layer.mlp.proj,
        name="mlp.proj",
        full_name="model.layers.0.mlp.proj",
        layer_index=0,
    )
    state = _AWQLayerState(
        modules={"mlp.proj": named_proj},
        subset_total=2,
        processed_subsets={0, 1},
        layer_module=layer,
        previous_weight_scale=0.5,
        pending_modules={"mlp.proj"},
    )
    processor.tasks["mlp.proj"] = {
        "inputs": [torch.ones(1, 2, 4)],
        "batch_indices": [0],
    }
    processor.tasks["mlp"] = {
        "inputs": [torch.ones(1, 2, 4)],
        "batch_indices": [0],
    }
    processor.gptq_model.awq_input_feature_aggregation = lambda name: (
        {"mode": "token_rows", "capture_root": True}
        if name == "mlp"
        else {"mode": "token_rows"}
        if name == "mlp.proj"
        else None
    )

    if completion_path == "no_config":
        processor.gptq_model.awq_get_modules_for_scaling = (
            lambda _layer, _features, _kwargs: []
        )
    else:
        mismatched_prev = nn.Linear(3, 5, bias=False)
        processor.gptq_model.awq_get_modules_for_scaling = (
            lambda _layer, features, _kwargs: [
                {
                    "prev_op": mismatched_prev,
                    "layers": [layer.mlp.proj],
                    "inp": features["mlp.proj"],
                }
            ]
        )

    processor._quantize_layer(layer_index=0, state=state)

    assert state.quantized is True
    assert state.modules == {}
    assert state.pending_modules == set()
    assert state.layer_module is None
    assert state.processed_subsets == set()
    assert state.subset_total is None
    assert state.previous_weight_scale is None
    assert "mlp" not in processor.tasks
    assert "mlp.proj" not in processor.tasks
    assert processor._feature_task_names == set()
    assert processor._feature_stats == {}
    assert processor._scale_feature_by_module == {}
    assert processor._awq_feature_kwargs == {}
    assert not hasattr(processor._scale_context, "layer_index")
    assert not hasattr(processor._scale_context, "prev_scale")


def test_awq_moe_root_capture_deduplicates_subsets_and_is_collapsed():
    processor = _TestAWQProcessor(QuantizeConfig(quant_method=METHOD.AWQ, format=FORMAT.GEMM, group_size=128))
    processor.gptq_model.awq_input_feature_aggregation = lambda name: (
        {"mode": "token_rows", "max_tokens": 16, "capture_root": True}
        if name == "mlp"
        else None
    )
    processor.tasks["mlp.experts.0.gate_proj"] = {
        "inputs": [torch.ones(1, 1, 4)],
        "batch_indices": [0],
    }
    processor._set_current_batch_index(0)
    processor.record_moe_root_input_feature("mlp", torch.full((1, 2, 4), 10.0))
    processor.record_moe_root_input_feature("mlp", torch.full((1, 2, 4), 99.0))
    processor._set_current_batch_index(1)
    processor.record_moe_root_input_feature("mlp", torch.full((1, 3, 4), 20.0))
    processor._set_current_batch_index(None)

    state = _AWQLayerState(modules={"mlp.experts.0.gate_proj": object()})
    features = processor._layer_input_features(state)

    assert features["mlp"].shape == (1, 5, 4)
    assert torch.equal(features["mlp"][0, :, 0], torch.tensor([10.0, 10.0, 20.0, 20.0, 20.0]))
    assert processor._feature_stats["mlp"]["batches"] == 2

    processor.tasks.pop("mlp.experts.0.gate_proj")
    processor._set_current_batch_index(2)
    processor.record_moe_root_input_feature("mlp", torch.full((1, 7, 4), 30.0))
    assert processor.tasks["mlp"]["inputs"][0].shape == (1, 5, 4)

    processor.tasks["mlp.experts.0.gate_proj"] = {
        "inputs": [torch.ones(1, 1, 4)],
        "batch_indices": [0],
    }
    processor.coverage_only = True
    processor._set_current_batch_index(3)
    processor.record_moe_root_input_feature("mlp", torch.full((1, 9, 4), 40.0))
    assert processor.tasks["mlp"]["inputs"][0].shape == (1, 5, 4)


def test_awq_can_concat_batch_tensors_requires_matching_trailing_shapes():
    compatible = [
        torch.randn(1, 36, QWEN3_HIDDEN_SIZE),
        torch.randn(2, 36, QWEN3_HIDDEN_SIZE),
    ]
    incompatible = [
        torch.randn(1, 423, QWEN3_HIDDEN_SIZE),
        torch.randn(1, 36, QWEN3_HIDDEN_SIZE),
    ]

    assert AWQProcessor._can_concat_batch_tensors(compatible) is True
    assert AWQProcessor._can_concat_batch_tensors(incompatible) is False


def test_awq_module_forward_slices_batch_aligned_kwargs_with_chunk_offset():
    processor = _TestAWQProcessor(QuantizeConfig(quant_method=METHOD.AWQ, format=FORMAT.GEMM, group_size=128))
    processor._quant_batch_size = 1

    class _Recorder(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(1))
            self.attention_masks = []
            self.position_ids = []

        def forward(self, x, attention_mask=None, position_ids=None):
            self.attention_masks.append(attention_mask.clone())
            self.position_ids.append(position_ids.clone())
            return x

    module = _Recorder()
    x = torch.randn(2, 8, 16)
    attention_mask = torch.stack(
        (
            torch.full((1, 8, 8), 1.0),
            torch.full((1, 8, 8), 2.0),
        ),
        dim=0,
    )
    position_ids = torch.tensor(
        [
            [0, 1, 2, 3, 4, 5, 6, 7],
            [10, 11, 12, 13, 14, 15, 16, 17],
        ]
    )

    out = AWQProcessor._module_forward(
        processor,
        x,
        module,
        {
            "attention_mask": attention_mask,
            "position_ids": position_ids,
        },
    )

    assert out.shape == x.shape
    assert len(module.attention_masks) == 2
    assert float(module.attention_masks[0][0, 0, 0, 0]) == 1.0
    assert float(module.attention_masks[1][0, 0, 0, 0]) == 2.0
    assert module.position_ids[0].tolist() == [[0, 1, 2, 3, 4, 5, 6, 7]]
    assert module.position_ids[1].tolist() == [[10, 11, 12, 13, 14, 15, 16, 17]]


def test_awq_module_forward_splits_accumulated_batches_even_when_quant_batch_size_is_one():
    processor = _TestAWQProcessor(QuantizeConfig(quant_method=METHOD.AWQ, format=FORMAT.GEMM, group_size=128))
    processor._quant_batch_size = 1

    class _Recorder(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(1))
            self.calls = []

        def forward(self, x):
            self.calls.append(int(x.shape[0]))
            return x

    module = _Recorder()
    x = torch.randn(4, 8, 16)

    out = AWQProcessor._module_forward(processor, x, module, {})

    assert out.shape == x.shape
    assert module.calls == [1, 1, 1, 1]


def test_generate_node_for_awq_scaling_keeps_kwargs_for_later_nodes():
    kwargs = {
        "attention_mask": torch.ones(1, 1, 36, 36),
        "position_ids": torch.arange(36).unsqueeze(0),
    }

    first_node, _ = generate_node_for_awq_scaling(
        inp=torch.randn(1, 36, 16),
        prev_op=object(),
        module_kwargs=kwargs,
        nodes_size=0,
        subset=[nn.Linear(16, 16, bias=False)],
        module2inspect=None,
    )
    later_node, _ = generate_node_for_awq_scaling(
        inp=torch.randn(1, 36, 16),
        prev_op=object(),
        module_kwargs=kwargs,
        nodes_size=1,
        subset=[nn.Linear(16, 16, bias=False)],
        module2inspect=None,
    )

    assert first_node["kwargs"] is kwargs
    assert later_node["kwargs"] is kwargs


def test_awq_align_module_kwargs_packs_mask_for_packed_feature_tensor():
    processor = _TestAWQProcessor(QuantizeConfig(quant_method=METHOD.AWQ, format=FORMAT.GEMM, group_size=128))
    inp = torch.randn(1, 5, 16)
    attention_mask = torch.tensor(
        [
            [
                [
                    [0.0, torch.finfo(torch.float32).min, torch.finfo(torch.float32).min],
                    [0.0, 0.0, torch.finfo(torch.float32).min],
                    [0.0, 0.0, 0.0],
                ]
            ],
            [
                [
                    [0.0, torch.finfo(torch.float32).min, torch.finfo(torch.float32).min],
                    [0.0, 0.0, torch.finfo(torch.float32).min],
                    [torch.finfo(torch.float32).min, torch.finfo(torch.float32).min, torch.finfo(torch.float32).min],
                ]
            ],
        ],
        dtype=torch.float32,
    )
    position_ids = torch.tensor(
        [
            [0, 1, 2],
            [10, 11, 12],
        ]
    )

    aligned = processor._align_module_kwargs_to_input(
        inp,
        {
            "attention_mask": attention_mask,
            "position_ids": position_ids,
        },
    )

    packed_mask = aligned["attention_mask"]
    assert packed_mask.shape == (1, 1, 5, 5)
    assert aligned["position_ids"].tolist() == [[0, 1, 2, 10, 11]]
    assert torch.isfinite(packed_mask[0, 0, 2, 0])
    assert packed_mask[0, 0, 0, 3] == torch.finfo(torch.float32).min
    assert packed_mask[0, 0, 3, 4] == torch.finfo(torch.float32).min


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("batch", [1, 2, 8])
def test_awq_pack_square_token_blocks_lengths_match_reference(device, batch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")

    torch.manual_seed(0)
    seq_len = 7
    keep_mask = torch.rand(batch, seq_len, device=device) > 0.4
    keep_mask[0, 0] = True
    attention_mask = torch.zeros(
        batch,
        1,
        seq_len,
        seq_len,
        device=device,
        dtype=torch.float32,
    )
    for batch_index in range(batch):
        keep = keep_mask[batch_index]
        attention_mask[batch_index, :, keep, :] = torch.arange(
            seq_len, device=device, dtype=torch.float32
        )

    packed = AWQProcessor._pack_square_token_blocks(attention_mask, keep_mask)
    lengths = [int(row.sum().item()) for row in keep_mask]
    total_kept = sum(lengths)
    expected = torch.full(
        (1, 1, total_kept, total_kept),
        fill_value=torch.finfo(attention_mask.dtype).min,
        dtype=attention_mask.dtype,
        device=device,
    )
    offset = 0
    for batch_index, length in enumerate(lengths):
        if length <= 0:
            continue
        keep = keep_mask[batch_index]
        block = attention_mask[batch_index : batch_index + 1][..., keep, :]
        block = block[..., keep]
        expected[..., offset : offset + length, offset : offset + length] = block
        offset += length

    torch.testing.assert_close(packed, expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("batch", [1, 2, 8])
@pytest.mark.parametrize("expand_source", [False, True])
def test_awq_pack_kept_token_rows_matches_reference(device, batch, expand_source):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")

    seq_len = 7
    row_patterns = torch.tensor(
        [
            [True, False, True, True, False, False, True],
            [False, True, True, False, True, False, False],
            [True, True, True, True, True, True, True],
            [False, False, False, False, False, False, False],
        ],
        device=device,
    )
    keep_mask = row_patterns.repeat((batch + 3) // 4, 1)[:batch]
    source_rows = 1 if expand_source else batch
    batch_tensor = (
        torch.arange(source_rows * seq_len, device=device, dtype=torch.int64)
        .reshape(source_rows, seq_len)
    )

    source = batch_tensor
    if source_rows == 1 and batch > 1:
        source = source.expand(batch, *source.shape[1:])
    expected = torch.cat(
        [source[batch_index, keep_mask[batch_index]] for batch_index in range(batch)],
        dim=0,
    ).unsqueeze(0)

    packed = AWQProcessor._pack_kept_token_rows(batch_tensor, keep_mask)

    assert torch.equal(packed, expected)


def test_awq_align_module_kwargs_crops_single_batch_max_cache_mask():
    """Replay must crop a max-cache causal mask instead of padding activations."""

    processor = _TestAWQProcessor(QuantizeConfig(quant_method=METHOD.AWQ, format=FORMAT.GEMM, group_size=128))
    seq_len = 232
    cache_len = 2048
    inp = torch.randn(1, seq_len, 16)
    mask = torch.full((1, 1, cache_len, cache_len), torch.finfo(torch.float32).min)
    causal = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool), diagonal=1)
    mask[..., :seq_len, :seq_len].masked_fill_(~causal, 0.0)
    position_ids = torch.arange(cache_len).unsqueeze(0)

    aligned = processor._align_module_kwargs_to_input(
        inp,
        {"attention_mask": mask, "position_ids": position_ids},
    )

    assert aligned["attention_mask"].shape == (1, 1, seq_len, seq_len)
    assert aligned["position_ids"].shape == (1, seq_len)
    assert torch.equal(aligned["position_ids"], torch.arange(seq_len).unsqueeze(0))
    # The first token can attend to itself; the upper triangle remains masked.
    assert aligned["attention_mask"][0, 0, 0, 0] == 0
    assert aligned["attention_mask"][0, 0, 0, 1] == torch.finfo(torch.float32).min


def test_awq_search_best_scale_coalesces_cpu_activation_replay():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available for this test run.")

    processor = AWQProcessor(
        tokenizer=None,
        qcfg=QuantizeConfig(quant_method=METHOD.AWQ, format=FORMAT.GEMM, group_size=16),
        calibration=CalibrationConfig(),
        gptq_model=types.SimpleNamespace(rotary_embedding=None),
        model=None,
        calculate_w_wq_diff=False,
    )
    processor._quant_batch_size = 1

    module = nn.Linear(16, 16, bias=False, device="cuda:0", dtype=torch.float16)
    inp = torch.randn(4, 8, 16, device="cpu", dtype=torch.float16)

    captured = {}
    prepare_calls = []
    original_prepare = AWQProcessor._prepare_module_forward

    def counting_prepare(self, x, module, module_kwargs):
        prepare_calls.append(1)
        return original_prepare(self, x, module, module_kwargs)

    def fake_compute_best_scale(
        self,
        _inp,
        w_mean,
        x_mean,
        module2inspect,
        layers_arg,
        fp16_output,
        module_kwargs,
        replay_batch_size=None,
        prepared_forward=None,
        bits=None,
        group_sizes=None,
        formats=None,
        syms=None,
    ):
        captured["inp_device"] = _inp.device.type
        captured["fp16_output_devices"] = [chunk.device.type for chunk in fp16_output]
        captured["fp16_output_shapes"] = [tuple(chunk.shape) for chunk in fp16_output]
        captured["replay_batch_size"] = replay_batch_size
        captured["prepared_forward"] = prepared_forward
        captured["group_sizes"] = group_sizes
        return torch.ones_like(w_mean, dtype=w_mean.dtype).detach().cpu(), 0.0

    monkey_patcher = MonkeyPatch()
    monkey_patcher.setattr(AWQProcessor, "_compute_best_scale", fake_compute_best_scale)
    monkey_patcher.setattr(AWQProcessor, "_prepare_module_forward", counting_prepare)

    try:
        processor._search_best_scale(
            module,
            module,
            [module],
            inp,
            module2inspect=module,
            kwargs={},
        )
    finally:
        monkey_patcher.undo()

    assert captured["inp_device"] == "cpu"
    # Chunked reference outputs stay on the replay (module) device; the grid
    # loop moves them per group instead of paying a host round trip here.
    assert captured["fp16_output_devices"] == ["cuda"]
    assert captured["fp16_output_shapes"] == [(4, 8, 16)]
    assert captured["replay_batch_size"] == 0
    assert captured["prepared_forward"] is not None
    assert captured["group_sizes"] == [16]
    assert len(prepare_calls) == 1


def test_awq_search_best_scale_can_disable_chunked_activation_streaming():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available for this test run.")

    processor = AWQProcessor(
        tokenizer=None,
        qcfg=AWQConfig(format=FORMAT.GEMM, group_size=16, scale_search_chunked_activations=False),
        calibration=CalibrationConfig(),
        gptq_model=types.SimpleNamespace(rotary_embedding=None),
        model=None,
        calculate_w_wq_diff=False,
    )
    processor._quant_batch_size = 1

    module = nn.Linear(16, 16, bias=False, device="cuda:0", dtype=torch.float16)
    inp = torch.randn(4, 8, 16, device="cpu", dtype=torch.float16)

    captured = {}

    def fake_compute_best_scale(
        self,
        _inp,
        w_mean,
        x_mean,
        module2inspect,
        layers_arg,
        fp16_output,
        module_kwargs,
        replay_batch_size=None,
        prepared_forward=None,
        bits=None,
        group_sizes=None,
        formats=None,
        syms=None,
    ):
        captured["inp_device"] = _inp.device.type
        captured["fp16_output_type"] = type(fp16_output).__name__
        captured["fp16_output_device"] = fp16_output.device.type
        captured["fp16_output_shape"] = tuple(fp16_output.shape)
        captured["group_sizes"] = group_sizes
        return torch.ones_like(w_mean, dtype=w_mean.dtype).detach().cpu(), 0.0

    monkey_patcher = MonkeyPatch()
    monkey_patcher.setattr(AWQProcessor, "_compute_best_scale", fake_compute_best_scale)

    try:
        processor._search_best_scale(
            module,
            module,
            [module],
            inp,
            module2inspect=module,
            kwargs={},
        )
    finally:
        monkey_patcher.undo()

    assert captured["inp_device"] == "cuda"
    assert captured["fp16_output_type"] == "Tensor"
    assert captured["fp16_output_device"] == "cuda"
    assert captured["fp16_output_shape"] == (4, 8, 16)
    assert captured["group_sizes"] == [16]


def test_awq_clip_search_nan_grid_keeps_unclipped_bound():
    processor = _TestAWQProcessor(QuantizeConfig(quant_method=METHOD.AWQ, format=FORMAT.GEMM, group_size=8))
    w = torch.ones(64, 16, dtype=torch.float16)
    input_feat = torch.ones(4, 16, dtype=torch.float16)

    def nan_quantize(src, dst, abs_max=None, bits=None, group_size=None, format=None, sym=None):
        assert group_size == processor.qcfg.group_size
        dst.fill_(float("nan"))

    processor._pseudo_quantize_tensor_into = nan_quantize

    best_max_val = processor._compute_best_clip(w, input_feat, n_grid=20, max_shrink=0.5)

    assert torch.equal(best_max_val, torch.ones(64, 2, 1, dtype=torch.float16))


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_awq_pseudo_quantize_nan_guard_uses_one_host_read(device):
    """The exit guard covers NaN inputs without a second full-weight scan."""
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA is not available for this test run.")

    processor = _TestAWQProcessor(
        QuantizeConfig(quant_method=METHOD.AWQ, format=FORMAT.GEMM, group_size=8)
    )
    torch.manual_seed(0)
    w = torch.randn(16, 8, device=device)

    # The symmetric scale limit is cached per process. Its first construction
    # reads a CPU constant, which is not an accelerator synchronization. Count
    # both the cold and warm calls so the result cannot depend on test order.
    _awq_symmetric_scale_limit.cache_clear()
    for cold in (True, False):
        recorder = _ScalarReadRecorder()
        with recorder:
            processor.pseudo_quantize_tensor(w)
        reads = recorder.scalar_read_devices
        assert reads[-1] == w.device
        if cold:
            assert len(reads) == 2
            assert reads[0].type == "cpu"
        else:
            assert reads == [w.device]
    assert _awq_symmetric_scale_limit.cache_info().misses == 1

    nan_weights = w.clone()
    nan_weights[0, 0] = float("nan")
    with pytest.raises(AssertionError):
        processor.pseudo_quantize_tensor(nan_weights)

    # Infinite weights produce finite-but-infinite scales; the dequantized
    # weights become NaN, so the exit guard must still reject them.
    inf_weights = w.clone()
    inf_weights[0, 0] = float("inf")
    with pytest.raises(AssertionError):
        processor.pseudo_quantize_tensor(inf_weights)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("sym", [True, False], ids=["sym", "asym"])
@pytest.mark.parametrize("chunked", [True, False], ids=["chunked", "legacy"])
def test_awq_best_scale_selection_matches_host_oracle(device, sym, chunked):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA is not available for this test run.")

    torch.manual_seed(0)
    processor = _make_scale_search_processor(sym=sym, chunked=chunked)
    linear = nn.Linear(8, 4, bias=False, device=device, dtype=torch.float32)
    linear.weight.requires_grad_(False)
    x = torch.randn(5, 8, device=device, dtype=torch.float32)
    fp16_output = linear(x).detach().clone()
    w_mean = torch.linspace(0.2, 1.4, 8, device=device, dtype=torch.float32)
    x_mean = torch.linspace(1.6, 0.3, 8, device=device, dtype=torch.float32)
    original = linear.weight.detach().clone()

    expected_ratio, expected_scales, expected_loss, candidates = _host_awq_best_scale(
        processor,
        x,
        w_mean,
        x_mean,
        linear,
        [linear],
        fp16_output,
        chunked=chunked,
        replay_batch_size=2,
    )
    assert torch.equal(linear.weight, original)

    actual_scales, actual_loss = processor._compute_best_scale(
        x,
        w_mean,
        x_mean,
        linear,
        [linear],
        fp16_output,
        {},
        replay_batch_size=2,
        prepared_forward=(x, {}) if chunked else None,
    )

    assert torch.equal(linear.weight, original)
    assert expected_ratio >= 0
    assert torch.equal(actual_scales, expected_scales)
    assert actual_loss == expected_loss
    assert torch.equal(actual_scales, candidates[expected_ratio])


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_awq_best_scale_first_minimum_tie_keeps_first_ratio(device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA is not available for this test run.")

    processor = _make_scale_search_processor(sym=True, chunked=True)
    linear = _ZeroLinear(8, 4, bias=False, device=device, dtype=torch.float32)
    linear.weight.requires_grad_(False)
    x = torch.randn(5, 8, device=device, dtype=torch.float32)
    fp16_output = torch.zeros(5, 4, device=device, dtype=torch.float32)
    w_mean = torch.linspace(0.2, 1.4, 8, device=device, dtype=torch.float32)
    x_mean = torch.linspace(1.6, 0.3, 8, device=device, dtype=torch.float32)

    expected_ratio, expected_scales, expected_loss, candidates = _host_awq_best_scale(
        processor,
        x,
        w_mean,
        x_mean,
        linear,
        [linear],
        fp16_output,
        chunked=True,
        replay_batch_size=2,
    )
    assert expected_ratio == 0
    assert expected_loss == 0.0
    assert torch.equal(expected_scales, candidates[0])
    assert not torch.equal(candidates[0], candidates[1])

    actual_scales, actual_loss = processor._compute_best_scale(
        x,
        w_mean,
        x_mean,
        linear,
        [linear],
        fp16_output,
        {},
        replay_batch_size=2,
        prepared_forward=(x, {}),
    )

    assert actual_loss == expected_loss
    assert torch.equal(actual_scales, candidates[0])


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_awq_best_scale_all_nan_losses_raise_and_restore(device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA is not available for this test run.")

    processor = _make_scale_search_processor(sym=True, chunked=True)
    linear = _NaNLinear(8, 4, bias=False, device=device, dtype=torch.float32)
    linear.weight.requires_grad_(False)
    x = torch.randn(5, 8, device=device, dtype=torch.float32)
    fp16_output = torch.zeros(5, 4, device=device, dtype=torch.float32)
    w_mean = torch.linspace(0.2, 1.4, 8, device=device, dtype=torch.float32)
    x_mean = torch.linspace(1.6, 0.3, 8, device=device, dtype=torch.float32)
    original = linear.weight.detach().clone()

    with pytest.raises(Exception):
        processor._compute_best_scale(
            x,
            w_mean,
            x_mean,
            linear,
            [linear],
            fp16_output,
            {},
            replay_batch_size=2,
            prepared_forward=(x, {}),
        )

    assert torch.equal(linear.weight, original)


@pytest.mark.parametrize("linear_count", [1, 2], ids=["single", "multiple"])
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("chunked", [True, False], ids=["chunked", "legacy"])
def test_awq_best_scale_reads_loss_scalar_once(device, chunked, linear_count):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA is not available for this test run.")

    torch.manual_seed(0)
    processor = _make_scale_search_processor(sym=True, chunked=chunked)
    if linear_count == 1:
        module = nn.Linear(8, 4, bias=False, device=device, dtype=torch.float32)
        linears = [module]
    else:
        module = _ParallelLinears(
            8,
            4,
            count=linear_count,
            device=device,
            dtype=torch.float32,
        )
        linears = list(module.layers)
    for linear in linears:
        linear.weight.requires_grad_(False)
    x = torch.randn(5, 8, device=device, dtype=torch.float32)
    fp16_output = module(x).detach().clone()
    w_mean = torch.linspace(0.2, 1.4, 8, device=device, dtype=torch.float32)
    x_mean = torch.linspace(1.6, 0.3, 8, device=device, dtype=torch.float32)

    recorder = _ScalarReadRecorder()
    with recorder:
        processor._compute_best_scale(
            x,
            w_mean,
            x_mean,
            module,
            linears,
            fp16_output,
            {},
            replay_batch_size=2,
            prepared_forward=(x, {}) if chunked else None,
        )

    assert recorder.scalar_reads == 1


@pytest.mark.parametrize("at_margin", [False, True], ids=["overflow", "rounded-margin"])
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_awq_best_scale_classifies_each_linear_for_guard_skip(device, at_margin):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA is not available for this test run.")

    torch.manual_seed(0)
    processor = _make_scale_search_processor(sym=True, chunked=True)
    module = _ParallelLinears(
        8,
        4,
        count=2,
        device=device,
        dtype=torch.float32,
    )
    safe_linear, guarded_linear = module.layers
    limit = float(torch.finfo(torch.float16).max) * 0.99
    rounded_limit = torch.tensor(limit, dtype=torch.float32)
    below_limit = torch.nextafter(rounded_limit, torch.zeros_like(rounded_limit))
    assert float(below_limit) < limit < float(rounded_limit)
    with torch.no_grad():
        safe_linear.weight.fill_(float(below_limit) if at_margin else 0.01)
        guarded_linear.weight.fill_(float(rounded_limit) if at_margin else 1.0e6)
    for linear in module.layers:
        linear.weight.requires_grad_(False)

    x = torch.randn(5, 8, device=device, dtype=torch.float32)
    fp16_output = module(x).detach().clone()
    w_mean = torch.linspace(0.2, 1.4, 8, device=device, dtype=torch.float32)
    x_mean = torch.linspace(1.6, 0.3, 8, device=device, dtype=torch.float32)

    if at_margin:
        # Uniform statistics give unit candidates, isolating the comparison
        # from scaling and keeping each bound one representable step apart.
        w_mean.fill_(1.0)
        x_mean.fill_(1.0)

    skip_flags = {}
    original = processor._pseudo_quantize_tensor_into

    def record(src, dst, *args, **kwargs):
        skip_flags.setdefault(id(dst), set()).add(
            bool(kwargs.get("skip_symmetric_bounds", False))
        )
        return original(src, dst, *args, **kwargs)

    processor._pseudo_quantize_tensor_into = record
    try:
        processor._compute_best_scale(
            x,
            w_mean,
            x_mean,
            module,
            list(module.layers),
            fp16_output,
            {},
            replay_batch_size=2,
            prepared_forward=(x, {}),
        )
    finally:
        del processor._pseudo_quantize_tensor_into

    assert skip_flags[id(safe_linear.weight)] == {True}
    assert skip_flags[id(guarded_linear.weight)] == {False}


@parameterized.expand([
    ("cpu_gs32", "cpu", 32),
    ("cpu_gs64", "cpu", 64),
    ("cpu_gs128", "cpu", 128),
    ("cuda0_gs32", "cuda:0", 32),
    ("cuda0_gs64", "cuda:0", 64),
    ("cuda0_gs128", "cuda:0", 128),
    ("cuda0_cuda1_gs128", ("cuda:0", "cuda:1"), 128),
])
def test_awq_weight_mean_matches_legacy_impl(param_name, device, group_size):
    if isinstance(device, (list, tuple)):
        devices = list(device)
        for dev in devices:
            if not torch.cuda.is_available() or torch.device(dev).index >= torch.cuda.device_count():
                pytest.skip(f"{dev} is not available")
    elif isinstance(device, str) and device.startswith("cuda"):
        if not torch.cuda.is_available():
            pytest.skip("CUDA is not available for this test run.")

    torch.manual_seed(0)
    if isinstance(device, (list, tuple)):
        dtype = torch.float16
        layer_groups = []
        for dev in device:
            layer_groups.append([
                nn.Linear(QWEN3_HIDDEN_SIZE, QWEN3_HIDDEN_SIZE, bias=False, device=dev, dtype=dtype)
                for _ in range(3)
            ])

        baseline_layers = [layer for group in layer_groups for layer in group]
        baseline = _compute_legacy_w_mean(baseline_layers, group_size)
        fast = _compute_fast_w_mean_multi(layer_groups, group_size)
        fast = fast.to(baseline.dtype)

        # Accuracy table
        abs_diff = (fast - baseline).abs()
        with torch.no_grad():
            safe_baseline = torch.where(baseline == 0, torch.ones_like(baseline), baseline)
            rel_diff = abs_diff / safe_baseline.abs()
        max_abs_diff = abs_diff.max().item()
        max_rel_diff = rel_diff.max().item()

        header = f"{'Metric':<20}{'Measured':<20}{'Tolerance':<20}"
        separator = "-" * len(header)
        print(f"AWQ weight mean comparison (fast vs baseline) [{param_name}]")
        print(separator)
        print(header)
        print(separator)
        atol = 5e-4
        rtol = 1e-3
        print(f"{'max_abs_diff':<20}{max_abs_diff:<20.6e}{atol:<20.6e}")
        print(f"{'max_rel_diff':<20}{max_rel_diff:<20.6e}{rtol:<20.6e}")
        print(separator)
        assert torch.allclose(fast, baseline, rtol=rtol, atol=atol)

        # Timing comparison
        def _time_it(fn, runs=5, warmup=2):
            for _ in range(warmup):
                fn()
            torch.cuda.synchronize(torch.device(device[0]).index)
            start = time.perf_counter()
            for _ in range(runs):
                fn()
            torch.cuda.synchronize(torch.device(device[0]).index)
            return (time.perf_counter() - start) / runs

        def fast_fn():
            _ = _compute_fast_w_mean_multi(layer_groups, group_size)

        def legacy_fn():
            _ = _compute_legacy_w_mean(baseline_layers, group_size)

        fast_time = _time_it(fast_fn)
        legacy_time = _time_it(legacy_fn)

        GREEN = "\033[32m"
        RED = "\033[31m"
        YELLOW = "\033[33m"
        RESET = "\033[0m"

        delta_ms = (fast_time - legacy_time) * 1e3
        rel = (fast_time / legacy_time) if legacy_time > 0 else float("inf")
        if rel <= 1.0:
            color = GREEN
            verdict = "faster"
        elif rel <= 1.05:
            color = YELLOW
            verdict = "≈ parity"
        else:
            color = RED
            verdict = "slower"

        print(f"AWQ weight mean timing [{param_name}]")
        print("+----------------+------------+--------------+-------------+---------------+")
        print("| Metric         | Fast (ms)  | Legacy (ms)  | Delta (ms)  | Relative      |")
        print("+----------------+------------+--------------+-------------+---------------+")
        print(
            f"| runtime        | {fast_time*1e3:10.3f} | {legacy_time*1e3:12.3f} | "
            f"{delta_ms:11.3f} | {color}{rel:>11.3%} {verdict:<7}{RESET}|"
        )
        print("+----------------+------------+--------------+-------------+---------------+")

        assert fast_time <= legacy_time * 1.05, (
            f"Streaming mean slower than legacy for {param_name}: "
            f"{fast_time*1e3:.3f} ms vs {legacy_time*1e3:.3f} ms"
        )
        return

    device_str = device
    dtype = torch.float16 if device_str.startswith("cuda") else torch.float32

    attn = _DummyQwen3SelfAttention(QWEN3_HIDDEN_SIZE, device_str, dtype)
    layers = [attn.q_proj, attn.k_proj, attn.v_proj]

    batch_size = 4
    inp = torch.randn(batch_size, QWEN3_HIDDEN_SIZE, device=device_str, dtype=dtype)

    processor = _TestAWQProcessor(QuantizeConfig(quant_method=METHOD.AWQ, format=FORMAT.GEMM, group_size=group_size))

    captured = {}

    def fake_compute_best_scale(
        self,
        _inp,
        w_mean,
        x_mean,
        module2inspect,
        layers_arg,
        fp16_output,
        module_kwargs,
        replay_batch_size=None,
        prepared_forward=None,
        bits=None,
        group_sizes=None,
        formats=None,
        syms=None,
    ):
        assert group_sizes == [self.qcfg.group_size] * len(layers_arg)
        # Per-layer symmetry is resolved and forwarded alongside bits/group_sizes.
        assert syms == [self.qcfg.sym] * len(layers_arg)
        captured["fast"] = w_mean.detach().to(torch.float32).cpu()
        captured["baseline"] = (
            _compute_legacy_w_mean(layers_arg, self.qcfg.group_size).detach().to(torch.float32).cpu()
        )
        return torch.ones_like(w_mean, dtype=w_mean.dtype).detach().cpu(), 0.0

    monkey_patcher = MonkeyPatch()
    monkey_patcher.setattr(AWQProcessor, "_compute_best_scale", fake_compute_best_scale)

    try:
        processor._search_best_scale(
            attn,
            layers[0],
            layers,
            inp,
            module2inspect=attn,
            kwargs={},
        )
    finally:
        monkey_patcher.undo()

    assert "fast" in captured and "baseline" in captured
    if dtype == torch.float32:
        atol = 2e-7
        rtol = 2e-7
    else:
        atol = 5e-4
        rtol = 1e-3
    fast = captured["fast"]
    baseline = captured["baseline"]

    abs_diff = (fast - baseline).abs()
    with torch.no_grad():
        safe_baseline = torch.where(baseline == 0, torch.ones_like(baseline), baseline)
        rel_diff = abs_diff / safe_baseline.abs()

    max_abs_diff = abs_diff.max().item()
    max_rel_diff = rel_diff.max().item()

    header = f"{'Metric':<20}{'Measured':<20}{'Tolerance':<20}"
    separator = "-" * len(header)
    print(f"AWQ weight mean comparison (fast vs baseline) [{param_name}]")
    print(separator)
    print(header)
    print(separator)
    print(f"{'max_abs_diff':<20}{max_abs_diff:<20.6e}{atol:<20.6e}")
    print(f"{'max_rel_diff':<20}{max_rel_diff:<20.6e}{rtol:<20.6e}")
    print(separator)

    assert torch.allclose(fast, baseline, rtol=rtol, atol=atol)

    def _time_it(fn, runs=5, warmup=2):
        for _ in range(warmup):
            fn()
        if device == "cuda":
            torch.cuda.synchronize(device_str)
        start = time.perf_counter()
        for _ in range(runs):
            fn()
        if device == "cuda":
            torch.cuda.synchronize(device_str)
        return (time.perf_counter() - start) / runs

    fast_time = _time_it(lambda: _compute_fast_w_mean(layers, group_size))
    legacy_time = _time_it(lambda: _compute_legacy_w_mean(layers, group_size))

    GREEN = "\033[32m"
    RED = "\033[31m"
    YELLOW = "\033[33m"
    RESET = "\033[0m"

    delta_ms = (fast_time - legacy_time) * 1e3
    rel = (fast_time / legacy_time) if legacy_time > 0 else float("inf")
    if rel <= 1.0:
        color = GREEN
        verdict = "faster"
    elif rel <= 1.05:
        color = YELLOW
        verdict = "≈ parity"
    else:
        color = RED
        verdict = "slower"

    print(f"AWQ weight mean timing [{param_name}]")
    print("+----------------+------------+--------------+-------------+---------------+")
    print("| Metric         | Fast (ms)  | Legacy (ms)  | Delta (ms)  | Relative      |")
    print("+----------------+------------+--------------+-------------+---------------+")
    print(
        f"| runtime        | {fast_time*1e3:10.3f} | {legacy_time*1e3:12.3f} | "
        f"{delta_ms:11.3f} | {color}{rel:>11.3%} {verdict:<7}{RESET}|"
    )
    print("+----------------+------------+--------------+-------------+---------------+")

    assert fast_time <= legacy_time * 1.05, (
        f"Streaming mean slower than legacy for {param_name}: "
        f"{fast_time*1e3:.3f} ms vs {legacy_time*1e3:.3f} ms"
    )


def test_awq_token_rows_replay_rotary_uses_the_retained_rows_positions():
    """Rotary must be rebuilt from the retained rows' real positions (#4176 item 4).

    Attention modules that take ``position_embeddings`` do not accept
    ``position_ids``, so ``_sanitize_kwargs`` drops the replay positions and
    ``_prepare_module_forward`` rebuilt rotary from ``arange(N)``. The retained
    rows' positions were ``[0, 51, 102, ...]``, so rotary was evaluated at
    synthetic offsets and contradicted ``docs/awq-calibration-aggregation.md``.
    """

    class _RecordingRotary(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("inv_freq", torch.zeros(1))
            self.seen = []

        def forward(self, x, position_ids, **kwargs):
            self.seen.append(position_ids.detach().clone())
            return (torch.zeros_like(x), torch.zeros_like(x))

    class _Attention(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(4, 4))

        def forward(self, x, position_embeddings=None, attention_mask=None):
            return x

    class _Root(nn.Module):
        def __init__(self):
            super().__init__()
            self.rotary_emb = _RecordingRotary()

    root = _Root()
    attention = _Attention()
    processor = AWQProcessor(
        tokenizer=None,
        qcfg=AWQConfig(format=FORMAT.GEMM, group_size=4, bits=4),
        calibration=CalibrationConfig(),
        gptq_model=types.SimpleNamespace(rotary_embedding="rotary_emb"),
        model=root,
    )
    doc_len = 1024
    processor.inputs_cache = types.SimpleNamespace(
        attention_masks=[None],
        position_ids=[torch.arange(doc_len).unsqueeze(0)],
        layer_input_kwargs=[{}],
    )

    # Rows 0, 51 and 102 of one long document were retained.
    retained = [0, 51, 102]
    replay = processor._token_row_replay_kwargs(
        [torch.zeros(1, len(retained), 4)],
        [0],
        [(0, row) for row in retained],
        torch.float32,
    )
    assert replay["position_ids"].tolist() == [retained]

    sanitized = processor._sanitize_kwargs(replay, attention)
    assert "position_ids" not in sanitized
    processor._prepare_module_forward(
        torch.zeros(1, len(retained), 4), attention, sanitized
    )

    assert root.rotary_emb.seen, "rotary was never called"
    assert root.rotary_emb.seen[-1].tolist() == [retained], (
        "rotary was rebuilt from synthetic arange positions instead of the "
        "retained rows' real positions"
    )


def test_awq_best_scale_all_nan_losses_raise_scale_group_error():
    """An all-NaN grid must take the fallback contract, not a bare Exception (#4176 item 5)."""

    processor = _make_scale_search_processor(sym=True, chunked=True)
    linear = _NaNLinear(8, 4, bias=False, dtype=torch.float32)
    linear.weight.requires_grad_(False)
    x = torch.randn(5, 8, dtype=torch.float32)
    fp16_output = torch.zeros(5, 4, dtype=torch.float32)

    with pytest.raises(_AWQScaleGroupError) as excinfo:
        processor._compute_best_scale(
            x,
            torch.linspace(0.2, 1.4, 8),
            torch.linspace(1.6, 0.3, 8),
            linear,
            [linear],
            fp16_output,
            {},
            replay_batch_size=2,
            prepared_forward=(x, {}),
        )

    message = str(excinfo.value)
    assert "_NaNLinear" in message
    assert "no finite reconstruction loss" in message


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_awq_activation_mean_reduces_without_explicit_fp32_tile(device, dtype):
    from gptqmodel_torch.awq_search import activation_mean

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    class WidenedTiles(torch.utils._python_dispatch.TorchDispatchMode):
        def __init__(self):
            self.copies = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if (
                func.overloadpacket in (torch.ops.aten.to, torch.ops.aten._to_copy)
                and isinstance(result, torch.Tensor)
                and result.ndim == 2
                and result.dtype == torch.float32
            ):
                self.copies += 1
            return result

    gen = torch.Generator(device=device).manual_seed(4212)
    values = torch.randn(99, 64, device=device, dtype=dtype, generator=gen)
    expected = values.double().abs_().mean(dim=0).to(dtype)
    with WidenedTiles() as probe:
        result = activation_mean(values, 31)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    assert probe.copies == 0


@torch.inference_mode()
def test_awq_host_master_replays_without_new_cuda_weight_storage():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(732)
    processor = _make_scale_search_processor(sym=True, chunked=True)
    linear = nn.Linear(128, 128, device="cuda", dtype=torch.float16, bias=False).eval()
    original = linear.weight.detach().cpu()
    x = torch.randn(5, 128, device="cuda", dtype=torch.float16)
    w_mean = original.float().abs().mean(0).cuda()
    x_mean = x.float().abs().mean(0)
    args = (x, w_mean, x_mean, linear, [linear], linear(x), {})
    kwargs = {"replay_batch_size": 2, "prepared_forward": (x, {})}

    processor.max_chunk_memory = original.nbytes
    resident_scales, resident_loss = processor._compute_best_scale(*args, **kwargs)

    class CUDAMasterCopies(torch.utils._python_dispatch.TorchDispatchMode):
        def __init__(self):
            self.copies = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if (
                func.overloadpacket in (torch.ops.aten.to, torch.ops.aten._to_copy)
                and isinstance(result, torch.Tensor)
                and result.shape == original.shape
                and result.dtype == args[0].dtype == original.dtype
                and result.device.type == "cuda"
                and result.data_ptr() != args[0].data_ptr()
            ):
                self.copies += 1
            return result

    processor.max_chunk_memory = original.nbytes // 2
    with CUDAMasterCopies() as probe:
        host_scales, host_loss = processor._compute_best_scale(*args, **kwargs)

    torch.testing.assert_close(host_scales, resident_scales, rtol=0, atol=0)
    assert host_loss == resident_loss
    torch.testing.assert_close(linear.weight.cpu(), original, rtol=0, atol=0)
    assert probe.copies == 0
