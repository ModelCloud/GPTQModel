# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import argparse
import itertools
import math
import os
import sys
from collections.abc import Iterable
from copy import deepcopy
from dataclasses import dataclass, fields
from functools import reduce
from pathlib import Path

from tokenicer.chat_template import Template


_ROOT = Path(__file__).resolve().parents[2]
_CUTLASS_EXT_DIR = _ROOT / "gptqmodel_ext" / "cutlass_extensions"

_CUTLASS_ROOT = os.environ.get("GPTQMODEL_CUTLASS_DIR")
if _CUTLASS_ROOT is not None:
    _CUTLASS_ROOT = Path(_CUTLASS_ROOT)
else:
    _CUTLASS_ROOT = _ROOT / "cutlass"

_CUTLASS_PYTHON_DIR = _CUTLASS_ROOT / "python"


def _prepend_sys_path(path: Path) -> None:
    path_text = str(path)
    if path_text in sys.path:
        sys.path.remove(path_text)
    sys.path.insert(0, path_text)


def _cutlass_python_bindings_present(path: Path) -> bool:
    return (
        (path / "cutlass_library.py").is_file()
        or (path / "cutlass_library" / "__init__.py").is_file()
    )


_prepend_sys_path(_CUTLASS_EXT_DIR)
if _cutlass_python_bindings_present(_CUTLASS_PYTHON_DIR):
    _prepend_sys_path(_CUTLASS_PYTHON_DIR)
else:
    raise RuntimeError(
        "CUTLASS python bindings not found under "
        f"`{_CUTLASS_PYTHON_DIR}`. Set GPTQMODEL_CUTLASS_DIR to a valid CUTLASS checkout."
    )

from vllm_cutlass_library_extension import (  # noqa: E402
    DataType,
    EpilogueScheduleTag,
    EpilogueScheduleType,
    MixedInputKernelScheduleType,
    TileSchedulerTag,
    TileSchedulerType,
    VLLMDataType,
    VLLMDataTypeNames,
    VLLMDataTypeSize,
    VLLMDataTypeTag,
    VLLMDataTypeTorchDataTypeTag,
    VLLMDataTypeVLLMScalarTypeTag,
    VLLMKernelScheduleTag,
)


#
#   Generator templating
#

DISPATCH_TEMPLATE = """
#include "machete_mm_launcher.cuh"

namespace machete {

{% for impl_config in impl_configs %}
{% for s in impl_config.schedules %}
extern torch::Tensor impl_{{ impl_config.type_sig }}_sch_{{ s.signature }}(MMArgs);
{%- endfor %}

torch::Tensor mm_dispatch_{{ impl_config.type_sig }}(MMArgs args) {
  [[maybe_unused]] auto M = args.A.size(0);
  [[maybe_unused]] auto N = args.B.size(1);
  [[maybe_unused]] auto K = args.A.size(1);
    
  if (!args.maybe_schedule) {
    {%- for option in impl_config.heuristic %}
    {% if option.has_condition %}if ({{ option.condition }})
    {%- else %}else
    {%- endif %}
        return impl_{{ impl_config.type_sig }}_sch_{{ option.signature }}(args);{% endfor %}
  }

  {%- for s in impl_config.schedules %}
  if (*args.maybe_schedule == "{{ s.signature }}")
    return impl_{{ impl_config.type_sig }}_sch_{{ s.signature }}(args);
  {%- endfor %}
  TORCH_CHECK_NOT_IMPLEMENTED(false, "machete_gemm(..) is not implemented for "
                                     "schedule = ", *args.maybe_schedule);
}
{%- endfor %}


static inline std::optional<at::ScalarType> maybe_scalartype(
    std::optional<at::Tensor> const& t) {
    if (!t) {
      return std::nullopt;
    } else {
      return t->scalar_type();
    };
}

torch::Tensor mm_dispatch(MMArgs args) {
  auto out_type = args.maybe_out_type.value_or(args.A.scalar_type());
  auto a_type = args.A.scalar_type();
  auto maybe_g_scales_type = maybe_scalartype(args.maybe_group_scales);
  auto maybe_g_zeros_type = maybe_scalartype(args.maybe_group_zeros);
  auto maybe_ch_scales_type = maybe_scalartype(args.maybe_channel_scales);
  auto maybe_tok_scales_type = maybe_scalartype(args.maybe_token_scales);

  {% for impl_config in impl_configs %}
  if (args.b_type == {{ impl_config.b_scalar }}
      && a_type == {{ impl_config.a_torch }}
      && out_type == {{ impl_config.out_torch }}
      && {% if impl_config.b_group_scale -%}
      maybe_g_scales_type == {{ impl_config.b_group_scale }}
      {%- else %}!maybe_g_scales_type{%endif%}
      && {% if impl_config.b_group_zeropoint -%}
      maybe_g_zeros_type == {{ impl_config.b_group_zeropoint }}
      {%- else %}!maybe_g_zeros_type{%endif%}
      && {% if impl_config.b_channel_scale -%}
      maybe_ch_scales_type == {{ impl_config.b_channel_scale }}
      {%- else %}!maybe_ch_scales_type{%endif%}
      && {% if impl_config.a_token_scale -%}
      maybe_tok_scales_type == {{ impl_config.a_token_scale }}
      {%- else %}!maybe_tok_scales_type{%endif%}
  ) {
      return mm_dispatch_{{ impl_config.type_sig }}(args);
  }
  {%- endfor %}
  
  TORCH_CHECK_NOT_IMPLEMENTED(
    false, "machete_mm(..) is not implemented for "
    "a_type=", args.A.scalar_type(),
    ", b_type=", args.b_type.str(),
    ", out_type=", out_type,
    ", with_group_scale_type=", maybe_g_scales_type
        ? toString(*maybe_g_scales_type) : "None",
    ", with_group_zeropoint_type=", maybe_g_zeros_type
        ? toString(*maybe_g_zeros_type) : "None",
    ", with_channel_scale_type=", maybe_ch_scales_type
        ? toString(*maybe_ch_scales_type) : "None",
    ", with_token_scale_type=", maybe_tok_scales_type
        ? toString(*maybe_tok_scales_type) : "None",
    "; implemented types are: \\n",
    {%- for impl_config in impl_configs %}
    "\\t{{ impl_config.type_option }}\\n",
    {%- endfor %}
    "");
}

std::vector<std::string> supported_schedules_dispatch(
    SupportedSchedulesArgs args) {
    auto out_type = args.maybe_out_type.value_or(args.a_type);
    
    {% for impl_config in impl_configs %}
    if (args.b_type == {{ impl_config.b_scalar }}
        && args.a_type == {{ impl_config.a_torch }}
        && out_type == {{ impl_config.out_torch }}
        && {% if impl_config.b_group_scale -%}
        args.maybe_group_scales_type == {{ impl_config.b_group_scale }}
        {%- else %}!args.maybe_group_scales_type{%endif%}
        && {% if impl_config.b_group_zeropoint -%}
        args.maybe_group_zeros_type == {{ impl_config.b_group_zeropoint }}
        {%- else %}!args.maybe_group_zeros_type{%endif%}
    ) {
        return {
            {%- for s in impl_config.schedules %}
            "{{ s.signature }}"{% if not loop.last %},{% endif %}
            {%- endfor %}
        };
    }
    {%- endfor %}
    
    return {};
};

}; // namespace machete
"""

IMPL_TEMPLATE = """
#include "machete_mm_launcher.cuh"

namespace machete {
    
{% for sch in schedules %}
struct sch_{{ sch.signature }} {
  using TileShapeNM = Shape<{{ sch.tile_shape }}>;
  using ClusterShape = Shape<{{ sch.cluster_shape }}>;
  // TODO: Reimplement
  // using KernelSchedule   = {{ sch.kernel_schedule }};
  using EpilogueSchedule = {{ sch.epilogue_schedule }};
  using TileScheduler    = {{ sch.tile_scheduler }};
  using EpilogueTileType = cutlass::epilogue::collective::EpilogueTileAuto;
};
{% endfor %}
    
{% for impl_config in impl_configs %}
template<typename Sch>
using Kernel_{{ impl_config.type_sig }} = MacheteKernelTemplate<
  {{ impl_config.a }},  // ElementA
  {{ impl_config.b }},  // ElementB
  {{ impl_config.out }},  // ElementD
  {{ impl_config.accumulator }}, // Accumulator
  {{ impl_config.b_group_scale }}, // GroupScaleT
  {{ impl_config.b_group_zeropoint }}, // GroupZeroT
  {{ impl_config.b_channel_scale }}, // ChannelScaleT
  {{ impl_config.a_token_scale }}, // TokenScaleT
  cutlass::gemm::KernelTmaWarpSpecializedCooperative,
  Sch>;

{% for sch in impl_config.schedules %}
torch::Tensor 
impl_{{ impl_config.type_sig }}_sch_{{ sch.signature }}(MMArgs args) {
  return run_impl<Kernel_{{ impl_config.type_sig }}<sch_{{ sch.signature }}>>(args);
}
{%- endfor %}
{%- endfor %}

}; // namespace machete
"""

PREPACK_TEMPLATE = """
#include "machete_prepack_launcher.cuh"

namespace machete {

torch::Tensor prepack_B_dispatch(PrepackBArgs args) {
  auto convert_type = args.maybe_group_scales_type.value_or(args.a_type);
  {%- for t in types %}
  {# Preserve the empty line in the generated source. #}
  if (args.a_type == {{ t.a_torch }}
      && args.b_type.size_bits() == {{ t.b_num_bits }}\x20
      && convert_type == {{ t.convert_torch }}) {
    return prepack_impl<
      PrepackedLayoutBTemplate<
        {{ t.a_tag }}, // ElementA
        {{ t.b_tag }}, // ElementB
        {{ t.convert_tag }}, // ElementConvert
        {{ t.accumulator_tag }}, // Accumulator
        cutlass::layout::ColumnMajor,
        cutlass::gemm::KernelTmaWarpSpecializedCooperative>
    >(args.B); 
  }
  {%- endfor %}
  
  TORCH_CHECK_NOT_IMPLEMENTED(false, 
    "prepack_B_dispatch(..) is not implemented for "
    "atype = ", args.a_type,
    ", b_type = ", args.b_type.str(),
    ", with_group_scales_type= ", args.maybe_group_scales_type ? 
        toString(*args.maybe_group_scales_type) : "None");
}

}; // namespace machete
"""

TmaMI = MixedInputKernelScheduleType.TmaWarpSpecializedCooperative
TmaCoop = EpilogueScheduleType.TmaWarpSpecializedCooperative


@dataclass(frozen=True)
class ScheduleConfig:
    tile_shape_mn: tuple[int, int]
    cluster_shape_mnk: tuple[int, int, int]
    kernel_schedule: MixedInputKernelScheduleType
    epilogue_schedule: EpilogueScheduleType
    tile_scheduler: TileSchedulerType


@dataclass(frozen=True)
class TypeConfig:
    a: DataType
    b: DataType | VLLMDataType
    b_group_scale: DataType
    b_group_zeropoint: DataType
    b_channel_scale: DataType
    a_token_scale: DataType
    out: DataType
    accumulator: DataType


@dataclass(frozen=True)
class PrepackTypeConfig:
    a: DataType
    b_num_bits: int
    convert: DataType
    accumulator: DataType


@dataclass
class ImplConfig:
    types: TypeConfig
    schedules: list[ScheduleConfig]
    heuristic: list[tuple[str | None, ScheduleConfig]]


def generate_sch_sig(schedule_config: ScheduleConfig) -> str:
    tile_shape = (
        f"{schedule_config.tile_shape_mn[0]}x{schedule_config.tile_shape_mn[1]}"
    )
    cluster_shape = (
        f"{schedule_config.cluster_shape_mnk[0]}"
        + f"x{schedule_config.cluster_shape_mnk[1]}"
        + f"x{schedule_config.cluster_shape_mnk[2]}"
    )
    kernel_schedule = VLLMKernelScheduleTag[schedule_config.kernel_schedule].split(
        "::"
    )[-1]
    epilogue_schedule = EpilogueScheduleTag[schedule_config.epilogue_schedule].split(
        "::"
    )[-1]
    tile_scheduler = TileSchedulerTag[schedule_config.tile_scheduler].split("::")[-1]

    return (
        f"{tile_shape}_{cluster_shape}_{kernel_schedule}"
        + f"_{epilogue_schedule}_{tile_scheduler}"
    )


# mostly unique shorter sch_sig
def generate_terse_sch_sig(schedule_config: ScheduleConfig) -> str:
    kernel_terse_names_replace = {
        "KernelTmaWarpSpecializedCooperative": "TmaMI_",
        "TmaWarpSpecializedCooperative_": "TmaCoop_",
        "StreamKScheduler": "streamK",
    }

    sch_sig = generate_sch_sig(schedule_config)
    for orig, terse in kernel_terse_names_replace.items():
        sch_sig = sch_sig.replace(orig, terse)
    return sch_sig


# unique type_name
def generate_type_signature(kernel_types: TypeConfig):
    return str(
        "".join(
            [
                VLLMDataTypeNames[getattr(kernel_types, field.name)]
                for field in fields(TypeConfig)
            ]
        )
    )


def generate_type_option_name(kernel_types: TypeConfig):
    return ", ".join(
        [
            f"{field.name.replace('b_', 'with_') + '_type'}="
            + VLLMDataTypeNames[getattr(kernel_types, field.name)]
            for field in fields(TypeConfig)
        ]
    )


def is_power_of_two(n):
    return (n != 0) and (n & (n - 1) == 0)


def to_cute_constant(value: list[int]):
    def _to_cute_constant(value: int):
        if is_power_of_two(value):
            return f"_{value}"
        else:
            return f"Int<{value}>"

    if isinstance(value, Iterable):
        return [_to_cute_constant(value) for value in value]
    else:
        return _to_cute_constant(value)


def unique_schedules(impl_configs: list[ImplConfig]):
    # Use dict over set for deterministic ordering
    return list(
        {
            sch: None for impl_config in impl_configs for sch in impl_config.schedules
        }.keys()
    )


def unsigned_type_with_bitwidth(num_bits):
    return {
        4: DataType.u4,
        8: DataType.u8,
        16: DataType.u16,
        32: DataType.u32,
        64: DataType.u64,
    }[num_bits]


def _schedule_signature(schedule):
    return {"signature": generate_terse_sch_sig(schedule)}


def _dispatch_context(config):
    types = config.types
    optional_torch_types = {
        name: None if (dtype := getattr(types, name)) == DataType.void else VLLMDataTypeTorchDataTypeTag[dtype]
        for name in ("b_group_scale", "b_group_zeropoint", "b_channel_scale", "a_token_scale")
    }
    return dict(
        type_sig=generate_type_signature(types),
        type_option=generate_type_option_name(types),
        b_scalar=VLLMDataTypeVLLMScalarTypeTag[types.b],
        a_torch=VLLMDataTypeTorchDataTypeTag[types.a],
        out_torch=VLLMDataTypeTorchDataTypeTag[types.out],
        schedules=[_schedule_signature(schedule) for schedule in config.schedules],
        heuristic=[
            dict(has_condition=condition is not None, condition=condition, **_schedule_signature(schedule))
            for condition, schedule in config.heuristic
        ],
        **optional_torch_types,
    )


def _prepack_context(types):
    return {
        "b_num_bits": types.b_num_bits,
        "a_torch": VLLMDataTypeTorchDataTypeTag[types.a],
        "convert_torch": VLLMDataTypeTorchDataTypeTag[types.convert],
        "b_tag": VLLMDataTypeTag[unsigned_type_with_bitwidth(types.b_num_bits)],
        "a_tag": VLLMDataTypeTag[types.a],
        "convert_tag": VLLMDataTypeTag[types.convert],
        "accumulator_tag": VLLMDataTypeTag[types.accumulator],
    }


def _implementation_context(config):
    return dict(
        type_sig=generate_type_signature(config.types),
        schedules=[_schedule_signature(schedule) for schedule in config.schedules],
        **{field.name: VLLMDataTypeTag[getattr(config.types, field.name)] for field in fields(config.types)},
    )


def _implementation_schedule(schedule):
    return dict(
        tile_shape=", ".join(to_cute_constant(schedule.tile_shape_mn)),
        cluster_shape=", ".join(to_cute_constant(schedule.cluster_shape_mnk)),
        kernel_schedule=VLLMKernelScheduleTag[schedule.kernel_schedule],
        epilogue_schedule=EpilogueScheduleTag[schedule.epilogue_schedule],
        tile_scheduler=TileSchedulerTag[schedule.tile_scheduler],
        **_schedule_signature(schedule),
    )


mm_dispatch_template = Template(DISPATCH_TEMPLATE)
mm_impl_template = Template(IMPL_TEMPLATE)
prepack_dispatch_template = Template(PREPACK_TEMPLATE)


def create_sources(impl_configs: list[ImplConfig], num_impl_files=8):
    sources = []

    sources.append(
        (
            "machete_mm_dispatch",
            mm_dispatch_template.render(impl_configs=[_dispatch_context(config) for config in impl_configs]),
        )
    )

    prepack_types = []
    for impl_config in impl_configs:
        convert_type = (
            impl_config.types.a
            if impl_config.types.b_group_scale == DataType.void
            else impl_config.types.b_group_scale
        )
        prepack_types.append(
            PrepackTypeConfig(
                a=impl_config.types.a,
                b_num_bits=VLLMDataTypeSize[impl_config.types.b],
                convert=convert_type,
                accumulator=impl_config.types.accumulator,
            )
        )

    def prepacked_type_key(prepack_type: PrepackTypeConfig):
        # For now, we can just use the first accumulator type seen since
        # the tensor core shapes/layouts don't vary based on accumulator
        # type so we can generate less code this way
        return (prepack_type.a, prepack_type.b_num_bits, prepack_type.convert)

    unique_prepack_types = []
    prepack_types_seen = set()
    for prepack_type in prepack_types:
        key = prepacked_type_key(prepack_type)
        if key not in prepack_types_seen:
            unique_prepack_types.append(prepack_type)
            prepack_types_seen.add(key)

    sources.append(
        (
            "machete_prepack",
            prepack_dispatch_template.render(
                types=[_prepack_context(types) for types in unique_prepack_types],
            ),
        )
    )

    # Split up impls across files
    num_impls = reduce(lambda x, y: x + len(y.schedules), impl_configs, 0)
    num_impls_per_file = math.ceil(num_impls / num_impl_files)

    files_impls: list[list[ImplConfig]] = [[]]

    curr_num_impls_assigned = 0
    curr_impl_in_file = 0
    curr_impl_configs = deepcopy(list(reversed(impl_configs)))

    while curr_num_impls_assigned < num_impls:
        room_left_in_file = num_impls_per_file - curr_impl_in_file
        if room_left_in_file == 0:
            files_impls.append([])
            room_left_in_file = num_impls_per_file
            curr_impl_in_file = 0

        curr_ic = curr_impl_configs[-1]
        if len(curr_ic.schedules) >= room_left_in_file:
            # Break apart the current impl config
            tmp_ic = deepcopy(curr_ic)
            tmp_ic.schedules = curr_ic.schedules[:room_left_in_file]
            curr_ic.schedules = curr_ic.schedules[room_left_in_file:]
            files_impls[-1].append(tmp_ic)
        else:
            files_impls[-1].append(curr_ic)
            curr_impl_configs.pop()
        curr_num_impls_assigned += len(files_impls[-1][-1].schedules)
        curr_impl_in_file += len(files_impls[-1][-1].schedules)

    for part, file_impls in enumerate(files_impls):
        sources.append(
            (
                f"machete_mm_impl_part{part + 1}",
                mm_impl_template.render(
                    impl_configs=[_implementation_context(config) for config in file_impls],
                    schedules=[_implementation_schedule(schedule) for schedule in unique_schedules(file_impls)],
                ),
            )
        )

    return sources


def _default_output_dir() -> Path:
    configured = os.environ.get("GPTQMODEL_CACHE_DIR")
    if configured:
        cache_root = Path(configured).expanduser()
    else:
        xdg_cache_home = os.environ.get("XDG_CACHE_HOME")
        cache_root = (
            Path(xdg_cache_home).expanduser() / "gptqmodel"
            if xdg_cache_home
            else Path.home() / ".cache" / "gptqmodel"
        )
    return cache_root / "machete" / "generated" / "manual"


def generate(output_dir: str | os.PathLike[str] | None = None):
    # See csrc/quantization/machete/Readme.md, the Codegeneration for more info
    # about how this works
    sch_common_params = dict(
        kernel_schedule=TmaMI,
        epilogue_schedule=TmaCoop,
        tile_scheduler=TileSchedulerType.StreamK,
    )

    # Stored as "condition": ((tile_shape_mn), (cluster_shape_mnk))
    default_tile_heuristic_config = {
        #### M = 257+
        "M > 256 && K <= 16384 && N <= 4096": ((128, 128), (2, 1, 1)),
        "M > 256": ((128, 256), (2, 1, 1)),
        #### M = 129-256
        "M > 128 && K <= 4096 && N <= 4096": ((128, 64), (2, 1, 1)),
        "M > 128 && K <= 8192 && N <= 8192": ((128, 128), (2, 1, 1)),
        "M > 128": ((128, 256), (2, 1, 1)),
        #### M = 65-128
        "M > 64 && K <= 4069 && N <= 4069": ((128, 32), (2, 1, 1)),
        "M > 64 && K <= 4069 && N <= 8192": ((128, 64), (2, 1, 1)),
        "M > 64 && K >= 8192 && N >= 12288": ((256, 128), (2, 1, 1)),
        "M > 64": ((128, 128), (2, 1, 1)),
        #### M = 33-64
        "M > 32 && K <= 6144 && N <= 6144": ((128, 16), (1, 1, 1)),
        "M > 32 && K >= 16384 && N >= 12288": ((256, 64), (2, 1, 1)),
        "M > 32": ((128, 64), (2, 1, 1)),
        #### M = 17-32
        "M > 16 && K <= 12288 && N <= 8192": ((128, 32), (2, 1, 1)),
        "M > 16": ((256, 32), (2, 1, 1)),
        #### M = 1-16
        "N >= 26624": ((256, 16), (1, 1, 1)),
        None: ((128, 16), (1, 1, 1)),
    }

    # For now we use the same heuristic for all types
    # Heuristic is currently tuned for H100s
    default_heuristic = [
        (cond, ScheduleConfig(*tile_config, **sch_common_params))  # type: ignore
        for cond, tile_config in default_tile_heuristic_config.items()
    ]

    def get_unique_schedules(heuristic: dict[str, ScheduleConfig]):
        # Do not use schedules = list(set(...)) because we need to make sure
        # the output list is deterministic; otherwise the generated kernel file
        # will be non-deterministic and causes ccache miss.
        schedules = []
        for _, schedule_config in heuristic:
            if schedule_config not in schedules:
                schedules.append(schedule_config)
        return schedules

    impl_configs = []

    # ``out`` is the epilogue's output element type. The 16-bit images round the
    # fp32 accumulator in the CUTLASS epilogue, so a bias added afterwards to
    # the narrowed tensor double-rounds every row and turns a pre-bias partial
    # sum above 65504 into inf even when the biased result is finite (#5725).
    # A biased layer therefore asks for the fp32 image and finishes with
    # ``(out + bias.float()).to(activation_dtype)``: one rounding, after the
    # complete reduction. Bias-free layers keep the 16-bit image.
    GPTQ_kernel_type_configs = list(
        TypeConfig(
            a=a,
            b=b,
            b_group_scale=a,
            b_group_zeropoint=DataType.void,
            b_channel_scale=DataType.void,
            a_token_scale=DataType.void,
            out=out,
            accumulator=DataType.f32,
        )
        for b in (VLLMDataType.u4b8, VLLMDataType.u8b128)
        for a in (DataType.f16, DataType.bf16)
        for out in (a, DataType.f32)
    )

    impl_configs += [
        ImplConfig(x[0], x[1], x[2])
        for x in zip(
            GPTQ_kernel_type_configs,
            itertools.repeat(get_unique_schedules(default_heuristic)),
            itertools.repeat(default_heuristic),
        )
    ]

    AWQ_kernel_type_configs = list(
        TypeConfig(
            a=a,
            b=b,
            b_group_scale=a,
            b_group_zeropoint=a,
            b_channel_scale=DataType.void,
            a_token_scale=DataType.void,
            out=out,
            accumulator=DataType.f32,
        )
        for b in (DataType.u4, DataType.u8)
        for a in (DataType.f16, DataType.bf16)
        for out in (a, DataType.f32)
    )

    impl_configs += [
        ImplConfig(x[0], x[1], x[2])
        for x in zip(
            AWQ_kernel_type_configs,
            itertools.repeat(get_unique_schedules(default_heuristic)),
            itertools.repeat(default_heuristic),
        )
    ]

    # TODO: Support W4A8 when ready
    # # Stored as "condition": ((tile_shape_mn), (cluster_shape_mnk))
    # # TODO (LucasWilkinson): Further tuning required
    # qqq_tile_heuristic_config = {
    #     #### M = 257+
    #     # ((128, 256), (2, 1, 1)) Broken for QQQ types
    #     # TODO (LucasWilkinson): Investigate further
    #     # "M > 256 && K <= 16384 && N <= 4096": ((128, 128), (2, 1, 1)),
    #     # "M > 256": ((128, 256), (2, 1, 1)),
    #     "M > 256": ((128, 128), (2, 1, 1)),
    #     #### M = 129-256
    #     "M > 128 && K <= 4096 && N <= 4096": ((128, 64), (2, 1, 1)),
    #     "M > 128 && K <= 8192 && N <= 8192": ((128, 128), (2, 1, 1)),
    #     # ((128, 256), (2, 1, 1)) Broken for QQQ types
    #     # TODO (LucasWilkinson): Investigate further
    #     # "M > 128": ((128, 256), (2, 1, 1)),
    #     "M > 128": ((128, 128), (2, 1, 1)),
    #     #### M = 65-128
    #     "M > 64 && K <= 4069 && N <= 4069": ((128, 32), (2, 1, 1)),
    #     "M > 64 && K <= 4069 && N <= 8192": ((128, 64), (2, 1, 1)),
    #     "M > 64 && K >= 8192 && N >= 12288": ((256, 128), (2, 1, 1)),
    #     "M > 64": ((128, 128), (2, 1, 1)),
    #     #### M = 33-64
    #     "M > 32 && K <= 6144 && N <= 6144": ((128, 16), (1, 1, 1)),
    #     # Broken for QQQ types
    #     # TODO (LucasWilkinson): Investigate further
    #     #"M > 32 && K >= 16384 && N >= 12288": ((256, 64), (2, 1, 1)),
    #     "M > 32": ((128, 64), (2, 1, 1)),
    #     #### M = 17-32
    #     "M > 16 && K <= 12288 && N <= 8192": ((128, 32), (2, 1, 1)),
    #     "M > 16": ((256, 32), (2, 1, 1)),
    #     #### M = 1-16
    #     "N >= 26624": ((256, 16), (1, 1, 1)),
    #     None: ((128, 16), (1, 1, 1)),
    # }

    # # For now we use the same heuristic for all types
    # # Heuristic is currently tuned for H100s
    # qqq_heuristic = [
    #     (cond, ScheduleConfig(*tile_config,
    #                           **sch_common_params))  # type: ignore
    #     for cond, tile_config in qqq_tile_heuristic_config.items()
    # ]

    # QQQ_kernel_types = [
    #     *(TypeConfig(
    #         a=DataType.s8,
    #         b=VLLMDataType.u4b8,
    #         b_group_scale=b_group_scale,
    #         b_group_zeropoint=DataType.void,
    #         b_channel_scale=DataType.f32,
    #         a_token_scale=DataType.f32,
    #         out=DataType.f16,
    #         accumulator=DataType.s32,
    #     ) for b_group_scale in (DataType.f16, DataType.void)),
    #     *(TypeConfig(
    #         a=DataType.e4m3,
    #         b=VLLMDataType.u4b8,
    #         b_group_scale=b_group_scale,
    #         b_group_zeropoint=DataType.void,
    #         b_channel_scale=DataType.f32,
    #         a_token_scale=DataType.f32,
    #         out=DataType.f16,
    #         accumulator=DataType.f32,
    #     ) for b_group_scale in (DataType.f16, DataType.void)),
    # ]

    # impl_configs += [
    #     ImplConfig(x[0], x[1], x[2])
    #     for x in zip(QQQ_kernel_types,
    #                  itertools.repeat(get_unique_schedules(qqq_heuristic)),
    #                  itertools.repeat(qqq_heuristic))
    # ]

    if output_dir is None:
        output_path = _default_output_dir()
    else:
        output_path = Path(output_dir).expanduser()
    if output_path.exists():
        if not output_path.is_dir():
            raise RuntimeError(f"Machete output path is not a directory: `{output_path}`.")
        if any(output_path.iterdir()):
            raise RuntimeError(f"Machete output directory must be empty: `{output_path}`.")
    else:
        output_path.mkdir(parents=True)

    # Render each group of configurations into separate files
    for filename, code in create_sources(impl_configs):
        filepath = output_path / f"{filename}.cu"
        with filepath.open("w", encoding="utf-8") as output_file:
            output_file.write(code)
        print(f"Rendered template to {filepath}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Machete CUDA source files.")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    generate(args.output_dir)
