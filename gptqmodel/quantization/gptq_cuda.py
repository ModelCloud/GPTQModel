"""Optional native CUDA block update for GPTQ's 128-column path."""

from pathlib import Path

import torch

from gptqmodel.utils.cpp import (
    TorchOpsJitExtension,
    default_jit_cflags,
    default_jit_cuda_cflags,
    default_torch_ops_build_root,
    jit_disable_fma_contraction_flag,
)


def _sources() -> list[str]:
    root = Path(__file__).resolve().parents[2] / "gptqmodel_ext" / "gptq_block"
    return [str(root / "gptq_block.cpp"), str(root / "gptq_block.cu")]


_EXTENSION = TorchOpsJitExtension(
    name="gptqmodel_gptq_block_ops",
    namespace="gptqmodel_gptq_block",
    required_ops=("block_update",),
    sources=_sources,
    build_root_env="GPTQMODEL_GPTQ_BLOCK_BUILD_ROOT",
    default_build_root=lambda: default_torch_ops_build_root("gptq_block"),
    display_name="GPTQ block update",
    extra_cflags=default_jit_cflags(),
    extra_cuda_cflags=lambda: default_jit_cuda_cflags(include_lineinfo=True)
    + [jit_disable_fma_contraction_flag()],
    force_rebuild_env="GPTQMODEL_GPTQ_BLOCK_FORCE_REBUILD",
    verbose_env="GPTQMODEL_EXT_VERBOSE",
    requires_cuda=True,
    python_abi_dependent=False,
    stage_hip_sources=True,
)


def block_update_available() -> bool:
    """Build and load on first use, returning False when CUDA compilation fails."""
    return _EXTENSION.load()


def gptq_block_update(
    work: torch.Tensor,
    hinv: torch.Tensor,
    scale: torch.Tensor,
    zero: torch.Tensor,
    column_group: torch.Tensor,
    code_lo: torch.Tensor | None,
    code_hi: torch.Tensor | None,
    quantized: torch.Tensor,
    errors: torch.Tensor,
    losses: torch.Tensor,
    maxq: int,
) -> None:
    """Run the fused 128-column block update.

    ``code_lo``/``code_hi`` are the optional inclusive integer code range per
    ``(group, row)`` that keeps each reconstruction inside the destination
    dtype's finite range. Their rows must be contiguous; each bound may use
    its own outer stride. Passing both as ``None`` keeps the natural
    ``[0, maxq]`` grid exactly as before.

    ``quantized`` may alias ``work``. The kernel keeps each lane's current
    value in registers and suppresses its trailing work store when the output
    aliases the input, so GPTQ can write quantized columns back into its
    working weight without a second full-projection buffer.
    """

    _EXTENSION.op("block_update")(
        work, hinv, scale, zero, column_group, code_lo, code_hi,
        quantized, errors, losses, maxq,
    )
