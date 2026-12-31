<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# AWQ packed layout

AWQ checkpoints store `qweight` and `qzeros` packed along the **output**
dimension: one 32-bit word holds `32 / bits` consecutive output columns. The
bit order inside a word is not the same for every width. The classic INT4
layout interleaves the eight lanes as `[0, 2, 4, 6, 1, 3, 5, 7]` so that a
4-bit kernel can load a column pair with one shift. Every other width — 8-bit
in particular — is a plain little-endian stream, where lane `i` is output
column `i`.

Readers that consume the checkpoint must therefore know two things:

1. which width the checkpoint uses, and
2. whether that width carries the INT4 interleave.

Marlin and Machete then apply their own kernel-layout permutation on top of the
natural columns. An extra "undo" of the INT4 interleave for 8-bit input swaps
columns 1 and 2 inside every word and silently corrupts both weights and zero
points.

## Reader flow

The dequantizer and the Marlin/Machete repack share the same rule. Only the
4-bit path undoes the AWQ interleave; 8-bit input is already in natural order.
Widths outside 4 and 8 fail closed.

```mermaid
flowchart TD
    A["AWQ checkpoint<br/>qweight, qzeros, scales"] --> B{"bits from config"}
    B -->|"4"| C["unpack contiguous words<br/>lane i to column i"]
    B -->|"8"| C
    B -->|"other"| X["raise: unsupported AWQ width"]:::fail
    C --> D{"bits == 4 ?"}
    D -->|"yes"| E["reverse AWQ interleave<br/>AWQ_REVERSE_ORDER"]
    D -->|"no, 8-bit"| F["identity<br/>natural order"]
    E --> G["dense weight<br/>out_features x in_features"]
    F --> G

    classDef fail fill:#ffdddd,stroke:#cc0000,color:#660000
```

## Marlin and Machete repack

`awq_marlin_repack` and `awq_to_marlin_zero_points` read a packed AWQ word and
write the Marlin tile layout. `AwqMacheteLinear` and `AwqSwordfishLinear` do
the equivalent un-interleave during post-init repack, using
`_awq_undo_interleave_order` with `repack_awq_packed_to_gptq` in bounded 4 MiB
tiles (no full `[K, N]` code matrix) before `machete_prepack_B` /
`swordfish_prepack_B`. The Machete wrapper keeps the natural 8-bit lane order;
the Swordfish wrapper preserves its historical `[0, 2, 1, 3]` 8-bit undo order
so only the scratch memory changes.

```mermaid
flowchart LR
    A["packed AWQ word<br/>K x N/pack"] --> B{"num_bits == 4 ?"}
    B -->|"yes"| C["undo AWQ interleave<br/>0,4,1,5,2,6,3,7"]
    B -->|"no, 8-bit"| D["identity lane index"]
    C --> E["Marlin / Machete layout<br/>permutation"]
    D --> E
    E --> F["quantized MMA"]

    classDef fail fill:#ffdddd,stroke:#cc0000,color:#660000
```

The Marlin zero-point path is the same decision, then `marlin_zero_points`
applies the Marlin permutation. Skipping the 8-bit undo leaves the natural
column order that `marlin_zero_points` expects.

`unpack_reorder_pack` requests INT32 codes with the reverse extraction offsets
already folded into the shift table. The unpacked codes therefore arrive in
natural column order without a separate `reverse_awq_order` column gather or
post-unpack mask plane, and `pack_exllama` shifts one INT32 lane at a time.
See [AWQ packing, affine rounding and repack scratch](kernel-scratch-lifecycle.md#awq-packing-affine-rounding-and-repack-scratch).

## Before and after

| Reader | Old behaviour | New behaviour |
| --- | --- | --- |
| `awq_to_marlin_zero_points` (`gptqmodel/utils/marlin.py:1124-1133` on main) | applied `argsort([0,2,1,3])` for 8-bit | undoes only the 4-bit interleave |
| `awq_marlin_repack_kernel` (`gptqmodel_ext/marlin/awq_marlin_repack.cu:99-105` on main) | `undo_pack[4] = {0,2,1,3}` for every non-4-bit width | lane index stays natural for 8-bit |
| `_undo_awq_interleave` (`gptqmodel/nn_modules/qlinear/machete_awq.py:35-45` on main) | permuted 8-bit with `[0,2,1,3]` | returns 8-bit input unchanged |
| `convert_awq_file` (`gptqmodel/utils/model_dequant.py:1569-1572` on main) | `bits = 4` and generic `unpack_cols`, no `AWQ_REVERSE_ORDER` | reads `bits` from the quantization config and uses `unpack_awq` + `reverse_awq_order` |

## 8-bit lane order and vLLM

Two consumers disagree about the 8-bit lane order, and neither reports a
problem:

- GPT-QModel's 8-bit packer (`pack_awq`) and readers (`_unpack_columnwise`,
  `dequantize_gemm`) use natural order: lane `i` of a 32-bit word is output
  column `i`.
- vLLM's `awq_marlin` repack (`awq_marlin_repack.cu`, `undo_pack[4] =
  {0, 2, 1, 3}` in both 0.11 and 0.33) and AutoAWQ undo a `[0, 2, 1, 3]`
  interleave for every non-4-bit width, which swaps lanes 1 and 2.

Decision for this change: **natural order stays canonical for GPT-QModel**, and
an 8-bit AWQ export logs a warning that the checkpoint is not
`awq_marlin`-loadable. The alternative — writing the `[0, 2, 1, 3]` interleave
and undoing it in every GPT-QModel reader — was rejected because:

1. It would change the meaning of every 8-bit AWQ checkpoint published since
   #3993, with no version marker to tell the two layouts apart.
2. The `awq_marlin` side of that decision lives in a compiled extension
   (`gptqmodel_ext/marlin/awq_marlin_repack.cu`), so flipping the canonical
   order cannot be validated without rebuilding and re-qualifying that kernel
   on every supported architecture.

The warning is emitted by `hf_compat_warnings` in
`gptqmodel/models/writer.py`, and the same function reports a quantized
`lm_head`. See the [checkpoint compatibility](checkpoint-compat.md) page for the
full contract.

Measured with an independent FP64 oracle (`out_features=64`, `in_features=128`,
`group_size=32`, 8-bit codes, maximum absolute weight error):

| Decode | Error vs FP64 oracle |
| --- | --- |
| natural order (GPT-QModel) | 4.12e-07 |
| vLLM `[0, 2, 1, 3]` order | 8.42 |

## Contracts

- `bits` is read from `quantization_config["bits"]`; a missing key keeps the
  historical 4-bit default.
- 4-bit checkpoints keep their existing interleave and numeric behaviour.
- 8-bit `qweight`/`qzeros` are decoded in natural column order.
- An unsupported width raises instead of guessing a layout.
- `dequantize_model` passes the checkpoint's quantization config into
  `convert_awq_file`, so the width is never hardcoded.
- 8-bit `qweight`/`qzeros` are written in natural lane order and are not
  vLLM-`awq_marlin`-compatible; saving one logs that limitation.

## Validation

- `tests/kernels/test_awq_machete_marlin.py::test_awq_marlin_zero_points_8bit_keeps_natural_column_order`
- `tests/kernels/test_awq_machete_marlin.py::test_machete_undo_awq_interleave_8bit_is_identity`
- `tests/kernels/test_awq_machete_marlin.py::test_awq_marlin_cuda_8bit_matches_dense_reference`
- `tests/test_model_dequant_fp8.py::test_convert_awq_file_4bit_restores_natural_column_order`
- `tests/test_model_dequant_fp8.py::test_convert_awq_file_reads_8bit_from_config`
- `tests/test_model_dequant_fp8.py::test_dequantize_model_awq_8bit_uses_config_bits`

Measured on RTX 4090 (SM 8.9): an 8-bit Marlin layer with `K=512`, `N=256`,
`group_size=128` moved from max error `3.306` to `4.88e-4` against a dense
Torch oracle. On CPU, a 64x16 AWQ GEMM shard moved from max error `0.2748` to
exact equality for 4-bit, and 8-bit dequantization no longer crashes on the
hardcoded width.

Introduced in [PR #3993](https://github.com/ModelCloud/GPTQModel/pull/3993) for
[issue #3974](https://github.com/ModelCloud/GPTQModel/issues/3974).

## Classic field selection

`pack_awq_columns` applies the lane order while reading a strided input slice.
The previous packer built a complete masked matrix and a complete
interleaved matrix before reducing either to packed words.

```mermaid
flowchart LR
    A["pack_awq_columns"] --> B["Select the ordered input lane"]
    B --> C["Mask and shift just that lane"]
    C --> D["OR into the output words"]
    D --> E["Return the same packed layout"]
```

Each iteration copies one strided lane into a reusable owned INT32 buffer,
masks and shifts it in place, and ORs it into the output words before reusing
the buffer for the next lane. The generic
2..8-bit `_pack_contiguous` stream reads full 32-code blocks through an
`as_strided` view and copies one word-sized INT32 field per packed word, plus
a bounded 32-column tail for a partial block. `quantize_awq_weight` asks the
affine rounder for a `uint8` code plane (every code is in `[0, 255]`) and
passes that view directly to `pack_awq`, so packing casts only the fields or
lanes it writes rather than a full INT32 or FP16 code plane. See
[AWQ packing, affine rounding and repack scratch](kernel-scratch-lifecycle.md#awq-packing-affine-rounding-and-repack-scratch)
and [AWQ quantization uint8 code plane](kernel-scratch-lifecycle.md#awq-quantization-uint8-code-plane).

## Bounded pack and repack scratch

`_pack_contiguous` uses a direct lane path when 2-bit or 4-bit input widths
tile a 32-bit word exactly: one output-sized word plane is built one lane at a
time, without the full `blocks x bits` word plane. `pack_exllama` chunks INT4
weight and zero lanes into 4 MiB row tiles and packs 2/8-bit group rows
directly with a bounded tail. `unpack_reorder_pack` transposes 2/4/8-bit
packed words lane by lane without materializing a full INT32 code plane, and
chunks generic 3/5/6/7-bit widths within a 16 MiB row budget. The packed bytes
and public signatures stay identical, and the forward dequantize path is
unchanged. See
[AWQ bounded pack and repack scratch](kernel-scratch-lifecycle.md#awq-bounded-pack-and-repack-scratch).
