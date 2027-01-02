# Torch INT8 checkpoint lifecycle and group-preserving layout

`TorchInt8Linear` accepts an 8-bit GPTQ checkpoint. Its persistent source is
`qweight`, `qzeros`, `scales`, and `g_idx` (plus optional `bias`). The CPU INT8
runtime is a derived, non-persistent layout. The source cannot be discarded
after `post_init`: GPT-QModel's save writer collects persistent buffers and must
reproduce the original GPTQ checkpoint.

## The problem with one scale per output channel

The original CPU INT8 kernel re-quantized the decoded checkpoint matrix to a
single symmetric scale per output channel:

```
channel_scale[n] = max_k |W[k, n]| / 127
code[k, n]       = round(W[k, n] / channel_scale[n])
```

A GPTQ checkpoint is **group-quantized**: `scales[g_idx[k], n]` may legitimately
differ by orders of magnitude across the groups that touch one output channel.
A per-channel scale must cover the largest group, so every code in a smaller
group truncates toward zero. When two groups differ by 1024x, the whole small
group rounds to `0` and its contribution to the matmul disappears.

Measured on `model.layers.0.mlp.gate_proj` of an 8-bit Qwen2.5-0.5B GPTQ
checkpoint (group 128, 7 groups): the per-channel requantization changed the
weight matrix by **7.9e-3** relative, while the group-preserving layout below is
**bit-exact** against the checkpoint decode. The kernel's own arithmetic error
against the fp64 checkpoint decode is `2.1e-4` — the same as `BACKEND.TORCH`.

## The new flow

```mermaid
flowchart TD
    A["GPTQ qweight, qzeros, scales, g_idx"] --> B["TorchInt8Linear.load_state_dict"]
    B --> C["persistent GPTQ source buffers"]
    C --> D["TorchInt8Linear.post_init"]
    D --> T["transform_cpu"]
    T --> E{"one g_idx entry per input channel?"}
    E -->|no| X["NotImplementedError: padding-aware metadata required"]
    E -->|yes| F["decode codes and zeros; no FP32 matrix needed"]
    F --> P["_normalize_g_idx: negative entries resolve to the last group; group counts + stable sort"]
    P --> G["_write_group_buffers: code-128 residuals, per-group scale, optional offset, input permutation"]
    G --> H["_bind_int8_runtime: Int8PackedModule aliases the buffers"]
    H --> I["_fused_op_forward"]
    I --> R["_refresh_int8_runtime"]
    R --> Q{"source signature matches?"}
    Q -->|yes| O["Int8PackedModule.forward: one kernel launch per group, FP32 reduction, one output rounding"]
    Q -->|no| T
    C --> S["get_state_dict_for_save"]
    S --> V["serialize original GPTQ buffers"]
    V --> B
    M["source edit, load, move, or clear_weight_cache"] --> I
    classDef failure fill:#ffe8e8,stroke:#b30000,color:#111
    class X failure
```

| Mechanism | Before | After |
| --- | --- | --- |
| Runtime numerics | Per-output-channel symmetric requantization of the decoded matrix (`_requantize_to_int8`) | The checkpoint's own `code` and per-group `scales`, repacked without re-quantizing |
| Buffer names | `int8_weight_nk` `[N, K]`, `int8_channel_scale` `[N]` | `int8_weight_gnk` (dense `[G, N, W]` when every group shares one aligned width, else one flat buffer with per-group panels), `int8_group_offsets` `[G+1]` for the flat layout, `int8_group_scale` `[G, N]`, optional `int8_group_offset` `[G, N]`, `int8_input_perm` `[K]` |
| Zero points | Folded into the per-channel scale by construction | Stored as the signed residual `code - 128`; an asymmetric checkpoint keeps a per-group additive offset, symmetric checkpoints store none |
| Activation order | Input order | Channels are sorted into group order once (`int8_input_perm`); the executor permutes activations, which is exact for integer-coded dot products |
| Ragged groups | Not representable | Each group is padded only to its own kernel-aligned width and executed with zero pad columns; an empty group stores no panel and launches no kernel |
| Matmul | One `aten::_weight_int8pack_mm` call | One call per group for symmetric sources; asymmetric groups apply the zero point before the reduction (bounded decode), then FP32 accumulation, one output rounding and one bias epilogue |
| Fusion | Concatenated `[N, K]` codes on the output axis | Concatenated dense `[G, N, W]` codes and `[G, N]` metadata on the output axis; sources must share `int8_input_perm`, and a source using the flat per-group-width layout is not fused |

### Group layout selection

```mermaid
flowchart TD
    A["transform_cpu: _group_layout(g_idx)"] --> B["_group_panel_widths: align each group; empty group width 0"]
    B --> C{"one aligned width for every group?"}
    C -->|yes| D["dense int8_weight_gnk [G, N, W]"]
    C -->|no| E["flat int8_weight_gnk + int8_group_offsets [G+1]"]
    D --> F["Int8PackedModule: one dense panel per group"]
    E --> G["Int8PackedModule: one flat panel per nonempty group"]
    F --> I["aten::_weight_int8pack_mm per nonempty group"]
    G --> I
    G -.-> H["width 0 group: no panel, no kernel launch"]
```

Before #5824 every group was padded to
`_align_int8_group_width(max(group_lengths))`, so a short or empty group owned
the widest group's panel. The flat layout stores `sum(out_features *
align(length_g))` bytes instead, and `Int8PackedModule` reads each panel
through `int8_group_offsets`; a group whose width is 0 is skipped entirely.

The runtime is still **8-bit codes plus group scales**, not an expanded
lower-bit weight cache: nothing denser than the checkpoint is retained.
`Int8PackedModule` aliases the runtime buffers, and no dense weight survives a
conversion or a forward. Normal tensor version counters detect edits; writes to
inference tensors without a version counter require `clear_weight_cache()`
before the next forward.

### Symmetric and asymmetric groups take different arithmetic

Symmetric GPTQ stores no offset (`zero == 128`), so the checkpoint weight is
exactly `scale * (code - 128)` and the native INT8 op computes it directly.
An asymmetric checkpoint needs `scale * (code - zero)`:

```mermaid
flowchart TD
    A["Int8PackedModule.forward"] --> B{"int8_group_offset present?"}
    B -->|no, symmetric| C["aten::_weight_int8pack_mm per group"]
    B -->|yes, asymmetric| D["decode a bounded [tile, width] weight tile"]
    D --> E["weight = residual * scale + offset<br/>zero point applied before the reduction"]
    E --> F["tile @ weight.t(), then release the tile"]
    C --> G["FP32 accumulation, one output rounding, bias epilogue"]
    F --> G
```

Splitting an asymmetric group into `scale * (code - 128)` plus
`scale * (128 - zero)` makes both terms large and rounds them separately. Their
cancellation leaves a residue even when every decoded weight is exactly zero,
so a zero-point far from 128 produced a non-zero output. The asymmetric path
reconstructs the checkpoint's integer `code - zero` per element first, then
reduces. The decoded tile is bounded by `_INT8_ASYMMETRIC_DECODE_TILE` output
channels, is never stored on the module, and is dropped before the next tile is
built, so the persistent layout stays 8-bit codes plus group metadata.

`FusionKernelSpec` concatenates the group-preserving codes for its executor.
Source leaves retain their original GPTQ checkpoint buffers. The fused executor
uses its concatenated runtime codes; a direct leaf forward rebuilds from that
leaf's source only when its source signature changed.

### Forward activation and bias scratch

The CPU forward never retains activation, output or decoded weight scratch
between calls.  For a batch whose FP32 activation is larger than 256 KiB it
fills one reusable `[rows, group_width]` FP32 scratch with one group at a time;
smaller batches keep a single full-width cast so decode latency is unchanged.
Symmetric groups call `aten::_weight_int8pack_mm` directly; asymmetric groups
decode one bounded output-channel tile at a time into the single FP32
accumulator.  The bias is added in place to that accumulator before the one
cast to the activation dtype.  Symmetric group products wider than the 16 MiB
transient budget are accumulated in output-column tiles, and the asymmetric
tile writes through `torch.mm(..., out=...)`/`addmm_` into the accumulator
instead of allocating a product plane.  The checkpoint-to-runtime repack
(`transform_cpu`) decodes packed checkpoint rows in bounded chunks. Ordered
layouts can fill runtime panels directly. Other layouts scatter signed INT8
through the inverse channel permutation. The full lifecycle and measurements are in
[Torch INT8 activation and bias scratch](kernel-scratch-lifecycle.md#torch-int8-activation-and-bias-scratch)
and
[Torch INT8 repack and symmetric group scratch](kernel-scratch-lifecycle.md#torch-int8-repack-and-symmetric-group-scratch).

## Measured CPU fixture

For a 512-input, 64-output 8-bit GPTQ layer with group size 128 (4 groups) and
no bias:

| Storage | Bytes after `post_init` |
| --- | ---: |
| Original GPTQ checkpoint buffers | 35,584 |
| Group-preserving runtime codes, scales, and permutation | 37,888 |
| Previous per-channel runtime codes and scales | 33,024 |
| Dense weight cache | 0 |

The `+4,864` bytes are the per-group `scales` rows (`[4, 64]` instead of
`[64]`) plus the `int64` input permutation; the `int8` code count is unchanged.
A 512-by-64 FP32 dequantized conversion matrix is 131,072 transient bytes and is
no longer materialized during `transform_cpu`.

Inference accuracy against an independent fp64 decode of the same checkpoint on
this fixture: relative error `2.1e-4`; the per-channel layout was `7.4e-3`.
FP16/BF16 visible outputs match the fp64 oracle inside the `2e-3` inference gate.

## Contract limits

- Exactly one `g_idx` entry per input channel is required. Checkpoints whose
  packed words carry zero-filled tail codes are truncated to `in_features`; a
  mismatch raises instead of silently mis-indexing groups.
- Negative `g_idx` entries are the packer's padding marker and resolve to the
  last group, matching `pack_block`. The group counts and the channel
  permutation use the same normalized value; the dequantized export gathers
  each group's exact rows, so empty and ragged groups keep their own bounds.
- 8-bit sources only. Expanding a 2/4-bit checkpoint into persistent INT8
  remains rejected by `_require_native_int8`.
- The activation-order permutation must be identical across fused siblings;
  otherwise the projections are not fused.

## Oversized groups during CPU preparation

For ordered, uniform, unpadded groups whose panels exceed the shift budget,
each tile is narrower than one panel. Divide the first channel by the group
width to obtain the panel index and column offset. A tile that crosses a
boundary fills the remaining columns of that panel and starts the next
panel at column zero. The last tile uses its actual channel count.

```mermaid
flowchart LR
    A["Decode signed tile"] --> B["Previously stage K by N ordered codes for multiple groups"]
    B --> C["Transpose all panels into final storage"]
    A --> D["Now fill current panel columns"]
    D --> F["Copy any remaining channels to next panel"]
    F --> E["Verify checkpoint reconstruction"]
    C --> E
```

This removes K × N temporary bytes for multiple oversized groups.

## Ordered groups with different aligned widths

When packed words cover K channels and stable sorting leaves them
in place, a tile can stream through any number of unequal panels. Each
completed panel receives -128 in its padding columns. Empty groups advance
the group index without consuming input or storage. Offsets count elements
in the flat runtime buffer, including padding.

```mermaid
flowchart LR
    A["Decode signed tile"] --> B["Before: stage all K by N codes"]
    B --> C["Transpose and pad each panel"]
    A --> D["After: fill flat panels from current column"]
    D --> E["Pad finished panels and carry position to next tile"]
    E --> F["Verify checkpoint reconstruction"]
    C --> F
```

## Ordered groups with padding

A short last group can share the aligned width of all earlier groups.
The same writer fills the final panels and returns a dense view without
offset metadata. For example, 252 channels in groups of 32 need four
padding columns at the end of the eighth panel.

```mermaid
flowchart LR
    A["Decode logical channels only"] --> B["Before: stage all ordered codes"]
    B --> C["Transpose and pad into dense panels"]
    A --> D["After: write and pad final panels directly"]
    D --> E["View as groups by outputs by width"]
    E --> F["Verify checkpoint reconstruction"]
    C --> F
```

Both layouts trim the last decoded tile to K channels before writing.
The final checkpoint word can contain unused lanes with nonzero bytes.
Exact reconstruction still gates release, so those bytes survive export.
Permuted inputs and unexpected packed row counts retain the scatter path.
