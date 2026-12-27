<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# GGUF bits and subtype resolution

`GGUFConfig` accepts the bit width (`bits`) and the ggml subtype (`format`)
separately. A full subtype such as `q8_0`, `q6_k` or `q5_k_m` already carries a
bit width, so the two inputs can disagree. This page records how the pair is
resolved, which conflicts are rejected, and why a full subtype is never
projected to its width-less token before that comparison.

The same resolution feeds the base config, per-module `dynamic` overrides and
the protocol compiler. Introduced by
[#5140](https://github.com/ModelCloud/GPTQModel/pull/5140), which fixes
[#5106](https://github.com/ModelCloud/GPTQModel/issues/5106).

## Resolution flow

`_normalize_gguf_config()` (`gptqmodel/quantization/config.py::_normalize_gguf_config`) is the only
place that combines the two inputs. Before projecting a full alias it asks
`_gguf_bits_spec_from_format_value()` (`config.py::_gguf_bits_spec_from_format_value`) for the alias's own
`GGUFBits` and compares widths.

```mermaid
flowchart TD
    A["GGUFConfig(bits, format)<br/>dynamic override or protocol variant"] --> B["_normalize_gguf_config()"]
    B --> C["_gguf_bits_spec_from_format_value(format)"]
    C --> D{"format is a full alias?<br/>q8_0 / q6_k / q5_k_m"}
    D -->|no: q_0, q_k_m or None| E["project to width-less token<br/>_normalize_gguf_public_format()"]
    D -->|yes| F{"alias bits == bits width?"}
    F -->|no| R1["raise Unsupported GGUF combination<br/>bits=4, format=q8_0"]
    F -->|yes| E
    E --> G["_gguf_bits_from_components(bits, token)"]
    G --> H{"subtype exists at that width?"}
    H -->|no| R2["raise Unsupported GGUF combination"]
    H -->|yes| I{"bits also names a subtype?"}
    I -->|yes| J{"same GGUFBits?"}
    J -->|no| R3["raise Unsupported GGUF combination"]
    J -->|yes| K["runtime GGUFBits"]
    I -->|no| K

    style R1 fill:#fdd,stroke:#c00,stroke-width:2px
    style R2 fill:#fdd,stroke:#c00
    style R3 fill:#fdd,stroke:#c00
```

`R1` is the width conflict added for #5106. `R2` is the pre-existing
existence check (the subtype does not exist at that width, for example
`bits=8, format=q_k_m`). `R3` covers a same-width subtype conflict such as
`bits="q4_k_m", format="q4_0"`.

## Protocol flow

The protocol compiler resolves `export.variant` before it constructs a
`GGUFConfig`. `_resolve_gguf_public_format()`
(`protocol.py::_resolve_gguf_public_format`) normalizes the variant through
the same alias path, compares the width (`protocol.py:1477`), and, when `bits`
is also a full subtype, compares the resolved subtype (`protocol.py:1489`).

```mermaid
flowchart TD
    P["weight.quantize.bits + weight.export.variant"] --> Q["_resolve_gguf_public_format()<br/>protocol.py"]
    Q --> R["_normalize_gguf_config(bits, None)<br/>bits width"]
    Q --> S["_normalize_gguf_public_format(variant)"]
    S --> T{"variant is a full alias?"}
    T -->|yes| U{"variant width == bits width?"}
    U -->|no| X["raise incompatible bits/export variant combination<br/>protocol.py:1477"]
    U -->|yes| V["variant GGUFBits"]
    T -->|no| W["width-less public token<br/>q_0 / q_k_m"]
    V --> Y{"bits is a full alias?"}
    W --> Y
    Y -->|yes| Z{"resolved subtype == bits subtype?"}
    Z -->|no| X
    Z -->|yes| AA["GGUFConfig(bits, public token)"]
    Y -->|no| AA

    style X fill:#fdd,stroke:#c00,stroke-width:2px
```

The documented payload `{"format": "gguf", "variant": "q4_k_m"}` with
`bits: q4_k_m` now compiles to `Q4_K_M`. The projected token `q_k_m` remains
accepted as well, so existing protocols keep working.

## Before and after

The removed mechanism projected a full alias to its width-less token and then
rebuilt the subtype from `bits`. The width in the alias was gone before any
comparison could run.

| Stage | Before (`e2f9676c6`) | After |
| --- | --- | --- |
| Format normalization | `_normalize_gguf_public_format()` turned `q8_0` into `q_0` and discarded the width | `_gguf_bits_spec_from_format_value()` returns the full `GGUFBits`. `_normalize_gguf_config()` compares widths before projection. |
| Subtype rebuild | `_gguf_bits_from_components(bits, "q_0")` (`config.py::_gguf_bits_from_components`) rebuilt `Q4_0` from `bits=4` | `_normalize_gguf_config()` rejects a conflicting pair and rebuilds a consistent pair. |
| Per-module `dynamic` | `clone_weight_only_config_for_module()` re-ran the same projection on the merged override | Both `_normalize_dynamic_layer_config()` and the clone call `_normalize_gguf_config()` to validate the merged override. |
| Protocol | `_resolve_gguf_public_format()` (`protocol.py::_resolve_gguf_public_format`) returned `export.variant` unchanged for an integer `bits`, and compared a raw variant with the projected token for a string `bits` | `protocol.py::_resolve_gguf_public_format` normalizes the variant and compares width (`protocol.py:1477`) and subtype (`protocol.py:1489`) before returning the public token |

Observable before/after for the reported pairs:

| Input | Before | After |
| --- | --- | --- |
| `bits=4, format="q8_0"` | `q4_0` | `Unsupported GGUF combination: bits=4, format=q8_0` |
| `bits=6, format="q4_k"` | `q6_k` | `Unsupported GGUF combination: bits=6, format=q4_k` |
| `bits=8, format="q4_0"` | `q8_0` | `Unsupported GGUF combination: bits=8, format=q4_0` |
| `bits="q8_0", format="q4_0"` | `q8_0` | `Unsupported GGUF combination: bits=q8_0, format=q4_0` |
| `bits=4, dynamic={".*down_proj": {"format": "q8_0"}}` | clone `q4_0` | `Unsupported GGUF combination: bits=4, format=q8_0` |
| protocol `bits=4, variant="q8_0"` | `q4_0` | `incompatible bits/export variant combination: bits=4, export.variant=q8_0` |
| protocol `bits="q4_k_m", variant="q4_k_m"` | rejected | `q4_k_m` |
| `bits=4, format="q4_k_m"` | `q4_k_m` | `q4_k_m` |
| `bits=8, format="q8_0"` | `q8_0` | `q8_0` |

## Failure and ambiguity contract

- **Width conflict** (`q8_0` vs `bits=4`): rejected. The message names both
  requested values, so the caller can see which side to change.
- **Same-width subtype conflict** (`bits="q4_k_m"`, `format="q4_0"`): rejected.
  The requested quality/variant is not silently downgraded.
- **Width-less format** (`q_0`, `q_k`, `q_k_m`): accepted; `bits` supplies the
  width and the public token supplies the subtype.
- **Consistent full alias** (`bits=8, format="q8_0"`): accepted and resolved to
  the alias's subtype.
- **Ambiguous protocol pair**: a full variant alias plus an integer `bits` is
  compared by width; a full variant alias plus a full subtype `bits` is
  compared by width and subtype. A mismatch raises rather than picking one.

`quantize_config.json` stores the resolved width-less `format` token plus
`bits`, and `shape_fallback` (see below). A conflicting request never reaches
that file because construction fails first, and a payload that still names a
conflicting full subtype is rejected on `QuantizeConfig.from_quant_config()`.

## Row shapes and the block-size fallback

A K-quant or IQ row packs in blocks of 256 (`Q2_0` packs in blocks of 64), so
a projection whose input width is not a multiple of that block cannot be
stored byte-exactly. `GGUFConfig` mirrors llama.cpp's `tensor_type_fallback`
(`llama-quant.cpp`): the module is packed with the block-32 type of the
closest quality (`Q4_K` -> `Q5_0`, `Q5_K` -> `Q5_1`, `Q6_K` -> `Q8_0`,
`Q2_K`/`Q3_K`/`TQ*` -> `Q4_0`, `IQ*` -> `IQ4_NL`), one warning names the
module, the requested type and the width, and the chosen type is written to
`quantize_config.json` as a per-module `dynamic` override so a reload and
`package()` resolve exactly the type the checkpoint holds.

`GGUFConfig(shape_fallback=False)` is the strict opt-out: `quantize()` raises
before any weight is packed and lists every module whose input width does not
divide the requested type's block. It never pads and never substitutes. The
flag round-trips through `to_dict()`/`from_quant_config()`.

## Extension points

Add a new ggml subtype to `_GGUF_BITS_ALIAS_INFO`
(`config.py:455`). If the subtype exists at several widths, its alias width is
the value compared at `config.py:1025`; no extra branch is needed. Width-in-name
formats such as `mxfp4`/`nvfp4` keep `variant == ""` and are handled by the
same alias path.
