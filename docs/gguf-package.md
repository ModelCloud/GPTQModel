<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# GGUF single-file packaging

`gptqmodel.package(GGUFPackageConfig(...))` writes one llama.cpp-readable
`.gguf` file from a GPT-QModel GGUF checkpoint directory. The packed payload is
already ggml block bytes, so this is a container change: tensor names move to
llama.cpp's `blk.N.*` spelling, whole output rows are reordered where an
architecture requires it, and dense tensors are stored at the target width. No
weight is dequantized, re-quantized, or rewritten.

```python
from gptqmodel import GGUFPackageConfig, package

out = package(
    GGUFPackageConfig(
        model_path="Qwen3-8B-gptqmodel-gguf",
        out_path="Qwen3-8B-Q4_K_M.gguf",
    )
)
```

The tokenizer is read from `model_path` by default. Pass `tokenizer_path=` for a
separate tokenizer directory, or a loaded `tokenizer=` object. The writer never
downloads weights and never executes checkpoint Python. Use a fast BPE
tokenizer without SentencePiece byte fallback. The export rejects
SentencePiece and WordPiece vocabularies.

## Why this is a packing problem

A GPT-QModel GGUF linear stores its payload in `qweight` as
`[out_features, bytes_per_row]` `uint8`, where each row is a run of complete
ggml blocks. One block spans a contiguous run of `in_features` values inside
that row. A transform is therefore byte-exact only when it moves or splits
**output rows**:

| Operation | Byte-safe | Why |
| --- | --- | --- |
| rename `model.layers.N.*` to `blk.N.*` | yes | names only |
| permute q/k output rows (Llama rotary interleave) | yes | each row keeps every block |
| split a fused tensor on its output dimension | yes | block boundaries are unchanged |
| stack per-expert tensors on the expert dimension | yes, same qtype and row layout | blocks are unchanged |
| scale, shift, or reorder input columns | no | crosses block boundaries |
| split a fused tensor on its input dimension | no | crosses block boundaries |

The writer enforces this by checking every planned tensor against the
architecture's declared shape. Padding (`in_features` not divisible by the
block size), a column-wise permutation, or a fused layout that would need a
dequantize/requantize pass fails with `UnsafeTransformError` before any output
file exists.

## Flow

```mermaid
flowchart TD
    A["gptqmodel.package(GGUFPackageConfig)"] --> B["_package_gguf reads config.json and quantization_config"]
    B --> C{"GPT-QModel GGUF checkpoint?"}
    C -- "no" --> R1["CheckpointFormatError"]
    C -- "yes" --> D["_resolve_arch and resolve_spec"]
    D --> E{"Registered layout or explicit opt-in?"}
    E -- "no" --> R2["UnsupportedArchitectureError"]
    E -- "yes" --> W["ArchSpec.validate_layout and _build_tokenizer_metadata"]
    W -- "incompatible" --> R3["Reject the layout"]
    W -- "valid" --> F["_plan_tensors checks names, storage, required tensors and shapes"]
    F -- "incompatible" --> R3
    F -- "valid" --> H["_write_gguf writes metadata, tensor info and payloads to a temporary file"]
    H --> I["_verify_written reads names, ggml types and shapes"]
    H -- "write fails" --> R4["Remove temporary file"]
    I -- "verification fails" --> R4
    I -- "verified" --> J{"overwrite?"}
    J -- "yes" --> K["os.replace publishes the file"]
    J -- "no" --> L["os.link publishes at a free destination"]
    K -- "publication fails" --> R4
    L -- "destination already exists" --> R5["FileExistsError and temporary file cleanup"]
    L -- "other publication failure" --> R4
    L -- "published" --> M["Remove temporary link"]
    classDef bad fill:#fdd,stroke:#c00,color:#111;
    class R1,R2,R3,R4,R5 bad;
```

Tensors are streamed one at a time: the file header and every tensor info are
written first, followed by the payloads. Row permutations and dtype conversion
use temporary storage scoped to the tensor being written. Publication requires
a successful read-back check. With `overwrite=False`, the destination
filesystem must support hard links. A competing publication raises
`FileExistsError`. Temporary file cleanup also runs if writing, verification
or publication fails.

## Architecture registry

`gptqmodel/packaging/arch.py` declares one `ArchSpec` per verified GGUF
architecture. A spec supplies the pre-tokenizer name, optional row
permutations, optional generated tensors (the Llama-3 `rope_freqs` table), and
the expected logical shapes. The generic metadata
(`block_count`, `context_length`, `embedding_length`, `feed_forward_length`,
`head_count`, `head_count_kv`, `head_dim`, `rope_theta`, `rms_norm_eps`,
`vocab_size`) is derived from `config.json` for every architecture.
`rope_parameters` supplies the frequency base and scaling, with a fallback to
legacy `rope_theta`/`rope_scaling`. The verified layouts support default and
linear RoPE, plus Llama-3 scaling on Llama. They require full rotary dimensions.
For registered architectures, omitted tensor dimensions, context length and RMSNorm epsilon
use the source model configuration defaults. The target MLP uses SiLU, so these
architectures accept `hidden_act` values `silu` and `swish`. Qwen2 and Qwen3
exports require full attention in every layer. Qwen2 also requires the query
projection width to equal the embedding width. Qwen3 cannot export an attention
output projection bias. Llama supports attention and MLP biases and checks the
presence and shape of each bias enabled in the source configuration.
The `metadata` option accepts scalar additions. Generated keys are reserved.

Verified layouts: `qwen2`, `qwen3`, `llama`. An architecture without a spec has
no known transform set, so it is refused by default. `allow_unverified_arch=True`
uses the generic name map and metadata with **no** weight transform; use it only
when the layout is known to need none.

For the verified dense decoders, the planner resolves GPT-QModel's canonical
paths through the package-owned map before consulting the GGUF library's
released checkpoint map. Per-module quantization rules still read the original
checkpoint path. Llama's Q and K row order and Qwen2's projection biases use
the target graph after either name mapping.

```mermaid
flowchart LR
    Source["Checkpoint path"] --> Canonical["Canonical map"]
    Canonical -->|Unknown path| Released["Released map"]
    Canonical -->|Known path| Graph["TargetGraph checks shape"]
    Released -->|Known path| Graph
    Released -->|Unknown path| Refuse["Refuse export"]
    Graph --> Payload["Preserve packed bytes and apply declared row order"]
```

Mixture-of-experts checkpoints are refused in this version: packing routed
experts needs an architecture-specific fusion (per-expert tensors are merged and
renamed differently per model family) that the writer does not implement.

## Tokenizer, chat template and generation metadata

llama.cpp keeps the vocabulary as flat arrays and the conversation template as
one metadata string. Both are copied from the checkpoint's Hugging Face
tokenizer, so the packaged file renders prompts the same way the checkpoint
does:

| GGUF key | Source |
| --- | --- |
| `tokenizer.ggml.model` | backend tokenizer type (`gpt2` for BPE, `llama` for Unigram, `bert` for WordPiece) |
| `tokenizer.ggml.pre` | architecture registry (`qwen2`, `llama-bpe`, `default`), overridable with `tokenizer_pre=` |
| `tokenizer.ggml.tokens` / `token_type` | one entry per embedding row; added tokens keep their id and become CONTROL or USER_DEFINED; unused rows become `[PAD<i>]`/UNUSED |
| `tokenizer.ggml.merges` | the tokenizer's merge table, spaces encoded as llama.cpp expects |
| `tokenizer.ggml.{bos,eos,unk,pad}_token_id`, `add_bos_token`/`add_eos_token` | the tokenizer's special-token ids; add flags follow the tokenizer's actual post-processing and are omitted when it cannot be determined |
| `tokenizer.chat_template` | `tokenizer.chat_template` verbatim, overridable with `chat_template=` |

`add_bos_token`/`add_eos_token` are not copied from the Hugging Face
attributes alone. Transformers 5 reports `add_bos_token=False` for Llama-3
tokenizers even though their `TemplateProcessing` post-processor prepends
`<|begin_of_text|>`. The exporter probes `tokenizer("a")` with and without
special tokens, falls back to the backend post-processor, and omits a flag it
cannot determine so llama.cpp uses its per-tokenizer default.

```mermaid
flowchart TD
    A["build_tokenizer_metadata"] --> B{"probe tokenizer('a') with and without specials"}
    B -- "special token appears only with specials" --> C["write add_bos/add_eos true"]
    B -- "no added special token" --> D["write add_bos/add_eos false"]
    B -- "probe unavailable" --> E["read backend post_processor"]
    E -- "TemplateProcessing or RobertaProcessing" --> F["write flag from the template"]
    E -- "unknown" --> G["omit key and use llama.cpp default"]
```

Generation defaults come from `generation_config.json` when the checkpoint has
one, mapped onto llama.cpp's sampling keys:

| HF field | GGUF key | Type |
| --- | --- | --- |
| `temperature` | `general.sampling.temp` | float |
| `top_k` | `general.sampling.top_k` | int32 |
| `top_p` | `general.sampling.top_p` | float |
| `min_p` | `general.sampling.min_p` | float |
| `repetition_penalty` | `general.sampling.penalty_repeat` | float |
| `mirostat`, `mirostat_tau`, `mirostat_eta` | `general.sampling.mirostat*` | int32/float |

Two deliberate choices:

- `general.sampling.sequence` is **not** written. llama.cpp replaces its whole
  sampler chain when that key is present, so writing a partial sequence would
  silently drop samplers. The scalar keys change the defaults of the chain
  llama.cpp already uses.
- `do_sample: false` in `generation_config.json` means greedy decoding in
  Transformers, where `temperature` is ignored; the faithful mapping is
  `general.sampling.temp = 0`.

llama.cpp's CLI tools read these keys through `common_params_sampling_from_model`.
`llama-cpp-python` keeps its own Python-side defaults and does not read them, so
a Python caller must still pass `temperature`/`top_k`/`top_p` explicitly; the
packaged values are the ones a llama.cpp tool would start from.

Any `metadata=` entry supplied by the caller is written last and wins over a
generated key.

## Failure contract

| Situation | Result |
| --- | --- |
| `quant_method` is neither `gptqmodel_gguf` nor the legacy `gguf` | `CheckpointFormatError` |
| no `config.json`, or no safetensors weights | `CheckpointFormatError` |
| a quantized module also stores `weight`/`scales`/`qzeros` | `CheckpointFormatError` |
| an untied checkpoint has no `lm_head` | `CheckpointFormatError` |
| a required block tensor is missing, including Qwen2 Q/K/V biases or Qwen3 Q/K norms | `CheckpointFormatError` |
| a packed matrix has a storage dtype other than `uint8` | `CheckpointFormatError` |
| an architecture without a registered layout | `UnsupportedArchitectureError` |
| a mixture-of-experts checkpoint | `UnsupportedArchitectureError` |
| padded or otherwise mismatched packed rows | `UnsafeTransformError` |
| unsupported attention or RoPE layout | `UnsafeTransformError` |
| unsupported tokenizer encoding or an extra metadata key colliding with a generated key | `PackageError` |
| a tensor with no llama.cpp name | `UnsupportedTensorError` |
| two sources map to one output name | `UnsupportedTensorError` |
| a ggml type unavailable for export, including `Q8_1` and `Q8_K` activation types | `UnsupportedQuantTypeError` |
| the `gguf` extra is not installed | `MissingDependencyError` |
| `out_path` exists and `overwrite=False` | `FileExistsError` |

## Tests

`tests/test_gguf_package.py` pins the contract:

| Test | Invariant |
| --- | --- |
| `test_packed_rows_are_copied_byte_for_byte` | every packed row and ggml type survives unchanged, including a mixed `Q4_K`/`Q6_K` plan |
| `test_dense_tensors_keep_their_declared_width` | embeddings keep F16/BF16; norms and biases are F32 |
| `test_metadata_and_tokenizer_arrays` | architecture, shape and tokenizer keys are readable by the `gguf` oracle |
| `test_native_reader_agrees_with_the_oracle` | the in-tree GGUF reader sees the same tensors and dims |
| `test_llama_permutes_qk_rows_and_keeps_every_row` | Llama's q/k reorder is a row permutation, not a rewrite |
| `test_llama3_rope_freqs_matches_the_piecewise_spec` | the generated rope table follows the documented scaling rule |
| `test_refuses_a_shape_the_arch_layout_does_not_allow` / `test_refuses_an_unmapped_tensor` / `test_refuses_mixture_of_experts` | unsafe layouts fail before a file is created |
| `test_refuses_a_non_gguf_quant_method` / `test_packages_a_legacy_gguf_quant_method` | a non-GGUF method is refused, while v7.10's legacy `quant_method: "gguf"` packages the same layout |
| `test_failed_write_publishes_nothing` / `test_writer_failure_leaves_existing_output_and_cleans_temp_file` | failure removes the temporary file and preserves existing output |
| `test_output_created_during_verification_is_preserved` | publication preserves a file created during verification |
| `test_llamacpp_loads_the_packaged_file` | llama.cpp loads, tokenizes and evaluates local Qwen2, Qwen3 and Llama fixtures when `llama-cpp-python` is installed |
| `test_packaged_llama3_tokenizer_keeps_the_bos_post_processor` / `test_llamacpp_adds_bos_for_a_llama3_post_processor` | a Llama-3 `TemplateProcessing` BOS is stored as `add_bos_token=true` and llama.cpp prepends it |
| `test_chat_template_is_packaged` / `test_chat_template_override_wins` | the template is stored verbatim and a caller override wins |
| `test_sampling_defaults_are_packaged` / `test_greedy_generation_maps_to_zero_temperature` | `generation_config.json` maps onto llama.cpp's sampling keys, without a sampler sequence |
| `test_caller_metadata_wins_over_generation_config` | an explicit sampling value overrides a derived one |
| `test_published_file_is_world_readable` | the published artifact is readable by serving processes |

`tests/test_gguf_package_e2e.py` is the end-to-end proof that the file executes
like its source checkpoint. It quantizes a real model, packages it, then decodes
the same prompt greedily through llama.cpp and through GPT-QModel and compares
the results:

| Test | Invariant |
| --- | --- |
| `test_chat_template_round_trips_and_renders_identically` | llama.cpp's Jinja formatter renders the packaged template to the same prompt as `apply_chat_template` |
| `test_tokenizer_matches` | llama.cpp tokenizes the rendered prompt to the same ids as the Hugging Face tokenizer |
| `test_sampling_defaults_are_readable` | the packaged `general.sampling.*` values match `generation_config.json` |
| `test_greedy_generation_and_logits_match` | 24 greedy tokens agree (at most one tie-break flip) and the next-token logits reach cosine >= 0.999 |

The test needs a CUDA device, the `gguf` extra and a local model directory; it
skips when any of them is unavailable.
