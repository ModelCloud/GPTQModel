# GPT-QModel Transformers 5 model ports

GPT-QModel requires Python 3.11+ and targets the Transformers 5.26 ABI when Transformers is installed. Transformers is a test-only dependency (`requirements/test.txt`), not a runtime requirement. The code under `ports/native` tracks the Transformers 5.26.0 sources. Independent ports under `ports/<family>` implement published architectures using GPT-QModel runtime components.
When updating the source release for the existing generated bundle, refresh it and its local patches with
`scripts/vendor_transformers_ports.py --refresh`, regenerate the parity fixtures,
and run the native parity, auto-registry and definition-loading tests.

## Runtime Transformers dependency

Transformers is not a runtime dependency. `requirements.txt` does not list it;
`requirements/test.txt` installs `transformers[chat-template]>=5.26.0,<5.27` for tests
and parity checks, and `requirements/tenstorrent-py312.txt` pins
`transformers==5.26.0` as the Tenstorrent validation-suite parity oracle.

Package import, quantization, checkpoint reload and generation use the package
runtime even when Transformers is installed. Serialized configurations target
the 5.26.0 format independently of installed packages.

### Checkpoint key conversion

When a checkpoint reports missing or unexpected weights, trace one released key
to the corresponding parameter in the native model. Start with the built-in
rules in `gptqmodel_torch/runtime/conversion_mapping.py`. A family can also
supply rules in `gptqmodel/models/ports/<family>/checkpoint.py`. For example,
Mistral Large 4 maps `vision_encoder.patch_conv.weight` to
`model.vision_tower.patch_embedding.weight` in its own loader. PaddleOCR-VL
registers mappings when its modeling module loads.

Run `python -m pytest -q tests/test_runtime_checkpoint.py` with the test
dependencies installed. The parity test compares the built-in tables before
runtime registrations. It checks which entries belong to each table and
compares the ordered conversion rules for shared entries. If a native module
uses a different parameter name, verify the target against the model, add a
released-key example and run the family's checkpoint loading tests before
updating the expected differences.

### Inbound GPTQ and AWQ integrations

Transformers, Optimum and PEFT initiate integration calls. The public
[`hf_` entry points](hf-interop.md#1-loader-contract) support kernel selection,
packing, conversion and post-load initialization. Downstream code also uses
`BaseQuantLinear` to identify packed layers. GPT-QModel never installs hooks
into these libraries. No setup call is needed.

| Operation | Previous behavior | Current behavior |
| --- | --- | --- |
| Process setup | `hf_compat.enable` could patch foreign constructors and Accelerate bindings | No registration or patching API |
| Native model execution | Foreign objects could pass native type checks | Native classes retain their own identity |
| KV rollback | A loaded framework class could qualify by name and identity | Only exact registered native classes qualify |
| External loading and training | Integrations call the GPT-QModel ABI | Same inbound ABI |

```mermaid
flowchart TD
    N["GPTQModel.load"] --> R["Native model and checkpoint loader"]
    R --> Q["Quantize or generate"]
    Q --> C{"Rollback requested for a supported cache type?"}
    C -->|Yes| S["Snapshot native layers before updates"]
    C -->|Unsupported cache on a guarded port| E["Reject before mutation"]
    H["Transformers or Optimum"] --> K["hf_select_quant_linear_v2"]
    K --> L["Caller loads packed weights"]
    L --> I["hf_gptqmodel_post_init"]
    P["PEFT"] --> B["Identify BaseQuantLinear layers for adapters"]
    classDef error fill:#fdd,color:#700
    class E error
```

The import inventory and subprocess tests check that package-owned execution
does not import Transformers. A separate integration suite exercises callers
with the external packages installed.

## GigaChat 3.5 cache and FP8 checkpoint loading

`GigaChat35Model.forward` builds one causal mask for the full-attention
layers and passes the current token padding mask to the linear-attention
layers. Its default cache derives positions from the first full-attention
layer, or the first linear-attention layer for a linear-only model.
The two cache layer types hold different state.

```mermaid
flowchart TD
    A["GigaChat35Model.forward"] --> B{"use_cache?"}
    B -- no --> N["Run with no cache"]
    B -- yes --> C["Use caller cache or build GigaChat35DynamicCache"]
    C --> D["Resolve positions from the active cache"]
    D --> E["DynamicLayer grows full-attention key and value history"]
    D --> F["GigaChat35LinearAttentionCacheLayer updates convolution and recurrent state"]
    F --> G["Rollback requires a reset and replay"]
    classDef failure fill:#ffe3db,stroke:#a23e24,color:#241913
    class G failure
```

| Operation | Previous behavior | Current behavior |
| --- | --- | --- |
| Allocate the model's default cache | Generic `DynamicCache` inferred layer types from the config. | `GigaChat35DynamicCache` builds the layer types explicitly. Linear state participates in batch selection and repetition. |
| Forward with `use_cache=False` | A supplied cache could still be read and updated. | The forward runs without cache state and returns no cache. |
| Select FP8 projections in `GPTQModel.load` | The quantization plan selected the expected packed slots. | The loader uses FP8 weight headers and translates released paths to runtime paths. Dense projections stay dense even when the plan allows quantizing them. |

## SigLIP2 positional interpolation scratch

The positional resize previously formed the two-axis interpolation matrix
for every patch in the batch before applying one weighted projection. Native
and standalone towers now bound the temporary matrix by processing output
positions in chunks. Each chunk uses the same interpolation weights and
matrix multiplication as the original path.

## Models introduced in Transformers 5.23 through 5.25.1

Comparing the 5.22.2 distribution with 5.25.1 yields 26 new model families. This count includes config-only families that share an existing decoder. Text, vision and audio components within one composite model count as one family.

| First release | Already present in GPT-QModel | Added to GPT-QModel |
| --- | --- | --- |
| 5.23 | dots3_note, lfm3, lfm3_vl | granite_docling, inkling2, internlm3, iquestcoder, jev |
| 5.24 | apertus1p5, exaone, inkling2_loop | dory, hy_v4_vl, lara_mini, omniasr, omniasr_ctc, sarvam_mla, sarvam_moe, wavtokenizer |
| 5.25 | ovis2_5 | ergo, kolibri1_1, llava_onevision1_5, minicpm5_moe, param2moe, pi05 |

Two task mappings were also added for families that predate 5.23. Beam gained token classification. JEV decision checkpoints can identify themselves using their Gemma 4, Qwen2 or Qwen3.5 backbone and a decision-head sidecar.

InternLM3 and the standard IQuest-Coder models use the local Llama decoder. Param-2 MoE and Sarvam-30B use the local GLM-4-MoE decoder. Sarvam-105B uses the local DeepSeek-V3 decoder. Each family retains its checkpoint configuration and model type. IQuest's looped architecture is a separate model.

Use the task-specific class for continuous actions, audio codes, decisions or CTC transcription. For example, these calls load the WavTokenizer codec and PI0.5 policy into GPT-QModel classes:

```python
from gptqmodel.models.ports.pi05 import PI05ForConditionalGeneration
from gptqmodel.models.ports.wavtokenizer import WavTokenizerModel

codec = WavTokenizerModel.load(src="swiss-ai/wavtokenizer-small-speech-40token")
policy = PI05ForConditionalGeneration.load(src="lerobot/pi05_base")
```

The GPTQ/AWQ entry point for supported decoder models is `GPTQModel.load`. The available task heads and quantization coverage are listed in [Supported models](supported-models.md).

### How a checkpoint selects a local task

A checkpoint's model type and the requested task select its model class. A speech encoder, CTC head and speech generation model can use different weights and output types. The locally declared task tables keep those choices explicit.

```mermaid
flowchart TD
    A["GPTQModel.load"] --> M{"Standard local, explicit-file, or Hub config.json?"}
    M -- yes --> N["checkpoint_config reads the selected directory, file, or Hub snapshot"]
    M -- no --> O["Framework config metadata reader"]
    N --> P{"Checkpoint declares configuration_files?"}
    P -- yes --> Q["Select the compatible config file in the same directory or Hub snapshot"]
    P -- no --> B["load_model_config inspects metadata"]
    Q --> B
    O --> B
    B --> C{"Backbone eligible for a JEV sidecar?"}
    C -- yes --> D{"legacy_config finds decision metadata?"}
    D -- yes --> E["JevConfig and JevQModel"]
    C -- no --> F["local_model_loader_for_config"]
    D -- no --> F
    F --> G["Definition-owned LocalModelLoader"]
    H["Explicit task loader, e.g. NativeForCTC"] --> I["NativeConfig reads the selected config"]
    I --> J{"_NativeModel._model_class finds a local task entry?"}
    J -- yes --> K["Load package-owned class and checkpoint weights"]
    J -- no --> L["Raise unsupported task/model_type"]
    G --> K
    E --> K
    classDef failure fill:#ffe3db,stroke:#a23e24,color:#241913
    class L failure
```

| Operation | Previous behavior | Current behavior |
| --- | --- | --- |
| Read model metadata for dispatch and trust checks | The framework read every config. | GPT-QModel reads standard local and Hub config JSON with its checkpoint path policy, including version-selected files from the same snapshot. GGUF metadata is read by GPT-QModel's package-owned GGUF reader for all supported GGUF architectures; unsupported architectures raise `NotImplementedError`. |
| Construct a typed config from standard JSON | The framework resolved the file and called `PreTrainedConfig.from_dict`. | GPT-QModel reads the selected metadata, applies constructor overrides, and instantiates the family config through its package-owned `from_dict`. The constructor accepts package configs. Pass external metadata through the family config’s `from_dict` method. Unsupported model types have no framework reader fallback and raise a clear error. |
| Look up a task class | `_registry` described generated families only. | `_local_registry` combines generated entries and independent model classes; each task has its own table. |
| Load a decision checkpoint with a backbone model type | `load_model_config` selected the backbone's definition. | For supported backbone types it checks the selected revision and subfolder for a decision sidecar before selecting the definition. |
| Load packed query, key and value projections from disk | Equal-sized chunks could assign the wrong rows to grouped-query attention projections. | `CheckpointTranslator` reads each destination shape; `_SizedSplit` uses the cumulative widths to select the correct rows. |

### JEV decision head sidecars

Published JEV checkpoints can keep the decision head in `head.safetensors`
(`proj.weight`/`proj.bias`) or `readout.safetensors` (`weight`) beside the
backbone `model.safetensors`. `JevForDecision.load` selects the
package-defined sidecar for the legacy decision settings. The port loader
checks the primary checkpoint's paths after key mapping, then opens the
selected sidecar only if it needs one of its declared tensors. A readout
sidecar supplies `proj.weight`, and an absent `proj.bias` initializes to zero.
The loader raises if a required sidecar file or tensor is missing.
The meta-shell path
(`GPTQModel.load(..., quantization=..., offload_to_disk=True)`) still loads
the sidecar in `JevQModel.after_model_load` when `proj.weight` is meta.

```mermaid
flowchart TD
    A["JevForDecision.load"] --> D["Select sidecar from legacy decision settings"]
    D --> B["checkpoint_io.load"]
    B --> C["_resolve_checkpoint_files reads primary weights"]
    C --> E["Read and normalize primary state dict"]
    E --> G{"Sidecar tensor missing after key mapping?"}
    G -- no --> J["convert_and_load_state_dict_in_model"]
    G -- yes --> I["_fill_checkpoint_sidecar reads selected file"]
    I -- found --> J
    I -- required file or tensor absent --> F["Raise a checkpoint load error"]
    J --> K["initialize_weights fills a missing proj.bias with zeros"]
    L["Meta shell from build_shell_model"] --> M["JevQModel.after_model_load"]
    M --> N{"proj.weight.is_meta?"}
    N -- yes --> O["Read legacy sidecar into proj"]
    N -- no --> P["Keep materialized weights"]
    classDef failure fill:#fdd,stroke:#b22,color:#222
    class F failure
```

| Operation | Previous behavior | Current behavior |
| --- | --- | --- |
| Direct `JevForDecision.load` or `LocalModelLoader.load` with a legacy sidecar | The port loader left `proj` randomly initialized | `_fill_checkpoint_sidecar` restores missing `proj` tensors from the selected file |
| Materialized `GPTQModel.load` with a legacy sidecar | `JevQModel.after_model_load` read the file only when `proj.weight.is_meta` | The port loader restores the materialized head before `after_model_load` |
| Both legacy filenames are present | The first eager implementation merged the sidecar dictionaries | The legacy decision settings select one filename and its tensor paths |
| Primary checkpoint provides the head | The first eager implementation opened stale sidecars before checking keys | The resolved primary paths satisfy the load without opening a sidecar |

### Inherited image-generation constructors

Image-token generation used to receive a framework config before the shared
constructor adapter could run. The mixin now calls the same adapter as
model-defined constructors before building its decoder and vocabulary head.
Native config instances keep their identity.

```mermaid
flowchart LR
    C["Caller config"] --> T["Normalize at the constructor boundary"]
    T --> D["Build the owned decoder and output head"]
```

## BLOOM tensor-parallel partial sums

The BLOOM legacy exact mode reads dense weight slices and accumulates its
output and FFN down projections in shard order. Those projections do not
execute their module-level calibration hook. The effective quantization plan
now explicitly keeps both dense in this configuration. QKV and the FFN up
projection continue through the normal quantization path. AWQ quantizes
those eligible projections without scale folding in this variant because
its usual fold assumes the dense targets execute their module forwards.

## Porting policy

- **Every supported model is ported.** Each `MODEL_MAP` definition selects its
  implementation through a `LocalModelLoader` (`gptqmodel/models/local.py`)
  whose config and modeling code live in `gptqmodel/models/ports/<port>/`.
  Each new family uses an independent GPT-QModel implementation. The original
  configuration, checkpoint tensors, and reference implementation specify its
  math and checkpoint contract.
- **Package-owned runtime, framework seams only.** Ports import modeling
  primitives from `gptqmodel/models/ports/runtime`: the model base, configs,
  cache classes, mask builders, attention registry, RoPE config helpers,
  output dataclasses, generation decode loop/config, and processor/tokenizer
  bases. Model configs, loaders, processors and tokenizers resolve through
  package-owned registries; unsupported model types or processors fail with a
  clear error rather than falling back to framework auto classes. The dependency inventory checks for zero runtime imports. The guarded weight
  initializers live in
  `gptqmodel/models/ports/runtime/initialization.py`, not in the framework.
  Ports never import `transformers.models.*`.
- **No backward compatibility.** Ports are written to the 5.26 conventions:
  no `cache_position`, no tuple or legacy caches, no `rope_scaling` reads, no
  `return_dict` tuple plumbing, no version checks or import fallbacks for
  Transformers symbols. Released configs with old field names are converted
  once at config-parse time.
- **No global changes.** GPT-QModel never patches, monkeypatches or registers
  into Transformers, the HF ecosystem (Optimum, OpenVINO, safetensors,
  `huggingface_hub`) or other libraries (Accelerate, torch, Triton),
  not even temporarily or scoped; this includes `AutoConfig`/`AutoModel`,
  quantizer registries and assigning onto (vendored) model classes at load
  time.
  Offload uses GPT-QModel's own hooks (`gptqmodel.weight_loader`, no Accelerate),
  and per-model fixes go on the loaded instance. GPT-QModel checkpoints load
  with `GPTQModel.load`; loading GPT-QModel-only features through plain
  Transformers is unsupported. `tests/test_transformers_unpatched.py` enforces
  it. Checkpoint `auto_map`,
  `trust_remote_code` and the safety bypass cannot replace a definition-owned
  loader. A checkpoint's configuration Python may still run when both
  `trust_remote_code=True` and `GPTQ_BYPASS_SAFETY_CHECKS=1` are set, but an
  unsupported model type has no auto-model fallback and fails with a clear
  error. See
  [implementation selection](trust-remote-code-isolation.md).
- **Enforced.** `tests/test_model_port_policy.py` fails on a definition
  without a `LocalModelLoader`, a `transformers.models.*` import (or top-level
  model-family re-export such as `AutoConfig`) anywhere in `gptqmodel/` outside
  its tracked exceptions, dynamic class resolution on the
  `transformers` package (`getattr(transformers, <name>)`,
  `import_module("transformers.models...")`), or a stale pre-5.23 pattern in a
  port. Checkpoint-declared class names (tokenizer, processor and
  sub-processor types, `architectures`) select only vendored or framework
  classes; `tests/test_no_transformers_family_imports.py` checks at runtime
  that supported loads import no `transformers.models.<family>` module. The
  in-tree defusing registry matches vendored models using their original
  Transformers class paths. The porting procedure is in the
  [model-porting skill](../.agents/skills/gptqmodel-model-porting/SKILL.md).

Independent ports record their behavioral references in `NOTICE` files.
The existing generated bundle retains its upstream notices and licenses.

## Tokenizer selection

The standalone tokenizer registry owns model defaults. The port generator
indexes the tokenizer implementations in the source tree. It no longer reads
the Transformers tokenizer mapping or generates a second table of defaults.

```mermaid
flowchart LR
    A[Model type] --> B[Package tokenizer mapping]
    B --> C{Provider location}
    C -->|Standalone| D[Shared tokenizer class]
    C -->|Model port| E[Generated class index]
    D --> F[Native tokenizer loader]
    E --> F
    G[Checkpoint metadata and model overrides] --> F
```

GPT-2, Gemma, Llama and RoBERTa use the same provider classes in both
packages. BART checkpoints select the RoBERTa provider. Use
`Tokenizer.load(src=directory)` to load a tokenizer from a checkpoint.

## Kimi K2.5 vision attention batches

The vision tower now passes segment lengths to each attention block. Equal
length segments use a single batched SDPA call with one batch entry per
image or clip. Mixed sizes retain independent attention for each segment.

```mermaid
flowchart LR
    L["Image and clip lengths"] --> W["Reuse lengths throughout the vision tower"]
    W --> S{"Equal lengths and SDPA?"}
    S -->|Yes| B["One batched attention call"]
    S -->|No| C["Attention per segment"]
```

## Independent modeling in the native package

The modeling modules for all 142 native families are maintained in GPT-QModel. They retain their existing native module paths so checkpoint class lookup and downstream imports continue to work. The port generator lists these families in `INDEPENDENT_FAMILIES` and excludes their modeling files from both refresh and patch recording. The [native notice](../gptqmodel/models/ports/native/NOTICE) identifies the behavioral reference. Configuration and processor provenance is tracked separately from the modeling implementation.

## MPT input embedding gradients

MPT previously ignored the checkpoint's input embedding gradient fraction.
During training, the token embedding lookup now preserves its forward values
and scales the gradient of that lookup. Inference and explicitly supplied
embedding tensors continue through the existing path.

## CohereCompass multimodal position metadata

The prefill used to read CUDA scalars for each text, image or video run.
The model now moves its small integer metadata to the host once, computes
each run's position offsets there, and sends the resulting positions and
deltas back to the input device.

```mermaid
flowchart LR
    M["Modality IDs, grid sizes, and padding mask"] --> H["Transfer integer metadata to CPU"]
    H --> R["Group modality runs and derive positions"]
    R --> P["Return position IDs and rotary deltas to the input device"]
```

## BLOOM key validity in static generation

BLOOM previously computed ALiBi directly from the input padding tensor,
which mismatched the full allocated static key axis and could misread an
already-prepared attention mask. BLOOM and Falcon now use the same
key-validity normalization before constructing their own ALiBi biases.

## Vendored Transformers families

The generator reads a Transformers 5.26.0 source directory and requires
Python and PyPcre. You can use an unpacked source tree without installing
Transformers. The generator reads mapping literals and module exports from
that directory without importing the source package. The parity suite still
requires an installed copy of Transformers.

```bash
python scripts/vendor_transformers_ports.py /path/to/transformers/src/transformers . --all --refresh
```

```mermaid
flowchart LR
    A[Selected source directory] --> B[Read task mappings and class exports]
    B --> C[Resolve family dependencies]
    C --> D[Apply local patches]
    D --> E[Write port files and registry]
    E --> F[Hash generated files into manifest]
```

GPT-QModel's hand edits (5.23-convention rewrites such as
`capture_outputs`/`can_return_tuple` instead of legacy return paths) are
recorded as `scripts/vendor_patches/<family>.patch` and applied after copying,
and `native/MANIFEST.json` pins each generated file (sha256 and
`verbatim`/`patched`/`generated`). To change a vendored file, edit it, run
`python scripts/vendor_transformers_ports.py <transformers/src/transformers> . --record-patches`
and commit the file with its patch and the manifest.
`tests/test_native_vendor_manifest.py` regenerates the tree and requires byte
equality. `tests/test_native_port_parity.py` requires every vendored class to
equal native Transformers bit-exactly for the default forward,
`output_hidden_states`, `output_attentions`, `return_dict=False`, a cached
decode step, the loss and greedy `generate`. A rewrite that cannot reproduce
native tuple semantics stays verbatim, with an exact
`STALE_PATTERN_EXCEPTIONS` entry in `tests/test_model_port_policy.py`.

## MPT output logit scaling

The shared causal head previously returned the raw MPT projection even when
the checkpoint supplied `logit_scale`. MPT now resolves the numeric scale
at construction, including `inv_sqrt_d_model`, and applies it to the projected
logits before computing loss or returning scores to generation.

## Qwen2-Audio placeholder expansion

Qwen2-Audio previously read two CUDA scalars and wrote embeddings for each
live prompt token. When a prompt has one placeholder per clip, the port now
cumulates each audio or text token's expansion width and scatters the
embeddings in batches.

```mermaid
flowchart LR
    M["Padding mask and audio placeholders"] --> W["Cumulative expanded token widths"]
    W --> T["Assign text embeddings, IDs and labels"]
    W --> A["Assign each clip's valid audio embeddings"]
    T --> P["Build positions from the merged attention mask"]
    A --> P
```

## LFM2-VL patch-only vision features

LFM2-VL now requests vision patch hidden states without running the
SigLIP2 image pooling head. It constructs its own projected visual tokens
from these patch features. Standalone SigLIP and SigLIP2 calls continue to
use the registered pooling head as configured.

## MPT ALiBi allocation

MPT previously built a position-bias table for the configured maximum
context at every step. The decoder now builds the table for the current
key axis. A static cache still uses its full masked capacity, while dynamic
decode builds only the live suffix.

## Idefics2 image batch membership

Idefics2 and SmolVLM now use an explicit pixel mask, when supplied, to decide
which image slots belong to the image tower. Pixel values are used as a
padding sentinel only when no mask was given. The native merger validates
projected features against each text row before scattering them into the
prompt, including calls with precomputed features.

| Input | Before | After |
| --- | --- | --- |
| Explicit valid zero-valued image | Dropped by the pixel-value sentinel | Encoded according to the supplied mask |
| Incorrect placeholder count in one row | Global scatter could use features from another row | Rejected before text embedding insertion |

```mermaid
flowchart LR
    P["get_image_features"] --> M{"Pixel mask supplied"}
    M -->|Yes| V["Select slots with valid pixels"]
    M -->|No| S["Select nonzero image slots"]
    V --> C["Encode features by row"]
    S --> C
    C --> N{"inputs_merger counts agree for each row"}
    N -->|Yes| D["Scatter features into the text row"]
    N -->|No| E["Raise ValueError"]
```

## Optional dependencies

| Extra | Packages | Used by |
| --- | --- | --- |
| `media` | `requests` (remote media downloads), Pillow (image decoding), `einops` (torchvision must match the installed torch) | DeepSeek-VL2, LLaVA-Qwen2, legacy MiniCPM-V, OpenVLA, ZDTaichu5, InternS1 stochastic depth |
| `minicpm-o` | `vector-quantize-pytorch` | MiniCPM-o 2.6 TTS codec |
| `pangu-alpha` | `jieba` | PanGu-α tokenizer |

Text-only loading never imports these backends. Using a component without its
backend raises `ImportError` naming the extra.

Vision towers use package-owned modules. Checkpoint fields such as `timm_model_ids`
identify the original backbone and are retained for weight loading.
The main package and standalone wheel no longer require the external
`timm` package. Reference tests that compare against an external model
may still use it in an isolated environment.

### Native vision checkpoint compatibility

The `timm_wrapper` loader selects a registered backbone from the architecture
field before the first dot. Arbitrary third-party registry entries are
unsupported. The table lists the accepted base names.

| Family | Checkpoint architecture | Loading constraints |
|---|---|---|
| ResNet | `resnet18`, `resnet26`, `resnet34`, `resnet50`, `resnet101`, `resnet152` | Requires torchvision residual blocks. Supports feature extraction and classification. |
| ViT | `vit_tiny_patch16_224`, `vit_small_patch16_224`, `vit_base_patch16_224`, `vit_large_patch16_224` | Match the checkpoint patch grid and pooling configuration. |
| CLIP and DINOv2 | `vit_large_patch14_clip_224`, `vit_large_patch14_clip_336`, `vit_large_patch14_reg4_dinov2` | Preserve CLIP input normalization and DINOv2 register tokens. |
| SigLIP | `vit_so400m_patch14_siglip_224`, `vit_so400m_patch14_siglip_384` | Uses latent attention pooling by default. |
| MobileNetV3 | `mobilenetv3_small_100` | Supports features and classification. |
| MobileNetV5 | `mobilenetv5_300m_enc` | Encoder only. Used by Gemma 3n. |
| FastViT | `fastvit_mci3` | Encoder only. Supply `inference_mode=True` in `model_args` and reparameterized weights. |

For validation preprocessing use square center crops or squash mode.
When an ImageNet-1k checkpoint omits its labels, the wrapper uses
torchvision category names. These can be shorter than the original
synset descriptions. Random training augmentations can differ from the
external library.

## MPT decoder projection bias

Native MPT now allocates decoder projection biases when the checkpoint
config enables them. Dense loading and quantization use the same four
projection leaves. Standalone MPT continues to declare its existing
bias-free layout requirement.

## MiniCPM-V 4.6 generation logits

Generation gates last-token projection on the model's declared forward
parameters. Previously MiniCPM-V 4.6 accepted `logits_to_keep` through
keyword arguments, so generation projected every prompt token. The explicit
parameter lets generation request one row, while a full forward retains
all rows by default.

## GPTBigCode encoder attention cache

Cross-attention previously received a plain self-attention cache from the
default decoder path, so it projected the complete encoder sequence again
for every decoder token. The cross-attention variant now allocates a split
cache when the model owns cache construction. The first cross-attention call
stores its encoder keys and values. Subsequent decoder calls reuse those
values while appending decoder tokens to the self-attention cache.

## Defused models in Python

`gptqmodel_torch.defusing` identifies vendored classes by their original Transformers class paths
during conversion. GPT-QModel presents those paths on private subclasses.
Unmodified modules return to their vendored class after conversion. Modules
with a defused runtime keep a private subclass and its serialization recipe.

| Boundary | Before | After |
| --- | --- | --- |
| Serialize a retained subclass | Pickle tried to look up the generated subclass as a global vendored class | The recipe records the original vendored class and the defused runtime behavior |
| Restore bound forwards | Pickle resolved methods by a name the module did not expose | Importable in-tree defusing functions are rebound after restoring module state |

```mermaid
flowchart TD
    A["Finish conversion on a private subclass"] --> B{"Defused behavior added?"}
    B -- no --> C["Restore vendored class"]
    B -- yes --> D["Keep subclass and attach serialization recipe"]
    D --> E["Serialize vendored class, module state and defusing functions"]
    E --> F["Rebuild subclass and rebind forwards on reload"]
```

This supports in-memory model interoperability with `torch.save(model)`.
Safetensors checkpoints store tensor keys and reload across the move to in-tree
defusing. Whole-model Python pickles created with external Defuser can contain
its original module paths. Load such pickles in their original environment and
save a GPT-QModel safetensors checkpoint for use in the new environment.

## MPT prefix attention

MPT previously constructed a causal mask even when its config marked the
model as prefix-LM. The native decoder now passes prefix membership into the
mask builder as one bidirectional block per row. The normal causal mask
still applies to the suffix, and padding and unwritten cache slots remain
masked. A prepared four-dimensional attention mask can supply the complete
visibility pattern directly.

## Packed documents in token-level DSA

DeepSeek V3.2 and GLM MoE DSA used to apply one causal indexer mask across
an entire packed row. The indexer now gets the document boundaries from
the packed mask and excludes earlier documents before top-k selection.

```mermaid
flowchart LR
    P["Packed query boundaries"] --> C["Build cumulative compression counts"]
    C --> D["Find document starts from count jumps"]
    D --> S["Select keys within the query document"]
    S --> A["Build the attention mask in physical token order"]
```

## GPTNeo local attention over a static cache

GPTNeo previously selected local attention windows from the last rows of a
context-sized triangle. An allocated static cache placed those rows at its
capacity rather than the current query position. Eager attention now builds
the local window from logical queries and the key tensor's cache offset,
combines that visibility with the supplied mask, and fills blocked scores
once. The reusable context-sized triangle is gone.

## GLM5-Next indexed attention with packed samples

The indexer previously grouped all tokens in the packed row together. Each
sample now starts at a new compression group. Indexed attention limits
candidates to groups belonging to the current sample and maps selected ranks
back to physical token positions.

```mermaid
flowchart LR
    P["Packed cumulative sequence lengths"] --> C["Align sample starts to compression groups"]
    C --> S["Select completed groups and optional tail within each sample"]
    S --> I["Map cumulative ranks to physical token indices"]
    I --> A["Apply the indexed attention mask"]
```

## MPT positional configuration

Native MPT previously built an ALiBi table for every config. It now builds
the table when ALiBi is enabled. Without ALiBi, its learned-position variant
applies the checkpoint position embeddings to the input, and its
position-free variant retains the normal causal and padding masks.

| Checkpoint config | Native positional path |
| --- | --- |
| ALiBi enabled | Build the key-aligned attention bias |
| ALiBi disabled, learned positions enabled | Add the restored position table at the query positions |
| ALiBi disabled, learned positions disabled | Use only the causal and padding mask |

```mermaid
flowchart LR
    D["MptModel.forward"] --> A{"attn_config.alibi"}
    A -->|Yes| B["build_mpt_alibi_tensor"]
    A -->|No| P{"learned_pos_emb"}
    P -->|Yes| W["Add wpe at query positions"]
    P -->|No| C["Use token embeddings"]
    B --> M["MptAttention.forward with causal mask"]
    W --> M
    C --> M
```

## MPT sequence IDs

MPT previously built only a causal mask even when `attn_uses_sequence_id`
was enabled. In that mode, the native decoder now uses the current query
positions to select the matching token types and disallows keys from other
documents. Training requires the documented `token_type_ids` input. For
cached continuation, the IDs cover both the cached prefix and current
queries.

```mermaid
flowchart LR
    I["Query and key sequence IDs"] --> E["Compare IDs at physical cache positions"]
    E --> M["Combine the sequence and causal masks"]
    M --> A["Apply the composed attention mask"]
```

## MPT feed-forward width

The native MPT attention blocks previously constructed every feed-forward
projection at four times the model width, even when the checkpoint declared
a different expansion ratio. The shared MLP now derives its tensor dimensions
from that configuration, so the pre-quantization shell, checkpoint and
calibration agree. Standalone MPT retains its existing fourfold admission
requirement.

## PLaMo 3 rotary placement

GPT-QModel provides Apache-2.0 compatibility code for PLaMo 3.
PFN's model code, tokenizer and weights have separate terms under the
[PLaMo Community License Agreement](https://plamo.preferredai.jp/info/plamo-community-license-en).
See the [port notice](../gptqmodel/models/ports/plamo3/NOTICE) for the
reference revisions and the provenance of the test outputs.

`Plamo3Model.forward` prepares a rotary table for each active attention
pattern. A cached forward uses the visible key length from
`cache.get_mask_sizes`. A sliding layer sees the retained window and the
current chunk. Each layer receives its mask and rotary table through the
same placement and replay hooks as its activations. A supplied cache is
consumed even when the caller requests outputs without a cache.

| Step | Before | After |
| --- | --- | --- |
| Cached prefill and continuation | Attention could recompute the phase from backbone buffers on a separate device | The backbone builds each table before the decoder layers run |
| Uncached calibration replay | Layers consume captured tables when available | Layers receive the same rotary input as a regular forward |

```mermaid
flowchart LR
    F["Plamo3Model.forward"] --> G["Read the visible key length per pattern"]
    G --> R["Build masks and local rotary tables"]
    R --> D["Place decoder inputs"]
    D --> A["Plamo3Attention updates the cache and rotates Q and K"]
```

## MiniCPM-SALA attention masks

MiniCPM-SALA accepts a two-dimensional visibility mask for hybrid decoders.
Nonzero entries mark visible keys. A short mask supplies an all-visible
prefix, while an overlong mask aligns to the right. The current suffix
controls Lightning-token validity; masked Lightning tokens emit zero and
leave the recurrent state unchanged, including decay.

Full-only configurations may supply a boolean or additive four-dimensional
mask. The head dimension broadcasts from one head or matches the attention
heads. Eager attention handles mixed-dtype biases and requests for attention
weights. It applies the bias before softmax and casts the weights to the value
dtype before the weighted sum. A Lightning layer requires a two-dimensional
mask when a mask is supplied.

Sparse full layers use valid-token positions for compression windows, process
the dense causal prefix in bounded query chunks, and select original visible
tokens for the sparse softmax. Masked queries in the sparse suffix emit zero.

```mermaid
flowchart LR
    M["2D visibility mask"] --> A{"Short or overlong?"}
    A -->|Short| P["Prepend visible prefix"]
    A -->|Overlong| R["Align to the right"]
    P --> L["Lightning validity and full-layer visibility"]
    R --> L
    L --> S{"Sparse full layer eligible?"}
    S -->|Yes| B["Chunk the dense prefix and sparse selection"]
    S -->|No| C["Use SDPA or eager attention"]
    B --> G["Gather selected original keys and values"]
```

## MiniCPM-SALA hybrid cache

The cache combines full-attention keys and values with per-layer Lightning
recurrent state. Full keys are stored after optional rotation and include
physical sequence length and padding; Lightning state is FP32. Sparse full
layers keep per-row fine and coarse complete-window means plus compact
unfinished tails, starting compression independently when a row reaches
`dense_len`. The cache reuses completed windows when the historical mask
matches. It combines each unfinished tail with newly visible keys and retains
only the remaining tail. A changed historical mask rebuilds compression from
the visible keys. Lightning prefill uses the shared block recurrence over
visible tokens. Padding consumes no decay step, and the per-head decay rates
keep FP32 precision across model dtype conversions.

`use_cache` creates a cache when none is supplied, and an explicit cache
carries continuation state. Reorder, selection and repeat transform every
batch state consistently, including duplicate rows. Reset drops all state and
allows a different batch size. Nonzero crop raises `NotImplementedError`;
callers replay the prefix for a shorter context.

```mermaid
flowchart LR
    I["Input tokens and visibility mask"] --> C{"Cache supplied?"}
    C -->|No| N["Create MiniCPMSALACache"]
    C -->|Yes| U["Continue physical sequence"]
    N --> K["Append full KV and advance Lightning state"]
    U --> K
    K --> S{"Sparse history mask matches?"}
    S -->|Yes| A["Extend completed windows from compact tails"]
    S -->|Changed| R["Rebuild windows from visible keys"]
    S -->|Compression inactive| O["Return cache with physical length"]
    A --> O
    R --> O
```

## Integrated definitions

| Definition / model type | Implementation | Limits |
| --- | --- | --- |
| `Raon1MiniQModel` / `raon1_mini` | Owned RDA/MLA, mHC and SiTU-MoE | Persistent byte weights/scales only; no trained quality, GPU, native MXFP8 GEMM, extended context, fusion or performance qualification |
| `Plamo3QModel` / `plamo3` | Offset-norm hybrid sliding/full decoder and unigram tokenizer | Dense cached generation across split placement and Torch AWQ/GPTQ checkpoint round trips verified; CPU, single-GPU CUDA/ROCm and free-threaded dual-GPU paths, native CUDA AWQ/GPTQ kernels, dual-GPU BALANCED quantization, concurrent greedy generation, FlashAttention-2/flex attention and fail-closed fusion verified; fusion executor finds zero eligible groups because qkv/gate_up are already fused; no benchmarked translation quality, 262144 context or actual fusion execution |
| `Spark2_5QModel` / `spark2_5` | Owned packed-QKV/head-gated hybrid decoder | No trained quality, GPU, model disk placement, extended context, fusion or concurrent-execution qualification |
| `RwgQModel`, `FalconQModel` | Native Falcon, historical RW config adapter and local ALiBi repair | RW1B source/meta only; 180B config inaccessible. No trained quality, GPU/FlashAttention, extended context or fusion qualification |
| `TeleChat2QModel` / `telechat` | Owned TeleChat/TeleChat2 decoder and source tokenizer dialects | Apache code notices do not grant model-artifact commercial rights; later model cards reference community terms. Original requested 7B endpoint inaccessible; no trained/GPU/fusion qualification |
| `SolarOpen2QModel` / `solar_open2` | Owned hybrid GQA/KDA decoder and Upstage provenance | Apache source and separate Upstage Solar artifact license with derivative-model branding conditions. No trained payload, GPU, FLA, fusion, million-token context or concurrent execution qualification |
| `Ovis2_5QModel` / `ovis2_5` | Owned Qwen3/SigLIP2 NaViT soft-visual-vocabulary binding and Apache notices | Native Ovis2 remains separate; no trained-payload quality, GPU, fusion, concurrency or foreign-cache qualification |
| `Ovis2_6_MoeQModel`, `Ovis2_6_NextQModel` | Owned NaViT/visual-vocabulary wrapper and native Qwen3 MoE/Next decoders | No trained-payload quality, GPU, optimized FLA, fusion, concurrency or foreign-cache qualification |
| `OvisQModel` / `ovis` | Package-owned Ovis 1.0/1.5/1.6 visual vocabulary and pinned Apache notices | Native Ovis2 is separate; no trained weights, GPU, fusion, concurrent execution, foreign cache or AWQ fold/search qualification |
| `Qwen3QModel` / `qwen3`, released Marin-32B | Exact native Qwen3 and pinned Qwen/Marin assets and licenses | Raw `marin` fails explicitly; no trained weights, GPU, new fusion, foreign cache, parallel or full-context qualification |
| `QwenQModel` / original `qwen` | Owned fused-QKV/TikToken port, pinned sources and separate code/release licenses | Code Apache; separate Tongyi release and 1.8B research terms retained. No trained weights, GPU, fusion, foreign caches or parallel execution qualification |
| `Phi3SmallQModel` / `phi3small` | Independent Phi-3-small-8k decoder and cl100k tokenizer. [Microsoft MIT notice and asset provenance](../gptqmodel/models/ports/phi3small/NOTICE) | Dense and sparse layers support prefill and single-token decode with a growing package `DynamicCache`; dense attention supports eager causal weights, optional SDPA, and 4D masks. No fused execution or trained-checkpoint quality qualification. |
| `Phi4MMGPTQ` / legacy `phi4mm` | Owned LoRA/vision/audio binding, pinned MIT source and assets | Native `phi4_multimodal` remains distinct; no trained weights, GPU, fusion, foreign caches, whole-model offload or parallel execution qualification |
| `Qwen2VLQModel`, `Qwen2VLTextQModel` / `qwen2_vl`, `qwen2_vl_text` | Exact native composite/headless selection and Apache provenance | Headless feature extraction rejects generation; no trained weights, GPU, new fusion or foreign-cache qualification |
| `Qwen2_5_VLQModel`, `Qwen2_5_VLTextQModel` / `qwen2_5_vl`, `qwen2_5_vl_text` | Exact native composite/headless selection, Apache source and retained Qwen3B research license | Headless generation rejected; published width 37 cannot satisfy TorchAWQ packing. No trained weights, GPU or new fusion qualification |
| `QwenDriveQModel` / `qwen_drive` | Owned root VLM wrapper over native Qwen3.5, Apache source and pinned assets | VLM only; planner, perception and official scene processor unqualified. No trained weights, GPU, fold/search or fusion qualification; two static protocol diagnostics remain |
| `SenseNovaLoopQModel` / `sensenova_loop` | Owned fixed-count Loop plan, per-visit caches and FP32 mHC routers over native Qwen3.5; pinned Apache source | Adaptive `loop_gate` ignored (preserved on save); DynamicCache only. No trained weights, GPU, fusion or static-cache qualification |
| `KlearQModel` / `klear` | Package-owned dense/MoE port, pinned Base/Instruct sources and Apache notices | No trained-weight, GPU, FlashAttention, fusion, parallel or compiler qualification |
| `KimiK3QModel`, `KimiLinearQModel` / AttnRes variants | Package-owned MLA/KDA, vision and K3 TikToken/XTML; exact native delegation for ordinary KimiLinear | No trained-weight, GPU, fused FLA, FlashAttention, MTP, video, parallel or compiler qualification |
| `DeepSeekV2QModel` / `deepseek_v2` | Native-derived compatibility and pinned legacy source | No GPU/trained-checkpoint quality, FlashAttention, distributed experts or full packed-checkpoint round trip; expert parallelism rejected |
| `DeepSeekV3QModel` / `deepseek_v3`, `kimi_k2` | Native bridge, checkpoint conversion and pinned Kimi/DeepSeek provenance | Kimi partial-group routing rejected; no GPU, trained-checkpoint accuracy or production FP8 qualification |
| `DeepSeekV4QModel` / `deepseek_v4` | Native Transformers 5.23 and pinned BF16 checkpoint schema | BF16 checkpoint metadata gated (HTTP 401); no trained weights, GPU, FP8/FP4, MTP accuracy or packed export qualification |
| `DeepSeekV41FlashQModel` / `deepseek_v41` | Package-owned text decoder, Engram hashing and dSpark stages from the pinned DeepSeek-V4.1-Flash reference (MIT); reference-oracle and key-inventory tests | Explicit calibration API only; vision tower not ported; FP8/FP4 kernels and activation fake-quantization not simulated; padded batches rejected; no trained weights or GPU qualification |
| `DeepSeekVLV2QModel` / `deepseek_vl_v2` | Local vision, language and processor port; pinned source, licenses and notices | Eager text attention only; no trained-weight accuracy, GPU/FlashAttention, tensor/expert parallel or fusion qualification |
| `DotsOCRQModel` / `dots_ocr` | Clean-room Apache-2.0 multimodal OCR port (see [port NOTICE](../gptqmodel/models/ports/dots_ocr/NOTICE)); native Qwen2 decoder primitives and package-owned vision tower | Eager CPU parity and released checkpoint metadata verified; no trained-weight quality, GPU/FlashAttention, video, fusion or AWQ fold qualification; quantization covers decoder projections only |
| `DeciLMQModel` / `deci`, `nemotron-nas` | Heterogeneous GQA, sink cache, pinned source and Apache license | No GPU/trained evaluation or native AWQ folding; shifted-sink continuation chunks must be shorter than window minus sinks; eager/SDPA only |
| `DreamQModel` / `dream` | Pinned Dream source and Apache license, diffusion flow | No trained 7B evaluation, GPU, FlashAttention or sliding-window qualification; uncached Hub/tokenizer loading unverified |
| `ChatGLMQModel` / `chatglm` | GLM2/3/4 pinned sources and licenses, selection/cache coverage | No trained-checkpoint quality, GPU or long-context qualification; GLM2 rotary uses GLM3-style FP32 frequencies; static/sliding caches and tokenizer-specific chat helpers unsupported; ChatGLM1 rejected |
| `CloverMoeQModel` / `clover_moe` | Clean-room Apache-2.0 preview/commit block diffusion, hybrid linear/full attention and MoE; the released shard index resolves right convolution taps and block-softmax scalars | Released tokenizer and tiny checkpoint replay verified; AWQ uses plain packing only; trained-checkpoint quality, performance and fusion remain unqualified |
| `IQuestQ1QModel` / `iquest_q1` | Clean-room hybrid full/sliding GQA, learned sink keys, sandwich norms and routed experts (see [port NOTICE](../gptqmodel/models/ports/iquest_q1/NOTICE)) | Released tokenizer/chat template and tiny BF16 prefill/generation fixtures verified; AWQ uses plain quantization only; trained-checkpoint quality, GPU kernels and fusion remain unqualified |
| `CodeGenQModel` / `codegen` | CodeGen/CodeGen2 partition and checkpoint provenance; native four partitions, package-owned eight partitions | No trained multi-GB/GPU accuracy, packed quantized reload or multi-GPU concurrency qualification; ambiguous legacy metadata requires explicit `qkv_layout` |
| `DbrxQModel` / `dbrx` | Native fused QKV and expert banks with built-in defusion | GPTQ and AWQ public quantization and reload in `tests/test_dbrx_local_port.py` |
| `Ernie4_5_MoeQModel` / `ernie4_5_moe` | Native Transformers 5.23 selection and checkpoint ownership | Native MTP remains excluded; no GPU, trained 21B, non-dynamic cache or fusion qualification |
| `Ernie4_5_VLMoeQModel` / `ernie4_5_moe_vl`, `ernie4_5_vl_moe` | Native ERNIE VL, legacy metadata, processor and font provenance | Uses the bundled tokenizer compatibility path; no trained 28B, GPU, long-context or legacy-alias fusion qualification |
| `ExaOneQModel` / `exaone` | EXAONE 3.0/3.5 source and rollback flow, validation | No trained-checkpoint quality, GPU, FlashAttention or fusion qualification; unsupported cache layers/offloading rejected |
| `GrinMoeQModel` / `grinmoe` | Pinned Microsoft GRIN-MoE source and SparseMixer flow, validation | Native dynamic cache only; eager and SDPA retain distinct source window semantics; no GPU, trained-checkpoint quality or fusion qualification |
| `InstellaQModel` / `instella` | Clean-room Apache-2.0 implementation from a behavioral spec, golden fixtures, selection and qualification | Code is Apache-2.0 (weights keep AMD's RAIL-MS license); failed cache needs reset; cached dynamic-NTK crossing differs from full recomputation; no trained 3B, GPU, FlashAttention or fusion qualification |
| `JetNemotronQModel` / `jet_nemotron` | Owned hybrid Jet mixer/full/sliding attention port with pinned NVIDIA and FLA notices | Plain AWQ only; fusion unqualified for mixed recurrent and attention branches; no trained-weight quality or multi-GPU qualification |
| `HymbaQModel` / `hymba` | Pinned NVIDIA hybrid, cache and calibration flow, provenance, coverage | Failed hybrid cache requires reset; no trained 1.5B, accelerator kernels/packing, offload or multi-GPU qualification |
| `InternLM2QModel` / `internlm2` (InternLM2/2.5) | Pinned InternLM2/2.5 sources, packed layout and cache limits | No trained 1.8B/7B/20B or GPU qualification; static/foreign caches and fusion unsupported; cached NTK boundary crossing differs from full-sequence recomputation |
| `Exaone4QModel`, `Exaone4_5QModel` / `exaone4`, `exaone4_5_text`, `exaone4_5` | Native text/vision alias, checkpoint schemas and flow | Native MTP omitted; no trained-checkpoint quality, GPU packed kernels or fusion qualification |
| `BailingMoeQModel` / `bailing_moe`, `bailing_hybrid` | Ling dense/MLA/hybrid/MTP provenance | No GPU, trained evaluation, fused FLA or full public quantize/save/load qualification |
| `ApertusQModel`, `Apertus1p5TextQModel`, `Apertus1p5QModel` / `apertus`, `apertus1p5_text`, `apertus1p5` | Native Apertus and package-owned 1.5 text/multimodal qualification; pinned Apache-2.0 Swiss AI fork | Official gated checkpoint returned HTTP 401: no trained weights, official tokenizer/chat template or checkpoint key audit; no GPU/FlashAttention/CUDA xIELU, packed GPTQ/AWQ roundtrip or fusion qualification; vision attention remains the source's fixed implementation |
| `AgnesQModel` / `agnes` | Agnes 3.0 Flash multimodal port and pinned Apache-2.0 provenance | No GPU/FP16, trained-checkpoint load/quality, video file decoder or fused FLA/CUDA qualification; recurrent crop/assisted rollback explicitly unsupported |
| `BaiChuanQModel` / `baichuan` | Baichuan 1/2 source and layout provenance; pinned Apache-2.0 sources for 7B/13B variants | No GPU, trained-checkpoint or monolithic 7B payload audit; static/tuple/offloaded caches, AWQ scale search/replay, upstream chat/quantizer helpers and fusion unqualified |
| `BrumbyQModel` / `brumby` | Manifest AI 14B/4B and retention 1.0.7 provenance; Apache-2.0 | No publisher CUDA/Triton-kernel parity, GPU packing or trained-checkpoint quality qualification; KV-only/static/offloaded caches and speculative rollback rejected |
| `AfMoeQModel` / `afmoe` | Native Afmoe / Trinity qualification; Transformers 5.23.0 Apache-2.0 implementation; pinned Mini/Nano/Large index schemas and checkpoint license recorded locally | CPU pseudoquantization; no GPU packing/kernel or trained-checkpoint quality qualification; no scaling/folding claim |
| `InternLMQModel` / `internlm` | InternLM 1 port; Apache-2.0; upstream revision `96e127d08d851a88cac736a9b091dd953ae1b873` | No GPU or trained 7B numerical/quality qualification; fusion and foreign/static/quantized KV caches unsupported |
| `LFM3QModel` / `lfm3` | Native Transformers 5 text model and checkpoint schema | No trained weights, GPU, fused convolution, compiler, concurrent execution or fusion qualification |
| `LFM3VLQModel` / `lfm3_vl` | Native model and fixed native media components | No trained weights, GPU, FlashAttention, concurrent execution or fusion qualification |
| `LFM3OmniQModel` / `lfm3_omni` | Pinned package-owned model, processor and codec | Dynamic text/codec cache only; beams/multiple returns rejected; no trained weights, GPU, live transcription quality, concurrent execution or fusion qualification |
| `KimiK25QModel` / `kimi_k25` | Native multimodal model, distinct TikToken/tool renderer and media adapters | Extended legacy media budgets/custom timestamps rejected; no trained weights, GPU, concurrent execution, compiler or fusion qualification |
| `KimiVLQModel` / `kimi_vl` | Package-owned MoonViT, projector, MLA/MoE decoder, processor and Tiktoken tokenizer; pinned Moonshot provenance | No trained-weight quality, GPU kernels, training, sampling, AWQ search, fusion, video or concurrent-execution qualification; tiny CPU GPTQ round trip only |
| `LLaDA2MoeQModel` / `llada2_moe` | Pinned packed-QKV diffusion MoE and six released decoder policies; Apache-2.0 | Ambiguous versions require explicit `llada_version`; no trained weights, GPU/FlashAttention, concurrent execution, compile, non-dynamic caches, scale folding or fusion qualification |
| `InternVLChatQModel` / `internvl_chat` | Package-owned legacy wrapper/vision port and pinned licenses; native decoders and package-owned InternLM2 | Eager vision only; unmerged LoRA requires adapter merge; no trained weights, GPU/FlashAttention, distributed or fusion qualification |
| `K2HorizonQModel` / `k2_horizon` | Pinned IFM dense/MoVA/sparse-MoE sources, Apache license and notice | DynamicCache only; no trained weights, GPU/FlashAttention/FlexAttention, sliding-window, distributed or fusion qualification |
| `Step3p5QModel` / `step3p5` | Pinned StepFun Step-3.5-Flash configuration and checkpoint inventory | [Hybrid attention and routed experts](#step-35-flash-attention-and-routed-experts) with synthetic FP32, FP16, and BF16 validation. AWQ uses plain quantization. MTP layers 45–47 are preserved as out-of-model tensors. Trained-checkpoint quality, FlashAttention, and fusion remain unqualified. |
| `Step3p7QModel` / `step3p7` | Pinned StepFun Step-3.7-Flash configuration, text/vision modeling, image preprocessing, processor and checkpoint inventory; Apache-2.0 provenance in the port NOTICE | Text/vision tower plus projector; MTP layers 45-47 preserved as out-of-model tensors, no MTP execution; language projections and expert linears quantize while vision and projector stay full precision; AWQ uses plain quantization with no fold declarations; no trained weights, GPU/FlashAttention/FlexAttention or fusion qualification |
| `StepRoboticsQModel` / `step_robotics` | Clean-room Step3-VL-10B port from a frozen behavioral specification and golden fixtures (see the port NOTICE); local Qwen3 decoder, CLIP-style vision tower and projector | Text and single/multi-image multimodal prompts; dense decoder projections are GPTQ targets while vision, projector, embeddings, norms and output head stay dense by default; no trained-checkpoint quality, production BF16 accuracy, video, batched multimodal generation or fusion qualification; AWQ uses plain quantization until replay and fold qualification |
| `InternS2PreviewQModel` / `intern_s2_preview` | Pinned hybrid model, processor and distinct scientific tokenizer, Apache-2.0 provenance | PROT/XNA semantics differ from S1; no trained weights, GPU/fused FLA/FlashAttention, concurrent execution, static/offloaded/arbitrary-beam caches or MTP qualification |
| `InternS1QModel` / `interns1` | Pinned dense/MoE model, vision, media processor and scientific tokenizer; Apache-2.0 | IUPAC/FASTA semantics differ from S2; no trained weights, GPU/FlashAttention/FlexAttention, concurrent execution, training, RDKit chemistry or video-file decoding qualification |
| `InternS2MobiusQModel` / `interns2_mobius` | Pinned hybrid linear/full-attention MoE, external expert banks, vision tower, media processor and scientific tokenizer; Apache-2.0 provenance | MTP keys excluded and inert; no trained weights, GPU/FlashAttention/FlexAttention, concurrent execution, FP8 variant, full 262k context or fusion qualification; AWQ uses plain quantization only because repeated expert banks and parallel consumers prevent independent norm folds |
| `LlamaQModel` legacy aliases / `longllama`, `stablelm_epoch`, `yi` | Pinned source, license and native-class selection | No trained weights, GPU, concurrent execution, compiler or fusion qualification; memory eviction prevents speculative cache cropping |
| `MimoQModel` / `mimo` | Pinned XiaomiMiMo source and original MIT/repository notices | Distinct from native MiMo-V2-Flash; no speculative MTP decoding, trained-weight, GPU, concurrent execution or fusion qualification |
| `LlavaQwen2QModel` / `llava_qwen2` | Pinned Apple/S2 sources, licenses and acknowledgements | No video, trained weights, GPU, concurrent execution or fusion qualification; 103 port-wide static diagnostics remain documented |
| `LocateAnythingQModel` / `locateanything` | Clean-room Apache-2.0 implementation compatible with the released checkpoint format (see the port NOTICE); native Qwen2/Qwen3 decoders | No trained weights, GPU/Magi/FlashAttention, compiler, concurrent execution or fusion qualification; decoded PIL frames only, no container/live video qualification |
| `PaddleOCRVLQModel` / `paddleocr_vl` | Clean-room Apache-2.0 implementation of the published PaddleOCR-VL configuration, vision tower, projector, processor and conditional-generation decoder (see the port NOTICE); pinned release provenance | Single-frame images only; no video/audio, trained-weight quality, GPU/FlashAttention, compiler, concurrent execution or fusion qualification; packing table and vision head preserved but not executed; plain AWQ without scale folds |
| `MageVLQModel` / `mage_vl` | Pinned Microsoft source, Apache/MIT licenses and notices | Neural DCVC rejected; traditional codec lifecycle fixture only; optional StreamMind gate unqualified; no trained weights, GPU, concurrent execution or fusion qualification |
| `MiniCPMGPTQ` / `minicpm` | Original MiniCPM scaled dense/8x2B MoE port, Apache-2.0 | Uses the bundled legacy serialized-BPE normalization; no trained weights, actual 128k execution, GPU or fusion qualification |
| `MiniCPMSALAQModel` / `minicpm_sala` | Clean-room MiniCPM4/Lightning hybrid decoder with sparse full attention, hybrid cache and released-schema checkpoint translation (see the port NOTICE) | CPU FP32/FP16 fixture replay and Torch GPTQ/plain AWQ checkpoint round trips verified; no trained-checkpoint quality, GPU/accelerator throughput, maximum-context, vision/audio, processor, fusion or foreign-cache qualification |
| `MiniCPMVQModel` / `minicpmv` | Six legacy MiniCPM-V vision/resampler/decoder layouts, Apache-2.0 | Native MiniCPM-V 4.6 remains separate; no trained weights, GPU, foreign-cache or fusion qualification |
| `MiniMaxQModel`, `MiniMaxM2GPTQ` | Owned Text-01 hybrid attention/cache and exact native M2, MIT/Apache notices | No trained weights, GPU, long-context RoPE or fusion qualification |
| `MimoV2QModel` / `mimo_v2` | Source-matched XiaomiMiMo hybrid decoder, pinned provenance and MIT notices | Separate from original MiMo and native MiMo-V2-Flash; no trained weights, GPU or fusion qualification |
| `MobileLLMQModel` / `mobilellm` | Clean-room Apache-2.0 implementation from a behavioral specification (see the port's NOTICE); checkpoint-format compatible | Official HF assets returned HTTP 401: architecture qualification only; no released-checkpoint/tokenizer or trained-weight quality claim; published weights keep their own license terms |

Only the definitions listed here are qualified. Rows do not qualify other
architectures, kernels or trained checkpoints by analogy.

## IQuest-Q1 hybrid attention and retained cache

IQuest-Q1 follows the released schedule for full and sliding attention. Its
default cache retains key positions through crop, batch select, batch repeat
and reset. A caller-provided sliding `DynamicCache` supplies the retained
prefix offset used to align the keys and padding mask. The sliding visibility
rule is `q - k < sliding_window`. Two-dimensional padding masks cover the
cached prefix and current tokens. Four-dimensional masks compose with causal
and sliding visibility. A learned key per KV head contributes an FP32 sink
weight with zero sink value. Fully masked rows produce zero context.

| Stage | Initial port | Current port |
| --- | --- | --- |
| Eager attention | Allocated scores for every query at once and expanded K and V to all query heads. | Evaluates query tiles against grouped K and V. Explicit diagnostic and attention-weight requests still materialize the full attention matrix. |
| Sliding cache supplied by a caller | Constructed key positions for the entire prefix. | Uses `DynamicCache.get_mask_sizes` to align the retained prefix and mask. |
| Logit selection | Projected all tokens before slicing. | Projects the requested hidden-state rows. Loss and diagnostics use the full projection. |

```mermaid
flowchart TD
    A["IQuestQ1Attention.forward"] --> B["Align cached K/V, positions and mask"]
    B --> C{"Attention weights or diagnostics requested?"}
    C -->|Yes| D["Compute full scores and reported tensors"]
    C -->|No| E["attn_context uses grouped K/V and query tiles"]
    F["StandaloneIQuestQ1.forward"] --> E
    D --> G["Output projection"]
    E --> G
```

## Step-3.5-Flash attention and routed experts

The port sends Q, K, and V in batch, head, token, channel order. Full and
sliding layers build their masks using the cache length before each update.
The sliding path uses its own head counts and window from the checkpoint
configuration. [Released configuration](https://huggingface.co/stepfun-ai/Step-3.5-Flash/blob/ab446a3de5e171ea341227e24bb1f090e1b771f7/config.json)

| Attention interface | Contract |
| --- | --- |
| SDPA (default) | The mask builder handles padding, the sliding window, and cache offsets. Torch applies causal attention directly when the mask builder can omit the mask. |
| Eager | Additive masks and FP32 softmax. Select eager to request attention probabilities. |
| FlexAttention | Explicit selection with the runtime's block mask and PyTorch's device and head-dimension limits. Calls in evaluation use zero dropout. Training requires zero attention dropout. |

| Routed expert stage | Initial rewrite | Current port |
| --- | --- | --- |
| Packed projections | Gathered a full gate, up, and down matrix per routing slot | Groups token rows by expert and uses views of the registered matrices |
| Defused reduction | Cast routing weights to the activation dtype before multiplying | Applies FP32 routing weights and casts after the per-token sum |

```mermaid
flowchart TD
    A["Step3p5MoE._route"] --> B{"Expert storage"}
    B -->|Packed parameters| C["Step3p5Experts.forward groups token rows"]
    C --> D["Apply gate, up, and down with one expert's weight views"]
    D --> E["Restore original routing slot order"]
    B -->|Per-expert linears| F["linear_loop_experts_forward writes the original slots"]
    E --> G["Apply FP32 routing weights, sum slots, cast to activation dtype"]
    F --> G
```

## Falcon grouped-query attention

Falcon's grouped-query decoder previously expanded cached keys and values
before selecting an attention backend. SDPA now receives the compact cache
and handles grouping using its available implementation. The eager path
still expands heads when needed to compute attention probabilities.

```mermaid
flowchart LR
    K["Compact K/V cache"] --> B{"Attention backend"}
    B -->|SDPA| G["Dispatch grouped attention"]
    B -->|Eager| E["Expand K/V for explicit attention probabilities"]
```

## LFM2-VL unresized inputs

LFM2-VL previously resized every input shape group even when image resizing
was disabled. The processor now preserves aligned input dimensions and
treats each unresized image as one crop. Placeholder planning uses the same
dimensions as patch extraction. Requests that enable resize use the existing
resize and tiling path.

| Resize request | Before | After |
| --- | --- | --- |
| Enabled | Resize and tile as configured | Resize and tile as configured |
| Disabled | Resize anyway | Validate alignment and patchify the original dimensions |

```mermaid
flowchart LR
    I["Lfm2VlImageProcessor._preprocess"] --> R{"do_resize"}
    R -->|Yes| S["resize_and_split"]
    R -->|No| A{"validate_unresized_size"}
    A -->|Aligned| O["One crop at input dimensions"]
    A -->|Unaligned| E["Raise ValueError"]
    O --> P["Patchify and report spatial shape"]
    S --> P
```

## FalconMamba cached continuation

FalconMamba stores the depthwise convolution tail and the selective scan's
recurrent state separately. The convolution consumes the prior window and all
new tokens, and the scan starts from the stored state on every continuation.
When a sequence mask is supplied, the mixer applies its rightmost active
positions before the input projection and after the convolution. The mixer
previously ran every scan sequentially. With associative scan enabled, long
CUDA queries compose the same state transitions in bounded windows.
The native Jamba and Zamba mixers now select the same windowed scan using
their `use_associative_scan` configuration. They previously always used
the sequential recurrence, including when the option was enabled.

| Input | Previous behavior | Current behavior |
| --- | --- | --- |
| Initial prefill | Padded causal convolution and zero initial state | Padded causal convolution and zero initial state |
| One-token continuation | Updated window and prior recurrent state | Updated window and prior recurrent state |
| Multi-token continuation | Cache tail used as the convolution input and recurrent state reset | Prior window prepended to the new tokens and recurrent state carried forward |
| Singleton batch with padding | Padding mask skipped | Active sequence positions masked |

```mermaid
flowchart TD
    F["FalconMambaMixer.forward"] --> M["apply_mask_to_padding_states"]
    M --> C["causal_conv1d_forward"]
    C --> P{"Prior convolution state?"}
    P -->|No| Initial["Convolve the new sequence with left padding"]
    P -->|Yes, one token| Step["Update the cache and convolve its window"]
    P -->|Yes, multiple tokens| Chunk["Convolve prior history plus new tokens<br/>Update the cached tail"]
    Initial --> S["mamba_scan_forward"]
    Step --> S
    Chunk --> S
    S --> Eligible{"Flag enabled, NVIDIA CUDA, no gradients, and at least 64 query tokens?"}
    Eligible -->|Yes| Parallel["Compose affine updates in windows of up to 256 tokens"]
    Eligible -->|No| Sequential["Apply the sequential recurrence"]
    Parallel --> State["Carry the last state between windows and write the final state to the cache"]
    Sequential --> State
```

## MPT training dropout

MPT's attention probability dropout now accepts a fractional checkpoint
value. The decoder applies the separate embedding dropout after input
embedding lookup and the residual probability to both projected residual
branches. Attention probability dropout stays inside the attention
reduction. All three modules use the normal training/evaluation state.

## CohereCompass generation from an image prefix

A text continuation of an existing multimodal cache previously used text
positions for all rotary axes. Generation now applies the prefix's
multimodal delta to the three spatial axes and preserves the separate text
positions used to build the causal mask. A new text-only prompt resets the
previous rotary delta.

```mermaid
flowchart LR
    C["Cached image prefix"] --> D["Read its rotary delta for continuation"]
    T["Current text positions"] --> M["Keep text positions for the causal mask"]
    D --> S["Offset the three spatial axes"]
    T --> S
```

## GPTBigCode cross-attention weight ownership

GPTBigCode's optional cross-attention modules previously had no module-plan
owners. The plan now declares its normalization and all three projections as
dense. Decoder text calibration supplies no independent encoder activations,
so this branch stays dense for GPTQ and AWQ while its weights remain part of
the checkpoint inventory.

## DBRX router query scope

DBRX selects current router rows by cache position and guards the valid-token denominator for fully masked batches.

```mermaid
flowchart LR
    M["2D padding mask"] --> S["Select positions from the pre-forward cache offset"]
    S --> R["Match mask to current router rows"]
    R --> W["Sum expert choices and probability mass for valid rows"]
    W --> L["Reduce with the valid-token denominator, bounded below by one"]
```

Static cache masks can include capacity past the current queries. Using the
pre-forward cache offset keeps those slots out of the auxiliary loss.

## GPTBigCode mask allocation

GPTBigCode previously built and initialized a persistent-in-memory causal
triangle from its configured context limit. The decoder already builds the
forward mask from the current query and cache. It now relies on that mask
alone, so there is no context-squared buffer at construction or checkpoint
load.

## Ernie 4.5 VL MoE router scope

The released text router and canonical dense MLP both use a gate key after
name translation. The Ernie native loader scopes the text-router transpose
to layers that register a text router. Dense gates use ordinary checkpoint
key resolution, while text and vision router banks and score biases use the
modality router names in the shared alias table.

| Source weight | Previous behavior | Current behavior |
| --- | --- | --- |
| Dense gate | Broad text-router conversion consumes the canonical gate key | Direct assignment to the dense gate |
| Sparse text router | Converted into an unbound released name | Scoped transpose and assignment to the canonical router |
| Sparse vision router and modality biases | Converted into unbound released names | Assign to the canonical owners |

```mermaid
flowchart TD
    L["Ernie4_5_VLMoeModelBase._load_checkpoint_weights"] --> O["scope_text_router_conversion reads text-router owners"]
    O --> S["Scope the text-router transpose to those layers"]
    S --> N["canonical_checkpoint_load_config"]
    N --> D["Dense FFN gate assignment"]
    N --> R["Text and vision router assignments"]
```

## Falcon ALiBi with a static cache

Falcon previously built relative bias over only the live tokens even when
a static cache exposed additional key slots. The bias now uses the
causal mask's physical capacity. Padding and unwritten slots keep their
masked status, and live tokens retain their own cumulative key ranks.

```mermaid
flowchart LR
    M["Causal mask and padding metadata"] --> K["Align valid keys to the cache capacity"]
    K --> B["Compute ALiBi from live key ranks"]
    B --> C["Combine the bias and causal mask"]
```

## MPT native attention layout

MPT previously allocated a multihead fused projection for every model
variant. The native multi-query layout now uses separate query and key/value
widths, including a single cached key/value head. Attention broadcasts that
head across queries. The shared attention uses the default score scale only
when the config leaves it unset, so an explicit zero applies ALiBi without
query-key scores. Standalone retains its existing multihead admission.

## Geometry overrides and decoder schedules

Model config loading accepts the published and canonical spellings for a
dimension. It resolves aliases before constructing the config. A hybrid
decoder can then infer its layer schedule using the effective layer count.
Conflicting values for equivalent spellings fail at config construction.

| Configuration override | Previous resolution | Current resolution |
| --- | --- | --- |
| Canonical spelling | Apply before deriving the schedule | Apply before deriving the schedule |
| Published spelling on grouped hybrid configs | Mutate the constructed config and leave its old schedule | Apply before deriving the schedule |
| A declared child config with no explicit schedule | Instantiate the child, then serialize its inferred schedule and overlay the new geometry | Merge the raw child metadata and override before constructing the child |
| Contradictory equivalent spellings | Depends on the spelling that reached the early phase | Reject the conflicting overrides |

```mermaid
flowchart TD
    F["ModelingConfig.from_dict"] --> N["Merge declared child overrides with raw metadata"]
    N --> A["Collect overrides for each dimension alias group"]
    A --> V["_normalize_names validates equivalent spellings"]
    V -->|Conflict| E["Raise ValueError"]
    V -->|Valid| C["Construct the family config"]
    C --> S["Derive schedule from the selected geometry"]
```

An explicit child schedule remains part of the checkpoint metadata. A geometry
override must supply a matching schedule when the saved one no longer fits.

## Jet-Nemotron chunk-state products

The checkpoint loader translates each released `post_attention_layernorm.weight`
to the runtime `post_attn_layernorm.weight`. The 482-entry inventory and strict
fixture load in [the port tests](../tests/test_jet_nemotron_local_port.py)
cover this mapping.

The two chunk-state products previously used a private Triton kernel.
During inference on NVIDIA SM80 or later, the port broadcasts the leading
dimensions, reshapes to a batch of matrices, rounds both operands to BF16
and calls `torch.bmm` with FP32 output. Gradients, empty tensors and other
devices keep the Torch matmul over BF16-rounded FP32 operands.

On GB10, the batched product matched the former kernel in 12 cases with
1, 8 or 32 heads, a 16-token chunk and widths 24, 64, 128 and 256. At
8 heads and width 128, median latency decreased from 127.34 to 89.76 µs.
CUDA events measured 30 calls after ten warmups with alternating order.
These timings exclude the rest of the recurrent update.
