<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Modeling vocabulary

This is the normative vocabulary for model internals in
`gptqmodel/models/ports` and `gptqmodel_torch`. It covers config fields,
modules, parameters, tensor operands, and operations. Native and standalone
implementations use one term for one concept.

Use the canonical identifier when adding or editing modeling code. If a
concept is missing, amend this file in the same PR that introduces it. Define
the role and, where relevant, its shape, axis, or unit. Use a new term when the
difference affects shapes, parameter ownership, cache behavior, or semantics.
Search the existing implementations and reuse the shared operation when its
contract fits.

## Normative naming rules

These rules apply to config consumed by modeling, registered modules,
parameters, buffers, local variables that carry the same concept, and modeling
operation names.

- Use `ATTN` in package-owned constants and registries, including
  `ALL_ATTN_FUNCTIONS` and `ALL_MASK_ATTN_FUNCTIONS`. Preserve external
  framework names, environment variables and serialized metadata keys.
- Spell attention as `Attn` in model class names, including compound names
  such as `LlamaAttn`, `RobertaSelfAttn` and `GPTNeoFlashAttn2`. Use `attn`
  in functions, methods, local objects and factories, for example
  `eager_attn_forward`, `get_attn`, `attn_context` and `attn_class`.
  Use the same spelling in imports, output recorders and class-name lookups.
  Model execution helpers follow this rule during calibration, quantization,
  replay and decoding. Examples include `CapturedAttnMasks`, `AttnRows`,
  `LlamaGSQAttnStage`, `rotate_attn_inputs` and `attn_scores`.
  Keep the GSQ stage label `"attention"` and serialized configuration keys
  unchanged when renaming the Python objects that use them.
  Keep framework signatures, output fields, configuration properties and
  published checkpoint keys in their required spelling. Examples include
  `attention_mask`, `output_attentions`, `num_attention_heads` and `full_attention`.
  The same rule covers runtime helpers, cache classes, test doubles and benchmark
  functions. Use `attn_backend_name` and `LinearAttnLayer`. Keep a framework
  oracle's original spelling when importing or comparing against it.
- Use lowercase `snake_case` for functions and variables. Established short attention names `q`, `k`,
  and `v` are canonical for split projections. Fused modules carry the
  `fused_` prefix: `fused_qkv`, `fused_qk`, `fused_kv`, and
  `fused_gate_up`. Do not expand them into checkpoint spellings.
- The suffix after `fused_` is the established fused-concept name, not a
  character-level join. Attention operand groups use the compact tokens
  `qkv`, `qk`, and `kv`. A multi-word FFN group keeps its component
  separator: `fused_gate_up`. Do not write `fused_gateup` or
  `fused_q_k_v`.
- Name a module for the concept it owns. Register split attention projections
  as `self.q`, `self.k`, and `self.v`. Register a fused projection as
  `self.fused_qkv`. Do not use `q_proj`, `proj_q`, `query_key_value`, or another
  synonym as the runtime module name.
- Container and group names are canonical too. Every self-attention block,
  whether it belongs to a text decoder, a vision tower, or an audio tower,
  registers its attention module as `self_attn`. Cross-attention, including
  encoder-decoder attention, registers `cross_attn`; `encoder_attn` is its
  external spelling, never a runtime container. A block registers its
  feed-forward block as `mlp`. Do not keep
  `self_attention`, `attention`, `attn`, `attentions`, `ffn`, or
  `feed_forward` as a block-level runtime spelling for the same role. Those
  spellings, together with `encoder_attn`, are checkpoint-boundary or
  family-internal names only. A family-specific wrapper inside a canonical
  container uses `attn` for an inner attention module, as in `self_attn.attn`. The sole exception is a
  BERT/Roberta-style encoder block that owns a distinct `self`/`output`
  decomposition and keeps `attention` as its container. Translate the
  external container spelling at the checkpoint boundary.
- A parameter path is the registered module path plus its parameter leaf.
  Runtime `q` therefore owns `q.weight`, not a second logical name such as
  `q_proj.weight`.
- Counts use the plural noun being counted. Use `layers_hidden`, `vocab`,
  `attn_heads`, `kv_heads`, `experts`, and `experts_per_token`.
  Do not add `num_` to a count. Do not use `_size` for a cardinality.
  `hidden_size` and `intermediate_size` describe widths rather than counts.
- Use one name for one semantic quantity. If two quantities differ by scope,
  layout, ownership, or execution, qualify the name rather than introducing a
  synonym. Examples include `decoder_layers_hidden`, `swa_attn_heads`,
  `expert_width`, and `value_head_dim`.
- Use nouns for config fields, modules, parameters, and tensors. Use verbs for
  operations, such as `project_qkv`, `split_heads`, `position_qk`,
  `repeat_kv`, `update_kv`, `route`, and `project_logits`.
- Use plural names for collections and singular names for one item.
  `layers`, `experts`, and `position_ids` are collections. `layer`, `expert`,
  and `position_id` identify one item.
- Do not encode a metric unit in a count name. Put the unit in the field
  definition, for example `sliding_window` counts tokens and `patch_size`
  measures pixels.
- Do not use `getattr`, `hasattr`, `config.get`, membership checks, or
  alternate-key branches to discover model geometry in modeling code. Config
  normalization must produce one explicit value, including explicit `None` or
  `False` for a disabled feature.
- Do not inspect checkpoint paths, legacy config keys, or framework aliases in
  a model forward path. Those are boundary concerns.
- A family-specific concept may use a family-qualified canonical term. It may
  not reuse a shared term with different semantics.

An alias is an ingress or egress spelling. It is not a second modeling term.
An alias map must identify one canonical runtime target and must reject
conflicting declarations.

LED encoder attention uses `q_global`, `k_global`, and `v_global` for its
distinct full-source branch when querying a globally attending source token.
Regular queries use the ordinary `q`, `k`, and `v` projections, including
when attending to global source positions. Pegasus-X instead represents its
learned global stream with `global_embedding` and applies
`global_input_layernorm` before the same attention projections used for text.

## Config and checkpoint boundaries

Modeling starts after config normalization and ends before checkpoint
serialization.

| Stage | Owning code | Required behavior |
| --- | --- | --- |
| Config load | `gptqmodel_torch/dimensions.py`, `gptqmodel_torch/model_config.py`, typed `ModelingConfig` classes, and `FlatConfigGroup.from_config` | Translate published and legacy keys, resolve defaults, validate the complete group, and construct explicit runtime fields. |
| Config save | `checkpoint_dimensions`, `ModelingConfig.to_dict`, and `FlatConfigGroup.to_checkpoint` | Emit the family's published schema while retaining omitted versus explicit-null behavior. |
| Weight load | `gptqmodel/models/definitions`, `lazy_checkpoint_aliases`, `checkpoint_key_for_load`, and `gptqmodel.weight_loader.translate` | Resolve external tensor paths and layouts into the canonical runtime module tree. |
| Weight save | `checkpoint_key_for_save`, conversion maps, and the checkpoint writer | Map canonical runtime paths to the selected published checkpoint schema. New GPT-QModel exports use canonical paths where the schema permits them. |
| Framework integration | Model wrapper and public forward signature | Adapt required framework names such as `inputs_embeds`, `attention_mask`, `cache`, and `hidden_states` before internal modeling. |

Hub file resolution (tokenizer, processor, and checkpoint assets) goes through
`gptqmodel/utils/hub.py`; modeling and processing ports do not import
`transformers.utils.hub` directly.

The runtime tree has one spelling for each module. Compatibility tables may
recognize multiple external spellings, but they must converge before model
construction. Calibration, packing, quantization replacement, cache logic,
and forward code consume only the canonical tree.

Follow the [re-fusion contract](contracts/model/refusion.md) when a checkpoint
container is split or rebuilt.

### Config ingress and egress

Normalize head counts before deriving head width, repeating keys and values or
constructing a nested attention group. Duplicate spellings must agree. Save the
family's wire field, including `attention_heads` for XGLM. The model and its
attention modules read `attn_heads` and store the query count as `self.attn_heads`,
including in vision and audio layers. Keep `kv_heads` independent even
when both counts are equal. A router, MoE block or causal LM that stores
a separate routed population count uses `routed_experts`. Expert banks retain `num_experts` where
the defusion or distributed runtime reads that interface.

The following mappings are representative. A family may add more at its
config boundary, but it must use the same canonical target when the semantics
match.

| Runtime field | External or legacy spellings |
| --- | --- |
| `layers_hidden` | `num_hidden_layers`, `num_layers`, `n_layer`, `n_layers`, and `depth` when the section is a physical layer stack |
| `vocab` | `vocab_size`, `padded_vocab_size`, and family vocabulary-table row counts when they identify the same quantity |
| `attn_heads` | `num_attention_heads`, `attention_heads`, `num_heads`, `n_head` and `n_heads` |
| `attn_heads_per_layer` | `num_attention_heads_per_layer` or legacy `attention_heads_per_layer`. One query head count per physical layer. |
| `sliding_attention.attn_heads` | `swa_num_attention_heads` for a grouped sliding-window configuration. |
| `kv_heads` | `num_key_value_heads`, `num_kv_heads`, and family-specific KV-head counts |
| `experts` | `num_experts`, `n_routed_experts`, and `num_local_experts` when they identify the routed population |
| `experts_per_token` | `num_experts_per_tok` and `num_experts_per_token` |
| `shared_experts` | `num_shared_experts` and `n_shared_experts` |
| `intermediate_size` | `ffn_hidden_size`, `encoder_ffn_dim`, and `decoder_ffn_dim` when they identify the feed-forward inner width |
| `hidden_size` | `d_model`, `n_embd`, `n_embed`, and `embedding_dim` when they identify the residual width |
| `text_config` | `language_config` and `llm_config` after tower normalization |
| `rope_parameters` | `rope_scaling`, with `type` normalized to `rope_type` |
| `dtype` | `torch_dtype` |

When a published field is not a model dimension, keep its published name at
the boundary and expose a typed runtime field only when modeling needs a
stable concept. Do not hide an unresolved external spelling behind an
attribute fallback.

## Runtime config contract

Modeling consumes resolved config and uses direct field access. An explicit
disabled value in a normalized config represents a valid feature state.

## Framework runtime imports

Modeling code imports framework primitives from
`gptqmodel/models/ports/runtime`, never from `transformers.modeling_*`:

| Module | Provides |
| --- | --- |
| `runtime` | attention backends and `ALL_ATTN_FUNCTIONS`, `GradientCheckpointingLayer`, `TransformersKwargs`, `FlashAttnKwargs`, `Unpack`, `ModelOutput` and the output dataclasses, the generic task heads |
| `runtime.attention` | `ALL_ATTN_FUNCTIONS`, `AttnInterface`, package-owned SDPA and eager paged-attention backends, `pack_gqa`, `use_gqa_in_sdpa`, `create_position_bias_mask`, `slice_logits_to_keep` |
| `runtime.flex_attention` | package-owned FlexAttention bridge (`flex_attention_forward`, `WrappedFlexAttention`, `compile_friendly_flex_attention`, `make_flex_block_causal_mask`, `get_flex_attention_lse_kwargs`, `repeat_kv`) |
| `runtime.layers` | `GradientCheckpointingLayer` and the generic task heads (`GenericForSequenceClassification`, `GenericForTokenClassification`, `GenericForQuestionAnswering`) |
| `runtime.model_output` | package-owned `ModelOutput` (`OrderedDict` behavior, legacy cache aliases, pytree registration) |
| `runtime.outputs` | output dataclasses (`BaseModelOutput*`, `CausalLMOutput*`, `Moe*Output*`, multimodal, classification and seq2seq outputs) |
| `runtime.generation_outputs` | package-owned generate output dataclasses (`GenerateDecoderOnlyOutput`, `GenerateEncoderDecoderOutput`, `GenerateBeamDecoderOnlyOutput`, `GenerateBeamEncoderDecoderOutput`) and the `GenerateOutput` union |
| `runtime.base` | `ModelBase` re-export, `AudioTokenizerBase`, `load_checkpoint` |
| `runtime.decorators` | `auto_docstring`, `add_start_docstrings`, `can_return_tuple`, `merge_with_config_defaults`, `forward_wrapper_callback` (fusion decorator unwrapping) |
| `runtime.output_capturing` | `capture_outputs`, `OutputRecorder`, hidden-state selection |
| `runtime.generic` | `ExplicitEnum`, `GeneralInterface`, `TensorType`, `PaddingStrategy`, `is_flash_attention_requested`, `maybe_autocast`, `to_numpy`, `to_py_obj`, torch/numpy type predicates |
| `runtime.import_utils` | optional-dependency availability checks (`is_torch_available`, `is_vision_available`, `is_torchvision_available`, `is_rocm_platform`, ...), `transformers_version`, torch/torchvision/torchcodec version comparisons, `requires`, `requires_backends` |
| `runtime.framework` | package-owned infrastructure class lookup for the vendored auto registry (`resolve_framework_class`, `known_tokenizer_class_names`); resolves runtime seams and never resolves a `transformers.models.*` family |
| `runtime.constants` | image normalization constants and processor file names (`FEATURE_EXTRACTOR_NAME`, `IMAGE_PROCESSOR_NAME`, `PROCESSOR_NAME`, `VIDEO_PROCESSOR_NAME`) |
| `runtime.io` | `safe_load_json_file` |
| `runtime.type_validators` | `interval` (validated dataclass field bounds) |
| `runtime.chat_templates` | `compile_jinja_template` (sandboxed chat-template compilation) and `_get_template_variables` (undeclared chat-template variables) |
| `runtime.image_utils` | `ChannelDimension`, `PILImageResampling`, `ImageInput`, `ImageType`, package-owned `SizeDict`, image type predicates, batching and resize helpers, `get_image_size`, `get_image_size_for_max_height_width`, `get_max_height_width`, `load_image`/`load_images`/`load_image_as_tensor`, PIL/torchvision interpolation mappings, preprocessing validation |
| `runtime.image_transforms` | `to_channel_dimension_format`, `resize`, `rescale`, `normalize`, `center_crop`, `pad`/`PaddingMode`, `to_pil_image`, `convert_to_rgb`, `flip_channel_order`, `safe_squeeze`, bbox format conversion and panoptic RGB id helpers, `divide_to_patches`, `split_to_tiles`, `group_images_by_shape`, `reorder_images` |
| `runtime.feature_extraction` | package-owned `BatchFeature`, `FeatureExtractionMixin`, `SequenceFeatureExtractor` and `PushToHubMixin` (Hub save/load for feature extractors) |
| `runtime.image_processing` | package-owned processor bases (`ImageProcessingMixin`, `BaseImageProcessor`, `PilBackend`, `TorchvisionBackend`, `BaseVideoProcessor`, `VideoProcessorMixin` in `runtime.image_processing_base` / `runtime.image_processing_utils` / `runtime.image_processing_backends` / `runtime.video_processing_utils`), re-exported `FeatureExtractionMixin` / `SequenceFeatureExtractor`, and size helpers (`get_size_dict`, `convert_to_size_dict`, `is_valid_size_dict`, `select_best_resolution`, `get_patch_output_size`) |
| `runtime.processing` | processor kwargs TypedDicts (`TextKwargs`, `ImagesKwargs`, `VideosKwargs`, `AudioKwargs`, `ProcessingKwargs`, `OmniModalProcessingKwargs`), `MultiModalData`, `_UNMARKED`, package-owned `BatchFeature`, and package-owned `ProcessorMixin` / `OmniModalProcessorMixin` (`runtime.processor_mixin`, with a compatibility metaclass accepting framework processor instances) |
| `runtime.tokenization` | Shared `TokenizerBase`, `PythonBackend`, `TokenizersBackend`, input types, `BatchEncoding`, `AddedToken`, and chat-template helpers |
| `runtime.tokenization_converters` | package-owned slow-to-fast tokenizer converters (`SLOW_TO_FAST_CONVERTERS`, `SentencePieceExtractor`, `SpmConverter`, `TikTokenConverter`, and the converter subclasses used by checkpoint tokenizer loading) |
| `runtime.tokenization_integrations` | package-owned tokenizer conversion integrations: Mistral tekken conversion (`MistralConverter`, `resolve_mistral_format`, `convert_tekken_tokenizer`, `save_tekken_format`, `TEKKEN_VOCAB_FILE`, `is_tekken_vocab_filename`) and GGUF tokenizer conversion (`GGUF_TOKENIZER_MAPPING`, `get_gguf_tokenizer`, `convert_gguf_tokenizer`, `GGUF_PRE_TOKENIZER_SPLITS`); the GGUF unigram builder resolves the package-owned `T5Tokenizer` through the package tokenizer registry |
| `runtime.configuration` | package-owned `ConfigBase`, `SubConfigSpec`, `classproperty`, `remap_legacy_layer_types`, and config serialization/loading helpers (`to_dict`, `to_diff_dict`, `from_dict`, `load`, `save`, `get_configuration_file`, `recursive_diff_dict`, `get_head_shapes`); package `PushToHubMixin`/`hf_api` live in `runtime.hub_mixin` |
| `runtime.rope_config` | package-owned `RotaryEmbeddingConfigMixin` (`standardize_rope_params`, `validate_rope`, `convert_rope_params_to_dict`) and `rope_config_validation` |
| `runtime.heterogeneity` | package-owned `HeterogeneousConfigMixin` and `AmbiguousGlobalPerLayerAttributeError` (per-layer config overrides) |
| `runtime.decision` | `DecisionConfig`, `DecisionMixin`, `Question`, prompt/input helpers for the JEV decision surface |
| `runtime.distributed` | `DistributedConfig` (parallel sizes and sharding plans), `DistributedDeviceMesh`, `initialize_distributed_mesh` and `prepare_distribute_model` (package-owned mesh creation) |
| `runtime.distributed_apply` | package-owned parallel-plan resolution (`resolve_parallel_plans`) and `maybe_distribute_model` orchestration |
| `runtime.distributed_parallel` | package-owned tensor- and expert-parallel styles (`ALL_PARALLEL_STYLES`, `EPImplementationInterface`, `apply_tensor_parallelism`, `apply_expert_parallelism`, `verify_tp_plan`, `gather_state_dict_for_save`) |
| `runtime.distributed_fsdp` | package-owned FSDP2 plan application (`apply_fully_sharded_data_parallelism`, `ALL_FSDP_STYLES`, tied embed/lm_head plan resolution) |
| `runtime.distributed_pipeline` | package-owned pipeline-parallel stages (`PipelineStage`, `PipelineIdentityLayer`, `apply_pipeline_parallelism`) |
| `runtime.sharding` | package-owned `DtensorShardOperation` shard-on-read slicing for DTensor checkpoint loading |
| `runtime.flash_attention` | package-owned FlashAttention bridge (`flash_attention_forward`) selecting optional `flash_attn`, `flash_attn_interface`, or hub kernels |
| `runtime.pytorch_utils` | package-owned `Conv1D` (its `isinstance` check also recognizes the framework `Conv1D`), `is_conv1d`, and `id_tensor_storage` |
| `runtime.checkpoint` | package-owned checkpoint conversion engine (`convert_and_load_state_dict_in_model`), transform classes (`WeightConverter`, `WeightRenaming`, `PrefixChange`, `GroupWeightRename`, `Inkling2IndexOffsetWeightRename`, `LayerPairCollapse`), tensor operations (`ConversionOps`, `Chunk`, `Concatenate`, `Interleave`, `MergeModulelist`, `Split`, `Transpose`, `PermuteForRope`, `ErnieFuseAndSplitTextVisionExperts`, `ErnieSplitAndDecoupleTextVisionExperts`, `Inkling2LoopDequantizeExperts`, `Inkling2LoopMergeMessageQueries`, `Inkling2UnpadVocab`), the conversion mapping table (`get_checkpoint_conversion_mapping`, `register_checkpoint_conversion_mapping`, `USER_REGISTERED_MAPPINGS`), and apply/sort helpers (`apply_converters`, `apply_renamings`, `build_glob_alternation`, `dot_natural_key` in `runtime.conversion_utils`) |
| `runtime.gguf_quantizer` | package-owned GGUF loader (`GgufQuantizer`, `GgufConfig`, `get_gguf_quantizer`): reads GGUF tensors through `internal_gguf`, maps them onto canonical parameter names, and applies each architecture's tensor transforms (llama/mistral/deci Q/K permutation, gemma2/gemma3 offset norms, gpt2 Conv1D weight transposition, bloom QKV de-interleaving, MoE gate/up merges, GPT-OSS interleaving, Qwen3.5 tiled-to-grouped permutations, Mamba/LFM2/Nemotron transforms); unsupported architectures raise `NotImplementedError` |
| `runtime.type_validators` | `interval` and the processor kwarg validators (`padding_validator`, `image_size_validator`, `device_validator`, ...) |
| `runtime.video_utils` | `VideoMetadata`, `VideoInput`, `make_batched_videos`, `make_batched_metadata`, `group_videos_by_shape`, `reorder_videos`, `load_video` and backend sampling helpers |
| `runtime.audio_utils` | `AudioInput`, `load_audio`, `load_audio_as`, `make_list_of_audio`, `mel_filter_bank`, `window_function`, `spectrogram`, `power_to_db`, `amplitude_to_db` |
| `runtime.compiler` | `is_torchdynamo_compiling`, `is_tracing`, `torch_int`, `torch_compilable_check` |
| `runtime.kwargs` | `accepts_precomputed_kwargs` |
| `runtime.hooks` | `force_module_hooks` (fire a child module's hook around a parent forward) |
| `runtime.initialization` | the guarded tensor initializers, imported as `init` |
| `runtime.logging` | `get_logger`, `getLogger`, and the `warning_once` / `info_once` helpers without patching the stdlib logger |
| `runtime.vision` | packed attention bounds, rotary position ids, window indices, interpolation taps |
| `runtime.masking` | `create_causal_mask`, `create_sliding_window_causal_mask`, `create_bidirectional_mask`, `create_chunked_causal_mask`, `create_recurrent_attn_mask`, `create_compression_mask`, `create_masks_for_generate` |
| `runtime.moe` | `use_experts_implementation`, `ExpertsInterface`, `ALL_EXPERTS_FUNCTIONS` |
| `runtime.moe_kernels` | optional fused MoE kernel bridges (`deepgemm_bf16_experts_forward`, `sonicmoe_experts_forward`) loaded from Kernel Hub on first use |
| `runtime.loss` | task losses (`fixed_cross_entropy`, `ForCausalLMLoss`, `ForMaskedLMLoss`, ...) and `LOSS_MAPPING` used by the package model base |
| `runtime.cache` | package-owned key/value cache classes (`Cache`, `CacheLayerMixin`, `DynamicCache`, `StaticCache`, `EncoderDecoderCache`, the static and compressed layers) with a compatibility metaclass and `__class__` adapter that interoperate with framework cache instances in both directions; see below |
| `runtime.framework_compat` | shared bridge for package-owned classes with framework counterparts: `FrameworkCompatMeta` accepts framework classes and instances in package `isinstance`/`issubclass` checks, and `FrameworkCompat` exposes an already-loaded framework counterpart through `__class__` without importing Transformers |
| `runtime.paged_attention_cache` | package-owned `PagedAttnCache` with its allocators, cache pool, request state, memory handler and distributed helper; uses `runtime.framework_compat` so framework and package `PagedAttnCache` instances interoperate in both directions |
| `runtime.generation` | package-owned `GenerationMixin` decode loop (`runtime.generation_mixin`), `GenerationMode`, cache-implementation constants, shared logits processors/warpers and stopping criteria (`runtime.generation_primitives`), streamers (`runtime.generation_streamers`, re-exported through `runtime.generation_primitives`), remaining logits processors and stopping criteria (`runtime.generation_logits`, `runtime.generation_stopping`), candidate generators (`runtime.generation_candidate`), `GenerationConfig`/`CompileConfig`/`ContinuousBatchingConfig`/watermarking configuration (`runtime.generation_config`), watermark processors (`runtime.generation_watermark`), generate output dataclasses (`runtime.generation_outputs`), `ContinuousMixin` (re-exported from `runtime.continuous_batching`), and `PagedAttnCache` (`runtime.paged_attention_cache`) |
| `runtime.generation_continuous` | compatibility re-export of the package-owned `ContinuousMixin` from `runtime.continuous_batching.continuous_api`; no framework import |
| `runtime.generation_helpers` | decode-loop helpers replacing framework utilities: `move_to_device`, `prune_linear_layer`, FSDP/distributed checks, `is_sklearn_available`, custom-generate trust gating and requirements validation |
| `runtime.continuous_batching` | package-owned continuous-batching runtime: request/future state containers, `FIFOScheduler`/`PrefillFirstScheduler`, continuous-batching logits processors, I/O buffers (`ContinuousBatchingIOs`, `HostDeviceIOPair`), config initialization/validation, offloading manager, model runner, manager (`ContinuousBatchProcessor`, `ContinuousBatchingManager`), mixin (`ContinuousMixin`), output routing/background-thread control, and helpers |
| `runtime.mtp_layers` | package-owned multi-token prediction layers and helper model (`MtpLayer`, `MtpLayerHC`, `MtpModel`) used by `MTPCandidateGenerator`; builds on the port's decoder layer, norm, rotary and cache classes, and loads MTP checkpoint tensors through the package checkpoint engine |

`runtime/model_base.py` is the package-owned model base (`ModelBase`,
`AudioTokenizerBase`) that every port inherits. Checkpoint loading
and saving are package-owned in `runtime/checkpoint_io.py`; the state-dict
conversion engine and its transform wrappers live in
`runtime/checkpoint_engine.py`, the tensor conversion operations in
`runtime/conversion_ops.py`, and the conversion mapping table in
`runtime/conversion_mapping.py`. Tensor,
pipeline, expert and FSDP loading (`tp_plan`, `tp_size`, `device_mesh`,
`distributed_config`) takes its configuration from the package-owned
`runtime/distributed.py`, which also prepares the device mesh. Plan resolution
and the `maybe_distribute_model` orchestration live in
`runtime/distributed_apply.py`; applying the pipeline, tensor, expert and FSDP
plans lives in `runtime/distributed_pipeline.py`,
`runtime/distributed_parallel.py` and `runtime/distributed_fsdp.py`.
No modeling file imports `transformers.modeling_*`.

GGUF loading lives in `runtime/gguf_quantizer.py`: supported architectures
(`bloom`, `deci`, `falcon`, `gemma2`, `gemma3`, `gpt2`, `gpt_oss`, `lfm2`,
`llama`, `mamba`, `minimax_m2`, `mistral`, `nemotron`, `phi3`, `qwen2`,
`qwen2_moe`, `qwen3`, `qwen3_5`, `qwen3_5_moe`, `qwen3_moe`, `stablelm`,
`starcoder2`) read and dequantize through `internal_gguf` and apply the
architecture's tensor processor; unsupported architectures raise
`NotImplementedError` instead of falling back to the framework quantizer.

A behavior switch is not a portability shim. `runtime/compiler.py` keeps the
compile-safe check semantics but deliberately does not reproduce the
framework's `TRANSFORMERS_DISABLE_TORCH_CHECK` environment variable: disabling
checks silently changes results, so it is not a package option.

Initialization inside a port uses `runtime.initialization` (imported as `init`)
rather than `torch.nn.init` directly. Each initializer skips a tensor the
loader already filled (`is_initialized()`), so `_init_weights` stays safe to
run after a checkpoint load.

### Shared runtime contracts

Some framework modules are not modeling code but *shared runtime objects*:
they cross the boundary in both directions, so a package copy would split
class identity and break `isinstance` against values the framework creates.
The generation stack, including continuous batching, is package-owned.
The standalone and integrated tokenizer runtimes share the same backend
classes and `TokenizerBase`. Checkpoint metadata may identify a tokenizer by
an external class name. The registry resolves that name to a native class.
`gptqmodel._accelerate_isolation` still rebinds framework
Accelerate hooks and is tracked by the dependency inventory.

Transformers is a test-only dependency (`requirements/test.txt`), not a runtime
requirement. The only runtime Transformers imports are two guarded seams,
tracked by `tests/test_transformers_dependency_inventory.py`:

- `gptqmodel/_accelerate_isolation.py` rebinds framework Accelerate hooks
  within its documented scope; when Transformers is absent, `install()` is a
  no-op and `is_installed()` remains false.
- `gptqmodel/utils/torch.py` installs the model-global-state construction guard
  when Transformers is loaded; when it is absent, the installers return without
  importing or patching it.

No `transformers.models.*` imports remain in `gptqmodel` or `gptqmodel_torch`
outside the vendored native ports.

Model configs, loaders, processors and tokenizers resolve through package-owned
ports and registries. `gptqmodel_torch/tokenization` has no lazy
`transformers.AutoTokenizer` fallback or framework tokenizer-class lookup: a
checkpoint whose tokenizer class is not package-owned raises a clear error
instead of importing Transformers. Unsupported model types and processors fail
with a clear error rather than falling back to framework auto classes.

When `transformers` is not installed, `import gptqmodel` succeeds and
package-owned runtime classes work without the framework. The documented
Accelerate isolation and construction-guard seams activate only when
Transformers is present; unsupported model types and processors fail with a
clear error.

MTP-assisted decoding (`GenerationConfig.use_mtp`) is package-owned:
`runtime.generation_candidate.MTPCandidateGenerator` constructs a
`runtime.mtp_layers.MtpModel` from the main model and the MTP checkpoint
weights, and uses the package `MtpCache` (`runtime.cache`). `MtpLayer`,
`MtpLayerHC` and `MtpModel` are exported from `runtime`. The DFlash candidate
generator uses the package `DFlashCache`. `BaseStreamer`, `TextStreamer`,
`TextIteratorStreamer`, `AsyncTextIteratorStreamer` and
`TextDiffusionStreamer` are package-owned in `runtime.generation_streamers` and
re-exported through `runtime.generation_primitives`, `runtime.generation` and
`runtime`.

The package-owned KV-cache classes in `runtime.cache` use a compatibility
metaclass and a `__class__` adapter so framework cache instances satisfy
package `isinstance`/`issubclass` checks and package cache instances satisfy
framework checks. `runtime.framework_compat` provides the same contract for
`PagedAttnCache` and `GenerationMixin`: `FrameworkCompatMeta` recognizes
the framework class by module and name, while `FrameworkCompat` (used by
`PagedAttnCache` only) returns the loaded framework counterpart from
`__class__` without importing Transformers. `GenerationMixin` intentionally
does not install a `__class__` adapter because it is in every model's MRO and a
`__class__` descriptor blocks class reassignment used by the defuser; framework
checks against a model instance's `GenerationMixin` base are not part of the
contract. Copying a
framework class without such an adapter would split class identity and
silently reject one side's object; any future shared-object copy needs an
equivalent contract before it is made package-owned.

`ProcessorMixin` and `OmniModalProcessorMixin` are package-owned in
`runtime.processor_mixin` (re-exported by `runtime.processing`). Their
compatibility metaclass makes framework processor instances and classes satisfy
package `isinstance`/`issubclass` checks, and the package mixins accept both
package and framework feature extractors, image/video processors and
tokenizers. The reverse check is the remaining seam: framework entry points
that test `isinstance(processor, transformers.ProcessorMixin)` (Trainer,
pipelines and CLI serving) do not recognize package processors; GPT-QModel's
own `is_processor` accepts both.

## Registered modules and parameters

The canonical module leaf is also the exported runtime tensor segment. A
boundary adapter may translate an external name, but the module registry and
forward path use the canonical leaf.

| Scope | Canonical runtime names | Rule |
| --- | --- | --- |
| Text tower | `text` in `node_path`, `model` in a standalone state-dict prefix | `.text` is logical tower identity. Registered tensor paths retain the framework hierarchy. |
| Layer stack | `layers`, one `layer` logical segment per physical block | Use the zero-based physical index in `node_path`. |
| Self-attention container | `self_attn` | Use `self_attn` in both registered and logical paths. |
| TimeSformer temporal mixing | `time_embedding`, `temporal_layernorm`, `temporal_attn`, `temporal_projection` | Learned frame positions, pre-normalization, attention across frames and a separate residual projection. Spatial attention uses `self_attn`. |
| Cross-attention container | `cross_attn` | Includes encoder-decoder attention. `encoder_attn` and `crossattention` are external spellings only. |
| Split attention projections | `q`, `k`, `v` | Each owns its own `weight` and optional `bias`. |
| Fused attention projection | `fused_qkv` | Stored row order belongs to the checkpoint mapping. |
| Gated DeltaNet combined projections | `in_proj_qkvz`, `in_proj_ba` | Each key-head group stores query, key, value and output gate rows in `in_proj_qkvz`. The matching `in_proj_ba` group stores update-rate and decay input rows. |
| Gated DeltaNet separate projections | `fused_qkv`, `gate`, `decay`, `update_rate` | Separate linears inside `self_attn`. The gate has one row per value channel. The decay and update rate each have one row per value head. |
| Attention output | `out` | Use one output projection leaf inside the attention module. |
| Attention norms | `q_norm`, `k_norm` | Use only for distinct query and key normalization modules. |
| Attention context norm | `o_norm` | Normalize the context produced by attention before its output projection. |
| Attention output gate | `gate` inside the attention container | The container scopes the name, so it does not collide with the feed-forward `gate`. |
| Query gate | `query_gate` inside `self_attn` | Per-head scalar gate on the RoPE-transformed query: `weight` is `[attn_heads, head_dim]`, `bias` is `[attn_heads]`, and its sigmoid output weights two attention contexts. It is not a hidden-size linear projection. |
| Relative position gate | `relative_position_gate` inside `self_attn` | WavLM applies a content-dependent sigmoid gate per head and frame to a shared relative position table. The gate owns its `projection` and per-head `scale`. |
| Dynamic convolution generator | `dynamic_conv1d.kernel_generator.input`, `dynamic_conv1d.kernel_generator.output` | Two-stage low-rank projection producing per-channel convolution taps. `input` reduces the hidden width to the generator rank; `output` expands the rank to channel-major, oldest-first taps. The generator is owned by the mixer's convolution, not the attention projections. |
| Feed-forward projections | `gate`, `up`, `down` | Use `fused_gate_up` for a fused gate/up module with a defined layout. |
| Block norms | `input_layernorm`, `pre_attn_layernorm`, `post_attn_layernorm`, `post_self_attn_layernorm`, `post_feedforward_layernorm`, `final_layernorm` | Use `input_layernorm` for the block input, including Apertus, InternLM2, Pixtral and Zonos 3 audio. The position determines the name for both LayerNorm and RMSNorm. `post_self_attn_layernorm` and `post_feedforward_layernorm` normalize sublayer outputs before residual addition. |
| Vision and multimodal attention objects | `attn_conv`, `attn_gate`, `attn_biases`, `attn_bias_idxs` | Florence-2 convolution, IDEFICS cross-attention gate, and LeViT bias table and index buffer. Translate released and older native names at load time. |
| Attention biases and input norms | `attn_sink_bias`, `relative_attn_bias`, `global_relative_attn_bias`, `relative_attn_bias_layer`, `layernorm_before_attn` | Keep published keys such as T5’s `SelfAttention.relative_attention_bias.weight` and MiMo’s `attention_sink_bias` at the checkpoint boundary. |
| Residual modules | `attn_residual_gate`, `self_attn_res_norm`, `self_attn_res_proj` | Ergo loads `post_attention_residual.scale` into `attn_residual_gate.weight`. Kimi K3 checkpoints retain `self_attention_res_norm` and `self_attention_res_proj`. |
| Residual parameters | `post_attn_residual`, `post_attn_residual_scale` | Doge multiplies the residual by a learned vector. Zaya combines the attention branch and residual through a module with separate scale and bias parameters. |
| Post-attention operations | `post_attn_dropout`, `post_attn_convolution` | Dropout or short convolution applied after attention. Translate released spellings at the checkpoint boundary.
| Attention inputs and cores | `attn_input`, `core_attn`, `attn_dropout` | Inkling2 retrieves attention residuals through `attn_input`. ChatGLM and GLM-4 register one `core_attn` with an `attn_dropout` module. The config field remains `attention_dropout`. |
| Vision transformer residual gains | `attn_scale`, `mlp_scale` | DINOv2 multiplies each branch by a learned channel gain before adding the branch to its residual stream. |
| Causal waveform mixer gain | `mixer_scale`, `mlp_scale` | Learned per-channel gains applied to the depthwise convolution and feed-forward residuals. The pre-MLP norm is `pre_feedforward_layernorm`. |
| Norm gate projections | `gate_up_projection`, `gate_down_projection` | Low-rank projections owned by a gated norm. They remain inside the norm container and are never quantized as ordinary block projections. |
| Token embedding | `token_embedding` | The operation name is `embed`. The framework hook remains `get_input_embeddings`. |
| Position embedding | `position_embedding`, `rotary_embeddings` | Use the first for additive position embeddings and the second for rotary tables. |
| Output head | `lm_head` | A task-specific classifier uses a qualified head name. |
| Routing | `router`, `experts`, `shared_experts` | A routed expert population and a shared population are separate concepts. |
| Vision patch encoder | `patch_embedding` | Use `patch_grid` for grid geometry. |
| Swin2SR reconstruction | `first_convolution`, `conv_after_body`, `upscale` | Extract shallow RGB features, project deep features before residual addition, and specify the integer pixel shuffle factor per spatial axis. |
| Patch coordinate embeddings | `row_embedding`, `column_embedding` | Learn independent additive embeddings for each axis of the patch grid. |
| State-space block | `mixer`, `conv`, `dt_proj`, `state` | Qualify the state when more than one recurrence exists. |
| Quantized linear parameters | `weight`, `bias`, `qweight`, `qzeros`, `scales`, `g_idx` | Parameter leaves describe storage, not a second module identity. |

### Module containers

A container groups child modules. Its registered name is canonical, so the
same role uses the same container name in every family. An external container
spelling is translated at the checkpoint boundary; modeling code never keeps a
second container for the same role.

| Role | Canonical container | Common external containers |
| --- | --- | --- |
| Self-attention (text decoder, vision tower, audio tower) | `self_attn` | `self_attention`, `attention`, `attn`, and nested `attn.attention` / `attention.self_attention` |
| Cross-attention (including encoder-decoder attention) | `cross_attn` | `crossattention`, `encoder_attn`, `encoder_attention`, `cross_attention`, and `encoder_attn_layer_norm` for its sibling norm |
| Feed-forward block | `mlp` | `ffn`, `feed_forward`, `feedforward`, `mlp_block`, `ff` |
| Routed expert population | `experts` | A family-qualified population keeps its qualifier, such as `text_experts` |
| Shared expert population | `shared_experts` | |
| Router | `router` | A published `gate` router normalizes to `router` |

Keep both levels when attention has a nested wrapper. GPT-Neo's
`attn.attention`, Reformer’s `attention.self_attention` and CPM-Ant’s
`self_att.self_attention` all become `self_attn.attn`. A qualified inner
name such as `cross_attn.multihead_attn` retains its qualifier. Every self-attention block uses
`self_attn` at the block level, including vision and audio towers.
`self_attention`, `attention`, `attn`, and `attentions` are never
block-level runtime names for a self-attention container. `encoder_attn` is
the external spelling of `cross_attn`, including for encoder-decoder
attention; it is never a runtime container. An encoder attention block that
owns a distinct `self`/`output` decomposition (BERT/Roberta) is a different
concept and keeps `attention` as its container, with `attention.self` and
`attention.output` as its children. Self- and cross-attention are distinct
roles: `self_attn` never absorbs `cross_attn`, and `cross_attn` never absorbs
`self_attn`.

XLNet's two-stream relative attention is a family-qualified concept, not a
standard `q`/`k`/`v` self-attention block: it owns raw rank-three
`q`/`k`/`v`/`o`/`r` parameters plus segment and bias parameters, and the
released XLNet schema names the container `rel_attn`. Keep `rel_attn` as its
runtime container; it is not a synonym for `self_attn`.

Apply this order when choosing a container name:

1. A block's self-attention, in a text decoder, vision tower, or audio tower,
   is `self_attn`.
2. A block's attention to another sequence (encoder states or a multimodal
   tower), including encoder-decoder attention, is `cross_attn`, not
   `encoder_attn`.
3. A block's feed-forward block is `mlp`.
4. An inner family-specific wrapper inside one of those containers keeps its
   family name, for example `self_attn.attn` or `mlp.ffn`. The inner name
   never replaces the canonical block-level container.
5. Only a BERT/Roberta-style `attention.self` / `attention.output`
   decomposition uses `attention` at the block level.

BART-family decoders (BART, mBART, Pegasus, Marian, Blenderbot, M2M-style
ports), OPT, Whisper, and MusicGen register their two feed-forward projections
directly on the decoder layer as `up` and `down`, without an `mlp` container.
That layout is canonical. The published `fc1` / `fc2` spellings stay at the
checkpoint boundary.

Granite Speech, LASR, and Nemotron ASR Streaming Conformers use `mlp_before` for the first feed-forward
block before self-attention and `mlp` for the half-step block after convolution.
The audio projector uses `self_attn` for its learned queries and `cross_attn`
when those queries attend to acoustic frames.

Grounding DINO's bidirectional fusion uses `q_vision` and `k_text` to score
vision tokens against text tokens. The same scores pool `v_text` into the
vision stream and `v_vision` into the text stream. Its `vision_scale` and
`text_scale` are learned channelwise gains on the corresponding residual
updates. The detector's `query_embedding` stores one content vector per
object query. The separate `query_position_mlp` projects the sinusoidal
encoding of the query's current box into the detector width.

### Tensor ingress mappings

These are common compatibility spellings. Apply them only when the external
tensor has the same role and layout. A different role needs a distinct
canonical term.

| Canonical runtime path | Common external paths |
| --- | --- |
| `q.weight` | `q_proj.weight`, `query.weight`, `wq.weight`, `q_lin.weight`, `linear_q.weight`, `to_q.weight` |
| `k.weight` | `k_proj.weight`, `key.weight`, `wk.weight`, `k_lin.weight`, `linear_k.weight`, `to_k.weight` |
| `v.weight` | `v_proj.weight`, `value.weight`, `wv.weight`, `v_lin.weight`, `linear_v.weight`, `to_v.weight` |
| `fused_qkv.weight` | `qkv.weight`, `qkv_proj.weight`, `query_key_value.weight`, `wqkv.weight`, `c_attn.weight`, and `in_proj.weight` when the projection is one fused QKV block |
| `out.weight` | `o_proj.weight`, `out_proj.weight`, `wo.weight`, `out_lin.weight`, `linear_out.weight`, and `to_out.weight` inside attention |
| `vision_model.encoder.layers.N.self_attn.out.weight` | BLIP vision attention's released `projection.weight` after fused QKV attention |
| `high_res_vision_alpha` | DeepSeek-VL Hybrid's learned scalar multiplying the projected features from SAM's first global attention layer before adding them to the projected final features. |
| `qformer.query_tokens` | BLIP-2 and InstructBLIP's released root `query_tokens` learned table with shape `[1, num_query_tokens, qformer_hidden_size]` |
| `qformer_input_ids`, `qformer_attention_mask` | Tokenicer BERT IDs and padding mask for the instruction text supplied to the InstructBLIP query transformer. |
| `text_mlp`, `text_final_layernorm` | The InstructBLIP query transformer applies a separate residual feed-forward block and final normalization to the instruction tokens. |
| `gate.weight`, `up.weight`, `down.weight` | `gate_proj`, `up_proj`, and `down_proj`, `w1`, `w3`, and `w2` when the family uses SwiGLU semantics, or layer-direct `fc1` / `fc2` |
| `self_attn.gate.weight` | `self_attn.gate_proj.weight` and `self_attn.g_proj.weight` when the projection gates the attention output |
| `fused_gate_up.weight` | `gate_up.weight`, `gate_up_proj.weight`, and equivalent fused gate/up paths with a declared layout |
| `token_embedding.weight` | `embed_tokens.weight`, `word_embeddings.weight`, `wte.weight`, `tok_embeddings.weight`, and `embedding.weight` when they identify the token table |
| `post_attn_residual` | Doge’s bare `post_attention_residual` parameter. Preserve Ergo’s distinct `post_attention_residual.scale` mapping. |
| `post_attn_residual_scale` | Zaya’s `post_attention_residual_scale` module. Keep its parameter suffixes. |
| `input_layernorm.weight` | `attention_norm.weight`, `attention_layernorm.weight`, `ln_1.weight`, `norm1.weight`, and `layer_norm1.weight` when they normalize block input |
| `pre_attn_layernorm.weight` | `pre_attention_layernorm.weight` |
| `post_attn_layernorm.weight` | `post_attention_layernorm.weight`, `post_layernorm.weight`, `norm2.weight`, and `layer_norm2.weight` when they normalize the attention/MLP boundary |
| `final_layernorm.weight` | `ln_f.weight`, `norm_f.weight`, and `final_layer_norm.weight` |

Dense FFN projection aliases also apply inside each numbered LongCat-Flash
`mlps` block. The loader keeps the block index and normalizes the projection
name before matching the receiving tensor.

Alias matching belongs in the checkpoint loader. Modeling code must not try
several spellings or inspect whether a module exists.

GigaChat 4's attention indexer registers `indexer.q` and `indexer.k`. Its
released `indexer.wq_b` and `indexer.wk` spellings resolve at checkpoint ingress.

### Family projection layouts

Florence-2 vision maps both window and channel `qkv` to `self_attn.fused_qkv`.
Rows are query, key and value in that order. Zonos3 Mini stores a bare
`experts.fused_gate_up` bank with shape `[experts, 2 * intermediate_size, hidden_size]`.
Zonos3 Small audio owns a linear `fused_gate_up`. Its published `w13` has up
rows first and gate rows second. Both runtime projections put the gate first.
Apply generic `gate_up` aliases only within an FFN or expert container.
Family adapters handle other owners explicitly.

### DBRX expert banks

Use `transformer.blocks.N.mlp` for routing, expert registration and calibration.
Accept the published `ffn` path at load time. The inner `experts.mlp` in a
fused checkpoint identifies the bank and remains distinct from the block.

Original DBRX checkpoints store `w1`, `v1` and `w2` in fused banks. The built-in defuser and standalone loader expose `gate`, `up` and `down` under each numbered expert. Only `w2` is transposed.

### Tower final norms

A vision or audio tower's post-encoder norm is a final norm: register it as
`final_layernorm`. The released spelling is `post_layernorm`, which names the
end of the tower, not a block's attention/MLP boundary, so it must not be
mapped to `post_attn_layernorm`.

`gptqmodel_torch/checkpoint_keys.py` maps the released `post_layernorm` to
`final_layernorm`. Block-level norms keep their own released spellings
(`norm2`, `layer_norm2`, `ln_2`), which map to `post_attn_layernorm`.

## Module identity

Give each module a `node_name` and a root-relative `node_path` when assembling
the model tree. The name is the registered leaf, such as `q` or `fused_qkv`.
Keep registered names verbatim below the layer index, including nested
wrappers. The path starts with a dot. Use `.` for the model root and `.text` for the
language-model tower in a composite model. The `text` segment matches the
normalized `text_config` and names the text modality alongside `vision` and
`audio`. Use `lang` only for a human language or locale, such as a tokenizer's
`lang_code`. Use `layer` followed by the zero-based physical index for the
layer stack. For example, the first text layer's query projection has
`node_name="q"` and `node_path=".text.layer.0.self_attn.q"`.

Keep the identity on the module. Build it once from the assembled tree and
retain it during replacement at the same slot, including when packing
replaces a linear. Treat the identity as runtime metadata. Tensor keys still
follow the registered module hierarchy, e.g.
`model.layers.0.self_attn.q.weight`.

The registered hierarchy and the logical path serve different consumers.
`node_path` is stable across model families and quantization replacement.
State-dict paths remain the actual registered hierarchy.

Fused routed-expert storage is the exception: the packed tensors keep the
published `gate_up_proj` and `down_proj` parameter names that the framework
expert-fusion transform emits. Modeling reads the down projection through the
canonical `down` view; the checkpoint boundary owns the `down_proj` spelling.

## Common dimensions

| Identifier | Meaning |
| --- | --- |
| `layers_hidden` | Number of physical hidden layers in one stack. Use a qualified layer name for a distinct stack or execution count. |
| `vocab` | Token cardinality for a model with one vocabulary dimension. |
| `vocabulary.embedding_rows`, `vocabulary.output_rows`, `vocabulary.visible_tokens` | Token embedding rows, physical LM head rows, and visible token logits when these dimensions differ. |
| `hidden_size` | Width of the residual stream. |
| `intermediate_size` | Inner width of the feed-forward block. `ffn_width` is the resolved Liquid feed-forward width. |
| `expert_width`, `shared_expert_width` | Inner widths of routed and shared expert feed-forward blocks. |
| `attn_heads`, `kv_heads` | Query head count and the number of KV heads before repetition. Use these names on attention modules, in shared decoder geometry, and for runtime locals and parameters including GGUF conversion helpers. Keep published config field names at the input boundary. Static and paged caches use `kv_heads` for the stored count on each rank. Both caches divide the count for column-sharded `k` and `v` under the same parent or a column-sharded `fused_qkv`. Recognized parents are `self_attn`, `attn`, `global_attn`, and `mixer`. Gathered outputs keep the full count. |
| `kv_groups` | Query heads per KV head, computed as `attn_heads // kv_heads` for grouped-query attention. Store this ratio as `self.kv_groups` in both native and standalone modules. |
| `kv_head_dim` | Channels per KV head when the KV width differs from the query width. Use `head_dim` for a shared width. |
| `head_dim` | Channels per query/key head. Use `self.head_dim` even when a published config supplies `attention_head_size` or `dim_head`. |
| `key_head_dim`, `value_head_dim` | Per-head key and value widths when defined separately. Use these names in attention modules and caches even when the config supplies `k_head_dim` or `v_head_dim`. Keep the whole layer’s `hidden_size` distinct from these widths. |
| `experts`, `experts_per_token`, `shared_experts` | Routed expert population, selected experts per token, and the separate shared population. |
| `max_positions` | Maximum position count for a table or cache. Use a qualified form when several tables have different limits. |
| `batch`, `length` | Batch size and sequence length in a scope with one sequence. Qualify lengths when multiple sequences are present. |

Use the established geometry field when it already identifies the quantity.
For new count fields, name what is counted without a `num_` prefix. Preserve
an explicit dimension or axis when it distinguishes two quantities.

## Structured config groups

Flat checkpoint fields that describe one feature belong in one typed runtime
group. The group is the modeling interface. Its wire mapping is the only place
that knows the family's external field names.

| Runtime group | Members |
| --- | --- |
| `vocabulary` | `embedding_rows`, `output_rows`, `visible_tokens` |
| `latent_projection` | `rotary_dim`, `content_dim`, `value_dim`, `key_value_rank`, `query_rank` |
| `sliding_attention` | `attn_heads`, `kv_heads`, `head_dim` |
| `lightning` | MiniCPM-SALA Lightning attention's `attn_heads`, `kv_heads`, `head_dim`, query `scale`, and the `use_rope`, `qk_norm`, `output_norm`, `output_gate` flags |
| `sparse_config` | MiniCPM-SALA InfLLM-v2 selection geometry. `kernel_size` and `kernel_stride` count tokens per compression window and step. `block_size`, `window_size`, and `dense_len` count tokens per selected block, in the local window, and at the dense-to-sparse threshold. `topk` and `init_blocks` count additional selection slots and pinned initial blocks. |
| `expert_selection` | `groups`, `selected_groups`, `experts_per_token`, `normalize_weights`, `scale` |
| `delta_net` | `key_heads`, `value_heads`, `key_head_dim`, `value_head_dim`, `conv_kernel_dim` |
| `mixer` | Mixer-specific `expand`, `state_size`, `conv_kernel`, `time_step_rank`, `conv_bias`, `projection_bias`, `heads`, `groups`, and `chunk_size` |
| `ple` | Family-specific per-layer embedding geometry, including `layer_ids`, `embed_dim`, `conv_kernel_size`, `ngram_size`, `heads_per_ngram`, `vocab_base`, `vocab_multiple`, `seed`, `split_parts`, and `engram_bits` |
| `engram` | `layer_ids`, `table_rows`, `max_ngram_size`, `vocab`, `heads`, `head_dim`, `pad_token_id`, `compressed_vocab` |
| `ngram_embedding` | `order`, `splits`, `vocab_ratio`, `force_prime`, `embedding_dim`, `fusion`, `tensor_parallel`, `compressed_tokenizer`, `skip_input`, `layer_ids`, `all_layers`, `downproject_dim` |
| `dspark` | `target_layer_ids`, `block_size`, `noise_token_id`, `markov_rank`, `routed_experts`, `experts_per_token` |
| `candidate_selection` | `source_layer_id`, `topk_blocks`, `block_size` |
| `indexer` | `heads`, `kv_heads`, `head_dim`, `budget`, `compress_ratio` |
| `loop` | `start`, `end`, `passes` |
| `altup` | `inputs`, `active_index`, `coefficient_clip`, `correct_scale` |
| `conformer_attention` | `heads`, `chunk_size`, `context_left`, `context_right`, `logit_cap` |
| `subsampling_conv` | `channels`, `norm_eps`, `kernels`, `strides` |
| `patches` | `edge`, `pooling_kernel`, `positions` |
| `patch_embedding` | `embedding_dim`, `positions` |
| `patch_grid` | `patch_edge`, `merge_edge`, `frames_per_patch`, `max_image_edge` |
| `stage_widths`, `stage_heads`, `stage_groups` | Florence-2 DaViT channel width, spatial attention head count and channel attention group count per stage. |
| `attention_window` | Window geometry used by vision or audio attention |
| `audio_window`, `streaming_audio_window` | Audio chunk and streaming-cache window geometry |
| `relative_position` | `buckets`, `max_distance` |
| `axial_position`, `local_chunks`, `lsh_chunks`, `lsh_hash` | Reformer position, locality, and hashing geometry |

Add a member to the existing group when its shape, ownership, and semantics
match. Add a new group when the feature owns a different algorithm or
checkpoint schema. Do not add another flat runtime field merely to preserve an
external spelling.

## Attention and position

| Identifier | Meaning |
| --- | --- |
| `q`, `k`, `v` | Query, key, and value. Use these for split projection modules and projected operands in modeling code. Use qualified forms such as `q_norm`, `k_norm`, `q_rope`, and `k_rope` for distinct operations or components. |
| `fused_qkv` | A single fused query/key/value projection or its result. `project_qkv` returns the logical `(q, k, v)` tuple in that order. The checkpoint mapping defines stored row order. |
| `project_heads`, `split_heads` | Project and arrange attention operands for the attention backend, or split the last dimension of one projection into heads and channels. `split_heads` preserves the preceding axes. |
| `position_qk`, `rotary_embeddings` | Apply position information to Q and K, or build the rotary tables used by that operation. Use `position_ids` for token positions and `cos`, `sin` for rotary tables. |
| `repeat_kv` | Repeat KV heads for grouped-query attention. Use the existing expansion helpers where their layout contract applies. |
| `attention_mask`, `scores`, `weights`, `context` | Attention visibility or additive bias, pre-softmax scores, normalized attention weights, and the weighted sum of V. Document boolean mask polarity and tensor axis order at each operator boundary. |
| `relative_buckets`, `relative_attn_bias` | Integer bucket indices derived from query and key positions, and the learned table that maps each bucket to per-head logits. UMT5 owns a separate table in each self-attention layer. |
| `relative.keys`, `relative.values` | VITS self-attention owns separate vectors for signed token offsets within its configured window. The key changes the content-dependent score. The value contributes to the attention output under the same offset weights. |
| `relative_position_embedding`, `relative_position_limit`, `relative_keys` | SpeechT5 learns a key vector per clipped signed offset in acoustic frames. The dot product of a scaled query and its relative key adds a content-dependent attention score. |
| `attend`, `project_output` | Calculate attention context and apply the attention output projection, respectively. |
| `sliding_attention` | Geometry specific to sliding-window attention. `sliding_window` counts tokens in the window. |
| `local_radius`, `global_block_size` | For LongT5, the maximum token distance in local attention and the number of tokens in each transient-global encoder block. |
| `block_sparse_attention` | Phi-3-small visibility pattern. `blocksparse_block_size` counts tokens per block, `blocksparse_num_local_blocks` counts nearby causal blocks including the current one, and `blocksparse_vert_stride` is the period in key blocks. `blocksparse_homo_head_pattern` selects a shared phase across heads. |
| `short_mscale`, `long_mscale` | LongRoPE multipliers for both cosine and sine tables within and beyond the original context limit, respectively. |
| `softmax_scaling` | Per-head query scaling applied before attention or indexer scoring. The module owns `scale` and `bias` of shape `(heads,)`; each query head is multiplied by `scale[h] * log(position + 1) + bias[h]`. `head_dim_first` selects the tensor layout. |
| `latent_projection` | MLA geometry. Use `rotary_dim`, `content_dim`, `value_dim`, `key_value_rank`, and `query_rank` for the shared projection config. A resolved `query_rank=None` selects a direct query projection. |
| `indexer`, `candidate_selection` | An auxiliary operator that selects attention positions or groups, and the DeepSeek V4.1 policy for reusing selected blocks. |
| `wq_a`, `wq_b` | ERNIE low-rank query projection stages. `wq_a` maps hidden states to the query rank and `wq_b` expands the normalized latent query to per-head channels. |
| `wkv`, `wkv_a`, `wkv_b` | ERNIE shared key/value projections. HCA uses one shared `wkv` projection. MLA uses `wkv_a` for the latent key/value and positional key channels and `wkv_b` for per-head latent key and value maps. |
| `wo_a`, `wo_b` | ERNIE output projection stages. HCA uses `wo_a` to reduce each head group to its own rank, then mixes the gated groups with `wo_b`. MLA uses `wo_b` to project the gated head outputs back to the hidden width. |

Register `self.q`, `self.k`, and `self.v` directly for split projections.
Register `self.fused_qkv` for a fused projection and `self.out` for the attention
output projection. The registered module is the single owner of its parameters
and yields the path written on export.

```python
def project_qkv(self, hidden):
    return self.q(hidden), self.k(hidden), self.v(hidden)
```

### Rotary embeddings

RoPE has one implementation, in `gptqmodel/models/ports/rotary.py`. A family
supplies its parameters and declared variation; it does not reimplement the
buffer, scaling, or phase plumbing.

- `RotaryEmbedding` is the single-pattern shape: plain `inv_freq` and
  `original_inv_freq` buffers, `forward(x, position_ids)`.
  `DecoderRotaryEmbedding` is its decoder alias.
- `PatternRotaryEmbedding` is the per-layer-type shape: one
  `<layer_type>_inv_freq` / `<layer_type>_original_inv_freq` pair per rope
  type, `rope_type` and `attention_scaling` dicts, and
  `forward(x, position_ids, layer_type)`.
- Variation is declared, never re-implemented:
  - `layout = SPLIT_HALF | INTERLEAVED` selects adjacent-pair vs split-half
    channel order. `INTERLEAVED` families also use the matching
    `apply_rotary_pos_emb` rotation helper.
  - `compute_frequencies(...)` (or `compute_default_rope_parameters`) covers
    scaling, partial rotation, zero-tail layouts, and multi-axis merging. The
    default honors `partial_rotary_factor`.
  - `attention_scaling` is read from the initializer; do not hardcode `1.0`
    when the config can scale it.
- `reset_frequencies()` rebuilds the nonpersistent buffers after meta-device
  loading and is called from `_init_weights`. Do not write a family-specific
  reset loop.
- `VisionRotaryEmbedding` is the vision-tower shape: it owns only the
  `[seqlen, dim / 2]` outer-product table for patch coordinates and takes
  `(dim, theta)` rather than a config. Vision towers never restate it.
- For canvas M-RoPE, a `crop` is one contiguous run of visual tokens. A `frame`
  owns the downscaled `thumbnail` crop and any detail `slices`. The `canvas` is
  their shared spatial grid in decoder tokens, with `origin` the frame position
  along the temporal axis. Cache-owned `multimodal_rope_delta` offsets the three
  rotary axes from the ordinary text position after the multimodal prefill.
- `inv_freq_persistent` preserves a frequency table supplied by a checkpoint.
  Wav2Vec2-Conformer uses this flag for its rotary release.
- The config field is `rope_parameters`, keyed by layer type for the pattern
  shape and flat for the single shape, with `rope_type` and `rope_theta` in
  each entry. A pattern whose attention head width differs from the global
  configuration can carry its own `head_dim`. Its partial rotation and scaling
  use that width.

## Blocks, embeddings, and routing

| Identifier | Meaning |
| --- | --- |
| `encoder`, `decoder`, `layers` | An encoding stack, a decoding stack, and the sequence of physical blocks in a stack. |
| `hidden` | Hidden activations in a block or between blocks. Use `residual` for the saved residual branch. |
| `token_embedding`, `embed` | The token embedding module and the operation that embeds `input_ids`. Use `get_input_embeddings` for the framework hook. |
| `lm_head`, `project_logits`, `logits` | The token output head, the operation that applies it, and its scores before softmax. |
| `dummy_tokens_mask` | Boolean vector of length `vocab`. True entries suppress unused output IDs before sampling. |
| `mup_embedding_multiplier`, `mup_attn_multiplier`, `mup_width_multiplier` | Phi-3-small MuP factors for multiplying input embeddings, scaling attention scores relative to `1 / head_dim`, and dividing output logits, respectively. |
| `gegelu` | Phi-3-small gated activation over interleaved gate and up channels. `gegelu_limit` bounds the gate above and the linear branch on both sides before gating. |
| `input_layernorm`, `post_attn_layernorm`, `rms_norm_eps` | Norm of the block input, norm at the attention/MLP boundary where used, and epsilon for RMS normalization. |
| `mlp`, `gate`, `up`, `down` | The feed-forward block and the logical projections used in it. Use `fused_gate_up` for a fused gate/up projection with a defined layout. |
| `router`, `experts`, `shared_experts`, `experts_per_token` | The routing operation or module, the routed and shared expert populations, and the number of selected experts per token. |
| `sampling_offsets`, `sampling_weights` | Deformable cross-attention projections that predict xy sample offsets and per-head sample weight logits across feature levels. |
| `expert_capacity` | Maximum number of accepted token assignments per expert per sequence during a routing call, for Switch Transformers. |
| `expert_selection` | Settings that control grouped routing. The shared config uses `groups`, `selected_groups`, `experts_per_token`, `normalize_weights`, and `scale`. |
| `ple`, `engram`, `ngram_embedding` | Per-layer embeddings, DeepSeek Engram hashing and embeddings, and Nanbeige n-gram embeddings. Keep each embedding algorithm's geometry under its feature group. |
| `route`, `expert_output` | Select routed experts and combine their output. Keep routing weights separate from normalized attention weights. |

## Cache, recurrence, and decoding

| Identifier | Meaning |
| --- | --- |
| `cache`, `layer_idx`, `cache_slot` | Request-owned model state, physical layer index, and selected cache location when it differs from the layer index. |
| `cached_kv`, `update_kv` | Obtain the K/V tensors for attention using the cache, and write K/V to the owning cache entry. |
| `conv`, `kernel_size`, `stride` | Convolution, kernel extent, and stride along its documented axes. |
| `conv_state`, `recurrent_state` | Short-convolution history and the state updated by a recurrent scan or recurrence. |
| `compressed_k1`, `compressed_k2` | InfLLM-v2 fine and coarse key means, each stored per sequence and KV head with one row per complete key window. |
| `mixer`, `delta_net`, `recurrent_attention` | State-space mixer settings, shared gated DeltaNet settings, and Raon recurrent-attention settings. The recurrence determines the state layout. |
| `prefill`, `decode` | Process a prompt to establish cache state, and continue from the state as new tokens arrive. |
| `loop`, `dspark` | Inkling's physical repeated-layer interval and DeepSeek V4.1's draft settings. |
| `logits_to_keep` | Number of final token logits requested by the framework. Use it directly in the output-head path. |

## Block diffusion

| Identifier | Meaning |
| --- | --- |
| `block_size`, `mask_token_id`, `denoising_config` | Canvas width in tokens, the visible mask token ID, and the threshold policy for resolving masked sites. |
| `preview`, `commit` | Read a candidate masked block without mutating prefix state, or apply a resolved block to the recurrent and KV caches. |
| `log_decay`, `decay_bias` | Per-value-head log decay multiplier and bias applied before softplus in the gated DeltaNet recurrence. |
| `conv_right_weight` | Right-side convolution taps used only while previewing a block, distinct from the committed causal convolution history. |
| `bd_softmax_logit_scale`, `bd_softmax_history_bias`, `bd_softmax_history_c` | Per-value-head linear-attention block-softmax scales, history bias, and history count coefficient. |
| `moe_block_coreset_enabled`, `moe_block_coreset_top_p` | Preview-only router restriction over the cumulative top-p probability mass. |
| `dllm_length_penalty`, `dllm_think_end_bias` | Sampling ramps applied to stop tokens and the thinking-end token during block diffusion generation. |

## Vision, audio, and nested towers

| Identifier | Meaning |
| --- | --- |
| `text_config`, `vision_config`, `audio_config` | The config of each tower, kept separate from composite-model settings and other towers. |
| `patches`, `patch_embedding`, `patch_grid` | Image patch geometry at preprocessing/encoding, the dimensions of the learned patch embedding, and the grid consumed by embedding and merging. Share these values between steps when their meanings agree. |
| `extract_layers`, `reduces`, `reduce_dim` | CLIPSeg selects the outputs of zero-based vision blocks in reverse list order. Each linear map projects its selected tokens to the common mask decoder width. |
| `conditional_embeddings`, `film_mul`, `film_add`, `conditional_layer` | CLIPSeg projects one prompt vector per image to a channel-wise scale and offset. These modulate every token entering the specified zero-based decoder block. |
| `transposed_convolution` | CLIPSeg maps the decoded patch grid back to a single-channel foreground logit image. |
| `segment_embedding` | Kosmos-2.5 adds a learned embedding for text positions and another for image positions, including the image delimiters. |
| `reassembly`, `laterals`, `fusion`, `depth_head`, `predicted_depth` | Depth Anything reassembles selected patch tokens into spatial feature maps, projects them to a shared width, and fuses them from coarse to fine before predicting a relative depth map. |
| `patch_layernorm` | Normalize the vision tokens after patch and learned position embeddings, before the first vision block. |
| `downsample` | Reduce the vision grid after the encoder, for example with a sequence of strided convolutions. |
| `patch_size`, `temporal_patch_size` | Spatial patch extent in pixels and temporal patch extent in frames. |
| `encoder_stride` | Spatial downsampling factor of the encoder, in pixels per output token along each axis. |
| `mask_embedding`, `bool_masked_pos` | Learned replacement for a patch token and a boolean matrix of shape `[batch, patches]` selecting replacements in row-major order. |
| `attention_window`, `audio_window`, `streaming_audio_window` | Window geometry for a particular encoder or streaming cache. Give each field a defined unit at the owning config boundary. |
| `self_conditioning` | Granite Speech 5 projects mid-encoder states to a CTC posterior, projects that posterior back to the acoustic width, and adds it before the next encoder block. |
| `memory` | Fun-ASR-Nano SAN-M uses a depthwise temporal convolution over masked attention values and adds the resulting context to attention output. |
| `position_mode`, `conformer_kernel` | The Conformer positional encoding and depthwise convolution kernel in acoustic frames. |
| `relative_key_embedding`, `relative_left`, `relative_right` | Wav2Vec2-BERT attention's learned table and its signed distance limits in acoustic frames. Keys beyond the limits share the corresponding boundary row. |
| `relative_embedding`, `relative_layernorm`, `relative_positions` | SEW-D's learned distance table, its channel normalization, and the signed query-minus-key distance indices in squeezed acoustic frames. |
| `q_position`, `k_position` | Dedicated relative-position projections in SEW-D when the configuration uses separate weights for acoustic and positional inputs. |
| `chunk_size`, `left_chunks` | SeamlessM4T v2 uses this many acoustic frames per attention chunk and this many preceding chunks as left context. A negative `left_chunks` allows all preceding chunks. |
| `depth_layernorm` | Wav2Vec2-BERT applies this channel normalization after the causal depthwise convolution. |
| `pre_subsampler_mlp` | Add the optional half-step feed-forward residual before the Wav2Vec2-BERT subsampling adapter. |
| `subsampling_conv`, `conformer_attention` | Gemma 3n audio subsampling convolution and Conformer attention settings. |
| `speech_tokens` | Token IDs for the talker's codec prompt and stopping rules. |
| `modality_projector` | A learned projection between a non-text tower and the text tower. Qualify source and target when a model has more than one. |
| `context_layernorm`, `activation_layernorm` | Normalize cross-attention context or feed-forward activations. Kosmos-2 normalizes concatenated heads before the output projection and expanded activations before the down projection. IDEFICS normalizes vision tokens before constructing Perceiver keys and values. |
| `perceiver_config`, `perceiver_resampler`, `latents` | In IDEFICS, the configuration, module and learned query table for reducing each vision sequence to a fixed number of tokens. |
| `latents_layernorm` | Normalize the learned latent queries before projecting them for Perceiver attention. |
| `gated_cross_attn`, `attn_gate`, `mlp_gate` | IDEFICS attaches gated visual attention to a decoder layer at each `cross_layer_interval`. The two learned gates scale the attention and feed-forward residual updates independently. |
| `image_attention_mask`, `image_query_mask` | IDEFICS receives a visibility mask over image slots for each text position. Expand it over visual tokens for cross-attention and reduce it over image slots to detect queries with no visible images. |
| `image_encoder_embeddings`, `perceiver_embeddings`, `image_states` | IDEFICS accepts vision encoder tokens or resampled latents. Pack each sample's image slots into one key/value sequence for cross-attention. |
| `additional_vocab`, `additional_embedding`, `additional_output` | IDEFICS stores text and added token weights separately. The added vocabulary counts the extra embedding and output rows appended after the base vocabulary. |
| `image_embeds_position_mask` | A per-token keep mask marking the Kosmos-2 prompt slots whose ordinary token embeddings are replaced by image latents. |
| `video_pool`, `spatial_pool_stride` | LLaVA-NeXT-Video's per-frame reduction on the patch grid before the language projector. The stride counts patches per spatial axis. |
| `objectness_head`, `objectness_logits` | OWLv2 scores each patch independently of text queries. The output axes are image and flattened patch index. |
| `video_tower` | A separate vision encoder for the video frames, as in Video-LLaVA. The image tower uses the `vision_tower` module path. |
| `encoder_feature_layers` | Granite Speech Plus's zero-based block indices. Concatenate those block inputs in execution order before the final encoder output along the feature axis. |
| `head_dim_padding` | Zero channels appended to each Moonshine attention head for the attention operation. Scaling and the output projection use the unpadded width. |
| Moonshine `fused_gate_up` | The fused decoder input projection stores up rows first and gate rows second. Apply the activation to the gate half before multiplying. |
| Moonshine Streaming `frame_length` | Samples in each input waveform frame before the two stride-two convolutions. |
| Moonshine Streaming `sliding_windows` | Left and right encoder attention bounds in downsampled waveform frames. Zero right excludes future frames. |
| `layout_bias`, `x_position_embedding`, `y_position_embedding` | UDOP horizontal and vertical attention bias tables and absolute coordinate embeddings for the four edges of each document token or image patch. |
| `encoder_position_embedding`, `encoder_projection` | Learned audio-frame positions added to Moonshine Streaming encoder states, then the optional linear map from encoder width to decoder cross-attention width. |
| `position_depth`, `position_kernel`, `position_groups` | Acoustic positional convolution count, kernel width in downsampled frames, and channel groups. |
| `feature_norm_eps` | Epsilon in the waveform feature encoder normalization. The projected features and Transformer blocks use their own layer-normalization epsilon. |
| `tdnn_dim`, `tdnn_kernel`, `tdnn_dilation` | Output widths, temporal tap counts and tap spacing in frames for each XVector time-delay layer. |
| `xvector_output_dim` | Width of the speaker embedding and classification projection. |
| `subsampler` | A speech encoder's temporal reduction stage. Speech2Text uses strided convolutions and gated linear units. SeamlessM4T v1 applies separate strided convolutions to the attention input and residual before summing them. The encoder mask counts retained frames after subsampling. |
| `image_token_id`, `video_token_id`, `audio_token_id` | Modality placeholder IDs in the token sequence. Use `vision_start_token_id` and `vision_end_token_id` for delimiters. |

Shared vision helpers live in one place: `VisionRotaryEmbedding` in
`gptqmodel/models/ports/rotary.py` and `VisualEmbedding` in
`gptqmodel/models/ports/visual_embedding.py`. A tower imports them instead of
restating the class.

## Review and amendments

- Check the vocabulary before introducing names in any shared helper or
  model family. A PR that touches an existing implementation applies the
  vocabulary to the modeling it changes.
- Verify terms against the actual operator and its callers. When an
  amendment renames an existing concept, update affected consumers with
  the amendment.
- Reject a modeling patch that adds an alias branch, alternate config
  spelling, or `getattr`-style optional field lookup. Move the resolution to
  the owning config or checkpoint boundary.
- Verify that every registered projection uses its canonical leaf and that
  replacement modules retain both `node_name` and `node_path`.
- For a migration across a checkpoint or framework boundary, verify the
  public loader, module inventory, and save/reload under the existing
  schema. Review packed and cached paths when affected.
