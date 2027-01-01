# Quantization config serialization

For a known method, import its configuration class directly from `gptqmodel`.
For example, use `GPTQConfig(bits=4)`, `AWQConfig(bits=4)`, or `LLVQConfig()`.
Each constructor supplies its method and default checkpoint format.

| Quantization family | Public configuration classes |
| --- | --- |
| GPTQ and related solvers | `GPTQConfig`, `ADMMQConfig`, `OstQuantConfig`, `QQQConfig`, `TWLAConfig`, `SlimLLMConfig` |
| AWQ and rotation-based methods | `AWQConfig`, `ParoConfig` |
| Vector and trellis formats | `VPTQConfig`, `TetraConfig`, `LLVQConfig`, `FITQConfig`, `CPTCConfig`, `EXL3Config`, `CDQuantConfig`, `RPTQConfig`, `KronQConfig`, `SqueezeLLMConfig`, `OWQConfig`, `ReCastConfig`, `GPTVQConfig` |
| Two-level affine and sparse formats | `SpQRConfig` |
| Floating-point and block formats | `MacaqConfig`, `NVFP4Config`, `NF12Config`, `TTBlockfloatConfig`, `FP8Config` |
| Other weight formats and encoders | `RTNConfig`, `SINQConfig`, `GGUFConfig`, `BitsAndBytesConfig` |

For runtime method selection or serialized checkpoint data, use the corresponding entry point.

- `QuantizeConfig(...)` selects the concrete config from the supplied fields. A misspelled or
  method-incompatible keyword is a user error, so it fails closed.
- `from_quant_config(...)` reads `quantize_config.json` from an existing
  checkpoint. It stays lenient so old checkpoints keep loading.

Every concrete config class must normalise the fields that `to_dict()` assumes
are already `Enum` or dataclass instances. `EXL3Config` overrides
`__post_init__` without delegating to the base class, so it calls the shared
`_normalize_serialization_fields()` helper directly.

Introduced for issue #4052.

## Factory dispatch and validation

```mermaid
flowchart TD
    A["QuantizeConfig kwargs"] --> B["_normalize_quantize_config_constructor_kwargs"]
    B --> C["_resolve_quantize_config_class"]
    C --> D["_validate_quantize_config_factory_kwargs"]
    D -->|"unknown key"| E["TypeError with close-match hint"]
    D -->|"known field not accepted by target"| F["WARN and drop"]
    D -->|"accepted"| G["_prepare_target_quantize_config_kwargs"]
    G --> H["concrete config __post_init__"]
    H --> I["_normalize_serialization_fields"]
    I --> J["to_dict"]
    classDef fail fill:#ffd6d6,stroke:#c00000,color:#000
    class E fail
```

The factory validates the raw keyword set before target-specific normalisation.
`weight_only` is a constructor-only key consumed by the RTN/GGUF/FP8/BnB
normalisers. `backend` and `zero_point` are serialized compatibility keys; the
factory accepts them so `QuantizeConfig(**config.to_dict())` keeps working, and
`zero_point` is translated to `sym`.

## Per-class factory coercion

Both `_prepare_target_quantize_config_kwargs` (the factory) and
`from_quant_config` call `_normalize_quantize_config_payload_for_target_cls`.
That function reads `_METHOD`, `_FACTORY_FORMATS` and
`_FACTORY_KWARGS_NORMALIZER` through normal attribute lookup, so a subclass
that does not redeclare them inherits its parent's values.

```mermaid
flowchart TD
    A["payload, target_cls"] --> B{"target_cls is MacaqConfig<br/>and macaq_rotation set"}
    B -->|yes| C["rotation = macaq_rotation"]
    B -->|no| D
    C --> D{"_FACTORY_FORMATS non-empty<br/>and format parses"}
    D -->|"format not in _FACTORY_FORMATS"| E["log.info Auto fix format<br/>format = _FACTORY_FORMATS[0]"]
    D -->|"kept or unparseable"| F
    E --> F{"method parses and<br/>!= _METHOD, GPTQ if None"}
    F -->|"GGUFConfig + gptq"| G["silent coerce"]
    F -->|other| H["log.warn Auto-fix method"]
    F -->|"equal or unparseable"| I
    G --> I["_FACTORY_KWARGS_NORMALIZER if set"]
    H --> I
```

| Class | `_METHOD` | `_FACTORY_FORMATS` | `_FACTORY_KWARGS_NORMALIZER` |
| --- | --- | --- | --- |
| base classes | `None`, coerced to `GPTQ` | `()` | `None` |
| GPTQ, RTN | `GPTQ` | `()` | `None` (RTN: `_normalize_rtn_kwargs`) |
| ADMMQ, AWQ, CPTC | own method | `()` | `None` |
| Paro, QQQ, VPTQ, NF12, TT block-float, EXL3, CDQuant, RPTQ, KronQ, SqueezeLLM, OWQ, ReCast, GPTVQ, SpQR, SliM-LLM | own method | `<X>_EXPORT_FORMATS` | `None` |
| MACaQ | `MACAQ` | `MACAQ_EXPORT_FORMATS` | `None` |
| FP8, BitsAndBytes, GGUF | own method | `()` | `_normalize_{fp8,bitsandbytes,gguf}_kwargs` |

`_resolve_quantize_config_class` keeps its probe order. Its
`method == M or format == F` steps are the ordered
`_METHOD_OR_FORMAT_CONFIG_CLASSES` rows.

## Declared method, export formats and lifecycle

Each concrete class declares its per-method data as class attributes. Five
`BaseQuantizeConfig` methods read them, and `__post_init__` and the callers
(`models/base.py`, `quantization_run_plan.py`) call those methods. A
subclass that overrides one of the methods still decides, because
`__post_init__` calls the method, not the attribute.

| Method | Reads | Base default | Classes that declare it |
| --- | --- | --- | --- |
| `allowed_quant_methods()` | `_METHOD` | `None` → every `METHOD` | every concrete class (RTN: `GPTQ`) |
| `supported_export_formats()` | `_EXPORT_FORMATS` | `None` → `QUANT_METHOD_FORMAT_MAPPING[method]` | all but CPTC; ADMM-Q inherits GPTQ's |
| `default_desc_act()` | `_DEFAULT_DESC_ACT` | `True` (Paro) | all others: `False` |
| `uses_weight_only_lifecycle()` | `_WEIGHT_ONLY_LIFECYCLE` | `False` | RTN, GGUF, FP8, BnB, CPTC, NF12, TT block-float: `True` |
| `is_load_only()` | `_LOAD_ONLY` | `False` | FP8: `True` |

These stay methods because they compute from instance fields:
`ADMMQConfig.export_quant_method` and `CPTCConfig.requires_calibration_dataset`
(it returns `yaqa`), plus the normalizing `_resolve_checkpoint_format` of FP8,
BnB and GGUF. NF12 and TT block-float return a constant format from it.

## Declared `to_dict()` fields

`quantize_config.json` is `json.dumps(to_dict(), indent=2)` without
`sort_keys`, so key order is part of the format. `BaseQuantizeConfig.to_dict()`
writes the shared keys, then appends the attributes a class names in
`_META_FIELDS` and `_OUTPUT_FIELDS`, in tuple order, through
`_write_declared_fields`. Names in `_LIST_SERIALIZED_FIELDS` are written as a
fresh list. The hooks keep only computed, constant or conditional keys.

```mermaid
flowchart TD
    A["to_dict"] --> B["shared meta keys"]
    B --> C["_update_meta_payload"]
    C --> D["_META_FIELDS"]
    D --> E["shared top-level keys + meta"]
    E --> F["_OUTPUT_FIELDS"]
    F --> G["_update_output_payload"]
    G --> H["dynamic overrides"]
    H -->|"key no config owns"| X["ValueError"]
    H --> I["drop None and empty values"]
    I --> J["dict_scale_dtype_to_str"]
    J --> K["pop _STRIP_META_KEYS<br/>drop meta if empty"]
    classDef fail fill:#ffd6d6,stroke:#c00000,color:#000
    class X fail
```

VPTQ, MACaQ, FP8, BnB, EXL3, CDQuant, RPTQ, KronQ, SqueezeLLM, OWQ, ReCast, GPTVQ, SpQR and SliM-LLM declare `_OUTPUT_FIELDS`; Paro, ADMM-Q,
VQRound and TSGO declare `_META_FIELDS`; EXL3 and GGUF declare `_STRIP_META_KEYS`
(`_EXECUTION_ONLY_META_KEYS`, plus `fallback` for GGUF).

`_lift_serialized_meta_fields` reads `_SERIALIZED_META_FIELD_NAMES`, which
includes `_PARO_OPT_FIELDS`, `_ADMMQ_SOLVER_FIELDS`, `_VQROUND_META_KEYS`, and
`_TSGO_META_KEYS`. A name added to any of these tuples is therefore written to
`meta` and lifted back by both
`from_quant_config` and `QuantizeConfig(**config.to_dict())`.

## SpQR serialization

`SpQRConfig` is selected by `method="spqr"` or `format="spqr"`. Its
`_OUTPUT_FIELDS` are `row_group_size`, `outlier_relative_threshold`,
`simplified_outliers`, and `layout_version`; the shared payload
also writes `bits`, `group_size`, `desc_act`, and `sym`. Construction rejects
other bit widths, `group_size != 16`, `row_group_size != 16`,
`desc_act=True`, `sym=True`, a non-`spqr-v1` `layout_version`, and shared
options SpQR does not run. Dynamic overrides may only set `bits=3`. An infinite
`outlier_relative_threshold` is stored as the JSON-safe string `"inf"` and
restores as `inf`.

Saved checkpoints record `spqr_bits`, `spqr_group_size`,
`spqr_row_group_size`, `spqr_outlier_relative_threshold`,
`spqr_simplified_outliers`, and `layout_version` in safetensors metadata, and
`method`, `format`, and `layout_version` in the quantization config. Both
`from_quant_config` and `QuantizeConfig(**config.to_dict())` round-trip the
config.

## EXL3 normalisation

```mermaid
flowchart LR
    A["EXL3Config __post_init__"] --> B["_normalize_preprocessor_state"]
    B --> C["_normalize_serialization_fields"]
    C --> D["AutoDtypeCast"]
    C --> E["TelemetryConfig"]
    C --> F["MSEConfig"]
    D --> G["to_dict"]
    E --> G
    F --> G
```

Before this change, `EXL3Config(auto_dtype_cast="off").to_dict()` raised
`AttributeError: 'str' object has no attribute 'value'`, a reloaded EXL3
checkpoint kept `telemetry` as a dict and `auto_dtype_cast` as a string, and a
re-save raised `TypeError: asdict() should be called on dataclass instances`.

## Device and device_map resolution

```mermaid
flowchart TD
    A["_load_quantized device and device_map"] --> B["_normalize_requested_device_map"]
    B -->|"device_map is cpu or cuda:N string"| C["map to empty-key device map"]
    B -->|"Accelerate-style keyword"| D["keep keyword string"]
    B --> E{"device also set?"}
    E -->|"yes"| F["_validate_device_and_device_map_agree"]
    F -->|"family mismatch"| G["ValueError"]
    F -->|"families agree"| H["use device_map"]
    E -->|"no"| H
    classDef fail fill:#ffd6d6,stroke:#c00000,color:#000
    class G fail
```

Hugging Face accepts `device_map="cpu"` and `device_map="cuda:0"` as shorthand
for an empty-key map. GPT-QModel now does the same, and an explicit `device`
that selects a different device family from `device_map` raises instead of
being silently replaced.

## Checkpoint metadata round trip

```mermaid
flowchart LR
    A["writer.py meta_set static_groups"] --> B["to_dict meta payload"]
    B --> C["from_quant_config meta_field_map"]
    C --> D["GPTQConfig.static_groups"]
```

`static_groups` was written to `meta` by the writer but missing from the
`from_quant_config` meta field map, so QQQ re-quantization from a loaded config
always saw `False`.

## Before and after

| Area | Before | After |
| --- | --- | --- |
| Factory kwargs | `_filter_quantize_config_payload_for_target_cls` dropped unknown and foreign keys silently | `_validate_quantize_config_factory_kwargs` raises for unknown keys and warns for foreign known fields (`config.py:4760`) |
| EXL3 fields | `EXL3Config.__post_init__` bypassed base normalisation (`config.py:6303` before this change) | calls `_normalize_serialization_fields` (`config.py:6401`) |
| Serialization helper | duplicated in `BaseQuantizeConfig.__post_init__` | shared `_normalize_serialization_fields` (`config.py:5288`) |
| Bool fields | `bool()` accepted the string `"False"` as `True` (`config.py:4450` before this change) | `_validate_bool_fields` raises `TypeError` (`config.py:4452`); `desc_act` likewise |
| Calibration examples | `isinstance(example, dict)` rejected `BatchEncoding` (`calibration.py:352` before this change) | `isinstance(example, Mapping)` (`calibration.py:356`) |
| Device placement | explicit `device` replaced by `device_map` without a check (`loader.py:1735` before this change) | `_normalize_requested_device_map` (`loader.py:569`) validates agreement and maps HF device strings |
| `static_groups` | written to `meta`, absent from the reload map | mapped in `from_quant_config` (`config.py:4831`) |

## Failure contract

| Situation | Before | After |
| --- | --- | --- |
| `QuantizeConfig(bits=4, damp_percnt=0.1)` | typo dropped, `damp_percent` stayed `0.05` | `TypeError` with a `damp_percent` hint |
| `QuantizeConfig(method="awq", static_groups=True)` | field dropped silently | `WARN` naming the target class and ignored keys |
| Legacy checkpoint JSON with unknown keys | loaded | still loaded; `from_quant_config` remains lenient |
| `EXL3Config(auto_dtype_cast="bogus")` | accepted | `ValueError` |
| `[tokenizer(text)]` calibration input | rejected as unsupported | accepted as a mapping |
| `device="cpu", device_map="auto"` on a GPU host | loaded on CUDA | `ValueError` |
| `device_map="cpu"` or `"cuda:0"` | `ValueError` | accepted as an empty-key device map |
| `GPTQConfig(desc_act="False")` | became `True` | `TypeError` |

## Tests

| Test | Invariant |
| --- | --- |
| `tests/qcfg/test_config_serialization.py` | every concrete config normalises `auto_dtype_cast`, `telemetry`, and `mse`; EXL3 round-trips; `static_groups` reloads; bool fields reject strings and ints |
| `tests/qcfg/test_config_dispatch.py` | unknown factory kwargs raise, foreign known fields warn, `from_quant_config` stays lenient |
| `tests/test_calibration_mapping_input.py` | `BatchEncoding` calibration rows are accepted |
| `tests/test_loader.py` | HF device-map strings are accepted and device/device_map conflicts raise |

Measured with the commands in the pull request:

- Before the fix, the new and copied tests reported `20 failed, 42 passed`.
- After the fix, the same set reported `62 passed` on CUDA and ROCm.
- The related `tests/qcfg`, calibration, and loader set reported `139 passed`
  on both runtimes.
- An EXL3 `bits=2, auto_dtype_cast="off"` quantize and `save()` completed on
  both an RTX 4090 and an R9700; before the fix the same run quantized and then
  raised `AttributeError` inside `writer.py`.

## Quantized load keyword validation (#4945)

`_load_quantized` consumes its options with `pop`. A keyword that no `pop`
touched used to reach `QuantizeConfig.load`, which ignored it, so a
typo of a real option changed nothing. The loader now records every consumed
key and rejects the rest, deriving the accepted set from the function's own
signature and pops instead of a hand-written allow-list.

```mermaid
flowchart TD
    A["GPTQModel.load(path, **kwargs)"] --> B{"checkpoint has a GPTQModel<br/>quantization config?"}
    B -- yes --> C{"quantization= also passed?"}
    C -- yes --> D["ValueError: config comes<br/>from the checkpoint"]
    C -- no --> E["ModelLoader._load_quantized<br/>(_TrackedKwargs records every pop)"]
    E --> F{"backend is VLLM or SGLang?"}
    F -- yes --> G["pass through: engine owns<br/>its runtime options"]
    F -- no --> H{"kwargs left after<br/>normalisation?"}
    H -- no --> I["continue the load"]
    H -- yes --> J["TypeError naming each key,<br/>difflib hint when close"]
    B -- no --> K["load: HF constructor<br/>already raises for unknown keys"]
```

## AWQ `zero_point` / `sym` export (#6168)

AutoAWQ readers use `zero_point` to pick a kernel. Every GPT-QModel AWQ layout
stores a per-group zero-point tensor (`qzeros`, or `scaled_zeros` for
`GEMV_FAST`/`LLM_AWQ`), so the payload now always advertises
`zero_point: true` and keeps the canonical `sym` beside it. Previously
`zero_point = not sym` wrote `false` for the default symmetric config, and
vLLM then refused AWQ Marlin and fell back to its FP16-only legacy kernel,
which crashes at engine start on BF16 models.

`config.json` is serialized with `sort_keys=True`, so an explicit `sym` must be
authoritative regardless of key order. Payloads without `sym` (AutoAWQ and
pre-#6168 GPT-QModel checkpoints) keep the `zero_point`-derived behaviour.

```mermaid
flowchart TD
    A["quantize_config payload"] --> B{"'sym' present?"}
    B -- yes --> C["sym = payload sym<br/>(zero_point ignored)"]
    B -- no --> D{"'zero_point' present?"}
    D -- yes --> E["sym = not zero_point"]
    D -- no --> F["sym = class default<br/>(warn)"]
    G["AWQConfig.to_dict()"] --> H["zero_point = true<br/>sym = self.sym"]
```

| Payload | Before | After |
| --- | --- | --- |
| `AWQConfig(bits=4, group_size=128)` (sym) | `zero_point: false`, no `sym` | `zero_point: true`, `sym: true` |
| `AWQConfig(..., sym=False)` (affine) | `zero_point: true` | `zero_point: true`, `sym: false` |
| AutoAWQ `zero_point: false`, no `sym` | `sym=True` | `sym=True` (unchanged) |
| AutoAWQ `zero_point: true`, no `sym` | `sym=False` | `sym=False` (unchanged) |
| `sym` and `zero_point` both present | last key wins, so `config.json` (sorted) and `quantize_config.json` disagreed | `sym` wins in both files |

| Test | Invariant |
| --- | --- |
| `tests/qcfg/test_zero_point.py::test_awq_default_config_advertises_stored_zero_points` | default symmetric AWQ exports `zero_point: true` and `sym: true` |
| `tests/qcfg/test_zero_point.py::test_awq_layouts_advertise_stored_zero_points` | GEMM/GEMV/GEMV_FAST/LLM_AWQ all advertise stored zero points |
| `tests/qcfg/test_zero_point.py::test_awq_checkpoint_config_json_round_trips_through_the_loader` | the sorted `config.json` copy reloads as symmetric |
| `tests/qcfg/test_zero_point.py::test_awq_default_config_is_zero_point_for_transformers` | `transformers.AwqConfig` sees `zero_point=True` |

## Canonical `format` precedence over legacy `version`

AutoAWQ checkpoints use `version` as a legacy name for the checkpoint format,
and `QUANT_CONFIG_ARG_SYNONYMS` maps it to the canonical `format` field. The
parent `from_quant_config()` loop assigned both names to the same normalized
key, so the last member in mapping order won. That made equivalent JSON
payloads select different classes and kernels after formatting changed their
member order.

The old path is at `gptqmodel/quantization/config.py:8218` on the parent
commit. The new path detects the canonical key before entering the loop at
`gptqmodel/quantization/config.py:8155`, skips `version` while canonical
`format` exists, and preserves the legacy fallback when it does not.

```mermaid
flowchart TD
    A["quantize_config payload"] --> B["iterate members in JSON order"]
    B --> C["map version to format<br/>QUANT_CONFIG_ARG_SYNONYMS"]
    C --> D["assign normalized format<br/>config.py parent:8218"]
    D --> E{"more members?"}
    E -->|"yes"| B
    E -->|"no"| F["resolve config class and pack dtype"]
    F -.->|"sorted JSON puts version last"| X["AWQ GEMM int32<br/>canonical GPTQ v2 lost"]:::fail

    classDef fail fill:#ffdddd,stroke:#cc0000,color:#660000
```

```mermaid
flowchart TD
    A["quantize_config payload"] --> B{"canonical format present?<br/>config.py:8155"}
    B -->|"yes"| C["skip legacy version<br/>config.py:8218"]
    B -->|"no"| D["map legacy version to format"]
    C --> E["resolve method and format"]
    D --> E
    E --> F["concrete QuantizeConfig<br/>and checkpoint pack dtype"]
    E -.->|"invalid or incompatible canonical value"| X["normal validation error<br/>no legacy fallback"]:::fail

    classDef fail fill:#ffdddd,stroke:#cc0000,color:#660000
```

| Payload | Before | After |
| --- | --- | --- |
| `format=gptq_v2`, `version=gemm`, sorted JSON | `AWQConfig`, `GEMM`, int32 | `GPTQConfig`, `GPTQ_V2`, int32 |
| `format=gemv_fast`, `version=gemm`, sorted JSON | `AWQConfig`, `GEMM`, int32 | `AWQConfig`, `GEMV_FAST`, int16 |
| `version=gemm`, no canonical `format` | `AWQConfig`, `GEMM`, int32 | unchanged legacy AutoAWQ behavior |
| canonical `format` invalid or incompatible | order-dependent result | normal class or option validation error |

Canonical `format` now controls checkpoint family and pack dtype independent of
mapping order. A valid payload that only has the AutoAWQ `version` spelling
continues through the legacy branch. `from_quant_config()` and its public
`load()` sidecar path share the same decision.

| Test | Invariant |
| --- | --- |
| `tests/qcfg/test_config_dispatch.py::test_canonical_format_wins_legacy_version_regardless_of_key_order[gptq_v2]` | GPTQ v2 remains selected with both insertion orders and a sorted sidecar |
| `tests/qcfg/test_config_dispatch.py::test_canonical_format_wins_legacy_version_regardless_of_key_order[gemv_fast]` | GEMV_FAST retains its int16 packed layout with both insertion orders and a sorted sidecar |
| `tests/qcfg/test_config_dispatch.py::test_autoawq_version_defaults_the_layout_pack_dtype` | legacy-only AutoAWQ payloads continue to select GEMM, GEMV, and GEMV_FAST |

## Not in scope

`QuantizeConfig(method="gptq", format="gemm")` still auto-selects AWQ with a
warning. That is a separate dispatch contract. `GPTQModel.load(quantized_path,
quantization=X)` now raises instead of ignoring `X`: a quantized
checkpoint's bits/group_size/method/format come from the checkpoint itself
(#4945).
