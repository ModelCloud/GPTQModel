# Calibration config

For audio checkpoints, see [preparing speech calibration rows](speech-calibration.md#prepare-calibration-rows).

`quantize()` takes every calibration choice of a run in one frozen dataclass,
`CalibrationConfig` (`gptqmodel/quantization/config.py`, exported as
`gptqmodel.CalibrationConfig` and `gptqmodel.quantization.CalibrationConfig`).
The looper processors consume the same class; there is no second definition.

```python
from gptqmodel import CalibrationConfig, Quantize, SinkTokenPolicy

job = Quantize(
    "gptq:int4",
    model="Qwen/Qwen3-0.6B",
    data=CalibrationConfig(
        dataset=calibration_texts,  # strings, token ids, input_ids rows, HF datasets, ...
        concat_size=2048,           # optional fixed-length packing
        sort="desc",                # "asc", "desc", "shuffle", or None (input order)
        batch_size=1,
        min_length=10,              # drop rows with <= 10 non-padding tokens
        concat_separator=None,
        # Attention-sink policies; the default selects the tokenizer BOS
        # token and defers exclusion to the model.
        attention_sink=[SinkTokenPolicy()],
        # Select other tokens or weight sink rows in plain GPTQ:
        # attention_sink=[
        #     SinkTokenPolicy(token_id=128009, exclude=True),
        #     SinkTokenPolicy(token_id=128000, weight=16.0),
        # ],
    ),
)
run = job.Run()
```

| field | default | validation (`__post_init__`) |
| --- | --- | --- |
| `dataset` | `None` | not a `str`/`bytes`/`CalibrationConfig`; required unless the quantize config is weight-only |
| `concat_size` | `None` | `None` or a positive `int` (not `bool`); `0` is rejected, `None` disables packing |
| `sort` | `"desc"` | `None`, `"asc"`, `"desc"` or `"shuffle"` |
| `batch_size` | `1` | positive `int` (not `bool`) |
| `min_length` | `10` | non-negative `int` (not `bool`) |
| `concat_separator` | `None` | `None` or `str` |
| `attention_sink` | `(SinkTokenPolicy(),)` (`token_id=None`, `exclude=None`, `weight=None`) | a `SinkTokenPolicy` or a sequence of them (an empty sequence disables sink handling); each policy has `token_id` `None` (tokenizer BOS) or a non-negative `int`, `exclude` `None`/`bool` (model default on for Llama 3 GPTQ and QQQ, off otherwise), and `weight` `None` or finite `> 0`, not `bool`, GPTQ only, not with `exclude=True`; an explicit `token_id` needs `exclude` or `weight`; token ids must be unique ([attention-sink policies](calibration-attention-sinks.md)) |
| `adapter_dataset` | `None` | as `dataset`; requires a `Lora` adapter |
| `device` | `None` | Captured rows stay on the default device, use one named device, or rotate through the compute pool with `"balanced"`. |
| `spill_path` | `None` | `None` or a path ([spilling layer inputs](#spilling-layer-inputs-to-disk)) |

For token-ID calibration, `batch_size` counts individual decoder rows.
Each normalized item can hold several rows, for example when the caller
tokenized its dataset in chunks. Preparation separates the rows before
sorting and collation. A definition that disables batching receives each
row on its own. Named-tensor calibration keeps the supplied batch axis.

```mermaid
flowchart TD
    A["prepare_calibration_dataset"] --> B{"Named tensor inputs"}
    B -- "yes" --> C["_prepare_tensor_kwargs_dataset keeps each input batch"]
    B -- "no" --> D["Normalize, trim and filter each token row"]
    D --> E["Sort the retained rows or pack concat_size windows"]
    E --> F{"support_batch_quantize"}
    F -- "yes" --> G["collate_data uses at most batch_size rows"]
    F -- "no" --> H["One prepared row per forward"]
```

The defaults are the previous `quantize()` keyword defaults, so a default
`CalibrationConfig(dataset=data)` run writes the same checkpoint as the
previous `quantize(data)` call. Measured on Qwen2.5-0.5B-Instruct (fp16, 64
`nm-calibration` rows, `batch_size=1`, CUDA): GPTQ 4-bit `g128` (794 tensors)
and AWQ 4-bit `g128` (626 tensors) are bitwise identical to `main` at
`2ed6a6e4f` calling `quantize(texts, batch_size=1)`, `quantize_config.json` included.

`requantize(calibration, *, ...)` and
`GPTQModel.adapter.generate(src, *, packed, adapter, calibration, ...)`
take the same object. Set `adapter` on the quantization config and pass `fuse=True` when loading.

* `embed=` selects endpoint quantization and
  are only accepted by `requantize()` on a loaded quantized checkpoint. A fresh
  `quantize()` refuses `INPUT`/`BOTH` and refuses `OUTPUT`/`BOTH` on a tied
  head before calibration; `OUTPUT` on an untied head still works. See
  [embed-endpoint-quantize.md](embed-endpoint-quantize.md).
* `tokenizer=` is not a calibration field. It replaces the model's tokenizer
  (`self.tokenizer`), which tokenizes the calibration text but is also what
  `save()` writes next to the checkpoint and what `generate()` uses.
* `adapter_dataset` holds the EoRA samples. The EoRA pass has always reused the
  main pass's concatenation, sort, separator, minimum length and batch size,
  and falls back to `dataset` when no adapter samples are given, so the adapter
  samples are one more field of the same policy rather than a second config.

## Flow

```mermaid
flowchart TD
    U["model.quantize(calibration, *, tokenizer, backend, adapter, ...)"] --> T{"calibration"}
    T -- "None" --> N["CalibrationConfig()"]
    T -- "not a CalibrationConfig<br/>(list, Dataset, ...)" --> X1["TypeError"]
    T -- "already bound<br/>(prepare_dataset set)" --> X2["ValueError"]
    T -- "CalibrationConfig" --> V["validated in __post_init__"]
    N --> P
    V --> P{"run plan"}
    P -- "staged GSQ" --> G["quantize_llama_gsq_public(calibration=...)<br/>adapter_dataset / attention_sink rejected"]
    P -- "weight-only" --> W["_quantize_weight_only<br/>dataset ignored"]
    P -- "calibrated" --> D{"dataset is None"}
    D -- "yes" --> X3["ValueError: CalibrationConfig.dataset is required"]
    D -- "no" --> L{"adapter_dataset set<br/>without a Lora adapter"}
    L -- "yes" --> X4["ValueError"]
    L -- "no" --> B["_quantize_with_calibration<br/>calibration.bind(self.prepare_dataset,<br/>batch_size=run_plan.batch_size, adapter_dataset=None)"]
    B --> PR["every LoopProcessor<br/>prepare_dataset(concat_size, sort, batch_size,<br/>min_length, concat_separator)"]
    B --> E["EoRA: calibration_config.bind(..., dataset=adapter_dataset or dataset,<br/>attention_sink=())"]
    style X1 fill:#ffe8e8,stroke:#cc3333
    style X2 fill:#ffe8e8,stroke:#cc3333
    style X3 fill:#ffe8e8,stroke:#cc3333
    style X4 fill:#ffe8e8,stroke:#cc3333
```

`prepare_dataset` is a non-constructor field (`init=False`): only
`CalibrationConfig.bind()` sets it, and `bind()` re-validates the copy.
`LoopProcessor.__init__` passes `calibration_data_min_length=calibration.min_length`
to the bound preparer itself, so the minimum length no longer travels through a
`functools.partial`.

### Re-iterable sources with automatic batch sizing

Automatic sizing inspects the same calibration rows that dataset preparation
will later tokenize, trim and collate. Previously, sizing inspected a
re-iterable source twice and preparation opened it again. Each pass could
repeat stream I/O or observe different rows. The quantization entry point now
materializes such sources before sizing and passes the captured rows on to
preparation.

```mermaid
flowchart LR
    A["Re-iterable calibration source"] --> B["Capture rows once"]
    B --> C["Estimate automatic batch size"]
    B --> D["Prepare calibration rows"]
    C --> D
```

### Text sizing and the adapter pass

Automatic sizing uses encoded token lengths. The standard token-input path
encodes raw text once and passes those IDs and masks on to preparation.
Previously the estimator measured a sample selected by character length,
which could miss a denser, shorter string. It also used the main dataset's
batch size for a separate EoRA dataset. Each dataset now has its own memory
estimate and the prepared adapter stream uses its own batch size.

```mermaid
flowchart LR
    A["Raw main text"] --> B["Encode and count actual tokens"]
    B --> C["Prepare main calibration at its automatic size"]
    D["Separate EoRA samples"] --> E["Measure their own encoded lengths"]
    E --> F["Prepare EoRA at its independent automatic size"]
```

## Spilling layer inputs to disk

Set `CalibrationConfig.device` before quantization to select where captured rows live.
Capture and replay use the same selection. The quantizer's
`offload=OffloadConfig(enabled=True, path=dir)` controls completed module storage.
Omit its path to allocate a private temporary directory. Set
`offload=OffloadConfig(enabled=False)` to keep modules resident.

`CalibrationConfig(spill_path=dir)` keeps the calibration activations that
flow from layer to layer on disk instead of in host or accelerator memory. It
works for every processor: GPTQ, AWQ, GPTAQ, QQQ, MACaQ, Paro, EXL3 and the
rest read their layer inputs through the same `InputCache`. With `None` (the
default) nothing changes.

```mermaid
flowchart TD
    C["StageInputsCapture.cache_inputs<br/>first-layer batch captured"] --> S{"spill_path set<br/>and one positional input"}
    S -- "no" --> M["InputCache.layer_inputs: list in memory"]
    S -- "yes" --> W["spill_writer(...).put(batch)<br/>one safetensors file per batch"]
    F["ForwardExecutor._output_collection<br/>replay or native-capture forward"] --> E{"spill_path set and<br/>no early-stop capture hooks"}
    E -- "no" --> L["list in memory"]
    E -- "yes" --> R["ForwardExecutor._store_output<br/>keep output on compute device"]
    R --> W
    W --> Q["DiskBackedLayerOutputSequence<br/>batch i read on its recorded device"]
    Q --> N["next layer: subset forwards, replay,<br/>AWQ / Paro / G2PTQ consumers"]
    Q -- "no reference left" --> D["weakref.finalize removes its directory"]
    Q -- "CheckpointConfig boundary" --> K["ContinuationCodec stores it as the list it replaces"]
```

* Each pass writes into its own `tempfile.mkdtemp` directory under
  `spill_path`, so two passes over one layer (the pristine reference and the
  quantized replay of Paro/G2PTQ, or two processors) never share files. A
  directory is removed when its sequence is garbage-collected, or with its
  writer when a failed pass never finishes it.
* A batch reads back onto its logical calibration-cache device. The replay
  forwards its output directly to the scratch writer for the CPU copy, with
  the restore device recorded separately. Previously a cache on another GPU
  forced an extra peer transfer before the same CPU copy. Reads re-hash the
  batch file (xxh3-128) before returning it to the next layer.
* Not spilled, and kept in memory as before: per-batch kwargs, masks and
  position ids; subset forwards whose capture hooks stop each batch early
  (they produce no output); captures of concurrent module-tree branches, of
  unknown length, or with extra positional layer inputs (Gemma 3n/4); looped
  decoders' lazy capture.
* Checkpoints: the identity excludes `spill_path`. Each `CheckpointConfig`
  boundary serializes the spilled inputs like an in-memory list, so a spilled
  and an in-memory run resume from each other's checkpoints. The resumed
  layer's inputs are restored in memory; the layers after it spill again.

### Scratch cleanup after failed capture

The first-layer capture owns its scratch writer until it finalizes the
sequence. On failure it releases the private spill directory immediately,
including when the caller retains the exception. Previously the exception
traceback held the writer and delayed cleanup until the traceback was
released. Durable checkpoint writers still preserve completed shards for
resume.

```mermaid
flowchart LR
    A["Write scratch inputs during capture"] --> B{"Capture completed?"}
    B -- "yes" --> C["Transfer scratch ownership to the replay sequence"]
    B -- "no" --> D["Release the unfinished writer's private files"]
```

## Before and after

| before (`main` at `2ed6a6e4f`) | after |
| --- | --- |
| `quantize(calibration=None, calibration_concat_size=None, calibration_sort="desc", batch_size=1, tokenizer=None, backend=..., adapter=None, adapter_calibration_dataset=None, calibration_data_min_length=10, calibration_concat_separator=None, ..., calibration_exclude_attention_sinks=False)` (`gptqmodel/models/base.py:2095`), every argument positional-or-keyword | `quantize(calibration: Optional[CalibrationConfig] = None, *, tokenizer, backend, embed, checkpoint, measure_error)` (`gptqmodel/models/base.py:2095`) |
| internal `CalibrationConfig(dataset, prepare_dataset, concat_size, sort=None, concat_separator, batch_size, attention_sink)` (`gptqmodel/looper/loop_processor.py:334`) | one public `CalibrationConfig` (`gptqmodel/quantization/config.py:261`) with `min_length` and `adapter_dataset`; `prepare_dataset` set by `bind()` (`config.py:335`) |
| `BaseQModel._build_calibration_config(...)` (`base.py:2835`) assembled it from seven arguments | removed; `calibration.bind(...)` (`base.py:2851`) |
| `partial(self.prepare_dataset, calibration_data_min_length=...)` (`base.py:2897`) | `LoopProcessor` forwards `calibration.min_length` (`gptqmodel/looper/loop_processor.py:569`) |
| EoRA config rebuilt from `adapter_calibration_dataset` (`base.py:2945`) | `calibration_config.bind(dataset=adapter_dataset or dataset, attention_sink=())` (`base.py:2895`) |
| `requantize(calibration, embed_quant_config, calibration_concat_size, ...)` (`base.py:2629`) | `requantize(calibration: CalibrationConfig, *, ...)` (`base.py:2630`) |
| `GPTQModel.adapter.generate(..., calibration_dataset, calibration_dataset_concat_size, calibration_dataset_sort=None, batch_size, tokenizer, calibration_concat_separator)` (`gptqmodel/models/auto.py:1338`) | `generate(src, *, packed, adapter, calibration: CalibrationConfig, auth, tokenizer, ...)` (`auto.py:1344`) |
| `quantize_llama_gsq_public(..., calibration_concat_size, calibration_sort, calibration_data_min_length, calibration_concat_separator, ...)` (`gptqmodel/looper/gsq_training_model.py:661`) | `quantize_llama_gsq_public(wrapper, *, calibration, tokenizer, backend, unsupported)` |
| a bare list, an old keyword, or an old positional (`quantize(data, 2048)`) was accepted | `TypeError` (no alias, shim or deprecation path) |

`GPTQModel.adapter.generate()` previously defaulted to unsorted calibration
(`calibration_dataset_sort=None`); it now uses the `CalibrationConfig` default
`sort="desc"`. Pass `CalibrationConfig(sort=None)` for the input order.

## Failure paths

* `quantize(["text"])`, `quantize(calibration=dataset)`, `requantize(["text"], ...)`
  and `adapter.generate(..., calibration=["text"])` raise `TypeError` naming
  `CalibrationConfig`.
* Any removed keyword (`calibration_concat_size`, `calibration_sort`,
  `batch_size`, `calibration_data_min_length`, `calibration_concat_separator`,
  `calibration_exclude_attention_sinks`, `adapter_calibration_dataset`,
  `calibration_dataset*`) raises Python's `TypeError: unexpected keyword
  argument`. Every parameter after `calibration` is keyword-only, so an old
  positional call raises `TypeError` too.
* A pre-bound config passed to `quantize()` raises `ValueError`: the model owns
  dataset preparation.
* `adapter_dataset` without a `Lora` adapter raises `ValueError` before any
  layer is quantized (previously the samples were silently ignored).
* `quantize(embed=QuantizeEmbed.INPUT)` (or `BOTH`) raises
  `NotImplementedError` before calibration; `quantize(embed=QuantizeEmbed.OUTPUT)`
  (or `BOTH`) on a tied head raises the tied-head `NotImplementedError`.
  `requantize()` is unaffected.
* Norm tuning (`requantize(norm=...)`) and post-quantization EoRA generation
  reject `attention_sink` and `adapter_dataset`, which they cannot
  apply.
* A combined `requantize(embed=..., norm=...)` validates the whole
  norm half first: the calibration flags, a non-empty
  `norm_module_names(norm.types, norm.skip)` selection, the tokenizer type and
  the teacher path/id. Those checks run before the embeddings are re-packed, so
  a rejected request leaves the model unchanged and a corrected retry works on
  the same object instead of failing on the already-quantized endpoint.

Tests: `tests/test_calibration_config.py` (validation, the signatures,
`TypeError` for every removed keyword and for a bare dataset, a tiny-Llama
`quantize()` that records the exact `prepare_dataset` arguments, sink
provenance through save/reload, and the EoRA adapter samples).

## Shape limits used for automatic batches

For ordinary token preparation, automatic sizing caps the estimated width
at the same model position budget used by truncation. With concatenation
enabled, it uses the requested window width and allows for an individual
source document to emit several windows. Collation applies the resulting
batch cap to the number of windows actually available.

```mermaid
flowchart TD
    A["Estimate calibration batch size"] --> B{"Packing enabled?"}
    B -- "yes" --> C["Use concat_size and the automatic row ceiling"]
    B -- "no" --> D["Estimate source width and row count"]
    D --> E["Apply the model position budget for standard token preparation"]
    C --> F["Select a power-of-two batch cap from available memory"]
    E --> F
    F --> G["Collate only the prepared decoder rows"]
```

## Automatic sizing for row batches, EBSS and selected CUDA devices

Automatic sizing counts all logical rows inside a token-ID batch. Named
tensor inputs retain their supplied batch semantics. An EBSS run can size
from its configured number of sentences and sequence length before it
generates its corpus. For CUDA, the memory budget comes from the eligible
devices after applying the compute filter, using the smallest free-memory
result.

```mermaid
flowchart TD
    A["Calibration source"] --> B{"EBSS corpus pending?"}
    B -- "yes" --> C["Use sampling geometry"]
    B -- "no" --> D["Count decoder rows and estimate retained width"]
    E["Enumerate and filter eligible CUDA devices"] --> F["Read the smallest free-memory budget"]
    C --> G["Choose the memory-limited batch size"]
    D --> G
    F --> G
```
