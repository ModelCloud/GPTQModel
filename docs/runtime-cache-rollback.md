# Runtime KV cache rollback

How a modeling port decides whether it can snapshot and restore a caller-owned
KV cache when a forward raises after mutating it.

The short version: **ports declare the exact cache-layer kinds they can
restore, and the runtime resolves a concrete package or already-loaded
framework class to that kind by type identity.** The compatibility metaclass
still accepts framework subclasses for generation and interoperability;
rollback guards use exact classes for containers, live layers, and lazy
factories.

## Before

DeepSeek V2 and EXAONE each carried local class-name predicates. The guards
were written separately, so a new framework class, a lazy layer factory, or a
different cache keyword could bypass or duplicate the check.

```mermaid
flowchart TD
    F["forward with caller cache"] --> D{"port"}
    D -->|"DeepSeek V2"| DC["_is_dynamic_cache<br/>name/module check<br/>base 6d710de9d:81"]
    D -->|"EXAONE"| EC["_rollback_cache_on_error<br/>isinstance plus class-name check<br/>base 6d710de9d:42"]
    DC --> DL["_is_dynamic_layer<br/>name/module check<br/>base 6d710de9d:90"]
    DL --> DV{"cache, factory and live layers<br/>all match local predicate?"}
    EC --> EV{"live layers only match<br/>DynamicLayer or StaticLayer?"}
    DV -->|"no"| DE["TypeError"]
    DV -->|"yes"| RUN["run forward and snapshot"]
    EV -->|"no"| EE["ValueError"]
    EV -->|"yes"| EIGN["lazy factory unchecked<br/>cache keyword missed by outer wrapper"]
    EIGN --> RUN
    RUN -->|"exception"| RB["restore port-local snapshot"]
    RUN -->|"success"| OK["return cache"]
    style DE fill:#ffa39e,stroke:#a8071a
    style EE fill:#ffa39e,stroke:#a8071a
    style EIGN fill:#ffe7ba,stroke:#d46b08
```

The before table records the replaced mechanism:

| Port | Before | Failure mode |
| --- | --- | --- |
| DeepSeek V2 | `_is_dynamic_cache` and `_is_dynamic_layer` at `gptqmodel/models/ports/deepseek_v2/modeling_deepseek_v2.py:81` and `:90` on base `6d710de9d` | Duplicates runtime compatibility rules; future class changes need another port audit |
| EXAONE | `_rollback_cache_on_error` at `gptqmodel/models/ports/exaone/modeling_exaone.py:42` on base `6d710de9d`, checking live layers by class name | Lazy `layer_class_to_replicate` is unchecked; canonical `cache=` keyword skips the outer guard |

## After

`gptqmodel/models/ports/runtime/cache.py` owns the exact-class lookup:
`cache_layer_kind` maps a package class and its already-loaded framework
counterpart to one kind, `cache_layers_restorable` applies a port's declared
kind set to the lazy factory and every live layer, and `is_exact_cache_class`
checks a cache container. Transformers remains optional because framework
classes are resolved only from an already-imported `transformers.cache_utils`
module. DeepSeek V2 requires an exact `DynamicCache` instance. EXAONE accepts
exact `Cache`, `DynamicCache`, and `StaticCache` instances. Both accept
`DynamicLayer` as a lazy factory. EXAONE also supports installed `StaticLayer`
instances, which require a cache capacity at construction.

```mermaid
flowchart TD
    F["forward with caller cache"] --> D{"port"}
    D -->|"DeepSeek V2"| DK{"is_exact_cache_class(type(cache), DynamicCache)?"}
    DK -->|"no"| DREJ["TypeError"]
    DK -->|"yes"| P["port declares<br/>_SUPPORTED_CACHE_LAYER_KINDS"]
    D -->|"EXAONE"| EK{"isinstance(cache, Cache)?"}
    EK -->|"no"| EPASS["pass through for non-Cache input"]
    EK -->|"yes"| ET{"exact class in _SUPPORTED_CACHE_CLASSES?"}
    ET -->|"no"| EREJ["ValueError"]
    ET -->|"yes"| P
    P --> O{"cache.offloading or<br/>not cache_layers_restorable(cache, kinds)?"}
    O -->|"yes"| FAIL["fail closed before first write<br/>DeepSeek V2 TypeError<br/>EXAONE ValueError"]
    O -->|"no"| S["snapshot local to port<br/>dynamic references<br/>static touched window and counter"]
    S --> RUN["run forward"]
    RUN -->|"exception"| RB["restore snapshot and retry"]
    RUN -->|"success"| OK["return cache"]
    style FAIL fill:#ffa39e,stroke:#a8071a
    style DREJ fill:#ffa39e,stroke:#a8071a
    style EREJ fill:#ffa39e,stroke:#a8071a
    style EPASS fill:#ffe7ba,stroke:#d46b08
    style RB fill:#e6f7ff
    style OK fill:#d9f7be,stroke:#237804
```

Each port keeps its own contract:

| Situation | Before | After |
| --- | --- | --- |
| Package or framework `DynamicLayer` in DeepSeek V2 | Accepted through local name/module predicates | `cache_layer_kind` returns `dynamic`, which DeepSeek V2 declares |
| Package or framework `StaticLayer` in EXAONE | Accepted | `cache_layer_kind` returns `static`, which EXAONE declares |
| `StaticLayer` in DeepSeek V2 | Rejected by local predicate | Rejected because DeepSeek V2 declares only `dynamic` |
| Custom layer subclass or custom lazy factory | DeepSeek V2 rejected; EXAONE factory accepted | Both reject before mutation because exact type identity returns no kind |
| Custom EXAONE cache container | Accepted when its live layers qualified | Rejected before mutation because its update method can change state outside the layer snapshots |
| Static layer class as a lazy factory | EXAONE reached the layer constructor without the required capacity | Rejected during cache validation |
| Offloaded cache | Rejected by each port | Rejected by each port before mutation |
| Failure after decoder write or during output construction | Restored through port-local snapshot; EXAONE outer guard missed `cache=` | Restored through the same port-local snapshot for both `cache=` and `past_key_values` |

Snapshot strategy remains port-local: DeepSeek V2 retains dynamic-layer
references and metadata, while EXAONE copies only the touched static window and
counter and retains references for dynamic layers.

## IQuest Loop Coder draft rollback

`IQuestLoopCoderCache` keeps full first-pass keys and values. Each later
pass needs at most `loop_window_size - 1` prior tokens for its next query.
Generation creates the loop cache before draft verification begins. During
draft recording, each local cache also holds the states needed to roll back
the draft. Assisted decoding restores the previous recording mode on exit.

| Operation | Initial port | Current behavior |
| --- | --- | --- |
| Assisted generation without a supplied cache | Draft verification failed before prefill | `_prepare_cache_for_generation` supplies the loop cache to both target and assistant |
| Failed append | Retry reused the failed tokens | Both runtimes restore the global prefix and local windows before raising |
| `update_local` during draft recording | Every append dropped history beyond the immediate attention window | The cache retains draft history and gives attention only the visible suffix |
| `crop` after the window fills | Global history rewound, while local history could be missing tokens | The cache checks whether the old local window can be restored before changing either history |
| `crop(0)` after draft acceptance | Local history had already been trimmed | The cache releases recorded history and retains the bounded suffix |

```mermaid
flowchart TD
    P["_prepare_cache_for_generation"] --> A["activate_past_recording"]
    A --> B["update_local keeps draft states"]
    B --> C["Attention reads the visible suffix"]
    C --> R{"Forward succeeded?"}
    R -->|No| S["Restore both histories and re-raise"]
    R -->|Yes| D["crop validates local history"]
    D --> E{"Enough states to restore both histories?"}
    E -->|Yes| F["Crop global and local history"]
    F --> G["Retain only the next local window"]
    E -->|No| H["Raise before mutating the cache"]
```

For a caller-owned cache, `guard_iquest_cache` saves the global prefix
lengths and references to the local windows. Appending replaces K/V tensors,
so a failed forward can slice the global prefix and restore the old windows
without copying the full history. This guard covers the output head as well
as the decoder. It also applies to ordinary cached decoding.

`test_cache_rollback_restores_local_history_after_window` checks the next
decode against the accepted tokens. `test_failed_append_preserves_both_histories_for_retry`
checks a retry after the output projection fails. The assisted generation
test compares prompt lookup and a separate draft model with greedy decoding.

## Extension points

- Add a new runtime cache-layer class to `_LAYER_KIND_BY_CLASS` in
  `gptqmodel/models/ports/runtime/cache.py`. Framework counterparts resolve
  automatically by the same class name from an already-loaded
  `transformers.cache_utils` module.
- Declare the kinds a port can restore with its own
  `_SUPPORTED_CACHE_LAYER_KINDS` and call `cache_layers_restorable` before any
  mutation. Use `lazy_kinds` to restrict factories to layers that the
  container can construct without arguments. Keep the port's exception type
  and cache-prefix validation.
- Keep the snapshot implementation local to the port so dynamic and static
  layer semantics stay explicit.

## Tests

- `tests/test_runtime_cache.py`: exact package/framework kind lookup,
  subclass and spoof rejection, cache-class identity, factory and live-layer
  checks.
- `tests/test_deepseek_v2_local_port.py` and
  `tests/test_exaone_local_port.py`: package/framework prefill and decode,
  lazy, preallocated and populated caches, unsupported factory/layer/kind and
  offloading rejection, failure injection with rollback, retry, and EXAONE
  static storage-pointer preservation.
- `tests/test_optional_transformers_import.py`: package-only lookup and both
  ports with Transformers absent.
