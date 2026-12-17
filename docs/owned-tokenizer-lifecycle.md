<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Definition-owned tokenizer construction and normalization

GPT-QModel owns tokenizer normalization in `gptqmodel_torch.tokenization`.
The integrated loader selects the definition's tokenizer class before
normalizing its instance. `LocalModelLoader.load_tokenizer` prepares legacy
special-token metadata through `Tokenicer.prepare_load_kwargs`, then calls the
package-owned class. Checkpoint `auto_map`, `trust_remote_code` and
`code_revision` cannot replace that class. Native tokenizer paths without an
owned class retain the selected model config and disable checkpoint Python
when the model has a local loader.

Reusable tokenization machinery lives upstream in TokeNicer 0.1.14.
`tokenicer.runtime` owns the verified saved-graph encoder and the native
ByteLevel, ByteFallback, Fuse, delimiter and Qwen decode state.
`tokenicer.legacy_bpe` owns end-of-word pair-ranked BPE and native decode
tables for legacy assets plus the CTRL and Blenderbot Small word rules.
`tokenicer.legacy_japanese`, `tokenicer.legacy_moses`, and
`tokenicer.legacy_translation` own the GPT-NeoX-Japanese, Moses/BioGPT/XLM and
Marian/PLBART legacy tokenizer helpers. `tokenicer.legacy_sentencepiece` owns
literal SentencePiece decode tables and SentencePiece-to-BPE merge ordering,
and `tokenicer.legacy_text` owns legacy BERT-family text cleanup and RoFormer
word spans. `tokenicer.local_asset`
owns saved-graph profile qualification, versioned graph selection, legacy
Metaspace cache preparation and ByteLevel BPE binding. `tokenicer.metadata`
owns special-token override precedence, `tokenicer.chat` owns raw chat-result
rendering and the `compile_template` alias, and `tokenicer.bytelevel` owns the
ByteLevel tables and mixed added-token decoder. Package-owned tokenizer bases
and converters live in `gptqmodel.models.ports.runtime`
(`tokenization_base`, `tokenization_python`, `tokenization_tokenizers`,
`tokenization_converters`, and `tokenization_integrations`). The modules in
`gptqmodel_torch.tokenization` are Transformers adapters and compatibility
re-exports over those runtime classes and the TokeNicer APIs.

Preloading reads tokenizer JSON as data and preserves asset-selection kwargs
and explicit caller overrides. The shared tokenizer implementation owns
reusable normalization. Packaged tokenizer classes own source vocabularies,
BOS/EOS behavior, and source-specific serialization.

`LocalModelLoader.tokenicer_options` declares immutable normalization defaults
as option pairs. `load_hf_tokenizer` merges them with `setdefault`: an explicit
caller value, including `False` or `None`, wins. These options reach
`Tokenicer.load` for owned, native and already-constructed tokenizers; they do
not enter an owned tokenizer constructor. Options cannot replace the selected
config or checkpoint-code permission. Historical SentencePiece conversion is
an explicit provider profile, never inferred here from a model name or asset
hash. The in-tree tokenizer owns the conversion and its native-provider eligibility gate.

```mermaid
flowchart TD
    A["load_hf_tokenizer: selected model_config"] --> O["Merge tokenicer_options defaults; explicit caller values win"]
    O --> P{"Path or constructed instance?"}
    P -->|Instance| G
    P -->|Path| B{"Definition declares tokenizer_class?"}
    B -->|Yes| C["LocalModelLoader.load_tokenizer: strip checkpoint code selectors"]
    C --> D["Tokenicer.prepare_load_kwargs: selected JSON metadata only"]
    D --> E["Owned class from_pretrained"]
    D -->|Malformed selected metadata| F["Fail before construction; repair and retry"]
    E -->|Missing or corrupt assets| F
    E --> G["Tokenicer.load: normalize constructed instance once"]
    B -->|No| H["Tokenicer.load: native loading with selected config and effective trust"]
    H -->|Unavailable native tokenizer or denied code| F
    H --> I{"return_tokenicer?"}
    G --> I
    I -->|True: internal model load| J["BaseQModel.__init__: retain Tokenicer wrapper"]
    I -->|False: public helper default| K["Return native tokenizer"]
    J --> L["Processor receives wrapper.tokenizer; shared object preserved"]
    style F fill:#fdd,stroke:#c00
```

| Before | After | Code evidence |
| --- | --- | --- |
| Owned constructors received legacy dictionary-valued special tokens directly | Prepare metadata through the shared tokenizer API before construction | `models/local.py:72-80` |
| Internal loaders returned a normalized native tokenizer, and the constructor normalized it again | Internal calls request the wrapper; the constructor retains it | `utils/hf.py:2802-2845`, `models/loader.py` calls with `return_tokenicer=True`, `models/base.py:1054-1056` |
| A generic processor fixture inherited a release-specific tokenizer binding | Explicitly declare the fixture's generic tokenizer; retain separate real-release source tests | `tests/test_local_processor_loading.py`, `tests/test_internlm_tokenizers_local_port.py` |

The installation includes tokenizer support for original decoder vocabularies and the Emu3 visual token set. The in-tree readers handle binary SentencePiece model files and tiktoken-format rank files. Install `gptqmodel[moses]` for the Moses processing used by original XLM and BioGPT vocabularies, or `gptqmodel[roformer]` for RoFormer segmentation.

## DeepSeek ByteLevel release defaults

The DeepSeek V2 and V3 loaders apply the saved BOS and EOS settings when a
checkpoint declares the historical Llama fast tokenizer with the published
ByteLevel BPE post-processor. Explicit load-time BOS/EOS settings take
precedence. Passing `add_special_tokens=False` still omits inserted tokens.
The same provider uses TokeNicer's native ByteLevel decoder when available.
Offsets, token insertion, padding and truncation use the saved framework
provider.

## Whisper transcript decode

The vendored Whisper tokenizer uses the shared native ByteLevel table for
eligible transcript IDs. Its existing provider still strips prompts, handles
timestamp tokens and offsets, and applies optional transcript normalization.
Explicit tokenizer pipelines and an exposed mutable decoder use the
framework's decoder.

```mermaid
flowchart TD
    A["WhisperTokenizer.decode"] --> B["Existing prompt and timestamp handling"]
    B --> C{"Owned ByteLevel table accepts the IDs?"}
    C -->|Yes| D["TokeNicer text reconstruction"]
    C -->|No| E["Framework text reconstruction"]
    D --> F["Existing normalization and timestamp output"]
    E --> F
```

| Case | Earlier provider | Updated provider |
| --- | --- | --- |
| Eligible transcript IDs | Framework ByteLevel decoder | TokeNicer ByteLevel decoder |
| Explicit pipeline or exposed mutable decoder | Framework decoder | Framework decoder |

## Marian, PLBART, and BertGeneration decode

The original Marian and PLBART providers remap ordinary token IDs to TokeNicer
SentencePiece IDs when native decoding produces the same literal metaspace
rendering. BertGeneration uses the same native decoder with its existing
SentencePiece IDs and a one-byte piece-type flag per vocabulary entry. Each
provider applies current special-token filtering and cleanup.
The existing formatter handles retained special and added tokens, nonordinary
pieces, and custom SentencePiece denormalizers.

```mermaid
flowchart TD
    A["Marian, PLBART, or BertGeneration decode"] --> B{"Ordinary IDs after special-token filtering?"}
    B -->|Yes| C["TokeNicer SentencePieceProcessor.DecodeIds"]
    B -->|No| D["PythonBackend decode with provider formatter"]
    C --> E["Existing text cleanup"]
    D --> E
```

| Input | Earlier provider | Current provider |
| --- | --- | --- |
| Ordinary IDs | Convert each ID to a spelling and join | Decode the SentencePiece IDs in TokeNicer |
| Retained special, added, or nonordinary pieces | Existing provider formatter | Existing provider formatter |

## Bounded Llama ByteFallback decode

Once GPT-QModel has loaded and normalized a checkpoint's vendored Llama
tokenizer, a bounded ByteFallback graph can use TokeNicer for eligible ID rows.
This includes the released InternVL2-4B tokenizer. GPT-QModel keeps the
checkpoint's selected whitespace and special-token behavior. The framework
decoder handles larger vocabularies, explicitly supplied tokenizers, mutable
decoder access, and malformed byte runs that require the original replacement
rules.

```mermaid
flowchart TD
    A["Normalized vendored Llama provider"] --> B{"Bounded ByteFallback decoder available?"}
    B -->|Yes| C["TokeNicer decode for eligible rows"]
    B -->|No| D["Framework decode"]
    C -->|Unsupported row| D
```

| Decode case | Earlier provider | Updated provider |
| --- | --- | --- |
| Bounded ByteFallback graph and qualified IDs | Framework decode | TokeNicer reconstruction |
| Larger graph, explicit backend, or malformed byte run | Framework decode | Framework decode |

## Salesforce CTRL

The original Salesforce CTRL checkpoint still uses GPT-QModel's `CTRLTokenizer`
provider. With a TokeNicer version that includes native CTRL, the provider uses
TokeNicer for ordinary string-to-ID encoding and ID-to-string decoding.
GPT-QModel still owns its batch formatting, padding, truncation, and saved
vocabulary files. String-level `tokenize()` keeps the original BPE piece
spellings, including when a piece has no assigned ID. The existing provider
also handles custom token rules, live vocabulary edits, and installations
without native CTRL support.

```mermaid
flowchart TD
    A["load_hf_tokenizer"] --> B["CTRLTokenizer"]
    B --> C{"Native CTRL and standard token rules?"}
    C -->|Yes| D["TokeNicer encode or decode"]
    C -->|No| E["CTRLTokenizer reference BPE"]
    B -->|tokenize| E
    D --> F["Existing token IDs, text and batch formatting"]
    E --> F
```

| Operation | Earlier provider | With native CTRL |
| --- | --- | --- |
| Standard string encode and ID decode | Reference CTRL BPE and vocabulary | TokeNicer native engine through `CTRLTokenizer` |
| Special-token overrides and mutable vocabulary | Existing CTRL provider rules | Existing CTRL provider rules |
| Raw token strings and checkpoint saving | Existing CTRL provider rules | Existing CTRL provider rules |

## BlenderBot Small, BioGPT, and original XLM

BlenderBot Small keeps its case, punctuation, and newline rules. BioGPT and
original XLM keep their Moses word-tokenization and language-specific
normalization. With TokeNicer's native pair engine, each provider segments
representable uncached words in native code and caches the original spellings.
The reference segmenter preserves words with unseen Unicode scalars and
handles BlenderBot Small's live merge ranks after the provider exposes them
to a caller. GPT-QModel converts spellings against the current vocabulary and
applies each model's original decode and detokenization rules.

```mermaid
flowchart TD
    A["BlenderBot Small, BioGPT or XLM text"] --> B["Existing model word tokenizer"]
    B --> C{"Word cached?"}
    C -->|Yes| F["Return saved word pieces"]
    C -->|No| D{"Native table available for the word and merge ranks?"}
    D -->|Yes| E["TokeNicer pair BPE"]
    D -->|No| G["Reference pair BPE"]
    E --> H["Cache original word pieces"]
    G --> H
    H --> F
```

| Operation | Earlier provider | With TokeNicer pair BPE |
| --- | --- | --- |
| Uncached word segmentation | Reference BPE | TokeNicer C for representable words |
| Cached words | Existing word cache | Existing word cache |
| Word splitting, normalization, and ID mapping | Existing provider | Existing provider |

BlenderBot Small also uses TokeNicer to reconstruct sufficiently long ordinary
ID rows. The decoder builds its native spelling table when an eligible row
reaches 32 IDs and reuses that table from eight IDs onward. The provider keeps
its continuation-marker removal and optional text cleanup. Exposing the
decoder vocabulary, overriding token conversion, or adding entries that
differ from the native table activates the reference formatter. Unknown IDs
still resolve through the provider’s unknown-token rules.

```mermaid
flowchart TD
    A["BlenderBot Small decode"] --> B{"Eligible row and standard token rules?"}
    B -->|Yes| C["TokeNicer joined token spellings"]
    B -->|No| D["PythonBackend conversion and formatting"]
    C -->|Missing token ID| D
    C -->|Complete| E["Original continuation removal and cleanup"]
```

| Decode case | Earlier provider | Native reconstruction |
| --- | --- | --- |
| Ordinary long ID row | Python lookup and join | TokeNicer join with original continuation handling |
| Short cold row, mutable decoder, or custom token rules | Reference formatter | Reference formatter |

## Released TokeNicer ByteLevel decoding

Package-owned ByteLevel providers can use the TokeNicer C decoder from the
published wheel. TokeNicer's compact scalar decoder takes precedence when
available. The published bounded batch decoder can also decode a single row
using the same vocabulary bytes. The provider's existing Rust decoder handles
other ID containers and rows outside the native decoder's budget.

CPython 3.13 and 3.14 use the compact and bounded-batch entry points. CPython
3.12 builds expose only the generic `decode_str` entry point; Tokenicer's
`_ScalarDecode` adapter validates the row container and IDs before calling it.
GPT-QModel's `batch_decode` adapter decodes eligible list-of-list rows directly
and avoids Transformers' per-ID `to_py_obj` walk. A 2-D torch tensor (such as
the output of `generate`) is converted once with `tolist` and decoded through
the same row path; numpy inputs, cleanup that must run, and flat inputs keep
the framework path.

The same route accepts a serialized decoder sequence containing one ByteLevel
stage, as found in the released LFM2 and LFM2-VL tokenizer graphs. Sequences
with additional decoder stages use their existing provider.

| TokeNicer capability | Earlier decode route | Current decode route |
| --- | --- | --- |
| Bounded native batch decoder only | Provider's Rust decoder | TokeNicer C for eligible rows |
| Compact scalar decoder with bounded batch decoder | Compact scalar, then Rust | Compact scalar, then bounded native batch, then Rust |

## Upstream provenance

Tokenicer 0.0.21 added
`register_transformers_equivalent` ([Tokenicer PR #68](https://github.com/ModelCloud/Tokenicer/pull/68)):
`load_hf_tokenizer` declares each vendored `gptqmodel.models.ports.native` tokenizer
class an exact copy of the Transformers class of the same name, so Tokenicer's
class-gated normalization (for example SentencePiece handling for `LlamaTokenizer`)
applies unchanged. 0.0.20 added the legacy Metaspace
preparation fix from [Tokenicer PR #67](https://github.com/ModelCloud/Tokenicer/pull/67).
The preparation API first shipped in
[Tokenicer 0.0.19](https://github.com/ModelCloud/Tokenicer/releases/tag/v0.0.19),
including the changes from merged [PR #66](https://github.com/ModelCloud/Tokenicer/pull/66).
The published [PyPI source archive](https://pypi.org/project/tokenicer/0.0.19/)
was downloaded, SHA-256 verified and installed directly for release validation:
`aa2ca0a70ec1103ccfa98090d9e195417a673206ae142b34ece555e6b1d19bef`.
Published 0.0.18 lacks this API. Earlier source-candidate measurements below
remain identified by their tested revision.

The shared tokenizer implementation includes the Baichuan precedence repair
described below and an explicit `normalize_sentencepiece` profile that
defaults to `False`.
InternVL declares `True` for its historical native Llama/Phi variants; the
provider and class gate preserves InternLM2, Qwen and unrelated native
tokenizers. Caller overrides remain authoritative. Revision, subfolder and
other selected asset options reach the tokenizer for paths and constructed instances.
An arbitrary remote JSON-only instance created outside this selection context
cannot reveal its original revision: supply that revision explicitly instead
of assuming the repository's default branch.

## Fuyu and Persimmon ByteFallback decode

Fuyu selects the checkpoint tokenizer through the existing native selector.
Persimmon attaches the same decode state after its existing provider and
serialized pipeline have been resolved. When TokeNicer provides compact
ByteFallback decode, both providers can use one lazily built table for both
special-token modes. The table streams the effective Unigram spellings and uses the exact saved
Replace, ByteFallback, Fuse, and optional Strip stages. A read-only Rust
probe records skipped IDs in context so an ordinary metaspace remains a
space inside a decoded row.

The generic serialized provider also uses this table for BPE graphs with
the same decoder stages and up to 32,768 vocabulary entries. The vocabulary
limit bounds the first long request's table construction cost. When the
provider cannot establish the skip-special mask, filtered rows continue
through its existing decoder.

```mermaid
flowchart TD
    A["FuyuTokenizer.from_pretrained or resolved Persimmon provider"] --> B{"Standard owned Unigram graph and native capability?"}
    B -->|Yes| C["OwnedByteFallbackDecode captures effective spellings"]
    B -->|Other providers or explicit pipeline| D["Existing tokenizer decode"]
    C --> E{"Warm table or first long row?"}
    E -->|Yes| F["One native table with a shared skip mask"]
    E -->|Short cold row| D
    F -->|Valid compact IDs and UTF-8| G["Return decoded text"]
    F -->|Malformed bytes, unsupported IDs, or backend exposure| D
```

| Request | Previous behavior | Current behavior |
| --- | --- | --- |
| Warm decode of a qualified Fuyu or Persimmon row | Rust reconstructs and decodes the pieces | TokeNicer reconstructs bytes and decodes UTF-8 in C |
| Tokenization, padding, paired offsets and Fuyu image processing | Existing providers and processor | Existing providers and processor |
| Malformed byte runs, explicit tokenizer pipelines and older TokeNicer installs | Existing provider | Existing provider |

Cold requests shorter than 128 IDs use the existing provider. The same native
table serves both special-token settings, and token mutation, decoder exposure,
or raw backend access releases the table. Save and copy use the inherited
snapshot ownership rule. TokeNicer 0.1.6 uses its bounded native decoder for
rows up to 2,048 IDs when the output fits its scratch buffer. The existing
provider handles longer rows, unsupported IDs and any result containing
U+FFFD so malformed byte-run replacement follows the saved graph.

## Saved-graph calibration cache retirement

The native calibration encoder introduced by #9474 retains one verified
`SavedGraph` through a weak-key cache. A provider vocabulary change or a graph
encode failure permanently disqualifies that snapshot: the state must stop
using the graph and release it before falling back to provider encoding. The
retirement lifecycle is introduced by #9505.

```mermaid
flowchart TD
    A["tokenize_calibration_text"] --> B["calibration_encode_ids"]
    B --> C{"state.disabled?"}
    C -->|Yes| P["Provider encode"]
    C -->|No| D{"state.graph available?"}
    D -->|No| E["Time provider encode"]
    E --> F{"First short row?"}
    F -->|Yes| P
    F -->|No| G{"Row or accumulated budget reached?"}
    G -->|No| P
    G -->|Yes| H["Build and verify SavedGraph"]
    H -->|Failure| R["_retire state"]
    H -->|Success| I["SavedGraph.encode"]
    D -->|Yes| J{"Provider vocabulary size matches?"}
    J -->|No| R
    J -->|Yes| I
    I -->|Exception| R
    I -->|Not faster on first rows| R
    I -->|Success| K["Return native IDs"]
    R --> P
    style R fill:#fdd,stroke:#c00
```

| Lifecycle state | Earlier behavior | Current behavior | Code evidence |
| --- | --- | --- | --- |
| Short row before a build | Returned `None` without timing the provider, so short-only sets never reached the budget | Provider time is measured and accumulated; the first short row still cannot build | `gptqmodel_torch/tokenization/saved_graph_encode.py:161-183`, `:231-243` |
| Slow graph after a build | Kept permanently once verification passed | Timed for the first rows and retired when it is not faster than the provider | `gptqmodel_torch/tokenization/saved_graph_encode.py:216-228` |
| Vocabulary growth after the direct graph lookup | Disabled dispatch but retained `state.graph` and `state.vocab_size` | `_retire` clears the graph and metadata before provider fallback | `gptqmodel_torch/tokenization/saved_graph_encode.py:72-78`, `:196-203` |
| Graph encode exception | Disabled dispatch but retained `state.graph` | `_retire` clears the graph and metadata before provider fallback | `gptqmodel_torch/tokenization/saved_graph_encode.py:72-78`, `:209-215` |
| Vocabulary mismatch during graph construction | Cleared the graph but kept the obsolete vocabulary size | The same retirement path clears all retained snapshot state | `gptqmodel_torch/tokenization/saved_graph_encode.py:72-78` |

## Saved-graph plain ID encoding

`SavedGraphEncodeMixin.encode` serves the ID-only `encode()` contract from the
same verified saved graph. The provider's `encode()` builds a framework
`Encoding` through `encode_plus`; the native graph returns the ID list
directly. Only a plain single string with no pairing, padding, truncation,
tensor output or extra encode options takes the native path. Every other
request, and every tokenizer whose graph is not qualified, keeps the
provider's full path. Fuyu selects the owned tokenizer class when either the
native decoder or the saved-graph encoder is available, so the ID-only path
also exists on Python versions that cannot use the native decoder.

```mermaid
flowchart TD
    A["tokenizer.encode(text)"] --> B{"plain string and ID-only options?"}
    B -->|No| P["Provider encode_plus"]
    B -->|Yes| C{"saved graph verified and live?"}
    C -->|No| D{"build budget reached?"}
    D -->|No| E["Provider encode once"]
    D -->|Yes| F["Build and verify SavedGraph"]
    F -->|Failure| R["_retire state"]
    F -->|Success| G["SavedGraph.encode ids"]
    C -->|Yes| G
    G -->|Exception| R
    G -->|Success| I["Return ids"]
    E --> I
    R --> P
    style R fill:#fdd,stroke:#c00
```

| Request | Before | After |
| --- | --- | --- |
| Plain `encode()` after the verified graph exists | Rust `encode_plus` and a discarded `Encoding` | Native saved-graph ID list |
| Plain `encode()` before the build budget | Rust `encode_plus` | The same provider result, returned once instead of being recomputed on fallback |
| Pair, padding, truncation, tensor or offset options | Provider | Provider |
| Tokenizer with padding, truncation, split specials or a changed vocabulary | Provider | Provider, with the graph retired |

`enable_owned_serialized_decode` selects the same class for Persimmon when
the saved graph is available, even on Python versions where the native decoder
is not, so its over-limit literal `Split` leaves the Rust provider for the
ID-only contract.

On the released `adept/fuyu-8b` tokenizer with TokeNicer 0.1.7 on Apple
arm64, the verified graph returned identical IDs for 4,012 comparison rows and
measured 5.2, 23.1, 160.6 and 640.7 µs at 128, 1,024, 8,192 and 32,768
characters against 16.5, 183.3, 1,478.8 and 6,113.5 µs for the provider
(`3.2x` to `9.5x`). Building the graph took 210 ms, once per tokenizer.

The released `adept/persimmon-8b-base` tokenizer measured 1.49 ms at 8,192
characters through the loaded provider, against 779.6 ms for the Rust
provider (`523x`). Its graph build took 1.09 s. Persimmon crosses the single-row
build budget on its first qualifying row, so later rows take the native path.

Qwen2, Qwen3, Qwen3.5 and Qwen4 select their owned tokenizer class when the
saved graph is available even on interpreters without the compact native
decoder, so plain `encode()` takes the same path. On the released
`Qwen/Qwen3-0.6B` and `Qwen/Qwen2.5-0.5B-Instruct` tokenizers with TokeNicer
0.1.7 on Python 3.12, a 1,600-character row measured 0.224 ms and 0.218 ms
through the Rust provider against 0.008 ms through the verified graph
(`28x`). The native decoder was unavailable on that interpreter, so the
saved-graph encoder is the only owned path there.

### Short calibration rows

`calibration_encode_ids` uses the saved graph for every plain row once one is
verified. Short rows are timed too, so a calibration set made only of short
rows can reach the accumulated build budget; a single short row never triggers
a build. After the build, the first few graph rows are compared with the
provider average and the graph is retired if it is not faster. Before this
change, a dataset of short rows never triggered a build even when its provider
cost far exceeded the budget.

| Calibration set | Provider only | Accumulated budget | Change |
| --- | ---: | ---: | ---: |
| Fuyu, 2,000 rows of 128 characters | 32.9 ms | 33.3 ms | unchanged, budget not reached |
| Persimmon, 200 rows of 128 characters | 2,990 ms | 840 ms | 3.56× |

The Persimmon total includes its 0.8–1.1 s graph build, so a set shorter than
the build cost loses that difference once. Measured on the same machine:

| Persimmon rows at 128 characters | Provider only | With the graph | Change |
| ---: | ---: | ---: | ---: |
| 50 | 749 ms | 874 ms | 0.86× |
| 200 | 2,992 ms | 823 ms | 3.64× |
| 500 | 7,479 ms | 832 ms | 8.99× |

The loss is bounded by one build and reverses after about sixty rows. A
calibration set that short is not representative; the default calibration sets
are far above the crossover, so the budget does not need to model build cost.

| Row length | Provider pipeline | Verified graph | Speedup |
| ---: | ---: | ---: | ---: |
| Fuyu 128 characters | 25.9 µs | 8.2 µs | 3.2× |
| Fuyu 256 characters | 47.4 µs | 11.8 µs | 4.0× |
| Persimmon 128 characters | 14.95 ms | 29.3 µs | 510× |
| Persimmon 256 characters | 24.92 ms | 49.1 µs | 508× |

Both columns call `tokenize_calibration_text` on a warm tokenizer, so the
per-row wrapper (tensor construction and the long-sequence warning) is
included. The graph was built by one longer row before the measurement.

## XVERSE Metaspace and ByteFallback decode

`load_hf_tokenizer` attaches the shared ByteFallback decoder to package-owned
XVERSE BPE tokenizers with the saved `Metaspace` (`never`) and `ByteFallback`
sequence. Legacy `add_prefix_space: false` resolves to the same sequence.
Explicit pipeline overrides and installations without that native TokeNicer
profile retain the existing provider, including TokeNicer 0.1.6.

The XVERSE route allows up to 131,072 vocabulary entries. Its 100,534-entry
MoE A4.2B asset takes approximately 52 ms to build the shared table on the
measured machine, when a qualifying decode first needs it. Short cold requests
use the existing decoder. Warm requests use the shared table in both special
token modes, and malformed byte runs retain the saved decoder's replacement
rules. The generic BPE ByteFallback vocabulary limit remains 32,768.

| XVERSE load | Earlier decode | Current decode |
| --- | --- | --- |
| Released Metaspace graph and native capability | Rust saved decoder | Native decode for eligible rows |
| Explicit pipeline, other graph or older TokeNicer | Rust saved decoder | Rust saved decoder |

## Historical validation

An earlier combined suite passed **296 tests, no skips** in 24.34 seconds
(15 warnings). The consumer/config/InternLM/norm-teacher and guard
batch passes **288 tests, one optional PEFT skip** in 31.90 seconds. The
profile-forwarding and tokenizer-consumer batch passes **48 tests, no skips**
in 3.62 seconds. These batches overlap and are not additive.
Restoring the prior `load_hf_tokenizer` implementation in memory produces
**six intended failures and six controls passing in 0.19s**: package defaults
are missing, or the profile option leaks into the owned constructor. The
profile cases also pin native/owned/instance identity, explicit False/None,
exact IDs/decode, once-only wrapping and rejection of security/config keys.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHON_GIL=0 \
  /home/ubuntu/.venvs/gptqmodel-tf5/bin/python -s -m pytest -q --tb=short -ra -o addopts= \
  tests/test_local_tokenicer_options.py tests/test_local_tokenizer_loading.py
```
The public suite checks owned class selection, hostile checkpoint metadata,
legacy special-token flags and decode, input-asset immutability, subfolders,
missing/corrupt asset repair/retry, native return types and one normalization
per model load. The quantized consumer packs real AWQ linears and performs two
safetensors save/load cycles with identical token IDs, wrapper ownership and
logits. Removing preloading reproduces the legacy token-list construction
failure. Restoring the old native-tokenizer return reproduces duplicate
normalization in dense and quantized public loads (five failing cases in
0.45 seconds). Removing preloading fails at the intended native
`List[Union[str, AddedToken]]` check in 0.47 seconds.

Candidate `c14e1c8` exposed three Baichuan2-7B public failures: conflicting
legacy special-token flags split embedded EOS instead of producing source IDs
`[1, 46955, 2, 0]`. Upstream Tokenicer candidate
`b330955a1feb5c0841cb12cea14717a843e4edbc` restores the legacy map's precedence
while preserving explicit callers and modern decoder metadata. The integrated
Baichuan model/tokenizer/rotary, profile and shared-tokenizer run now passes
**206 tests, no skips, two warnings in 46.58 seconds**, with unchanged Baichuan
code, source IDs and assertions. The 89 real-tokenizer cases independently
pass on the same upstream pin. These measurements preceded the published
Tokenicer 0.0.19 qualification.

The final `4f23746c7` source candidate also passes **673 tests, no skips,
two warnings in 114.24 seconds** on the integrated checkout. This combines the
unchanged Baichuan source/reload cases with InternLM tokenizers, ChatGLM,
DeepSeek-V3, MOSS and the generic tokenizer/profile consumers:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHON_GIL=0 python -s -m pytest -q \
  --tb=short -ra -o addopts= -o log_cli=false \
  tests/test_baichuan_tokenizer.py tests/test_baichuan_local_port.py \
  tests/module_tree/test_baichuan_local_port.py tests/test_baichuan_rotary_buffers.py \
  tests/test_local_tokenicer_options.py tests/test_local_tokenizer_loading.py \
  tests/test_internlm_tokenizers_local_port.py tests/test_chatglm_local_port.py \
  tests/test_deepseek_v3_local_port.py tests/test_moss_local_port.py
```

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHON_GIL=0 python -s -m pytest -q \
  --tb=short -ra -o addopts= tests/test_baichuan_tokenizer.py \
  tests/test_baichuan_local_port.py tests/module_tree/test_baichuan_local_port.py \
  tests/test_baichuan_rotary_buffers.py tests/test_local_tokenicer_options.py \
  tests/test_local_tokenizer_loading.py
```

```bash
PYTHON_GIL=0 /home/ubuntu/.venvs/gptqmodel-tf5/bin/python -s -m pytest \
  tests/test_local_tokenizer_loading.py tests/test_local_model_loading.py \
  tests/test_local_processor_loading.py tests/test_trust_remote_code_isolation.py \
  tests/test_internlm_tokenizers_local_port.py tests/test_internlm_local_port.py \
  tests/test_internlm2_local_port.py tests/module_tree/test_internlm_local_port.py \
  tests/module_tree/test_internlm2_local_port.py tests/test_local_model_paths.py \
  -q --tb=short -ra -o addopts=
```

Qualification uses Python 3.14.6t with `PYTHON_GIL=0`, Torch 2.15 CPU,
Transformers 5.23.0, Tokenicer candidate 0.0.19 and SentencePiece 0.2.1.
It does not qualify GPU execution, trained-checkpoint quality or concurrent
model execution. Real-release source contracts are in each port's provenance
and tokenizer reference.

## Kimi encode options

The Kimi provider encodes literal text itself when the caller disables matching
special tokens. For calls with Transformers options, it passes those IDs to
the parent encode path so padding, truncation and sequence preparation still
use the caller's settings. Before this change the provider forwarded the
original string whenever options were present, and the parent could recognize
literal marker strings despite the explicit override.

```mermaid
flowchart TD
    A["Kimi encode with Transformers options"] --> B{"Match special tokens?"}
    B -- "Yes" --> C["Pass text to parent encode"]
    B -- "No" --> D["Encode the primary text and pair literally"]
    D --> E["Pass IDs to parent encode"]
    C --> F["Apply sequence options"]
    E --> F
```


## Native BioGPT and XLM decoding

For standard BioGPT and XLM providers, sufficiently long ID lists can use
TokeNicer to reconstruct the checkpoint’s token spellings. GPT-QModel
applies the complete-string end-of-word rule and the existing BioGPT Moses
detokenizer afterward. The reference path handles lists with fewer than eight
IDs, unknown IDs, custom added-token mappings, and callers who access the
mutable decoder map. Before invoking native reconstruction, the provider
checks that each added-token override agrees with the decoder vocabulary.
That fixed check costs more than a direct lookup for single-token requests
on both released checkpoints. Eight IDs is a shared cutoff that also covers
XLM's larger default special-token table.

```mermaid
flowchart TD
    A["Decode token IDs"] --> B{"Native and eligible decoder state?"}
    B -->|Yes| C["Filter special IDs when requested"]
    B -->|No| D["Reference token lookup"]
    C --> E["TokeNicer reconstructs token spellings"]
    E -->|Unknown ID| D
    E -->|Success| F["Apply provider end-of-word and detokenization rules"]
    D --> F
```

| Operation | Earlier provider | With native decoding |
| --- | --- | --- |
| Eligible ID-to-spelling reconstruction | Python token lookup | TokeNicer native decoder |
| Mutable vocabulary and custom added-token mappings | Existing provider | Existing provider |
| Word boundaries and Moses detokenization | Existing provider | Existing provider |
