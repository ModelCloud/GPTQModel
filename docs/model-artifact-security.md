<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Model artifact security

GPT-QModel stops the load when a selected GGUF has unexplained bytes, a chat template matches a security rule, or a checkpoint index points to an unsafe shard. Checks run automatically for local checkpoints and downloaded Hub snapshots. The runtime safety bypass for checkpoint Python does not disable artifact checks.

| Input | Previous behavior | Current behavior |
| --- | --- | --- |
| GGUF tensor data | Readers could ignore bytes outside declared tensors | The reader checks tensor bounds, overlap, alignment gaps and EOF. The only permitted gaps are zero-filled alignment bytes. The last tensor may end at EOF or have exactly its zero-filled alignment padding. |
| GGUF metadata | Config detection could parse GGUF before the native loader inspected it | GPT-QModel inspects the selected file before Transformers reads its config, including on the dense fallback path. It validates default and named templates in GGUF metadata. |
| Tokenizer and processor templates | Checkpoint-supplied instructions could reach prompt rendering | GPT-QModel parses template source without rendering it. It inspects standalone Jinja, named templates in `additional_chat_templates/`, legacy JSON and templates attached to loaded objects. An unused named template in the selected directory can stop the load. |
| Safetensors | Some loaders trusted suffixes or read headers directly | Before weight dispatch the loader checks root safetensors files and indexed shards, including nested shards. The safetensors parser checks the header and data ranges without materializing weights. Resharding also checks selected input shards before streaming their bytes. |
| Legacy PyTorch weights | One block-float reader relied on the installed PyTorch default | Restricted tensor deserialization is explicit. The dense model loader and legacy conversion reject a request for unrestricted deserialization. The existing quantized loader retains its safetensors policy. |

```mermaid
flowchart TD
    G["Selected GGUF"] --> I["validate_gguf_file"]
    I --> C["Config and model selection"]
    C --> D["Materialized checkpoint directory"]
    D --> V["validate_checkpoint_artifacts"]
    V --> L["Tokenizer and weight loading"]
    L --> T["validate_chat_template on loaded tokenizer or processor"]
    I -->|finding| E["Raise an error and stop"]
    V -->|finding| E
    T -->|finding| E
```

## Chat inspection and rendering

| Stage | Previous path | Current path |
| --- | --- | --- |
| Checkpoint inspection | `artifact_security._inspect_template` parsed with Jinja2. | `parse_chat_template` returns bounded syntax nodes. GPT-QModel applies its existing screening rules and stops the load on unsupported syntax or a policy rejection. |
| Calibration prompts | `_message_template` selected the tokenizer's `apply_chat_template` method directly. | `render_chat` accepts the DataShoal compiler for eligible text requests and delegates complex requests to the tokenizer or processor. Model-specific `apply_template` methods keep priority. |

```mermaid
flowchart TD
    A["validate_chat_template"] --> P["DataShoal parse_chat_template"]
    P -->|"syntax tree"| S["GPT-QModel screening rules"]
    P -->|"invalid or unsupported syntax"| E["UnsafeModelArtifactError"]
    S -->|"policy rejection"| E
    S -->|"accepted"| L["Tokenizer or processor loading"]
    L --> M["_message_template for calibration"]
    M -->|"model formatter available"| N["apply_template"]
    M -->|"provider chat template available"| T["Shared tokenizer chat rendering"]
    T -->|"eligible simple text"| D["DataShoal Template"]
    T -->|"other requests"| H["Provider apply_chat_template"]
    D -->|"unsupported source or data"| H
    N --> O["Rendered prompt"]
    D --> O
    H --> O
```

The Transformers chat-template extra supplies Jinja2 for the compatibility renderer. PyTorch also installs Jinja2. [DataShoal parser](https://github.com/ModelCloud/DataShoal/wiki/API-Reference#chat-template-syntax)

## Interpreting a rejection

The chat checks identify indicators of hidden instructions, including shell invocations, download-and-execute requests, selected instruction overrides, a message phrase that triggers an injected role, and invisible control characters. The parser also rejects external Jinja templates, private attributes and selected indirect or host operations. A legitimate template that includes a suspicious command as an example may be rejected. Compare the named artifact with the original publisher's revision when investigating. The reported incidents used both appended bytes and ordinary prompt instructions. [Incident report](https://malspark.com/blog/malicious-gguf-models-hugging-face/)

Inspection limits include 1 MiB per template, 64 MiB per inspected JSON file, 256 MiB for the GGUF metadata section, 100,000 tensors or metadata keys, four million aggregate GGUF array elements, and 1 MiB alignment. The GGUF validator accepts supported v2/v3 layouts whose tensor sizes it can compute. [GGUF format](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)

## Loading-stack review

- **Data and path integrity.** Shard names must stay inside the selected checkpoint or use the recognized Hugging Face blob-store layout. A safetensors index must refer to safetensors shards. The format's contiguous data requirement makes trailing payloads detectable. [Safetensors format](https://github.com/safetensors/safetensors#format)
- **Deserialization and code execution.** Package-owned model ports take precedence over checkpoint Python. The existing remote-code gate requires explicit trust and the safety bypass. Granting both gives checkpoint Python the permissions of the host process. Legacy pickle remains a higher-risk input even with the weights-only decoder. Remote adapters retain their separate permission, revision and digest checks. [Runtime safety](torch-runtime-safety-gate.md)
- **Dependency review on 2026-11-30.** PyPI's version-specific advisory data covered 110 distributions in the isolated validation environment, including PyTorch 2.15.0, Transformers 5.23.0, Jinja 3.1.6 and safetensors 0.8.0. One distribution had an active advisory. The optional llama.cpp interoperability tests bring in DiskCache 5.6.3 through llama-cpp-python. CVE-2025-69872 applies when someone can write to a cache that another process subsequently reads. GPT-QModel's core loader does not use DiskCache. [DiskCache advisory](https://github.com/advisories/GHSA-w8v5-vhqr-4h9v)
- **Residual exposure.** Static checks can miss novel, multilingual or obfuscated prompt injections. Well-formed tensors and metadata can carry arbitrary information, and weights can encode harmful behavior. The checks assume stable files between inspection and use. Native parser bugs, resource exhaustion during inference or template rendering, optional backend internals and tools that act on model output remain separate trust boundaries. [Jinja sandbox security considerations](https://jinja.palletsprojects.com/en/stable/sandbox/#security-considerations)
