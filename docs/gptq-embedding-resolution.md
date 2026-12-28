# Resolving packed GPTQ embeddings during dense export

**Design proposal.** Keep the saved embedding prefixes and use model structure
to identify tables in older checkpoints. This proposal changes how the exporter
chooses a layout. It requires no new checkpoint fields.

A packed embedding and a linear projection can have identical tensor shapes.
For example, both a token table and a vocabulary projection can be square.
Transposing the table then preserves its shape but changes the vector returned
for each token. Tests must compare row values.

## Current behavior

As described in [checkpoint interop](checkpoint-interop.md#quantized-gptq-token-embeddings),
the writer records the published owners of packed embedding tensors. For example,
the following fragment identifies the table stored as `model.embed_tokens.qweight`.

```json
{
  "quantization_config": {
    "meta": {
      "embedding_modules": ["model.embed_tokens"]
    }
  }
}
```

[Dense export](../gptqmodel/utils/model_dequant.py) validates the field's
syntax and uses exact prefix membership when present. An empty list explicitly
declares zero packed embeddings. When the field is absent, the legacy resolver
generates candidate names from layer paths and familiar embedding names.
A custom table name can escape this search, and a projection can share a
familiar name.

## Proposed resolution order

```mermaid
flowchart TD
    A["Read embedding_modules"] --> B{"Field present?"}
    B -->|Yes| C{"Valid list and all declared keys exist?"}
    C -->|Yes| D["Use exact published prefixes"]
    C -->|No| E["Stop before writing output"]
    B -->|No| F{"Can the local definition identify the owner?"}
    F -->|Yes| G["Use the module type"]
    F -->|No| H["Apply legacy name matching"]
    D --> I["Decode with the resolved layout"]
    G --> I
    H --> I
```

1. **Validate saved prefixes.** Check each declared prefix against the complete
   source key index across all shards. Report any missing `.qweight` key before
   writing output. A third-party rename can leave stale metadata. Do not silently
   guess a replacement. This check cannot detect a wrong prefix that still names
   an existing packed tensor.
2. **Resolve legacy owners by structure.** Only when the field is absent, use
   the package-owned model definition. If necessary, construct one weightless
   shell on the meta device per export. Map each published owner to its runtime
   weight slot using the load key mapping. Classify an `nn.Embedding` as a
   table and an `nn.Linear` as a projection, even if its name resembles a
   table. Preserve the original published key for output. Never load checkpoint
   weights or execute checkpoint Python for classification.
3. **Limit guessing to unresolved owners.** Keep the existing name resolver for
   unsupported families and individual keys the definition cannot identify.
   Report which keys used this fallback. An ambiguous mapping to conflicting
   module types should fail with the affected key.

Keep the first matching dynamic bit-width rule across runtime and published
names. Trim packing padding and emit embedding rows in `[vocab, hidden]` order.
Preserve the existing projection layout rules. Include the resolved embedding
prefixes in resume identity so a changed classification invalidates stale shards.

## Acceptance checks

Extend [dense export tests](../tests/test_model_dequant_dense.py) and
[save tests](../tests/test_save_dispatch.py) with these cases.

| Fixture | Expected result |
| --- | --- |
| Explicit empty list or valid prefixes across several shards | Skip shell construction and honor the declaration |
| Stale prefix after a rename | Report the missing key before creating output |
| Legacy model with a custom table and a linear layer named like a table | Resolve both by type and compare exact values using asymmetric square weights |
| Legacy model with multiple tables and one unknown owner | Apply name matching only to the unknown owner |
| Published alias with a later catch-all bit-width rule | Preserve the earlier rule and compare decoded token rows |
| Partial save followed by resume after a classification change | Preserve copied keys and rebuild stale output |
