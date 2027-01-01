# Staged GSQ training orchestration

Staged GSQ training in `gptqmodel/quantization/gsq_training.py` keeps the
trainable logits, candidate bank, validity mask, initializer plane, scales, and
optimizer momentum as required training state. Its orchestration also has
three transient planes: the Lion update direction, the masked logit plane used
by hard-weight export, and a replacement best-parameter snapshot.

```mermaid
flowchart TD
    A["train_stage_update"] --> B["GSQLion.step"]
    B --> C{"direction plane over 16 MiB?"}
    C -- yes --> D["flat 16 MiB chunk<br/>clone, add, sign"]
    D --> E["update parameter and momentum slice"]
    C -- no --> F["original full-vector expression"]
    A --> G["evaluate_hard_stage / export"]
    G --> H["GSQScalarTrainingModule.hard_weight"]
    H --> I["16 MiB row chunks<br/>masked argmax, gather, scale"]
    I --> J["required hard weight output"]
    G --> K{"validation loss improves?"}
    K -- yes --> L["copy_ into existing best snapshot"]
    K -- no --> M["keep existing best snapshot"]
```

The direction and hard-weight chunks use a 16 MiB element budget. Contiguous
Lion updates slice parameter, momentum, and gradient flat views and apply the
same `mul_`, `add`, `sign_`, and update order as the full expression; small,
empty, or non-contiguous tensors retain the full path. `hard_weight` writes
each row chunk directly into the required output plane, so argmax ties and
invalid candidates select the same first legal choice as the full formula.
Best-checkpoint refresh copies into the snapshot allocated before training
instead of allocating a second full snapshot while the first is live.

The measured peaks and latencies, shared-host conditions, and red/green
regression evidence are in
[GSQ staged optimizer, hard-weight and best-snapshot scratch](kernel-scratch-lifecycle.md#gsq-staged-optimizer-hard-weight-and-best-snapshot-scratch).
The stage driver still materializes one prepared block copy and the captured
microbatch clones needed for autograd; those are training inputs rather than
transient scratch.

The affine training adapter in `gptqmodel/quantization/gsq_training_affine.py`
also bounds its hard-code selection: `GSQAffineTrainingModule.hard_codes`
masks, argmaxes, gathers and applies zero points in 2M-element row chunks
instead of materializing the complete masked logit bank and int64 selection
plane, and its constructor and `prepare_affine_export` validate finiteness
through the shared 1M-element `_all_finite` scan.  Results, ties and export
dtypes stay bitwise identical.  See
[GSQ residual validation, packed-grid and refinement scratch](kernel-scratch-lifecycle.md#gsq-residual-validation-packed-grid-and-refinement-scratch).

Contracts:

- Persistent candidate, validity, initializer, logit, scale, and momentum
  buffers keep their existing shapes and dtypes.
- Hard-weight and Lion results are bitwise unchanged from the pre-chunk
  formulas.
- A validation improvement retains one best-parameter snapshot, never two.
- The public staged-GSQ configuration, model entry points, checkpoint layout,
  and packed export format are unchanged.
