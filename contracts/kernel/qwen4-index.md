# Qwen4 MoE text single-token CUDA indexer

The native BF16 graph supports unpadded batches on SM80 or newer with a
shared device position, fixed default RoPE, 64-wide query and KV heads,
two KV heads, two 64-wide index queries, 32 rotary channels and one index
key. It requires SDPA, intact capture-safe experts and disabled PLE and
router outputs. Batch size is bounded by the projection launch traits.
Keep the model immutable and use one stream for the graph's lifetime.

* Prefill populates the fixed KV and center buffers. The position is the
  next writable token index. Capacity includes all replayed steps. The
  graph rejects exhausted requests and inputs that exceed the position
  limit. There are 128 BF16 elements per KV row. The total element count
  must fit signed 32-bit addressing.
* Pooling appends K and V. Each pair uses the mean index key and the
  first member's rotary phase. The second token completes the pair,
  making the new center visible to that same query. Rank reads this
  center directly while one warp commits it for subsequent replays.
* Each of 256 warps per row keeps two candidates. The final block merges
  these 512 records using descending FP32 summed rectified dot products
  and earlier group index on ties. Equal scores can differ from the
  eager backend's device-dependent top-k tie order.
* Both output layouts expose the two best complete pairs in chronological
  order plus the current token if unpaired. The default compact layout zeroes
  unused positions and masks them out. The full layout masks every
  unselected and future position. Neither mode compresses retained KV.
* Three NVRTC launches use the current CUDA stream. No host token counts,
  dynamic row selection buffers or allocations proportional to expert
  count are needed by the indexer. One decoder graph owns the persistent
  buffers. Call prefill again to reset a batch.

Run `tests/test_qwen4_decode_graph.py` for dense FP64 attention comparisons,
group selection across C1–C8, short and partial groups, replay, capacity
and storage mutation tests. See [measurements](../../docs/continuous-decoding.md#tiny-qwen-moe-profiles).
