# macOS Accelerate corrupts the heap on float64 `cholesky(upper=True)`

PyTorch's macOS wheels use Apple Accelerate for LAPACK
(`BLAS_INFO=accelerate`, `LAPACK_INFO=accelerate`). Accelerate's
`dpotrf_`/`spotrf_` **upper-triangular** path corrupts the heap for float64
matrices of roughly 1450 rows or more. The call itself returns a correct
factor; the process dies later, usually in `gc` at interpreter shutdown or in
`free()` inside a libdispatch worker.

GPT-QModel never depended on that path for correctness, but it did call it
when finishing a Hessian factor on CPU, so it now routes every upper Cholesky
through [`cholesky_upper`](../gptqmodel/utils/torch_linalg.py), which computes
the lower factor and transposes it. The values are bit-identical.

## Reproduction

One call is enough; no loop is required.

```python
import torch

n = 2048
a = torch.randn(n, n, dtype=torch.float64)
H = a @ a.T + n * torch.eye(n, dtype=torch.float64)

U = torch.linalg.cholesky(H, upper=True)   # returns a correct factor...
print("ok")                                 # ...then the process dies here
```

Observed on macOS 27.0.1 / Apple M5 Ultra / PyTorch 2.15.0 / Python 3.13.15:

| Call | Runs | Crashed |
| --- | ---: | ---: |
| `cholesky(H, upper=False)`, f64, n=2048 | 4×20 iterations | 0 |
| `cholesky(H, upper=True)`, f64, n=2048 | 6 single calls | **5** |
| `cholesky(H, upper=True)`, f64, n=1536 | 6 single calls | **5** |
| `cholesky(H, upper=True)`, f64, n=1440 / 1024 | 4 / 8 | 0 |
| `cholesky(H, upper=True)`, **f32**, n=2048 | 6 × 3 constructions | **0** |
| `cholesky(H, upper=True)`, complex128, n=2048 | 6 | 0 |
| `cholesky_ex(H, upper=True)`, f64, n=2048 | 6 | **6** |
| `cholesky(H, upper=False).mT`, f64, n=2048 | 6 | **0** |
| `torch.cholesky_inverse(H, upper=True)`, f64, n=2048 | 4 | 0 |

The threshold is a row count, not a byte count: float32 and float64 flip
between 1440 and ~1500 rows even though they differ by 2x in bytes.

## Crash signatures

All three are the same heap corruption, detected at different points
(`~/Library/Logs/DiagnosticReports/python3.13-*.ips`):

* **SIGSEGV in GC at exit** — `EXC_BAD_ACCESS` in
  `deduce_unreachable`/`visit_decref` from `_Py_Finalize`: a wild `PyObject*`.
* **SIGABRT in `free`** —
  `BUG_IN_CLIENT_OF_LIBMALLOC_POINTER_BEING_FREED_WAS_NOT_ALLOCATED`,
  reached from `c10::InternedStrings::~InternedStrings`.
* **SIGTRAP on a libdispatch worker** —
  `_xzm_xzone_malloc_freelist_outlined <- malloc_type_posix_memalign <-
  libBLAS <- libLAPACK <- _dispatch_client_callout`, with
  `BUG IN CLIENT OF LIBMALLOC: memory corruption of free block`.

## Where the bug is

* ATen passes correct arguments on both paths: `uplo`, `n`,
  `lda = max(1, n)`, and a 32-bit `info` (LP64 ABI confirmed).
* Replacing Accelerate's routine with a naive C Cholesky via `__interpose`
  runs clean (f64 6/6, f32 4/4); the unmodified build crashes 5/6–6/6.
* Guard pages before and after the matrix, canaries in the surrounding
  allocation, and `malloc_zone_check` after every call show no damage to the
  buffer; `MallocGuardEdges`, `MallocScribble` and `libgmalloc` do not catch an
  earlier write. The corruption is in malloc metadata, and it needs the
  torch/Python heap state to surface.
* The failing library is Accelerate's
  `libLAPACK.dylib` (UUID `8A02E4DB-01CA-32D3-9384-DC2AF9FAE7C0`).

Conclusion: an **Apple Accelerate `potrf(uplo='U')` defect**, triggered by
PyTorch's `upper=True` route. It is not an ATen argument bug, and there is no
evidence it is tied to M5-specific CPU features (float32, complex128 and the
lower path are all clean; `VECLIB_MAXIMUM_THREADS` and `torch.set_num_threads`
do not change the outcome). It is specific to this macOS `libLAPACK` build.

## Workaround in GPT-QModel

```python
# gptqmodel/utils/torch_linalg.py
def cholesky_upper(matrix, *, out=None):
    if uses_transposed_upper(matrix):          # darwin + CPU + float64
        result = torch.linalg.cholesky(matrix).mT
        return out.copy_(result) if out is not None else result
    return torch.linalg.cholesky(matrix, upper=True, out=out)
```

For a symmetric positive-definite matrix, `cholesky(A).mT` is exactly the
upper factor, and it is bit-identical to `cholesky(A, upper=True)` at
64, 256, 512, 1024 and 1440 rows (float64) and for batched input. Only the
memory strides differ (C-contiguous instead of F-contiguous), which no
consumer observes. The helper is used by GPTQ/QQQ, Tetra, FITQ, NVFP4, VPTQ
and the Tenstorrent block-float quantizer.

The guard is deliberately narrow: only float64 CPU on macOS at
``n >= 1024`` (``MIN_TRANSPOSED_UPPER_DIM``) takes the transpose path. Float32,
non-Darwin hosts, and every matrix below the crash range keep the exact
previous call, so their results are bit-for-bit unchanged. For the large
float64 case the factor values are also bit-identical; only the memory
strides differ. With ``out=`` the transpose is metadata-only, so VPTQ's
two-buffer in-place contract is preserved.

## Upstream fix

The clean fix belongs in ATen, not in every caller. In
`aten/src/ATen/native/BatchLinearAlgebraKernel.cpp`, `apply_cholesky` already
selects `uplo`; on Apple platforms the upper branch can use the lower routine
on the transposed working buffer (the buffer is column-major, so this is a
stride swap) and transpose the result back:

```cpp
  char uplo = upper ? 'U' : 'L';
#if defined(__APPLE__)
  // Accelerate's potrf(uplo='U') corrupts the heap for large float64 matrices
  // (observed at n >= ~1500 on macOS 27 / M5). The lower path is unaffected
  // and is the exact transpose, so factor the transpose instead.
  if (upper) {
    input.transpose_(-2, -1);
    uplo = 'L';
  }
#endif
  ...
#if defined(__APPLE__)
  if (upper) {
    input.transpose_(-2, -1);
  }
#endif
```

Because the tensor is F-contiguous, transposing the *view* and calling
`dpotrf('L')` is equivalent and avoids a copy. The existing triangle cleanup
in `linalg_cholesky_ex_out` stays as is; it is orthogonal (see
[pytorch/pytorch#179152](https://github.com/pytorch/pytorch/issues/179152),
which documents that Accelerate's `potrf` also writes the unreferenced
triangle).

An upstream report should include: the one-call repro above, the row-count
table, the three crash signatures, `torch.__config__.show()`, the libLAPACK
UUID, and the interposition experiment as proof the defect is inside
Accelerate's `'U'` path.
