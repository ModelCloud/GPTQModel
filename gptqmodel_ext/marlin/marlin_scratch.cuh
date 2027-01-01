#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <tuple>

#include <c10/util/Exception.h>

namespace marlin {

// Maximum activation rows materialized in one Marlin permutation scratch.
// The GEMM already splits larger batches into independent launches; the
// permutation buffer can follow the same launch split instead of holding
// the whole batch at once.
constexpr int64_t MARLIN_MAX_PERMUTE_ROWS = 2048;
// ``marlin_mm`` halves ``max_par`` to 16 for ``prob_n > 4096``.  With the
// largest instantiated tile (``thread_m_blocks == 4``, 64 rows) that bounds
// one launch at 1024 rows, so the 2048-row permutation cap does not apply.
constexpr int64_t MARLIN_LARGE_N_PERMUTE_ROWS = 1024;
constexpr int64_t MARLIN_LARGE_N_THRESHOLD = 4096;

inline int64_t marlin_max_permute_rows(int64_t size_n) {
  return size_n > MARLIN_LARGE_N_THRESHOLD ? MARLIN_LARGE_N_PERMUTE_ROWS
                                           : MARLIN_MAX_PERMUTE_ROWS;
}

// Keep these calculations in int64_t even though the kernel ABI uses int for
// dimensions.  The caller checks the ABI limits separately before launching a
// kernel, while the capacity query must not silently wrap during sizing.
inline int64_t checked_scratch_mul(int64_t lhs, int64_t rhs,
                                   const char* description) {
  TORCH_CHECK(lhs >= 0 && rhs >= 0, description,
              " must be non-negative (got ", lhs, " and ", rhs, ")");
  TORCH_CHECK(lhs == 0 || rhs <= std::numeric_limits<int64_t>::max() / lhs,
              description, " overflows int64");
  return lhs * rhs;
}

inline int64_t checked_scratch_add(int64_t lhs, int64_t rhs,
                                   const char* description) {
  TORCH_CHECK(lhs >= 0 && rhs >= 0, description,
              " must be non-negative (got ", lhs, " and ", rhs, ")");
  TORCH_CHECK(rhs <= std::numeric_limits<int64_t>::max() - lhs, description,
              " overflows int64");
  return lhs + rhs;
}

inline int64_t checked_scratch_ceil_multiple(int64_t value, int64_t multiple,
                                             const char* description) {
  TORCH_CHECK(value >= 0 && multiple > 0, description,
              " has invalid arguments (got ", value, " and ", multiple,
              ")");
  const int64_t quotient = value / multiple;
  const int64_t remainder = value % multiple;
  const int64_t rounded_quotient =
      checked_scratch_add(quotient, remainder != 0 ? 1 : 0, description);
  return checked_scratch_mul(rounded_quotient, multiple, description);
}

// Marlin only instantiates thread_n 64/128/256 tiles, and is_valid_config
// requires size_n % thread_n == 0.  A width that admits only a narrower tile
// cannot launch a wider one, so sizing C scratch for max_thread_n alone would
// over-allocate.  For M <= 16 the planner only selects thread_m_blocks=1
// tiles, and the 256-wide tile exists only for thread_m_blocks >= 2.
inline int64_t marlin_scratch_feasible_thread_n(int64_t size_n,
                                                int64_t max_thread_n) {
  int64_t feasible = max_thread_n;
  if (size_n > 0) {
    if (size_n % 256 == 0) {
      feasible = 256;
    } else if (size_n % 128 == 0) {
      feasible = 128;
    } else if (size_n % 64 == 0) {
      feasible = 64;
    }
  }
  return std::min<int64_t>(max_thread_n, feasible);
}

inline int64_t marlin_scratch_max_thread_n(int64_t size_m, int64_t size_n,
                                           int64_t max_thread_n) {
  const int64_t m_limit =
      size_m <= 16 ? std::min<int64_t>(max_thread_n, 128) : max_thread_n;
  return std::min<int64_t>(
      m_limit, marlin_scratch_feasible_thread_n(size_n, max_thread_n));
}

inline std::tuple<int64_t, int64_t> marlin_scratch_sizes_checked(
    int64_t size_m, int64_t size_k, int64_t size_n, int64_t sms,
    int64_t max_thread_n, bool use_fp32_reduce, bool has_act_order) {
  TORCH_CHECK(size_m >= 0, "size_m must be non-negative (got ", size_m, ")");
  TORCH_CHECK(size_k >= 0, "size_k must be non-negative (got ", size_k, ")");
  TORCH_CHECK(size_n >= 0, "size_n must be non-negative (got ", size_n, ")");
  TORCH_CHECK(sms >= 0, "sms must be non-negative (got ", sms, ")");
  TORCH_CHECK(max_thread_n >= 0, "max_thread_n must be non-negative (got ",
              max_thread_n, ")");

  int64_t c_tmp_elements = 0;
  if (use_fp32_reduce) {
    // Split-M launches use a tile of at most 64 rows, so size reduction
    // scratch for that maximum tile on every SM.
    const int64_t rounded_m =
        checked_scratch_ceil_multiple(size_m, 16, "Marlin M capacity");
    const int64_t max_m_block_size = std::min<int64_t>(rounded_m, 64);
    const int64_t effective_max_thread_n =
        marlin_scratch_max_thread_n(size_m, size_n, max_thread_n);
    c_tmp_elements = checked_scratch_mul(
        checked_scratch_mul(sms, max_m_block_size, "Marlin C scratch capacity"),
        effective_max_thread_n, "Marlin C scratch capacity");
  }

  int64_t a_tmp_elements = 0;
  if (has_act_order) {
    // Activation-order permutation stages at most one launch's rows. Larger
    // batches are split into independent launches at or below the cap.
    const int64_t permute_rows =
        std::min<int64_t>(size_m, marlin_max_permute_rows(size_n));
    a_tmp_elements =
        checked_scratch_mul(permute_rows, size_k, "Marlin A scratch capacity");
  }
  return {c_tmp_elements, a_tmp_elements};
}

}  // namespace marlin
