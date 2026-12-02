// DSpark rolling target-feature window bookkeeping for restored snapshots
// (ember checkpoint ladder).
//
// A snapshot carries the host-side DSpark feature window that was live when it
// was taken. Inline snapshots at the END of a capturing prefill hold the full
// final window (min(n_swa, cur_pos) rows). An early checkpoint-ladder rung is
// taken mid-prefill, before the capture window starts, so it carries zero (or
// too few) rows. Restoring such a rung and prefilling a suffix shorter than
// n_swa would hand the drafter a window that covers only the suffix — a
// truncated window, not the documented "no window" (rewarm) mode. The restore
// path must detect that and run target-only AR instead.
#pragma once

#include <algorithm>

namespace dflash::common {

// Rows the DSpark window will hold after restoring a snapshot at `snap_pos`
// whose saved window has `restored_rows` rows and prefilling up to
// `prompt_len` with capture enabled (mirrors do_prefill's keep/append rule).
inline int ds4_restored_spec_window_rows(int restored_rows, int snap_pos,
                                         int prompt_len, int n_swa) {
    if (n_swa <= 0 || prompt_len <= 0) return 0;
    const int delta = std::max(0, prompt_len - snap_pos);
    restored_rows = std::max(0, std::min(restored_rows, n_swa));
    if (delta >= n_swa) return n_swa;            // fully recaptured
    if (delta == 0) return restored_rows;        // exact hit, no prefill
    return std::min(restored_rows, n_swa - delta) + delta;
}

// True when the drafter would receive a non-empty but incomplete window.
// Zero rows is the explicit "no features" mode (as for disk-adopted
// snapshots) and is left to the existing path.
inline bool ds4_restored_spec_window_partial(int restored_rows, int snap_pos,
                                             int prompt_len, int n_swa) {
    if (n_swa <= 0 || prompt_len <= 0) return false;
    const int need = std::min(n_swa, prompt_len);
    const int rows = ds4_restored_spec_window_rows(restored_rows, snap_pos,
                                                   prompt_len, n_swa);
    return rows > 0 && rows < need;
}

}  // namespace dflash::common
