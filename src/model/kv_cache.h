// Prefix KV cache — the token-level bookkeeping that lets the backend restore a
// prior turn's KV and prefill only the new suffix. This is the logic that gives
// the 29×/56× prefill reuse; it holds NO GPU state itself — it maps token
// prefixes to backend snapshot slots and decides where to snapshot.
//
// Two reuse points, ported from the ds4/lucebox prefix cache:
//   - lookup(): longest stored prefix that is a prefix of the new prompt →
//     (slot, prefix_len). The backend restores that slot and prefills only
//     prompt[prefix_len:].
//   - snap_cut(): where to snapshot the NEW prompt for future reuse — the last
//     completed turn boundary, or (cold prompt, no boundary yet) the ANCHOR:
//     the last user marker before the first assistant marker, so the shared
//     system-prompt prefix is cached from turn 1.
//
// SUPERSEDES the vendored engine policy layer. engine/dflash/server/
// prefix_cache.cpp (the inline+full-slot PrefixCache class) is NOT instantiated
// in ember, and DiskPrefixCache's policy methods (continued_interval /
// cold_prefix_boundary / boundary_align/trim, maybe_store_continued) are linked
// but UNWIRED — ember consumes only its init/save/lookup/longest_prefix_len blob
// interface. Checkpoint-cut and eviction policy live here + in main.c instead.
// Do not assume ember shares ds4/lucebox checkpoint TIMING: it reimplements it.
// (This is why disk_prefix_cache.h's boundary_align_tokens default is inert.)
#ifndef EMBER_KV_CACHE_H
#define EMBER_KV_CACHE_H

#include <stdbool.h>
#include <stdint.h>

#define EMBER_KV_MAX_SLOTS 64

typedef struct {
    int32_t *ids;      // owned copy of the prefix tokens [0,len)
    int      len;
    int      slot;     // backend snapshot slot holding this prefix's KV
    int64_t  lru;      // higher = more recently used
    // Checkpoint-ladder rung（System + Tools 錨點）。被保護不參與一般 LRU 淘汰：
    // 只有在沒有任何非錨點候選時才會被淘汰，且同時最多保護 anchor_protect_max
    // 份（超過時最舊的錨點降級為一般 entry）。
    bool     anchor;
} ember_kv_entry;

// 淘汰原因（供 kv reuse 日誌診斷用）。
typedef enum {
    EMBER_KV_EVICT_NONE = 0,
    EMBER_KV_EVICT_LEAF_LRU,      // 一般情況：最久未用的葉節點
    EMBER_KV_EVICT_ANCESTOR_LRU,  // 全部都是祖先：退而求其次淘汰最舊的祖先
    EMBER_KV_EVICT_ANCHOR_LRU,    // 只剩錨點可淘汰（容量極端不足）
} ember_kv_evict_reason;

// 提示詞中某位置所在的結構區域（只用 special token 判斷，不讀原文）。
typedef enum {
    EMBER_KV_REGION_NONE = 0,     // 沒有分歧（完全覆蓋）或無法判定
    EMBER_KV_REGION_SYSTEM,       // 第一個 User 標記之前：system + tools
    EMBER_KV_REGION_USER,
    EMBER_KV_REGION_TOOL,         // User 區塊內的 <tool_result>
    EMBER_KV_REGION_ASSISTANT,
} ember_kv_region;

const char *ember_kv_region_name(ember_kv_region r);
const char *ember_kv_evict_reason_name(ember_kv_evict_reason r);

// 與目前所有 RAM entry 比對的最長共同前綴（LCP）診斷。
typedef struct {
    int n_entries;        // 參與比對的 entry 數
    int best_lcp;         // 所有 entry 中最長的共同前綴長度
    int best_lcp_len;     // 該 entry 自身的長度
    int best_lcp_slot;    // 該 entry 的 slot（-1 表示沒有 entry）
    int diverge_pos;      // 首次分歧的 token 位置；-1 = 該 entry 完全是前綴
    ember_kv_region diverge_region;  // 分歧點所在區域
    int sys_anchor;       // 本提示詞的 System+Tools 錨點位置（-1 = 無）
    // 可還原的錨點命中：RAM 有一個長度恰為 sys_anchor 且 token 完全相符的 entry
    // （不論它是否受淘汰保護）。
    bool anchor_ram_hit;
    // 上述命中的 entry 目前是否受錨點淘汰保護（ANCHOR_PROTECT=0 時恆為 false）。
    bool anchor_protected;
} ember_kv_diag;

// 一次請求的快照槽規劃（在 state_lock 內一次決定，見 ember_kv_plan_snapshots）。
typedef struct {
    ember_kv_evict_reason reason;
    int  len;
    int  slot;
    bool anchor;
} ember_kv_evict_info;

typedef struct {
    int  snap_cut;          // 主快照位置（snap_slot < 0 時無效）
    int  snap_slot;
    bool snap_cold;         // 主快照是冷錨點（磁碟以 COLD 保存）
    bool snap_is_sys_anchor;// 主快照恰好是 System+Tools 錨點（RAM 以錨點保護）
    bool promoted;          // 冷提示詞的主快照升級為完整 prompt
    int  ladder_cut;        // 階梯 rung 位置（ladder_slot < 0 時無效）
    int  ladder_slot;
    int  available;         // 規劃當下可取得的槽數（不需淘汰 pin/reserve 中的 slot）
    const char *ladder_note;// rung 未排定的原因（"" = 已排定或不需要）
    ember_kv_evict_info evict[2];  // [0] 主快照、[1] rung 的淘汰紀錄
} ember_kv_snap_plan;


typedef struct {
    ember_kv_entry entries[EMBER_KV_MAX_SLOTS];
    int            n_entries;
    int            cap;          // usable slots (<= MAX_SLOTS)
    int            next_slot;    // round-robin cursor
    int64_t        lru_counter;
    bool           reserved[EMBER_KV_MAX_SLOTS];
    unsigned       pins[EMBER_KV_MAX_SLOTS];
    int            anchor_min;   // min tokens for an anchor checkpoint
    // chat markers (single special-token ids) for boundary/anchor detection
    int32_t        user_tok;
    int32_t        assistant_tok;
    int32_t        eos_tok;      // turn separator
    // Checkpoint ladder：同時被保護的 System+Tools 錨點上限（0 = 不保護）。
    int            anchor_protect_max;
    // <tool_result> 的 token 序列（可選；用於分歧區域判定，NULL = 不判定 TOOL）。
    int32_t        tool_open_ids[8];
    int            n_tool_open_ids;
    // 最近一次 ember_kv_reserve() 的淘汰資訊（無淘汰時 reason = NONE）。
    ember_kv_evict_reason last_evict_reason;
    int            last_evict_len;
    int            last_evict_slot;
    bool           last_evict_anchor;
} ember_kv_cache;

void ember_kv_init(ember_kv_cache *c, int cap_slots, int32_t user_tok,
                   int32_t assistant_tok, int32_t eos_tok);
void ember_kv_free(ember_kv_cache *c);

// Longest stored prefix of `prompt` → *slot,*len (or -1,0 if no hit). Marks the
// hit entry most-recently-used.
void ember_kv_lookup(ember_kv_cache *c, const int32_t *prompt, int n,
                     int *slot_out, int *len_out);

// Prevent a selected snapshot slot from being evicted/overwritten while a
// concurrent backend request restores it.
bool ember_kv_pin(ember_kv_cache *c, int slot);
void ember_kv_unpin(ember_kv_cache *c, int slot);

// Where to snapshot `prompt` for future reuse: the last completed turn boundary
// (eos followed by a role marker), else the anchor (last user before first
// assistant), else -1 if the prompt is too short. Returns the cut length.
// When `is_cold_anchor` is non-NULL it is set to 1 iff the returned cut is the
// cold-prompt anchor (no completed boundary yet) — the caller tags such a save
// as a cold system-prefix anchor for eviction protection — and 0 otherwise.
int ember_kv_snap_cut(ember_kv_cache *c, const int32_t *prompt, int n,
                      int *is_cold_anchor);

// Reserve a slot for a new snapshot at `cut` (LRU-evicting at capacity, but
// preferring to keep prefixes that are ancestors of others). Returns the slot.
int ember_kv_reserve(ember_kv_cache *c);

// Abandon an uncommitted reservation after generation/snapshot failure.
void ember_kv_release(ember_kv_cache *c, int slot);

// Commit: record that `slot` now holds prompt[0,cut). Drops any stale entry on
// the same slot.
// Record the logical token prefix for a backend snapshot. Returns false for an
// invalid entry or allocation failure; the slot remains uncached logically.
bool ember_kv_commit(ember_kv_cache *c, int slot,
                     const int32_t *prompt, int cut);
// 同上，但可標記為 checkpoint-ladder 錨點（淘汰保護）。
bool ember_kv_commit_ex(ember_kv_cache *c, int slot,
                        const int32_t *prompt, int cut, bool anchor);

// ── Checkpoint ladder ────────────────────────────────────────────────────
// System+Tools 錨點：第一個 User 標記的位置（[0,pos) = BOS + system + tools）。
// 新對話、compaction 後的請求、或中段被改寫的歷史都共用這段前綴。
// 位置 < anchor_min 時回傳 -1。
int ember_kv_sys_anchor(const ember_kv_cache *c, const int32_t *prompt, int n);

// 本次請求是否需要在 prefill 途中額外存一個「階梯」檢查點（System+Tools 錨點）。
// 條件：錨點存在、比 restore_len 長（尚未被覆蓋）、比主快照 snap_cut 短
// （snap_cut <= 0 視為沒有主快照）。回傳錨點位置或 -1。
int ember_kv_ladder_cut(const ember_kv_cache *c, const int32_t *prompt, int n,
                        int restore_len, int snap_cut);

// 設定 <tool_result> 的 token 序列（最多 8 個 token；超過則停用 TOOL 判定）。
void ember_kv_set_tool_open(ember_kv_cache *c, const int32_t *ids, int n);

// 判定 prompt[pos] 所在的結構區域。
ember_kv_region ember_kv_region_at(const ember_kv_cache *c,
                                   const int32_t *prompt, int n, int pos);

// LCP 診斷（不修改 LRU）。
void ember_kv_diagnose(const ember_kv_cache *c, const int32_t *prompt, int n,
                       ember_kv_diag *out);

// ember_kv_lookup + ember_kv_diagnose 合併成一次逐 entry 掃描（state_lock 內
// 只掃一遍 token）。diag 可為 NULL。
void ember_kv_lookup_diag(ember_kv_cache *c, const int32_t *prompt, int n,
                          int *slot_out, int *len_out, ember_kv_diag *diag);

// 目前可由 ember_kv_reserve 取得的槽數：未被 reserve、未被 pin 的 slot
// （空槽或可淘汰 entry 占用的槽）。>= k 時連續 k 次 reserve 保證成功。
int ember_kv_available_slots(const ember_kv_cache *c);

// 在同一臨界區內決定主快照與階梯 rung，並完成 reserve：
//  - ladder_enabled：EMBER_KV_LADDER 策略開關；
//  - rung_supported：實際生成路徑是否支援 rung（resident batching 不支援）；
//  - 冷提示詞只有在「支援 rung 且確定可取得兩槽」時才把主快照升級為完整
//    prompt 並由 rung 保存錨點；否則保留原本單槽的 COLD 錨點，
//    不會為了一個拿不到的 rung 先淘汰任何有效 entry；
//  - 若還原長度已覆蓋冷錨點，則只用一槽直接存完整 prompt。
// 呼叫端必須持有保護 c 的鎖。
void ember_kv_plan_snapshots(ember_kv_cache *c, const int32_t *prompt, int n,
                             int restore_len, int restore_slot,
                             bool ladder_enabled, bool rung_supported,
                             ember_kv_snap_plan *plan);

// 判斷是否應該提交已由後端保存的 prompt / ladder 快照：
// prompt 與階梯快照只取決於不可變的 prompt 前綴，且後端只有在原子完成
// snapshot_save() 後才會將 backend_saved 設為 true；因此即使客戶端在
// prefill 中途或解碼途中斷線取消，只要本次生成未發生後端錯誤（gen_ok）
// 且後端回報已存檔，就應保留並提交該快照，避免重試時從 0% 重跑冷 prefill。
static inline bool ember_kv_should_commit_snapshot(bool gen_ok,
                                                   bool backend_saved) {
    return gen_ok && backend_saved;
}

#endif  // EMBER_KV_CACHE_H
