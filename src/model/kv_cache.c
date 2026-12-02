#include "kv_cache.h"

#include <limits.h>
#include <stdlib.h>
#include <string.h>

void ember_kv_init(ember_kv_cache *c, int cap_slots, int32_t user_tok,
                   int32_t assistant_tok, int32_t eos_tok) {
    memset(c, 0, sizeof(*c));
    c->cap = cap_slots < EMBER_KV_MAX_SLOTS ? cap_slots : EMBER_KV_MAX_SLOTS;
    if (c->cap < 0) c->cap = 0;
    c->anchor_min = 512;
    c->anchor_protect_max = 2;
    c->last_evict_slot = -1;
    c->user_tok = user_tok;
    c->assistant_tok = assistant_tok;
    c->eos_tok = eos_tok;
}

void ember_kv_free(ember_kv_cache *c) {
    for (int i = 0; i < c->n_entries; i++) free(c->entries[i].ids);
    memset(c, 0, sizeof(*c));
}

static bool is_prefix(const int32_t *a, int alen, const int32_t *b, int blen) {
    if (alen < 0 || blen < 0 || (alen > 0 && (!a || !b))) return false;
    if (alen > blen) return false;
    return memcmp(a, b, (size_t)alen * sizeof(int32_t)) == 0;
}

void ember_kv_lookup(ember_kv_cache *c, const int32_t *prompt, int n,
                     int *slot_out, int *len_out) {
    ember_kv_lookup_diag(c, prompt, n, slot_out, len_out, NULL);
}

bool ember_kv_pin(ember_kv_cache *c, int slot) {
    if (!c || slot < 0 || slot >= c->cap ||
        c->pins[slot] == UINT_MAX) return false;
    for (int i = 0; i < c->n_entries; ++i) {
        if (c->entries[i].slot != slot) continue;
        c->pins[slot]++;
        return true;
    }
    return false;
}

void ember_kv_unpin(ember_kv_cache *c, int slot) {
    if (!c || slot < 0 || slot >= c->cap || c->pins[slot] == 0) return;
    c->pins[slot]--;
}

// Turn boundaries: an eos token followed (within a couple tokens) by a role
// marker. Retains the most recent `max` cut positions. Long-running agent
// conversations routinely contain more boundaries than the small stack buffer
// in ember_kv_snap_cut(); keeping the first `max` would permanently freeze the
// snapshot frontier once that buffer filled.
static int find_boundaries(const ember_kv_cache *c, const int32_t *p, int n,
                           int *cuts, int max) {
    if (!c || !p || !cuts || n <= 1 || max <= 0) return 0;
    int k = 0;
    for (int i = 0; i < n - 1; i++) {
        if (p[i] != c->eos_tok) continue;
        for (int j = i + 1; j <= i + 3 && j < n; j++) {
            if (p[j] == c->user_tok || p[j] == c->assistant_tok) {
                if (k < max) {
                    cuts[k++] = j + 1;
                } else {
                    memmove(cuts, cuts + 1,
                            (size_t)(max - 1) * sizeof(*cuts));
                    cuts[max - 1] = j + 1;
                }
                break;
            }
        }
    }
    return k;
}

// Anchor: the last user marker before the first assistant marker.
static int anchor_cut(const ember_kv_cache *c, const int32_t *p, int n) {
    int last_user = -1;
    for (int i = 0; i < n; i++) {
        if (p[i] == c->assistant_tok) break;
        if (p[i] == c->user_tok) last_user = i;
    }
    return last_user >= c->anchor_min ? last_user : -1;
}

int ember_kv_snap_cut(ember_kv_cache *c, const int32_t *prompt, int n,
                      int *is_cold_anchor) {
    if (is_cold_anchor) *is_cold_anchor = 0;
    int cuts[16];
    int nb = find_boundaries(c, prompt, n, cuts, 16);
    if (nb > 0) {
        // Cut at the FULL prompt, not at the last turn boundary.
        //
        // cuts[nb-1] is the boundary opening the turn being answered now, so it
        // sits *before* that turn's tool result and before the reply about to be
        // generated. Committing there leaves the cache permanently one exchange
        // behind: measured against a growing agent conversation, every turn
        // restored 5,709 tokens less than the previous turn had reached and
        // re-prefilled 11,468 tokens while adding only 5,759 — a constant lag
        // that never converges. It is not "no extra prefill"; it is one whole
        // exchange of extra prefill, forever.
        //
        // n is still a legal cut: the prompt ends with the generation prompt
        // (<|Assistant|><think>), and the next turn re-renders that same
        // assistant turn starting with those exact bytes, so [0,n) remains a
        // prefix of the next prompt. main.c bounds it with snap_cut <= n_prompt,
        // and the snapshot is taken at the end of prefill — before any sampled
        // token — so it does not reach into the generation frontier. The
        // post-tool snapshot still commits the longer prompt+generated frontier
        // when the reply is clean; this one is the floor that survives a
        // watchdog trip or budget force-close, which suppress that path.
        return n;
    }
    int anchor = anchor_cut(c, prompt, n);  // cold prompt → anchor (or -1)
    if (is_cold_anchor && anchor > 0) *is_cold_anchor = 1;
    return anchor;
}

// Prefer evicting a "leaf": an entry whose ids are NOT a strict prefix of any
// other entry, so shared ancestor prefixes stay resident. Among leaves, evict
// the least-recently-used.
//
// Checkpoint ladder：System+Tools 錨點 entry（anchor=true）在前兩輪完全不參與，
// 只有在所有非錨點都被 reserve/pin 住時才淘汰（第三輪）。*reason 回傳是哪一輪。
static bool evictable(const ember_kv_cache *c, int i) {
    return !c->reserved[c->entries[i].slot] && c->pins[c->entries[i].slot] == 0;
}

static int evict_victim(ember_kv_cache *c, ember_kv_evict_reason *reason) {
    int victim = -1;
    int64_t best_lru = 0;
    for (int i = 0; i < c->n_entries; i++) {
        if (!evictable(c, i) || c->entries[i].anchor) continue;
        bool is_ancestor = false;
        for (int j = 0; j < c->n_entries; j++) {
            if (j == i) continue;
            if (is_prefix(c->entries[i].ids, c->entries[i].len,
                          c->entries[j].ids, c->entries[j].len)) {
                is_ancestor = true;
                break;
            }
        }
        if (is_ancestor) continue;
        if (victim < 0 || c->entries[i].lru < best_lru) {
            victim = i;
            best_lru = c->entries[i].lru;
        }
    }
    if (victim >= 0) {
        *reason = EMBER_KV_EVICT_LEAF_LRU;
        return victim;
    }
    // All unreserved entries were ancestors. Keep correctness over policy and
    // choose the oldest unreserved entry.
    for (int i = 0; i < c->n_entries; ++i) {
        if (!evictable(c, i) || c->entries[i].anchor) continue;
        if (victim < 0 || c->entries[i].lru < best_lru) {
            victim = i;
            best_lru = c->entries[i].lru;
        }
    }
    if (victim >= 0) {
        *reason = EMBER_KV_EVICT_ANCESTOR_LRU;
        return victim;
    }
    // 只剩錨點：容量不足時仍需前進，淘汰最舊的錨點。
    for (int i = 0; i < c->n_entries; ++i) {
        if (!evictable(c, i)) continue;
        if (victim < 0 || c->entries[i].lru < best_lru) {
            victim = i;
            best_lru = c->entries[i].lru;
        }
    }
    if (victim >= 0) *reason = EMBER_KV_EVICT_ANCHOR_LRU;
    return victim;
}

int ember_kv_reserve(ember_kv_cache *c) {
    if (!c) return -1;
    c->last_evict_reason = EMBER_KV_EVICT_NONE;
    c->last_evict_len = 0;
    c->last_evict_slot = -1;
    c->last_evict_anchor = false;
    if (c->cap <= 0) return -1;
    int cap = c->cap;
    if (c->n_entries < cap) {
        // Return a slot id NOT owned by any live entry. The old round-robin
        // cursor could, once holes appeared, hand back a slot a committed entry
        // (possibly a protected ancestor) still owned — bypassing the eviction
        // policy and, on a non-committing generation, corrupting its KV.
        for (int s = 0; s < cap; s++) {
            if (c->reserved[s] || c->pins[s] > 0) continue;
            bool used = false;
            for (int i = 0; i < c->n_entries; i++)
                if (c->entries[i].slot == s) { used = true; break; }
            if (!used) {
                c->reserved[s] = true;
                return s;
            }
        }
    }
    ember_kv_evict_reason why = EMBER_KV_EVICT_NONE;
    int v = evict_victim(c, &why);
    if (v < 0) return -1;
    int slot = c->entries[v].slot;
    c->last_evict_reason = why;
    c->last_evict_len = c->entries[v].len;
    c->last_evict_slot = slot;
    c->last_evict_anchor = c->entries[v].anchor;
    free(c->entries[v].ids);
    c->entries[v] = c->entries[--c->n_entries];  // swap-remove
    c->reserved[slot] = true;
    return slot;
}

void ember_kv_release(ember_kv_cache *c, int slot) {
    if (!c || slot < 0 || slot >= c->cap) return;
    c->reserved[slot] = false;
}

bool ember_kv_commit(ember_kv_cache *c, int slot,
                     const int32_t *prompt, int cut) {
    return ember_kv_commit_ex(c, slot, prompt, cut, false);
}

// 錨點數超過上限時，把最久未用的錨點降級為一般 entry。
static void enforce_anchor_cap(ember_kv_cache *c) {
    for (;;) {
        int count = 0, oldest = -1;
        for (int i = 0; i < c->n_entries; ++i) {
            if (!c->entries[i].anchor) continue;
            count++;
            if (oldest < 0 || c->entries[i].lru < c->entries[oldest].lru)
                oldest = i;
        }
        if (count <= c->anchor_protect_max || oldest < 0) return;
        c->entries[oldest].anchor = false;
    }
}

bool ember_kv_commit_ex(ember_kv_cache *c, int slot,
                        const int32_t *prompt, int cut, bool anchor) {
    if (!c || c->cap <= 0 || slot < 0 || slot >= c->cap ||
        !prompt || cut <= 0) return false;
    // drop any stale entry pointing at this slot
    for (int i = c->n_entries - 1; i >= 0; i--) {
        if (c->entries[i].slot == slot) {
            free(c->entries[i].ids);
            c->entries[i] = c->entries[--c->n_entries];
        }
    }
    if (c->n_entries >= EMBER_KV_MAX_SLOTS ||
        (size_t)cut > SIZE_MAX / sizeof(int32_t)) return false;
    int32_t *copy = (int32_t *)malloc((size_t)cut * sizeof(int32_t));
    if (!copy) return false;
    memcpy(copy, prompt, (size_t)cut * sizeof(int32_t));
    ember_kv_entry *e = &c->entries[c->n_entries++];
    e->ids = copy;
    e->len = cut;
    e->slot = slot;
    e->lru = ++c->lru_counter;
    e->anchor = anchor && c->anchor_protect_max > 0;
    c->reserved[slot] = false;
    if (e->anchor) enforce_anchor_cap(c);
    return true;
}

// ── Checkpoint ladder ────────────────────────────────────────────────────

int ember_kv_sys_anchor(const ember_kv_cache *c, const int32_t *prompt, int n) {
    if (!c || !prompt || n <= 0 || c->user_tok < 0) return -1;
    for (int i = 0; i < n; i++) {
        if (c->user_tok == prompt[i])
            return i >= c->anchor_min && i > 0 ? i : -1;
        // 第一個 User 之前出現 Assistant：不是標準 system→user 結構，放棄。
        if (prompt[i] == c->assistant_tok) return -1;
    }
    return -1;
}

int ember_kv_ladder_cut(const ember_kv_cache *c, const int32_t *prompt, int n,
                        int restore_len, int snap_cut) {
    int a = ember_kv_sys_anchor(c, prompt, n);
    if (a <= 0 || a >= n) return -1;
    if (a <= restore_len) return -1;            // 已被還原的前綴覆蓋
    if (snap_cut > 0 && a >= snap_cut) return -1;  // 主快照就是（或早於）錨點
    return a;
}

void ember_kv_set_tool_open(ember_kv_cache *c, const int32_t *ids, int n) {
    if (!c) return;
    c->n_tool_open_ids = 0;
    if (!ids || n <= 0 ||
        n > (int)(sizeof(c->tool_open_ids) / sizeof(c->tool_open_ids[0])))
        return;
    memcpy(c->tool_open_ids, ids, (size_t)n * sizeof(int32_t));
    c->n_tool_open_ids = n;
}

const char *ember_kv_region_name(ember_kv_region r) {
    switch (r) {
        case EMBER_KV_REGION_SYSTEM:    return "system";
        case EMBER_KV_REGION_USER:      return "user";
        case EMBER_KV_REGION_TOOL:      return "tool";
        case EMBER_KV_REGION_ASSISTANT: return "assistant";
        default:                        return "none";
    }
}

const char *ember_kv_evict_reason_name(ember_kv_evict_reason r) {
    switch (r) {
        case EMBER_KV_EVICT_LEAF_LRU:     return "leaf_lru";
        case EMBER_KV_EVICT_ANCESTOR_LRU: return "ancestor_lru";
        case EMBER_KV_EVICT_ANCHOR_LRU:   return "anchor_lru";
        default:                          return "none";
    }
}

ember_kv_region ember_kv_region_at(const ember_kv_cache *c,
                                   const int32_t *prompt, int n, int pos) {
    if (!c || !prompt || pos < 0 || pos >= n) return EMBER_KV_REGION_NONE;
    // 以 pos 之前（不含 pos）最後一個角色標記判定所在區塊。
    int last_user = -1, last_asst = -1;
    for (int i = 0; i < pos; i++) {
        if (prompt[i] == c->user_tok) last_user = i;
        else if (prompt[i] == c->assistant_tok) last_asst = i;
    }
    if (last_user < 0 && last_asst < 0) return EMBER_KV_REGION_SYSTEM;
    if (last_asst > last_user) return EMBER_KV_REGION_ASSISTANT;
    // User 區塊：若區塊內（User 之後、pos 之前）出現 <tool_result> 序列則為 TOOL。
    const int m = c->n_tool_open_ids;
    if (m > 0) {
        for (int i = last_user + 1; i <= pos - m; i++) {
            if (memcmp(prompt + i, c->tool_open_ids,
                       (size_t)m * sizeof(int32_t)) == 0)
                return EMBER_KV_REGION_TOOL;
        }
    }
    return EMBER_KV_REGION_USER;
}

// 共用掃描：每個 entry 只逐 token 比對一次，同時得到 LCP 診斷與
// 「完整前綴」命中（LCP == entry 長度即為前綴）。回傳命中的 entry index。
static int scan_entries(const ember_kv_cache *c, const int32_t *prompt, int n,
                        ember_kv_diag *out) {
    ember_kv_diag local;
    ember_kv_diag *d = out ? out : &local;
    memset(d, 0, sizeof(*d));
    d->best_lcp_slot = -1;
    d->diverge_pos = -1;
    d->sys_anchor = -1;
    if (!c || !prompt || n <= 0) return -1;
    if (out) d->sys_anchor = ember_kv_sys_anchor(c, prompt, n);
    int best = -1, best_lcp = -1;
    int hit = -1, hit_len = 0;
    for (int i = 0; i < c->n_entries; i++) {
        const ember_kv_entry *e = &c->entries[i];
        if (!e->ids || e->len <= 0) continue;
        d->n_entries++;
        const int lim = e->len < n ? e->len : n;
        int k = 0;
        while (k < lim && e->ids[k] == prompt[k]) k++;
        if (k == e->len && e->len > hit_len) {   // 完整前綴命中
            hit = i;
            hit_len = e->len;
        }
        if (!out) continue;
        // 同 LCP 時偏好較短（完全是前綴）的 entry。
        if (k > best_lcp ||
            (k == best_lcp && best >= 0 && e->len < c->entries[best].len)) {
            best = i;
            best_lcp = k;
        }
        if (d->sys_anchor > 0 && e->len == d->sys_anchor && k == e->len) {
            d->anchor_ram_hit = true;
            if (e->anchor) d->anchor_protected = true;
        }
    }
    if (out && best >= 0) {
        d->best_lcp = best_lcp;
        d->best_lcp_len = c->entries[best].len;
        d->best_lcp_slot = c->entries[best].slot;
        if (best_lcp < c->entries[best].len) {
            d->diverge_pos = best_lcp;
            d->diverge_region = ember_kv_region_at(c, prompt, n, best_lcp);
        }
    }
    return hit;
}

void ember_kv_diagnose(const ember_kv_cache *c, const int32_t *prompt, int n,
                       ember_kv_diag *out) {
    if (!out) return;
    (void)scan_entries(c, prompt, n, out);
}

void ember_kv_lookup_diag(ember_kv_cache *c, const int32_t *prompt, int n,
                          int *slot_out, int *len_out, ember_kv_diag *diag) {
    if (!slot_out || !len_out) return;
    *slot_out = -1;
    *len_out = 0;
    if (!c || n < 0 || (n > 0 && !prompt)) {
        if (diag) scan_entries(NULL, NULL, 0, diag);
        return;
    }
    int hit = scan_entries(c, prompt, n, diag);
    if (hit >= 0) {
        c->entries[hit].lru = ++c->lru_counter;
        *slot_out = c->entries[hit].slot;
        *len_out = c->entries[hit].len;
    }
}

int ember_kv_available_slots(const ember_kv_cache *c) {
    if (!c) return 0;
    int k = 0;
    for (int s = 0; s < c->cap; s++)
        if (!c->reserved[s] && c->pins[s] == 0) k++;
    return k;
}

static int plan_reserve(ember_kv_cache *c, ember_kv_evict_info *ev,
                        int avoid_a, int avoid_b) {
    int slot = ember_kv_reserve(c);
    ev->reason = c->last_evict_reason;
    ev->len = c->last_evict_len;
    ev->slot = c->last_evict_slot;
    ev->anchor = c->last_evict_anchor;
    if (slot >= 0 && (slot == avoid_a || slot == avoid_b)) {
        ember_kv_release(c, slot);   // 防禦：絕不與來源／另一個快照共用槽
        slot = -1;
    }
    return slot;
}

void ember_kv_plan_snapshots(ember_kv_cache *c, const int32_t *prompt, int n,
                             int restore_len, int restore_slot,
                             bool ladder_enabled, bool rung_supported,
                             ember_kv_snap_plan *plan) {
    if (!plan) return;
    memset(plan, 0, sizeof(*plan));
    plan->snap_cut = -1;
    plan->snap_slot = -1;
    plan->ladder_cut = -1;
    plan->ladder_slot = -1;
    plan->ladder_note = "";
    if (!c || !prompt || n <= 0) return;
    plan->available = ember_kv_available_slots(c);

    int cold = 0;
    int cut = ember_kv_snap_cut(c, prompt, n, &cold);
    const int anchor = ember_kv_sys_anchor(c, prompt, n);
    int rung = -1;
    if (ladder_enabled && cold && cut > 0 && n > cut && anchor > 0) {
        if (restore_len >= cut) {
            // 冷錨點已被還原的前綴覆蓋：一槽直接存完整 prompt，不損失錨點。
            cut = n;
            cold = 0;
            plan->promoted = true;
        } else if (!rung_supported) {
            plan->ladder_note = "rung_unsupported";
        } else if (plan->available < 2) {
            plan->ladder_note = "single_slot";
        } else {
            rung = ember_kv_ladder_cut(c, prompt, n, restore_len, n);
            if (rung > 0) {
                cut = n;
                cold = 0;
                plan->promoted = true;
            } else {
                plan->ladder_note = "no_rung";
            }
        }
    } else if (ladder_enabled && !cold && cut > restore_len) {
        // 暖提示詞：還原長度未覆蓋錨點時，另外加一個 rung（需兩槽）。
        int want = ember_kv_ladder_cut(c, prompt, n, restore_len, cut);
        if (want > 0) {
            if (!rung_supported) plan->ladder_note = "rung_unsupported";
            else if (plan->available < 2) plan->ladder_note = "single_slot";
            else rung = want;
        }
    }

    if (cut > restore_len && cut > 0 && cut <= n) {
        plan->snap_slot = plan_reserve(c, &plan->evict[0], restore_slot, -1);
        if (plan->snap_slot >= 0) {
            plan->snap_cut = cut;
            plan->snap_cold = cold != 0;
            plan->snap_is_sys_anchor = cut == anchor;
        }
    }
    if (rung > 0 && plan->snap_slot >= 0) {
        plan->ladder_slot = plan_reserve(c, &plan->evict[1], restore_slot,
                                         plan->snap_slot);
        if (plan->ladder_slot >= 0) plan->ladder_cut = rung;
        else plan->ladder_note = "reserve_failed";
    }
}
