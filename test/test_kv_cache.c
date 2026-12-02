#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/model/kv_cache.h"

static int g_pass = 0, g_fail = 0;
#define CHECK(c, m) do { if (c) g_pass++; else { g_fail++; printf("  FAIL: %s\n", m); } } while (0)

// marker ids: user=1, assistant=2, eos=3
#define U 1
#define A 2
#define E 3

static void test_longest_prefix(void) {
    ember_kv_cache c;
    ember_kv_init(&c, 32, U, A, E);
    c.anchor_min = 2;  // small for tests
    int32_t p1[] = {U, 10, 11, 12, A, 20};       // 6 tokens
    int slot = ember_kv_reserve(&c);
    ember_kv_commit(&c, slot, p1, 4);            // cache prefix [U,10,11,12]

    // a longer prompt extending that prefix → hit at len 4
    int32_t p2[] = {U, 10, 11, 12, A, 20, E, U, 30};
    int s, len;
    ember_kv_lookup(&c, p2, 9, &s, &len);
    CHECK(s == slot && len == 4, "longest-prefix hit reuses the cached slot");

    // a divergent prompt → no hit
    int32_t p3[] = {U, 99};
    ember_kv_lookup(&c, p3, 2, &s, &len);
    CHECK(s == -1 && len == 0, "divergent prompt: no hit");
    ember_kv_free(&c);
}

static void test_anchor_cut(void) {
    ember_kv_cache c;
    ember_kv_init(&c, 32, U, A, E);
    c.anchor_min = 3;
    // system scaffolding then first user question, no assistant yet (cold turn 1)
    // [U(0) s s s U(4) q q]  → anchor = last user before first assistant = idx 4
    int32_t p[] = {U, 100, 101, 102, U, 200, 201};
    int is_anchor = -1;
    int cut = ember_kv_snap_cut(&c, p, 7, &is_anchor);
    CHECK(cut == 4, "anchor = last user marker before first assistant");
    CHECK(is_anchor == 1, "cold-prompt anchor cut is flagged (reason=COLD)");
    ember_kv_free(&c);
}

static void test_turn_boundary_cut(void) {
    ember_kv_cache c;
    ember_kv_init(&c, 32, U, A, E);
    // [U q A a E U q2 A a2 E U q3]  boundaries after each E→role
    // eos at idx 4 → role U at 5 → cut 6 ; eos at idx 10 → role U at 11 → cut 12
    int32_t p[] = {U,10,A,20,E, U,11,A,21,E, U,12};  // 12 tokens
    int is_anchor = -1;
    int cut = ember_kv_snap_cut(&c, p, 12, &is_anchor);
    // Two boundaries exist (cut 6 and cut 11), but once ANY completed exchange
    // is present the cut is the whole prompt. Stopping at cut 11 leaves the
    // turn currently being answered — its tool result and the reply about to be
    // generated — outside the snapshot, so the next turn re-prefills that whole
    // exchange. Measured against a growing agent conversation that was a
    // constant 11,468-token re-prefill per turn while only 5,759 tokens were
    // added. [0,n) stays a valid prefix of the next prompt because the trailing
    // generation prompt is re-rendered verbatim.
    CHECK(cut == 12, "snap at the full prompt, not the last turn boundary");
    CHECK(is_anchor == 0, "completed-boundary cut is not a cold anchor (reason=NORMAL)");
    ember_kv_free(&c);
}

static void test_recent_turn_boundary_cut(void) {
    ember_kv_cache c;
    ember_kv_init(&c, 32, U, A, E);

    // More boundaries than the internal 16-entry scratch buffer. Every E,U
    // pair contributes a cut; the newest cuts are 39 and 41, so the requested
    // last boundary is 41. The old first-16 scan returned 31 and stopped
    // advancing forever after a long conversation crossed 16 turns.
    int32_t p[41];
    p[0] = U;
    for (int turn = 0; turn < 20; turn++) {
        p[1 + turn * 2] = E;
        p[2 + turn * 2] = U;
    }
    int is_anchor = -1;
    int cut = ember_kv_snap_cut(&c, p, 41, &is_anchor);
    CHECK(cut == 41,
          "snapshot frontier follows the most recent turns after 16 boundaries");
    CHECK(is_anchor == 0,
          "recent completed-boundary cut is not a cold anchor");
    ember_kv_free(&c);
}

static void test_lru_eviction(void) {
    ember_kv_cache c;
    ember_kv_init(&c, 2, U, A, E);  // only 2 slots
    int32_t a[] = {U, 1};
    int32_t b[] = {U, 2};
    int32_t d[] = {U, 3};
    int s;
    s = ember_kv_reserve(&c); ember_kv_commit(&c, s, a, 2);
    s = ember_kv_reserve(&c); ember_kv_commit(&c, s, b, 2);
    // touch 'a' so 'b' is LRU
    int slot, len; ember_kv_lookup(&c, a, 2, &slot, &len);
    // reserve a third → must evict (prefer LRU leaf = b)
    s = ember_kv_reserve(&c); ember_kv_commit(&c, s, d, 2);
    // 'a' should still be present, 'b' evicted
    ember_kv_lookup(&c, a, 2, &slot, &len);
    CHECK(slot >= 0 && len == 2, "recently-used entry survives eviction");
    ember_kv_lookup(&c, b, 2, &slot, &len);
    CHECK(slot == -1, "LRU entry evicted at capacity");
    CHECK(c.n_entries == 2, "cache stays within capacity");
    ember_kv_free(&c);
}

static void test_disabled_and_invalid_cache(void) {
    ember_kv_cache c;
    ember_kv_init(&c, 0, U, A, E);
    int32_t p[] = {U, 1};
    CHECK(ember_kv_reserve(&c) == -1,
          "zero-capacity cache does not manufacture a slot");
    CHECK(!ember_kv_commit(&c, 0, p, 2),
          "zero-capacity cache rejects commits");
    CHECK(c.n_entries == 0, "invalid commit cannot create an entry");
    ember_kv_free(&c);
}

static void test_inflight_slot_lifecycle(void) {
    ember_kv_cache c;
    ember_kv_init(&c, 2, U, A, E);
    int32_t a[] = {U, 1};
    int32_t b[] = {U, 2};
    int s0 = ember_kv_reserve(&c);
    int s1 = ember_kv_reserve(&c);
    CHECK(s0 >= 0 && s1 >= 0 && s0 != s1,
          "concurrent reservations receive distinct physical slots");
    CHECK(ember_kv_reserve(&c) == -1,
          "all in-flight slots apply backpressure");
    ember_kv_release(&c, s1);
    CHECK(ember_kv_commit(&c, s0, a, 2),
          "reserved slot can be committed");
    CHECK(ember_kv_commit(&c, s1, b, 2),
          "released slot remains usable");

    int slot = -1, len = 0;
    ember_kv_lookup(&c, a, 2, &slot, &len);
    CHECK(slot == s0 && ember_kv_pin(&c, slot),
          "restore target can be pinned");
    int replacement = ember_kv_reserve(&c);
    CHECK(replacement == s1,
          "pinned restore target cannot be evicted");
    ember_kv_release(&c, replacement);
    ember_kv_unpin(&c, s0);
    replacement = ember_kv_reserve(&c);
    CHECK(replacement >= 0,
          "unpin makes a restore slot evictable again");
    ember_kv_release(&c, replacement);
    ember_kv_free(&c);
}

// ── Checkpoint ladder / LCP 診斷 ────────────────────────────────────────
// 模擬結構：[S S S S S S | U q q A a a E | U T T r r A b E | U q3 A]
//   S = system+tools（6 tokens），T T = <tool_result> 開頭序列（測試用 50,51）
#define T0 50
#define T1 51
static int build_conv(int32_t *p) {
    int n = 0;
    for (int i = 0; i < 6; i++) p[n++] = 100 + i;           // system+tools
    p[n++] = U; p[n++] = 200; p[n++] = 201;                  // user q
    p[n++] = A; p[n++] = 300; p[n++] = 301; p[n++] = E;      // assistant a
    p[n++] = U; p[n++] = T0; p[n++] = T1; p[n++] = 400; p[n++] = 401;  // tool result
    p[n++] = A; p[n++] = 302; p[n++] = E;
    p[n++] = U; p[n++] = 202; p[n++] = A;                    // gen prompt
    return n;
}

static void test_sys_anchor_and_ladder_cut(void) {
    ember_kv_cache c;
    ember_kv_init(&c, 8, U, A, E);
    c.anchor_min = 4;
    int32_t p[64];
    int n = build_conv(p);
    CHECK(ember_kv_sys_anchor(&c, p, n) == 6,
          "System+Tools 錨點 = 第一個 User 標記的位置");
    // 冷請求、沒有還原、主快照在完整 prompt → 需要錨點階梯
    CHECK(ember_kv_ladder_cut(&c, p, n, 0, n) == 6,
          "冷請求在錨點處加一個階梯檢查點");
    CHECK(ember_kv_ladder_cut(&c, p, n, 0, -1) == 6,
          "沒有主快照時仍保存錨點");
    CHECK(ember_kv_ladder_cut(&c, p, n, 6, n) == -1,
          "還原長度已覆蓋錨點 → 不重複保存");
    CHECK(ember_kv_ladder_cut(&c, p, n, 30, n) == -1,
          "暖請求（長前綴命中）不加階梯");
    CHECK(ember_kv_ladder_cut(&c, p, n, 0, 6) == -1,
          "主快照本身就是錨點 → 不需要額外階梯");
    c.anchor_min = 7;
    CHECK(ember_kv_sys_anchor(&c, p, n) == -1,
          "System 區太短（< anchor_min）不建立錨點");
    int32_t odd[] = {100, A, 1, U, 2};
    c.anchor_min = 1;
    CHECK(ember_kv_sys_anchor(&c, odd, 5) == -1,
          "User 之前先出現 Assistant 的非標準結構不建錨點");
    ember_kv_free(&c);
}

static void test_lcp_diag_identical_and_region(void) {
    ember_kv_cache c;
    ember_kv_init(&c, 8, U, A, E);
    c.anchor_min = 4;
    int32_t tool_open[] = {T0, T1};
    ember_kv_set_tool_open(&c, tool_open, 2);
    int32_t p[64];
    int n = build_conv(p);
    int s = ember_kv_reserve(&c);
    CHECK(ember_kv_commit(&c, s, p, n), "commit full conversation");

    ember_kv_diag d;
    ember_kv_diagnose(&c, p, n, &d);
    CHECK(d.n_entries == 1 && d.best_lcp == n && d.diverge_pos == -1 &&
          d.diverge_region == EMBER_KV_REGION_NONE,
          "相同前綴：LCP = 全長，沒有分歧點");

    // 單一 token 在 tool_result 中分歧（位置 17 = 401）
    int32_t q[64];
    memcpy(q, p, sizeof(int32_t) * (size_t)n);
    q[17] = 999;
    ember_kv_diagnose(&c, q, n, &d);
    CHECK(d.best_lcp == 17 && d.diverge_pos == 17 && d.best_lcp_slot == s,
          "中段單 token 分歧：diverge_pos 指向第一個不同的 token");
    CHECK(d.diverge_region == EMBER_KV_REGION_TOOL,
          "分歧點位於 tool_result 區");
    CHECK(strcmp(ember_kv_region_name(d.diverge_region), "tool") == 0,
          "region 名稱可列印");

    q[17] = p[17];
    q[2] = 999;  // system 區分歧
    ember_kv_diagnose(&c, q, n, &d);
    CHECK(d.diverge_pos == 2 && d.diverge_region == EMBER_KV_REGION_SYSTEM,
          "system 區分歧被標記為 system");

    q[2] = p[2];
    q[11] = 999;  // assistant 區（300 301 之後的 301）
    ember_kv_diagnose(&c, q, n, &d);
    CHECK(d.diverge_pos == 11 && d.diverge_region == EMBER_KV_REGION_ASSISTANT,
          "assistant 區分歧被標記為 assistant");

    q[11] = p[11];
    q[8] = 999;  // user 區
    ember_kv_diagnose(&c, q, n, &d);
    CHECK(d.diverge_pos == 8 && d.diverge_region == EMBER_KV_REGION_USER,
          "user 區分歧被標記為 user");
    ember_kv_free(&c);
}

static void test_mid_divergence_restores_nearest_checkpoint(void) {
    ember_kv_cache c;
    ember_kv_init(&c, 8, U, A, E);
    c.anchor_min = 4;
    int32_t p[64];
    int n = build_conv(p);
    int anchor = ember_kv_sys_anchor(&c, p, n);
    // 階梯：錨點 + 完整 prompt 兩個檢查點
    int sa = ember_kv_reserve(&c);
    CHECK(ember_kv_commit_ex(&c, sa, p, anchor, true), "commit 錨點 rung");
    int sf = ember_kv_reserve(&c);
    CHECK(ember_kv_commit(&c, sf, p, n), "commit 完整 prompt");

    // 中段（第二回合）單 token 分歧 → 最近的完整檢查點是錨點
    int32_t q[64];
    memcpy(q, p, sizeof(int32_t) * (size_t)n);
    q[15] = 777;
    int slot = -1, len = 0;
    ember_kv_lookup(&c, q, n, &slot, &len);
    CHECK(slot == sa && len == anchor,
          "中段分歧安全退回 LCP 之前最近的完整 checkpoint（錨點）");

    // 不會從較長快照截斷：完整 prompt entry 不可能被當成 q 的前綴
    ember_kv_diag d;
    ember_kv_diagnose(&c, q, n, &d);
    CHECK(d.best_lcp == 15 && d.best_lcp_slot == sf && d.diverge_pos == 15,
          "診斷指出最長 LCP 來自完整快照（但不可截斷使用）");
    CHECK(d.anchor_cached, "診斷回報錨點已在 RAM");

    // compaction 後：system+tools 相同，之後完全不同 → 仍命中錨點
    int32_t comp[] = {100,101,102,103,104,105, U, 900, 901, 902, A};
    ember_kv_lookup(&c, comp, 11, &slot, &len);
    CHECK(slot == sa && len == anchor, "壓縮後請求命中 System+Tools 錨點");
    ember_kv_free(&c);
}

static void test_anchor_survives_eviction_pressure(void) {
    ember_kv_cache c;
    ember_kv_init(&c, 3, U, A, E);  // 只有 3 個 slot
    c.anchor_min = 4;
    int32_t p[64];
    int n = build_conv(p);
    int anchor = ember_kv_sys_anchor(&c, p, n);
    int sa = ember_kv_reserve(&c);
    ember_kv_commit_ex(&c, sa, p, anchor, true);

    // 多輪、多個不相關的長對話（不是錨點的後代）一直塞進來
    for (int round = 0; round < 20; round++) {
        int32_t other[8] = {500 + round, 1, 2, 3, U, 7, A, round};
        int s = ember_kv_reserve(&c);
        CHECK(s >= 0, "壓力下仍能取得 slot");
        if (s >= 0) ember_kv_commit(&c, s, other, 8);
        CHECK(s != sa, "錨點 slot 不會被一般 entry 擠掉");
    }
    int slot = -1, len = 0;
    int32_t comp[] = {100,101,102,103,104,105, U, 900, A};
    ember_kv_lookup(&c, comp, 9, &slot, &len);
    CHECK(slot == sa && len == anchor, "20 輪淘汰壓力後錨點仍在");
    CHECK(c.last_evict_reason == EMBER_KV_EVICT_LEAF_LRU &&
          !c.last_evict_anchor && c.last_evict_len == 8,
          "淘汰資訊記錄被淘汰 entry 的長度與原因");
    ember_kv_free(&c);
}

static void test_anchor_cap_and_last_resort(void) {
    ember_kv_cache c;
    ember_kv_init(&c, 2, U, A, E);
    c.anchor_protect_max = 1;
    int32_t a1[] = {1, 2, 3};
    int32_t a2[] = {4, 5, 6};
    int s1 = ember_kv_reserve(&c);
    ember_kv_commit_ex(&c, s1, a1, 3, true);
    int s2 = ember_kv_reserve(&c);
    ember_kv_commit_ex(&c, s2, a2, 3, true);
    int anchors = 0;
    for (int i = 0; i < c.n_entries; i++) anchors += c.entries[i].anchor;
    CHECK(anchors == 1, "超過 anchor_protect_max 時最舊錨點降級");
    // 降級的 a1 會先被淘汰，a2 保留
    int s3 = ember_kv_reserve(&c);
    CHECK(s3 == s1 && c.last_evict_reason == EMBER_KV_EVICT_LEAF_LRU,
          "降級的舊錨點先被淘汰");
    int32_t x[] = {7, 8};
    ember_kv_commit(&c, s3, x, 2);
    // 把 x pin 住 → 唯一可淘汰的是錨點 a2（最後手段）
    CHECK(ember_kv_pin(&c, s3), "pin 一般 entry");
    int s4 = ember_kv_reserve(&c);
    CHECK(s4 == s2 && c.last_evict_reason == EMBER_KV_EVICT_ANCHOR_LRU &&
          c.last_evict_anchor,
          "只剩錨點可淘汰時才淘汰錨點（anchor_lru）");
    ember_kv_release(&c, s4);
    ember_kv_unpin(&c, s3);
    ember_kv_free(&c);
}

static void test_anchor_protection_disabled(void) {
    ember_kv_cache c;
    ember_kv_init(&c, 2, U, A, E);
    c.anchor_protect_max = 0;
    int32_t a1[] = {1, 2, 3};
    int s1 = ember_kv_reserve(&c);
    ember_kv_commit_ex(&c, s1, a1, 3, true);
    CHECK(!c.entries[0].anchor, "anchor_protect_max=0 時不標記錨點");
    ember_kv_free(&c);
}

static void test_snap_cut_ladder_promotes_cold_prompt(void) {
    ember_kv_cache c;
    ember_kv_init(&c, 8, U, A, E);
    c.anchor_min = 3;
    // 冷提示詞：[S S S S U q q A]（單回合，結尾是生成提示）
    int32_t p[] = {100, 101, 102, 103, U, 200, 201, A};
    int cold = -1;
    CHECK(ember_kv_snap_cut_ladder(&c, p, 8, false, &cold) == 4 && cold == 1,
          "停用 ladder：冷提示詞仍只存錨點（原行為）");
    CHECK(ember_kv_snap_cut_ladder(&c, p, 8, true, &cold) == 8 && cold == 0,
          "啟用 ladder：主快照改存完整 prompt");
    CHECK(ember_kv_ladder_cut(&c, p, 8, 0, 8) == 4,
          "錨點改由 ladder rung 保存");
    // 已有完成回合的暖提示詞不受影響
    int32_t w[] = {100, 101, 102, 103, U, 200, A, 300, E, U, 201, A};
    CHECK(ember_kv_snap_cut_ladder(&c, w, 12, true, &cold) == 12 && cold == 0,
          "暖提示詞切點不變（完整 prompt）");
    ember_kv_free(&c);
}

int main(void) {
    printf("ember kv_cache tests\n");
    test_longest_prefix();
    test_anchor_cut();
    test_turn_boundary_cut();
    test_recent_turn_boundary_cut();
    test_lru_eviction();
    test_disabled_and_invalid_cache();
    test_inflight_slot_lifecycle();
    test_sys_anchor_and_ladder_cut();
    test_lcp_diag_identical_and_region();
    test_mid_divergence_restores_nearest_checkpoint();
    test_anchor_survives_eviction_pressure();
    test_anchor_cap_and_last_resort();
    test_anchor_protection_disabled();
    test_snap_cut_ladder_promotes_cold_prompt();
    printf("──────────────────────────────\n  %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
