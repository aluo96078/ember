#include <math.h>
#include <stdio.h>

#include "../src/backend/validate_logits.h"

static int g_pass = 0, g_fail = 0;
#define CHECK(c, m) do { if (c) g_pass++; else { g_fail++; printf("  FAIL: %s\n", m); } } while (0)

int main(void) {
    printf("ember validate logits tests\n");
    float a[5] = {0.1f, 2.0f, -1.0f, 0.5f, 0.25f};
    float b[5] = {0.1f, 2.0f, -1.0f, 0.5f, 0.25f};
    ember_logits_cmp r = ember_compare_logits(a, 5, b, 5);
    CHECK(r.exact && r.present && r.finite && r.argmax_eq && r.maxdiff == 0.0,
          "完全相同的 logits 判定 exact");

    // 負例：argmax 不變，但改動其他 logit → 必須判定失敗
    b[3] = 0.5001f;
    r = ember_compare_logits(a, 5, b, 5);
    CHECK(!r.exact && r.argmax_eq && r.maxdiff > 0.0,
          "argmax 不變但其他 logit 漂移 → 判定失敗");
    b[3] = 0.5f;

    r = ember_compare_logits(a, 5, b, 4);
    CHECK(!r.exact && !r.present && r.maxdiff < 0.0, "長度不同 → 失敗");
    r = ember_compare_logits(a, 0, b, 0);
    CHECK(!r.exact && !r.present, "讀取失敗（空）→ 失敗");
    r = ember_compare_logits(NULL, 5, b, 5);
    CHECK(!r.exact && !r.present, "NULL → 失敗");

    b[0] = NAN;
    float a2[5] = {NAN, 2.0f, -1.0f, 0.5f, 0.25f};
    r = ember_compare_logits(a2, 5, b, 5);
    CHECK(!r.exact && !r.finite, "NaN（即使兩邊相同）→ 失敗");
    b[0] = INFINITY;
    r = ember_compare_logits(a, 5, b, 5);
    CHECK(!r.exact && !r.finite, "Inf → 失敗");

    printf("──────────────────────────────\n  %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
