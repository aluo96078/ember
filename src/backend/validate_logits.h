// --validate-prompt 的 logits 比對判準（GPU-free，可單元測試）。
// Checkpoint ladder 的 rung replay 必須與同切分冷算的 prompt logits「位元一致」：
// 兩邊都成功讀到、長度相同、全部是有限值、且最大絕對差為 0。只看 argmax
// （或只看生成 token）會漏掉不影響 argmax 的漂移。
#ifndef EMBER_VALIDATE_LOGITS_H
#define EMBER_VALIDATE_LOGITS_H

#include <math.h>
#include <stdbool.h>
#include <stddef.h>

typedef struct {
    bool   exact;       // 判定結果
    bool   present;     // 兩邊都有資料且長度相同
    bool   finite;      // 兩邊都沒有 NaN/Inf
    bool   argmax_eq;
    double maxdiff;     // present 為 false 時為 -1
} ember_logits_cmp;

static inline ember_logits_cmp ember_compare_logits(const float *a, size_t na,
                                                    const float *b, size_t nb) {
    ember_logits_cmp r;
    r.exact = false;
    r.present = a && b && na > 0 && na == nb;
    r.finite = r.present;
    r.argmax_eq = false;
    r.maxdiff = -1.0;
    if (!r.present) return r;
    double md = 0.0;
    size_t am = 0, bm = 0;
    for (size_t i = 0; i < na; ++i) {
        if (!isfinite(a[i]) || !isfinite(b[i])) {
            r.finite = false;
            continue;
        }
        const double d = fabs((double)a[i] - (double)b[i]);
        if (d > md) md = d;
        if (a[i] > a[am]) am = i;
        if (b[i] > b[bm]) bm = i;
    }
    r.maxdiff = md;
    r.argmax_eq = am == bm;
    r.exact = r.finite && md == 0.0;
    return r;
}

#endif  // EMBER_VALIDATE_LOGITS_H
