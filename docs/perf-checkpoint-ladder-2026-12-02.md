# Checkpoint 階梯與 kv reuse 診斷（2026-12-02）

分支：`perf/checkpoint-ladder-and-diag`（基底 `51c3076` v2026.8.24）

## 1. 問題

DeepSeek-V4 的快照（`DeepSeek4Snapshot`）除了只會往後追加的 `comp_kv` /
`index_comp_kv` 列之外，還包含 128 列的 `raw_kv` SWA 環形緩衝、
`attn/indexer_compressor` 滾動狀態、`hc_state` 與每層 `n_comp` 計數。這些
滾動狀態**不能**從較長的快照截斷回較早的位置，否則數值會靜默出錯。

原本的 `kv_cache.c` 只在「完整前綴」相符時才命中，而每次請求只能存一個
inline 快照：

- 冷提示詞（還沒有完成的回合）只會在 System+Tools 錨點存一份；
- 暖提示詞只存完整 prompt。

所以伺服器重啟後才開始的對話（第一個請求就已經是暖的）、compaction
之後的請求，或歷史中段被改寫時，雖然和既有快照共用約 17.8k tokens 的
System+Tools 前綴，仍然只能整段冷算。

## 2. 設計

### 2.1 Checkpoint 階梯（ladder rung）

- `GenerateRequest` / `ember_gen_request` 新增 `ladder_slot` / `ladder_pos`
  （零初始化即停用，舊呼叫端不受影響），結果新增 `ladder_saved`。
- `DeepSeek4Backend::do_prefill` 在同一次 prefill 內可以保存兩個完整快照
  （主快照與 ladder rung）。每個 chunk 都會在**最近一個尚未保存的檢查點**
  截斷（沿用 `clamp_prefill_chunk`），並在該步強制計算 logits，因此每份快照
  都是自己邊界上精確的 raw-SWA／壓縮器／HC 狀態，不需要任何截斷。
- 每個 rung 都是獨立的完整快照（`comp_kv` 只存 `[0,n_comp)` 列，System+Tools
  錨點約 17.8k tokens 時，一份約數十 MB），不與其他快照共用可變狀態。
- 伺服器端（`main.c`）：還原長度沒有覆蓋 System+Tools 錨點（第一個
  `<｜User｜>` 標記的位置）時，`ember_kv_ladder_cut()` 會要求一個 rung。
  只有後端回報 `ladder_saved` 才發佈邏輯前綴；磁碟副本以 `COLD` 原因保存。
- 啟用 ladder 時，冷提示詞的主快照改存**完整 prompt**（錨點交給 rung），
  同一對話的下一回合就能整段還原（`ember_kv_snap_cut_ladder()`）。
- RAM 淘汰：錨點 entry 標記為 `anchor`，前兩輪淘汰（葉節點 LRU、祖先 LRU）
  完全跳過，只有在沒有任何非錨點可淘汰時才會被淘汰（`anchor_lru`）。同時最多
  保護 `EMBER_KV_ANCHOR_PROTECT` 份（預設 2），超過時最舊的錨點降級。

### 2.2 kv reuse 診斷

每次產生都會多印一行（只記長度、位置與結構區域，**不印原文**）：

```
[ember] kv diag: ram_slots=5 ram_hit=1667 lcp=6600 lcp_slot=0 lcp_entry_len=11940 \
  diverge_pos=6600 region=user disk_prefix=1667 disk_probe_ms=0.5 disk_load_ms=-1.0 \
  disk_read=0 restore_src=ram anchor=1667 anchor_hit=1 anchor_protected=1 \\
  slots_avail=7 promoted=0 ladder=-1 ladder_slot=-1 ladder_note=-
```

| 欄位 | 意義 |
|---|---|
| `ram_hit` | RAM 前綴命中長度（可直接還原） |
| `lcp` / `lcp_slot` / `lcp_entry_len` | 與所有 RAM slot 的最長共同前綴，以及它來自哪個 slot、該 slot 長度 |
| `diverge_pos` | 首次分歧的 token 位置；`-1` 表示該 slot 完全是前綴 |
| `region` | 分歧點所在區塊：`system` / `user` / `tool`（User 區內 `<tool_result>`）/ `assistant` |
| `disk_prefix` / `disk_probe_ms` | 磁碟快取最長可用前綴與查詢耗時 |
| `disk_load_ms` / `disk_read` | 磁碟快照載入耗時（`-1` = 沒有載入）與是否成功讀入 |
| `restore_src` | 實際採用的還原來源（`ram`/`disk`/`none`；磁碟需 metadata commit＋pin 都成功才算） |
| `anchor` / `anchor_hit` / `anchor_protected` | 錨點位置、是否有可還原的錨點命中、該 RAM 錨點是否受淘汰保護（兩者分開回報） |
| `slots_avail` / `promoted` | 規劃當下可取得的槽數、冷提示詞是否升級為完整 prompt 快照 |
| `ladder` / `ladder_slot` / `ladder_note` | 本次 rung 與未排定原因（`rung_unsupported`、`single_slot`…） |

淘汰時另印：

```
[ember] kv evict: purpose=prompt_snapshot slot=3 len=45603 reason=leaf_lru
```

磁碟快取只保存 token hash，不保存 token id，所以磁碟端只能回報「最長可用
前綴」，無法低成本算出真正的 LCP。

### 2.3 環境變數

| 變數 | 預設 | 說明 |
|---|---|---|
| `EMBER_KV_LADDER` | `1` | `0` 停用階梯，回到原本的切點行為 |
| `EMBER_KV_ANCHOR_PROTECT` | `2` | 同時保護的錨點數；`0` = 不保護 |
| `EMBER_VALIDATE_LADDER_POS` | `n/2` 取奇數 | `--validate-prompt` 的 rung 位置 |
| `EMBER_VALIDATE_SKIP_LADDER` | 未設 | 設為非 0 時略過 ladder 驗證 |
| `EMBER_VALIDATE_CONFIGURED_PREFILL` | 未設 | 驗證器改用設定的 prefill 模式（如 sparse），而非 exact |
| `EMBER_VALIDATE_LADDER_PERTURB` | 未設 | 負例自測：改動一個非 argmax logit，驗證器必須判定失敗 |

注意：`compose.yaml` 只會轉送列出的變數，若要在容器中調整，必須寫進
`compose.override.yaml`。

## 3. 驗證

- `test_kv_cache`：94 項通過（新增：相同前綴命中、中段單 token 分歧退回最近
  檢查點、20 輪淘汰壓力下錨點仍在、compaction 後命中錨點、錨點上限降級與
  最後手段淘汰、冷提示詞升級為完整快照）。整套 ctest 47/47 通過
  （`release_changelog` 在沒有 git 的建置容器中無法執行，與本變更無關）。
- `--validate-prompt`（`--ds4-prefill exact`，1285 tokens，rung=643）：
  AR／還原 DSpark／新 DSpark／磁碟往返全部 token 一致；從 rung 還原再 replay
  與同切分冷算的 prompt logits **位元一致**（maxdiff=0），與不切分的
  baseline 也是 maxdiff=0。
- 伺服器端對端（sparse prefill、含 tools 的合成請求）：
  - 新對話：`restored=1667`（錨點）；
  - 同對話下一回合：`restored=11940/11956`（原本只會還原錨點 1667）；
  - compaction 型請求：命中錨點；
  - 第一個 user 訊息中段改 1 個字元：診斷顯示 `lcp=6600 region=user`，
    安全退回錨點。

## 4. 已知限制與後續

- 目前只有 System+Tools 錨點一個 rung。回合邊界 rung（例如上一個完成回合）
  可以用同一機制加入，但每個 rung 都會占用一個 RAM slot 與一次 D2H 複製，
  建議先用 `kv diag` 收集實際分歧分布再決定。
- 不含 tools 的一般聊天，下一回合會把前一個 assistant 回合渲染成
  `</think>…`，和本回合結尾的 `<think>` 不同，所以完整 prompt 快照在下一回合
  只能用到 `n-1` 個 token（原本就有的行為；錨點仍可用）。
- resident continuous batching 路徑會忽略 rung（`ladder_saved=false`，slot 會被釋放）。

## 5. Codex review 修正（9081b67、4123f81）

- 主快照與 rung 在同一個 `state_lock` 臨界區內由 `ember_kv_plan_snapshots()`
  規劃並 reserve。冷提示詞只有在「生成路徑支援 rung（非 resident batching，
  `ember_backend_supports_ladder()`）且確定可取得兩槽」時才升級；否則保留原本
  單槽 COLD 錨點，不會為拿不到的 rung 先淘汰有效 entry。
- 早期 rung 不帶 DSpark 特徵列；還原後若 window 會是「非空但殘缺」，該請求改走
  target-only AR（`deepseek4_spec_window.h`，log：`[ds4-spec] restored feature
  window incomplete ... -> target-only AR`）。
- `--validate-prompt` 的總判定納入 logits 位元一致（`validate_logits.h`）與
  「早期 rung + 短且不同 suffix」DSpark 腿。
- 在 sparse 模式（`EMBER_VALIDATE_CONFIGURED_PREFILL=1`）下，rung replay 與同切分
  冷算仍位元一致，但與「不切分」的冷算 logits 會不同（maxdiff 約 2～3）：近似
  prefill 的 chunk 切點本來就會影響數值（既有 inline 快照的切點也一樣）。另外
  既有的「新跑 DSpark」腿在 sparse 下與 AR baseline 不一致（第 17～21 個 token），
  該腿不經過 ladder 程式碼，屬既有行為。
