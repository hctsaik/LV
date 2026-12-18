## Why

現在使用者可以儲存覆核決定，但 LV 的收集清單匯出不會套用這些決定。若同一張圖有兩個物件，僅靠檔名也無法安全地改對物件。使用者需要先核對改動，再取得一份可重跑資料探索的資料集。

## What Changes

- 在「疑似標錯」與 CleanLab 加入「預覽與匯出」。清單涵蓋同一來源快照的所有分析紀錄，即使目前模型已無候選，仍可查閱及下載 CSV、JSON。
- 提供修正版 YOLO 偵測資料集 ZIP，逐框套用已確認的決定，保留分割、類別 ID、未修改的資料及負樣本。以版本清單記錄來源、改動與檔案雜湊。
- 預覽後若資料或覆核版本改變，要求重新預覽。全部輸出經本機下載，原始檔與覆核庫維持唯讀。

## Capabilities

### New Capabilities

- `cleanlab-cleanset-export` — 檢視完整覆核結果、下載報表與另存可追溯的 YOLO 修正版。

### Modified Capabilities

無。沿用前兩階段的快照、物件識別與覆核決定契約。

## Impact

依賴 `add-cleanlab-label-review` 和 `enhance-cleanlab-review-workspace`。涉及 Visualize 私有來源清單、CleanLab 本機 API、React / NativeApp 與自動化驗收。既有收集清單、標註回饋及來源檔案不會隨匯出變更。此階段不做格式轉換、框線編輯或重新訓練。交接順序見 [總指引](../../cleanlab-handoff.md)。
