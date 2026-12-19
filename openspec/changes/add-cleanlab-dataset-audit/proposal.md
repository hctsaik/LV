## Why
既有標籤排名無法呈現沒有框的原圖。模型與原標籤相異的比例也不能直接代表標錯率。

## What Changes
- 在 CleanLab 新增資料品質檢查，整合預測比對、重複影像與跨分割檢查。
- 以原圖和現有框送標並回讀修正副本。
- 統計已確認決定、比較候選命中率並允許用已修正類別重評。

## Impact
- Affected specs: cleanlab-dataset-audit
- Affected code: scripts, web/src, tests
- 不自動覆寫來源檔案，原有四階段行為保留。
