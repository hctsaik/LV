## Why
在 COCO 前 50 筆影像初核中，尚未確認需要改標的樣本。若只看單一模型選出的近鄰類別，平票、稀有類別和常見背景都可能把正確標籤推到前面。

## What Changes
- 在近鄰清單新增可獨立開關的多模型共識和分類別自動門檻，預設維持原始排名。0.2.8 起兩種排序都保留全部候選，達到門檻者優先。
- 逐筆顯示各模型建議、近鄰支持率和門檻。優先清單沿用原圖、人工決定、歷史和匯出。
- 用原始實圖和已知錯標副本分開驗收。記錄遺漏的錯標及固定覆核筆數下的表現。

## Impact
- Affected specs: cleanlab-review-priority
- Affected code: CleanLab ranking, FastAPI, React review workspace, tests
