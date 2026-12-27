## Why

近鄰投票能指出外觀相似但標籤不同的樣本。覆核人員也需要另一種線索，了解從其他影像學到的分類規律是否支持目前標籤。LV 已有高維特徵、物件身分及本機覆核紀錄，可在同一畫面增加這個選項。

## What Changes

- 在 React 與 NativeApp 的「疑似標錯」提供「本機模型輔助」入口。預設維持近鄰模式。使用者按下「開始訓練」後，LV 在本機自動完成三折訓練、預測與排序。
- 以來源影像內容分組做折外預測（out-of-fold，OOF）。每筆分數來自訓練時未看過該影像組的分類器。保護驗證集和測試集，對資料不足或分割不明的情況提供可操作的說明。
- 顯示原標籤品質分數、建議類別及其模型分數，保留原圖、目標框、近鄰證據、進度與人工決定。使用者可切回近鄰，已儲存決定共用，模型不自動改標。
- 記錄每次決定採用的建議來源、排名版本與相關分數。延伸既有覆核歷史與匯出，防止過期排名寫入。

## Capabilities

### New Capabilities

- `cleanlab-model-assisted-review` — 本機分組訓練、折外標籤品質排序、切換建議來源及追溯人工決定。

### Modified Capabilities

既有近鄰排序、人工決定與資料集匯出的預設行為維持相容。本變更新增的約束適用於選用模型輔助的流程。

## Impact

先依 [四階段交接指引](../../cleanlab-handoff.md) 確認前三階段的資料契約。重用 `scripts/react_web_shell.py`、`scripts/cleanlab_review_store.py`、React 標註品質與 CleanLab 工作區，使用 `requirements.txt` 已列出的 scikit-learn。僅在使用者啟動後消耗本機 CPU 與記憶體。

本版為 LV 自有的線性分類器與折外分數。範圍不包含串接 Cleanlab Studio、上傳資料、微調特徵模型、重新訓練 YOLO 偵測器、模型部署或自動套用建議。
