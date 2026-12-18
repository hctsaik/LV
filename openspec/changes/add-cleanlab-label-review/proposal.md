## Why

LV 已能依高維特徵近鄰找出疑似標錯，但使用者目前要離開候選清單才能看細節，也無法在清單內記下覆核決定。加入 **CleanLab 標籤覆核**，讓使用者依既有排序連續看圖、判斷並續做。

## What Changes

- 在 LV 資料探索的「類別混淆與疑似標錯 → 疑似標錯」加入 CleanLab 入口。可從指定候選進入，按既有順序逐筆導覽並返回清單。
- 顯示原圖、目前類別、建議類別與近鄰比例。物件分析在原圖上標示當前候選的目標框。
- 提供「接受建議」「保留原標籤」「改標」「留待覆核」。明確儲存後顯示結果。使用者可開回同一筆並改變決定。
- 將決定保存到 LV 本機覆核紀錄，於同一來源快照重新分析後恢復。來源影像與標註採唯讀方式使用。
- 初版以現有 LV 近鄰分析和人工覆核為範圍。整合目標是目前 React 工作區及 NativeApp 承載的同一工作區。
- 第一階段收尾包含公開資料去識別、同一分析套用標註回饋後的快取一致性、跨模型重新確認與離開前的草稿保護。依 [tasks.md](tasks.md) 的 4.3 和第 5 節補齊實際驗收。後續擴充另見[四階段交接指引](../../cleanlab-handoff.md)。

## Capabilities

### New Capabilities

- `cleanlab-label-review` — 從既有疑似標錯結果逐筆檢視證據、保存人工決定與接續覆核。

### Modified Capabilities

此儲存庫首次使用 OpenSpec 記錄這項能力。既有標註品質功能的相容性透過驗收案例覆蓋。

## Impact

- React 資料探索與標註品質頁新增入口及覆核畫面。Python 本機 API 新增候選分頁及覆核讀寫端點。
- 本機應用資料目錄新增覆核資料庫。Source snapshot、物件身分、版本衝突及錯誤狀態由本機後端管理。
- 畫面流程參考 Cleanlab Studio 的排序清單與逐筆 Resolver。使用 LV 的畫面元件、文字與互動。 [Cleanlab Studio 快速入門](https://help.cleanlab.ai/studio/quickstart/web/) · [Resolver](https://help.cleanlab.ai/studio/concepts/resolver/)
