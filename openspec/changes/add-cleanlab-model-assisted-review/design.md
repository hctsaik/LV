## Context

開始前先看 [交接指引](../../cleanlab-handoff.md)。本階段依賴前三階段交付的快照、完整清單、證據、版本化決定、批次與匯出。先確認它們實際使用的函式及欄位。下文標示「新增」的名稱為實作目標。

| 切入點 | 實作方式 |
| --- | --- |
| `scripts/react_visualize.py`、`scripts/visualize_embeddings.py` | 讀取與 `records` 同序的原圖雜湊、split、label、分析單位及高維特徵。物件模式的特徵來自框，分組用完整原圖。 |
| `scripts/probe_eval.py::train_probe`、`scripts/object_eval.py::neighbor_confusion` | 可參考前者的分類器設定。它的單次隨機切分無法提供全體折外分數。後者繼續提供近鄰證據。 |
| 新增 `scripts/cleanlab_model_assisted.py` | 純函式處理資格、分組、擬合、機率欄位對齊、排名與摘要，無網路或 SQLite 寫入。 |
| `scripts/react_web_shell.py` | 參考 `create_class_similarity_job` 的本機背景工作。重用 `app.state.raw_embeddings[run_id][model_id]`、`review_identity`、既有錯誤格式和鎖。 |
| `scripts/cleanlab_review_store.py` 與第三階段匯出程式 | 沿用同一覆核庫與 revision，遷移現存資料，只追加決定時的建議證據。 |
| `web/src/api.ts`、`LabelQualityWorkspace.tsx`、`CleanLabWorkspace.tsx` | 補齊型別、狀態、模式選擇與模型分數。共用原圖、框、篩選、快捷鍵和離開提示。 |

## Decisions

### 1. 明確定義可用資料

1. 以目前 run 的有效標籤與高維特徵為固定輸入。只有查詢覆核結果或匯出時才合併人工決定。既有覆核紀錄不參與本次訓練，畫面說明「依本次分析標籤評分」。如要使用修正版，先匯出新版並重新分析。不得使用散點圖投影、篩選結果、近鄰排名或暫存草稿作訓練資料。
2. 支援 Image Classifier 整圖與 Object Detector 物件級的單一類別。偵測資料整圖可能是 `mix` 或 `unknown`，本階段不開放，提示改用物件級。驗證每列可對應唯一 `record_id` 及有效原圖雜湊。特徵矩陣須為 N×D、N 等於紀錄數、D > 0，納入評分的向量要有限且非零，標籤不可空白。錯誤時報出筆數與原因。
3. split 去空白並轉小寫。若有 `train/training`，只包含這些列，排除 `val/valid/validation/test/testing` 及其他分割。凡出現在排除列的原圖 SHA-256，所有相同內容的訓練列也排除。若沒有 train，只有在整批為單一未辨識名稱（含全空白）時可指定 `confirmed_unsplit`，並須先在畫面確認「這批資料不含保留的驗證或測試資料」。含已識別保留集或多個未辨識名稱時禁止此選項。後端同樣驗證。
4. 用合格列實際出現的類別建立模型欄位順序。至少兩類，每類至少三個不同原圖 SHA-256。分組只依內容雜湊，保存決定仍依 `record_id`。一張圖含多類時，每類可各計一組，整張圖所有物件必須一起進出某折。標籤表合法但訓練沒有的類別仍可人工改標，不產生該類的模型分數。

### 2. 固定三折演算法 v1

1. 依 `record_id` 升冪排列合格列，保留回到 run index 的映射。每列做 L2 正規化。利用既有 scikit-learn 的 `StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)` 建立折，groups 使用原圖 SHA-256。檢查每折評分端非空、訓練端含全部合格類別、兩端 group 交集為空，全部合格列恰好各評一次。任何檢查失敗都停止。
2. 每折分別建立 `LogisticRegression(solver="lbfgs", C=1.0, max_iter=1000, random_state=42)`，只對該折訓練列呼叫 `fit`，只對留出的列呼叫 `predict_proba`。按 `classes_` 映射回固定類別順序，不以 YOLO 數字 ID 當矩陣欄號。若不收斂、出現非有限數、超出 [0,1] 或機率列總和偏離 1 超過 1e-6，整個工作失敗。只保留必要的逐筆分數及排名，不儲存可部署模型。
3. 每筆 `label_quality=P(目前類別)`，`suggested_score=max(P)`。若最高分唯一（前兩名差大於 1e-8）、超過 0.5 且最高類別不同於目前類別，才納入模型候選。以未四捨五入的 `(label_quality, record_id)` 升冪排列，分頁與第二階段一致。儲存及篩選不得重排原始名次。
4. `ranking_id` 為伺服器端產生的穩定 SHA-256。雜湊輸入包含算法版本、套件版本、scope、snapshot、特徵模型、按紀錄 ID 排序的特徵摘要、三折指派及結果摘要。數值採固定序列化，記錄採固定順序，排除時間和 job ID。另以 `run_id` 驗證有效作用域。同一 run 及模型只保留最新成功的 OOF 排名。相同結果可共用版本，不同版本使先前預覽失效。工作與排名限記憶體內，換 run 或 worker 後須重算。

### 3. API 與狀態

下表路徑以 `/api/v1/runs/{run_id}/cleanlab` 為前綴。新增工作 API。既有快照可由候選 GET 取得，候選總數為零也要回傳快照。查詢資格不得擬合模型。

| 請求 | 契約 |
| --- | --- |
| `POST /model-jobs` | `{model_id,snapshot_id,scope}`，scope 為 `train_only` 或 `confirmed_unsplit`。使用既有 run 資訊顯示確認選項。202 回 `job_id,run_id,state`。 |
| `GET /model-jobs/{job_id}` | 200 回 `job_id,run_id,model_id,snapshot_id,state,completed_folds,total_folds=3,error`。僅成功時回 `ranking_id,algorithm_version,scope,scored_count,excluded_by_reason,candidate_count`。排除原因至少區分非訓練列與跨分割重複列。 |
| `DELETE /model-jobs/{job_id}` | 202 請求取消。每折開始前、結束後及發布前檢查取消旗標，收到取消後不得再發布。已結束的工作回 409，未知工作回 404。 |

- 狀態為 `queued → running → completed/failed` 或 `queued/running → cancelling → cancelled`。加入既有 `has_active_job()` 互斥檢查。鎖內取得不可變工作輸入，鎖外擬合，發布前重新核對來源與當前 run 並以鎖保護狀態更新。不得清空另一模式的有效結果。啟動新工作期間停用該畫面 OOF 寫入。失敗或取消後只有先前仍驗證有效的完整排名可再使用。
- 不合法 scope 或資料不足回 422，重複啟動回 409 `JOB_ALREADY_RUNNING`，來源或排名失效回 409 `CLEANLAB_STALE_SOURCE` 或 `CLEANLAB_STALE_RANKING`。背景工作啟動後才發現的異常以 `state=failed` 與 `error={code,message,request_id}` 表示。前端分別顯示重試查詢、重新訓練或重新分析。禁止傳回檔案完整路徑、來源雜湊或向量。
- 共用 `GET /candidates`、`GET /evidence/{record_id}`、進度、`PUT /reviews/{record_id}`、`POST /batch/preview` 與 `POST /batch/commit`。加入 `ranking_source=knn|oof` 和 `ranking_id`。原 kNN 請求可省略來源，沿用第二階段的 kNN 版本規則。OOF 缺版本回 422，過期或不匹配回 409。批次可由伺服器預覽令牌綁定來源和版本。切勿先取 kNN 候選再與 OOF 相交，兩種排名可能互不重疊。
- 模型候選包含 `rank,index,record_id,record_revision,filename,obj_index,bbox,own,suggested,review,label_quality,suggested_score`，頁面另附來源和版本。TypeScript 用來源區分類型，近鄰欄位維持既有語意。OOF 模式要取得近鄰縮圖時，依該筆紀錄及模型建議的類別取第二階段證據，不要求它也在近鄰候選中。近鄰比例不得填入模型分數，近鄰投票的平票限制只適用於接受近鄰建議。統計和下一筆導覽依目前排名的完整候選集合計算。

### 4. 共用覆核、復原與匯出

- 寫入時由伺服器查核快照、紀錄、特徵模型、來源、排名版本、所見建議和 `expected_revision`。不得相信客戶端的分數。驗證通過後由排名取回建議與分數。沿用現有 `operation_id`，請求摘要涵蓋新增的來源及版本。舊 kNN 請求保留相容的重送規則。批次接受 OOF 建議在預覽和提交端均回 422，其他操作沿用第二階段最多 100 筆未審紀錄、明確選取、預覽、全有或全無的交易。
- 在目前決定及歷史紀錄增加 `ranking_source`、`ranking_id`（若已存在則重用）、`label_quality`、`suggested_score`、`algorithm_version`。遷移舊列時來源預設 knn，其餘未知值為空，不捏造歷史分數。保持 `model_id` 為特徵模型。既有 `k` 欄若為 NOT NULL，OOF 列以 0 表示不適用，對外以 null 或 CSV 空欄顯示。復原時使用原歷史決定及其證據，新增 revision，撤回到未覆核時 `review=null`，保留遞增的 `record_revision`。
- 第三階段的 CSV／JSON 升為 `schema_version=2`，保留原欄位順序，末尾依序追加 `ranking_source,ranking_id,label_quality,suggested_score,algorithm_version`，匯出決定時採用當時證據。未覆核列的新增欄位均為空。版本計算納入新 schema 和已儲存的證據，單純重新評分不改變匯出版本。舊快照、非當前候選及留待紀錄沿用第三階段規則。YOLO 副本僅依人工決定變更，未接受的模型建議不產生差異。

### 5. 可直接照做的畫面流程

1. 「疑似標錯」上方放「近鄰」「本機模型輔助」選項，位置在候選非空判斷之外。先顯示資料用途、訓練範圍及「開始訓練」。採用 `useUiLanguage`，中英文均可操作。
2. 工作中每秒查一次狀態，顯示完成折數、取消按鈕，遇到查詢錯誤只重查同一 job。切換模式、模型或離開時停止舊輪詢，忽略晚到的回應。回到相同工作可接續查詢。工作完成後按「檢視模型候選」載入專屬排名。訓練失敗可重試或回到近鄰。
3. 詳情顯示「原標籤品質 0.12」「建議 B，模型分數 0.88」「分數越低，模型對原標籤的支持越弱。僅供排序參考，並非標錯機率。」另列近鄰證據和歷史決定。來源、特徵模型、排名版本或建議有變時，保留已存摘要，清除可直接提交的接受選項，必須重新明確決定。保存草稿的離開提示涵蓋切換模式。持續使用同一筆原圖、框與可聚焦控制項。
