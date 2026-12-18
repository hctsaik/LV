## Context

先讀 [跨階段交接](../../cleanlab-handoff.md)、本變更的 [需求](specs/cleanlab-cleanset-export/spec.md) 和 [任務](tasks.md)。本階段只讀前兩階段的資料。先完成報表和差異預覽，再加入 ZIP，最後串接 GUI。

| 既有入口 | 實作注意事項 |
| --- | --- |
| `scripts/cleanlab_review_store.py` 的 `review_identity`、`CleanLabReviewStore.list_snapshot` | 使用完整來源快照及最新決定。依第二階段的儲存介面另取撤回後的 `record_revision`，在同一次一致性讀取完成。 |
| `scripts/react_visualize.py` 的 `run_image_visualization`、`scripts/visualize_embeddings.py` 的 `discover_detector_images` | 在展開物件前保留來源清單。物件級 `run["image_paths"]` 會重複同圖且缺少沒有框的圖片，不能用來列舉全部輸出檔案。 |
| `scripts/yolo_layout.py`、`scripts/interaction.py` 的 `discover_yolo_objects` | 以實際解析的影像、split、標註檔及框序號建對照。`obj_index` 是有效框的零起算順序，並非 TXT 實體行號。 |
| `scripts/react_web_shell.py` 的 `execute_visualization_job`、公開 run 回應、`cleanlab_candidates` | 私有來源資訊只存 worker。沿用 run 與授權檢查，另建快照報表功能，不使用候選切頁或 `curation_snapshot()` 當匯出來源。 |
| `web/src/LabelQualityWorkspace.tsx`、`CleanLabWorkspace.tsx`、`api.ts` | 共用一個 `CleanLabExportPanel.tsx` 與型別。依 `useUiLanguage` 顯示中英文。 |

## Goals / Non-Goals

- CSV / JSON 支援所有可驗證的影像與物件分析，涵蓋該次分析中的全部紀錄。另存 ZIP 支援單一已授權、可完整盤點的 YOLO 偵測根目錄。以實際下載的 ZIP 形成版本，使用者解壓到新目錄後再執行一般資料探索。
- 只輸出資料集項目、類別旁檔及本次清單。不任意複製整棵目錄，不修改來源、覆核資料庫或既有收集清單，不接受前端指定檔案系統目的地。

## Decisions

### 1. 建立一份匯出計畫供所有格式重用

建議新檔 `scripts/cleanlab_export.py`。以目前 run 的 `review_identity` 反查每筆 `record_id`，將同快照的最新有效決定左連接到全部 run 紀錄。不得依當前模型、候選清單、前端選取或歷史版本篩掉紀錄。若同快照的已存決定找不到對應紀錄或原類別不一致，回 409，禁止任何下載。

| decision | resolved_label | action | 輸出類別 |
| --- | --- | --- | --- |
| 未審，包括撤回至未審 | null | keep | 原類別 |
| `defer` | null | keep | 原類別 |
| `keep_original` | 原類別 | keep | 原類別 |
| `accept_suggestion` / `relabel` | 已儲存的類別 | relabel | 直接取儲存值，不重新詢問目前模型 |
| `exclude` | null | exclude_object / exclude_image | null，依分析單位決定 |

以 Worker 內部對照決定原始類別及輸出類別 ID。若回讀覆蓋層使 run 類別與磁碟標註不同，報表顯示 run 標籤並提示差異，阻擋有歧義的 ZIP，不能讓隱含的標註回饋改動原檔。

報表以 `record_id` 升冪，欄位固定為 `schema_version, export_version, snapshot_id, record_id, source_key, filename, split, unit, obj_index, bbox, original_label, decision, suggested_label, resolved_label, action, output_label, model_id, k, updated_at, record_revision`。起始 schema 版本 1。來源檔用同一快照內可區分同名圖的穩定不透明 `source_key`，僅顯示檔名。影像級 `obj_index`、`bbox` 為 null，物件級為原始零起算序號和正規化 `[cx,cy,w,h]`。未審時決定、建議、模型、k、決定時間均為 null，從未寫入的版本為 0，已撤回則保留遞增版本。後續可追加 `ranking_source`、`ranking_id`、`label_quality`，缺少的歷史資訊保持空值。

JSON 包含 `schema_version, export_version, snapshot_id, counts, rows`。CSV 使用標準庫 `csv`、UTF-8、欄名列、null 轉空欄、bbox 轉緊湊 JSON，對可能觸發試算表公式的文字加安全前綴；JSON 保留原字串。不得輸出絕對路徑、授權碼或工作目錄。用同一份列資料產生預覽、報表和清單。

### 2. 預覽和版本契約

前綴 `/api/v1/runs/{run_id}/cleanlab/exports`。不傳模型、輸出路徑、標註內容或前端自訂映射。

| 路由 | 輸入與輸出 |
| --- | --- |
| `GET /preview` | `view=all\|changed`，`offset=0`，`limit=30`（1–100）。首次由後端求版本，後續頁與切換視圖附 `export_version`。回傳 `{schema_version,snapshot_id,export_version,counts,zip_available,zip_blockers,view,total,offset,limit,rows}`。 |
| `POST /download` | 嚴格接受 `{snapshot_id,export_version,format}`，格式為 `csv`、`json` 或 `yolo_zip`。成功傳附件，MIME 分別為 `text/csv`、`application/json`、`application/zip`，檔名為 `cleanlab-<版本前12碼>.<副檔名>`。 |

`counts` 至少有 `records, reviewed, unreviewed, deferred, keep, relabel, exclude_object, exclude_image`。此處 `reviewed` 僅算已定案，`reviewed + unreviewed + deferred = records`，`keep + relabel + exclude_object + exclude_image = records`。可產出 ZIP 時另列打包前後實際影像及框數。只看改動為 `action != keep`，`total` 隨視圖變動，全快照統計固定。

`export_version` 為版本化規範 JSON 的 SHA-256，納入 schema、快照、排序後的全體紀錄 ID、目前 revision（含未審）、有效決定內容及來源檔案清單雜湊。排除本次生成時間、分頁、目前瀏覽模型和版本欄位自身。相同計畫的三種格式共用版本。再次下載或翻頁必須重算並核對；完成檔案後、發送成功回應前再以一致性快照核對當前 run、來源與決定，逾期即捨棄。耗時複製與壓縮期間不持有全域鎖。

沿用 LV 的 `code/message/request_id`。找不到 run 回 404；失效授權回 403；已切換 run、來源改動或版本變動回 409，前兩者引導重新分析，單純決定變動引導重新預覽；參數非法或不支援 ZIP 回 422；輸出失敗回 5xx。預覽對僅 ZIP 不可用的狀況回 200，`zip_blockers` 提供具體原因代碼與安全訊息。錯誤與公開 run 均須排除私有欄位。

### 3. 可重新分析的 YOLO ZIP

1. 分析開始時獨立保留私有來源盤點，包含已授權根目錄、影像與實際 TXT 的相對路徑、split、原始 SHA-256、類別表、檔案缺失狀態及不可讀項目。此盤點不改變第一階段的識別算法。預覽及打包時重查清單與內容，涵蓋新增、刪除、空標註與無框圖。NativeApp 重新確認原授權，失效須重選。不得從前端補傳原始路徑。
2. 支援標準 `images/{train,val,test}/…` 對應 `labels/{train,val,test}/…` 的單根資料集，含分割下的同名檔或巢狀子目錄。只收實際資料集影像及對應 TXT、根目錄 `classes.txt`、`data.yaml` 與產物清單。多根、混合標註、非 YOLO、預測分數、分割多邊形、無法判讀的列、未配對標註、重複映射或缺失來源要列阻擋原因。已知是空 TXT 的負樣本保留。未提供 TXT 且無法確認為負樣本時阻擋 ZIP，提示補明確空 TXT 後重跑。明示 ZIP 涵蓋的檔案種類。
3. 以原始類別 ID 順序保留完整類別表，包含沒有樣本的類別。類別名重複、ID 超界、`classes.txt` 與 `data.yaml` 衝突、或採用類別無唯一 ID 時拒絕 ZIP。既有安全且可攜的類別旁檔維持原內容。若 YAML 原資料根路徑不可攜，僅在能確定映射時產生等價的相對分割路徑與有序 `names`，記錄變更；無 YAML 時可由類別表和實際存在的分割產生。禁止攜帶來源機器路徑或下載指令。
4. 對每個 TXT 先讀完全部原始列，對照有效框序號與實體列號。限五欄偵測框，檢查 class_id、有限座標、有效寬高、原始 bbox 及來源雜湊。整圖改標僅允許唯一有效框且原類別相符。整圖排除須唯一對應該影像和專屬 TXT。先把所有動作綁到原始列，再一次輸出，避免移除前列後改錯下一列。保留未變動列的空白、數字精度和換行。全框被排除則寫零位元 TXT。不可將同圖其他框、同名別圖或未覆核紀錄一併改標。
5. 所有來源在已授權根目錄內，拒絕符號連結、絕對封存路徑、父層跳脫、反斜線與正規化後路徑碰撞（含大小寫與 Unicode）。採安全 POSIX 相對名稱封裝，根目錄可直接在 LV 開啟。原圖逐位元複製。附 `cleanlab-manifest.json`，內含 schema、版本、快照、UTC 生成時間、counts、每項變更對應的紀錄 ID / revision / 相對影像及標註 / 原框序號 / 原與新 ID / 動作、旁檔調整、各輸出檔 SHA-256（清單自身除外）。清單不含私有路徑。
6. 先在來源外的 worker 私有暫存區產出完成檔，逐檔核對實讀內容和計畫，關閉 ZIP 後檢查完整性及最終版本，再送附件。成功、取消、下載斷線和例外均清除暫存。版本表示內容，生成時間及 ZIP 封裝時間可不同。匯出時不建立來源目錄下的任何檔案。

### 4. 畫面與例外

「疑似標錯」入口放在候選數條件外，讓沒有候選但有歷史結果的同源分析仍能開啟。CleanLab 中若有草稿，提示「只匯出已儲存結果」並允許返回，不可偷偷儲存或丟棄。顯示全域摘要、分頁、僅看改動、檔名、split、物件序號（畫面從 1 起算）、原類別 → 輸出類別、當時建議及決定。警示排除整圖與僅排除一框的差別，列出對應數量，下載 ZIP 前明確確認範圍。提供 CSV、JSON 和 YOLO ZIP 三個按鈕。停用時緊鄰原因，409 已失效時禁止重用原版本。下載以附件正確交付為準，不假稱已寫入特定目錄。返回時保留覆核位置、篩選、焦點和草稿。

## Risks / Trade-offs

完整 ZIP 需要額外暫存空間，須在失敗時安全清除。來源格式眾多，第一版優先保證可驗證的單根 YOLO 偵測格式，其他來源仍能使用完整快照報表。重新分析產物可能受既有標註回饋覆蓋層影響，驗收須使用隔離的快取與空白回讀資料，另測有歧義時的阻擋行為。
