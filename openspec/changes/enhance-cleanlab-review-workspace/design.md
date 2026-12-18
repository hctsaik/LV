## Context

先讀 [第一階段設計](../add-cleanlab-label-review/design.md) 和 [交接指南](../../cleanlab-handoff.md)。原本的 `POST .../label-quality` 只回前 30 筆，`cleanlab_current_candidates` 有完整排序。新清單必須用後者。以下介面為待實作設計，檔名與函式名用來定位現有程式。

## Goals / Non-Goals

- 把進度、證據、單筆／批次決定、歷史都放進同一個 CleanLab。保持原本「資料探索 → 類別混淆與疑似標錯 → 疑似標錯」入口及現有資料探索選取。
- 延續來源唯讀、逐物件身分、重啟可讀、晚到回應不可覆蓋及舊請求可安全重試的約束。這裡的「排除」不刪檔、不移框，第三階段另存資料集才產生實際效果。
- 沿用 `scripts/object_eval.py::neighbor_confusion` 與 kNN 預設排名。不加入雲端、模型訓練、角色管理或背景自動改標。

## Decisions

### W1 清單、狀態和進度

所有路由前綴為 `/api/v1/runs/{run_id}/cleanlab`。沿用 `scripts/react_web_shell.py` 與 `web/src/api.ts`，新查詢與證據邏輯可抽成 `scripts/cleanlab_workspace.py` 純函式。前端從 `LabelQualityWorkspace.tsx` 傳入 run、模型與進入方式，`CleanLabWorkspace.tsx` 管理 active record、篩選、草稿；清單、證據、歷史及批次各自拆元件。

| 操作 | 介面與結果 |
| --- | --- |
| 查清單 | 擴充 `GET /candidates`。保留 model_id、offset（0 起）、limit（1–30）和舊欄位。選填 status、own、suggested、q。status 省略為全部，其餘為下表六值。類別精確比對，q 在檔名做不分大小寫的子字串比對。非法列舉、負 offset 或超限回 422。 |
| 查進度 | 回傳 `counts`（全排名六個互斥計數）、`ranking_total`（六項總和）、`total`（目前篩選筆數）、`first_unreviewed_offset`（篩選結果內首筆未審，沒有則 null）。候選另附 `rank`（原排名，1 起）、`record_revision`（未曾儲存為 0）、`consensus`。套用四個條件的交集，再分頁。 |
| 跳筆 | 顯示「結果第 x / total，原排名 #rank」。輸入 1 到 total 跳到篩選後位置，超界不送出。卡片深連結按未篩選原排名進入。篩選變更回第一頁，網路失敗保留條件並可重試。 |
| 找下一筆未審 | 同一 GET 可帶 `after_rank`（原排名）和 `status=unreviewed`。保留類別與檔名條件，回傳額外 `next_unreviewed_offset`，即第一個 rank 大於指定值的未審項在篩選結果中的位置，沒有則從頭找一次，空集合為 null。不要逐頁試探。 |
| 查看證據 | `GET /evidence/{record_id}?model_id=...&snapshot_id=...&ranking_id=...` 回 W2 資料與目前 review、record_revision。驗證候選仍有效。回應帶三個身分以便前端丟棄晚到資料。 |

| review.decision 或空值 | 狀態 | 已定案 |
| --- | --- | --- |
| review 為 null | unreviewed 未覆核 | 否 |
| defer | 留待覆核 | 否 |
| accept_suggestion | 接受建議 | 是 |
| keep_original | 保留原標籤 | 是 |
| relabel | 改標 | 是 |
| exclude | 排除 | 是 |

`counts` 的鍵用 unreviewed 和五個英文決定值。進度分子為四個已定案類別合計。跨模型的歷史另有入口，不混入這組計數。任何條件下都不以最近一頁或候選位置推算完成數。

`GET /candidates` 的每一頁都回 `snapshot_id`、`ranking_source` 及 `ranking_id`，空清單也要回傳。`ranking_source` 預設 knn。後端提供不透明 `ranking_id`，由快照、模型、排名方法／版本、k、實際參與排序的資料和有序候選結果摘要穩定導出，勿含覆核狀態或時間。新 UI 讀取下一頁及寫入均傳回當前版本。保留舊 kNN 無版本請求的原始驗證，若有傳則必須吻合。切換 run、模型、排名、來源標籤世代時取消舊請求、清除選取和預覽，先處理未存草稿。第四階段才接受 oof。

### W2 近鄰與類別表

1. 在 `neighbor_confusion` 增加預設關閉的證據選項，或抽出共用計算。保留該次 `nn[i]` 的投票索引，不重排同距離的投票者。舊摘要、k、建議和順序逐項回歸。共用快取不可缺少選擇證據所需的資料，也不持久保存 N×N 矩陣。
2. `effective_k=min(10,n-1)`。回傳 `vote_counts`（按類別列出整數票）、`voters`（實際投票者）、`own_examples` 和 `suggested_examples`。對照圖從各類全部紀錄按相同高維餘弦相似度降冪、同分以 run index 升冪取前五，排除本筆。每張含 record_id、index、filename、obj_index、label、cosine、in_vote、same_image。兩組對照可能包含投票圈外的樣本，不能拿來改票數。缺少某類時明示實際數量。
3. 並列最高為 `tie`，唯一最高但票數不超過一半為 `weak`，過半為 `majority`。只對既有候選加說明，不更動舊的 `mismatch` 選取。平票禁止直接接受（單筆及批次伺服器皆回 422），弱共識可由人逐筆接受。不可套用到已保存決定的歷史展示。
4. 以 `SourceImagePreview.tsx` 看原圖和唯一目標框。用既有 `/api/v1/runs/{run_id}/images/{index}/crop` 顯示物件，整圖走 `/thumbnail`。沿用 `ClassSimilarityWorkspace.tsx` 的鄰居卡呈現方式，但該工具的同類／競爭類結果不能替代本次投票。任何 JSON 禁止傳來源絕對路徑。
5. 保留原 `classes` 對應混淆矩陣，候選頁另給 `valid_labels`。有完整、唯一且經驗證的 YOLO 類別表時依原 ID 順序列出所有合法類別，含零樣本類；無對照表的分類資料沿用已解析類別。重名、索引衝突或與實際標註不一致時阻止有歧義的改標並提示修正。單筆與批次共用相同的伺服器端驗證。

### W3 保存、歷史與撤銷

| 介面 | 必要行為 |
| --- | --- |
| `PUT /reviews/{record_id}` | 延伸原有 body，加入 ranking_id、ranking_source 及第五種決定 exclude。只有 relabel 可帶 label。exclude、defer 的 resolved_label 都是 null，顯示與匯出要讀 decision。 |
| `GET /reviews?snapshot_id=...&offset=0&limit=30` | 從當前快照列出有歷史的紀錄，含已撤回、目前不在候選內者。按最後異動時間降冪、同秒按 record_id 升冪，含 filename、obj_index、record_id、record_revision、review 與總數。由資料探索提供「覆核紀錄」入口，即使當前沒有候選也能開啟。 |
| `GET /reviews/{record_id}/history?snapshot_id=...` | 最新版在前，顯示時間、版本、動作、決定、原類、當時建議、最後類別、模型、排名來源、批次 ID 及可復原目標。 |
| `POST /reviews/{record_id}/restore` | 傳 snapshot_id、expected_revision、target_revision、operation_id。驗證紀錄屬於當前快照且目標為本筆更早的已知版本。復原複製該版當時的決定和建議來源，另存新版本，絕不以目前建議替換。target_revision=0 僅代表已知初始未審狀態。回 review 和 record_revision。 |

在 `scripts/cleanlab_review_store.py` 做可重入的交易式遷移。保留舊 reviews、operations 與原請求雜湊相容性，歷史表以 (snapshot_id, record_id, revision) 唯一。將舊庫現值按原版本記為基準，不補造未知歷史。升級前 revision>1 的基準不提供未知舊版復原。加入可表達「已撤回」的最新版本索引；若移除 reviews 現值，仍須由版本索引比對 expected_revision。讀取未審時 review=null，UI 和匯出均採 record_revision。每次寫入將最新值、歷史及重送資料放在同一交易。也要處理同 operation_id 跨操作類型的衝突。

所有讀寫驗證目前 run、來源檔和快照。更新候選須再核對模型、排名、實際建議、證據與版本。復原以已驗證的同快照歷史為依據，不要求該筆仍在候選內。找不到紀錄回 404，輸入不合法回 422，版本、排行或來源過期回 409，資料庫故障回 5xx 且無殘留。相同操作重送沿用第一階段規則。

### W4 畫面和導覽

- 寬版上方進度與篩選，下方清單、原圖及決定。證據可展開至原圖下方。窄版清單可收起，原圖、決定、證據依序堆疊。使用 `useUiLanguage`、文字狀態、可見焦點與鍵盤可達的控制項。
- 成功後刷新受影響清單和計數，按 record_id 保留詳情。若已離開篩選，顯示「此筆已不符合篩選」，前後筆按原 rank 找鄰近符合者。按「儲存並前往下一筆未覆核」時切到未覆核狀態並用 after_rank。若沒有下一筆，保留詳情；若已存但下一筆讀取失敗，只重試導覽，不能再次提交。
- 以 `1–5` 選接受／保留／改標／留待／排除，只改草稿。`[`、`]` 上下筆，`Ctrl+Enter` 或 `Cmd+Enter` 儲存，另加 Shift 連續儲存，`?` 開說明。僅工作區聚焦且事件未被處理時觸發。略過輸入法組字、長按重複、文字／選單輸入和彈窗，保留原生按鈕、單選鍵與 Tab 導覽。儲存中鎖住重複動作，沿用第一階段離開保護。

### W5 批次操作

1. 僅可勾選未覆核，當頁全選只勾該頁合格者。翻頁保留勾選，顯示數量與清除操作。切換條件或離開時提示將清空選取。支援同一決定套用至 1–100 筆，接受採各筆各自建議，改標用一個合法共同目標。排除預覽標明影像或物件單位。
2. `POST /batch/preview` 收 snapshot_id、model_id、ranking_source、ranking_id、decision、僅改標時的 label、items（逐筆 record_id、expected_revision、suggested_label）。不收資料夾路徑或客戶端導出的最終值。伺服器逐筆驗證包含可讀主圖與合法框，回 preview_id、各筆前後值、阻擋原因與 can_commit。非過半不得批次接受。無效格式回 422，有項目不合格時禁用確認，禁止自動跳過。
3. `POST /batch/commit` 送相同內容加 preview_id、operation_id。preview_id 綁定規範化請求及伺服器預覽結果。確認時重新檢查，版本或預覽不符回 409。用一個 SQLite 交易更新所有項目、批次與歷史，成功回 batch_id、每筆新 revision 和決定。提交失敗保留勾選，確定未過期的重試沿用原 operation_id。
4. 已完成的操作先比對重送雜湊和各筆結果版本，再做「必須未覆核」等首次提交檢核，避免成功後重送反被當成新批次。重送結果仍為最新就回原批次結果，內容不同或任一筆已有新版本則回 409。

### W6 效能與一致性

候選頁快取鍵涵蓋 run、快照、排名、篩選和分頁，前端最多保留目前與相鄰兩頁。按需載入當前證據，最多預載下一筆影像。切換前重新確認即將顯示項目的來源及最新決定，儲存前仍依原契約完整驗證。每次獨立驗證用臨時字典按解析路徑去重 SHA-256，檢查每筆預期值；不得把該字典沿用至下一次驗證。保留寫入前最後一次獨立驗證。先量測再調整，執行次數與 409 回歸用於驗收，機器耗時另列。

## Risks / Trade-offs

- 建議與既有決定分開呈現，採用不同模型的建議必須重新選擇。平票規則只約束新增的接受動作；不改寫既有決定。
- 篩選時不得拿陣列位置代替紀錄 ID。歷史及第三階段匯出應從快照讀取最新有效值，不受清單過濾。
- 升級或批次失敗須回滾；禁止以清空舊覆核庫解決遷移問題。測試一律使用隔離的資料目錄。
