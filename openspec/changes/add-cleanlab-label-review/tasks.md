## 1. 候選與來源身分

- [x] 1.1 讀取既有標註品質端點、原圖路由及前端接線。基線命令 `python -m pytest -q tests/test_react_label_quality.py`：1 passed、1 failed；失敗是原圖變更後同 `k` 快取回傳 200（預期 409）。修正後與儲存測試合跑：7 passed。
- [x] 1.2 共用既有近鄰候選計算，保存完整排序給 CleanLab 分頁。31 筆同分候選測試確認舊端點仍維持前 30 筆，新端點跨頁完整、順序穩定且沒有本機路徑。
- [x] 1.3 以 run 實際解析的來源產生私有快照及穩定紀錄身分。測試涵蓋影像、標註列順序、類別表變更及不同資料夾同名影像；候選讀取與決定寫入皆會拒絕過期來源。
- [x] 1.4 新增 CleanLab 候選端點。分頁參數、總數、快照、不透明識別碼及既有決定回讀均由 API 測試驗證。

## 2. 決定儲存

- [x] 2.1 實作本機 SQLite 覆核庫與資料庫單元測試。交易回滾、並行 revision、operation ID 重送與 UTC 時間測試通過。
- [x] 2.2 新增決定寫入端點，實作四種決定及有效類別檢核。API 測試確認過期來源、非法改標與 revision 衝突的 HTTP 契約。
- [x] 2.3 同一資料目錄重建 worker 並以同一來源重分析後，已儲存決定與穩定快照可讀回；來源檔案雜湊保持一致。

## 3. React 與 NativeApp 工作區

- [x] 3.1 在疑似標錯清單與候選卡片加入入口。瀏覽器測試確認能開特定候選、返回清單及維持原有選取行為。
- [x] 3.2 完成前後導覽、原圖與單一目標框、類別資訊、四種決定及儲存。固定向量 YOLO 測試驗證寬窄版及放大檢視的框線對齊。
- [x] 3.3 完成未覆核／已儲存、載入失敗重試、原圖失敗重試、儲存失敗重送、衝突與空清單，以及未儲存離開提示；前後切換與候選返回流程通過瀏覽器驗收。

## 4. 驗證

- [x] 4.1 API 驗收案例通過：`python -m pytest -q tests/test_react_label_quality.py tests/test_cleanlab_review_store.py`，7 passed。
- [x] 4.2 Playwright React 案例通過：固定向量、實際 YOLO 標註與物件框流程在完整命令下 2 passed；真實 DINOv2 parity 測試因缺少模型權重略過。Playwright 使用 Annotation workspace 已安裝的套件路徑。
- [ ] 4.3 NativeApp 部分實際操作驗收：已匯入並啟動 VisualLatent 0.2.3；視窗顯示 build `261213_1006`、來源 commit `7251eac8`。附圖中的 NativeApp 外殼 build `261212_2138` 曾回報 `WORKER_START_FAILED`／`Connection refused`；本次先停止再從管理中心重開 VisualLatent，管理中心回報「已開啟 VisualLatent」，`/running` 列出一個 0.2.3 instance，重啟後 `/api/v1/health` 回 200（release commit `6ee603a`）。這證明本次啟動與重啟成功，但附圖中的歷史錯誤根因尚未查明。NativeApp 內 8 張影像範例完成分析，CleanLab 顯示 8 筆候選，已查看原圖並成功保存四種決定各一筆。物件級 YOLO NativeApp 驗收仍未完成：NativeApp 的 `/__nativeapp/host/pick-folder` 回 503（DevTools 記錄三次），沒有取得資料夾授權；手動加入的暫存 YOLO 資料夾因此不能分析，未驗證實際框線顯示與物件級覆核。此限制不影響瀏覽器端 B2 的固定向量 YOLO 框線驗收。
- [x] 4.4 記錄最終結果：OpenSpec strict 驗證有效、React build 成功、API／SQLite 7 passed、Playwright 2 passed／1 skipped。NativeApp 啟動、重啟及影像級 CleanLab 操作通過；NativeApp 物件級 YOLO 尚未驗證，資料夾授權端點回 503；附圖中的歷史啟動錯誤沒有在本次重啟中重現，但其根因未驗證。真實 DINOv2 parity 測試因缺少模型權重略過。

### API 驗收案例

| 案例 | 測試條件 | 通過條件 |
| --- | --- | --- |
| A1 既有功能與分頁 | 測試資料含 31 筆以上候選，安排同分案例 | 原端點保留原排序及前 30 筆。新端點回傳總數及穩定同分順序，跨頁無缺漏或重複。 |
| A2 四種決定 | 每種決定至少儲存一筆，另送空白／未列出的改標類別 | 最後類別分別對應建議、原類別、指定類別及空值；非法輸入回 422。儲存時間及 revision 可回讀。 |
| A3 身分隔離 | 同圖兩框、不同子資料夾同名影像、同來源重跑導致 run ID 改變 | 決定只關聯正確紀錄。同源重跑持續可讀。API JSON 無完整本機路徑。 |
| A4 來源過期 | 先建立結果與快取，再分別改動圖片、標註、類別對照或物件行序 | 原圖變更時相同 k 的既有快取請求回 409。CleanLab 清單及寫入拒絕過期快照，新快照不讀回舊決定。 |
| A5 併發和重送 | 兩個請求同 revision、模擬已提交但回應遺失、重複使用 operation ID | 僅一個寫入成功。相同請求重送時沒有新增 revision。不同內容使用同 ID、或嘗試蓋過更新 revision，回 409。 |
| A6 寫入失敗與重啟 | 模擬資料庫暫時寫入失敗，清除故障後重試，再用相同 app 資料目錄重啟 | 失敗無殘留決定，成功後重啟可讀回。原圖、標註與類別表的內容雜湊前後一致。 |

### 瀏覽器驗收案例

| 案例 | 操作 | 通過條件 |
| --- | --- | --- |
| B1 入口與導覽 | 從疑似標錯開特定候選，切上一／下一筆、跨頁，再返回 | 每筆原圖、目前與建議類別、已存決定對應正確候選。邊界按鈕停用。返回時回到疑似標錯清單，舊選取行為仍可使用。 |
| B2 原圖與框 | 使用同一張有兩個已知不同位置框的測試圖片，分別進兩筆，切換寬／窄視窗 | 顯示原圖，圖上只有對應的框且隨影像對齊。整圖模式沒有目標框。 |
| B3 四種操作 | 同一趟操作完成四筆覆核，修改一筆既有決定，回清單重開 | 每筆顯示獨立的已存決定。留待覆核與未覆核可區別。存後保持當前筆，改標必須選有效類別。 |
| B4 失敗與草稿 | 模擬原圖讀取失敗、儲存錯誤、過期版本，另嘗試離開未儲存草稿 | 影像失敗有提示且不能儲存。儲存失敗保留草稿並提供重試。衝突顯示重新讀取選項。離開前可保留或捨棄草稿。 |
| B5 空態與鍵盤 | 測試無候選及分析錯誤，另以鍵盤開啟、改標、儲存、導覽與返回 | 空畫面有可辨識狀態。鍵盤可完成流程，儲存狀態可讀，返回焦距合理。 |

### 驗證命令

從 LV 根目錄執行。瀏覽器需有專案既有的 Playwright 與 Chromium 測試環境。

```sh
openspec validate add-cleanlab-label-review --type change --strict
python -m pytest -q tests/test_react_label_quality.py tests/test_cleanlab_review_store.py
npm --prefix web run build
python -m pytest -q -m e2e tests/e2e/test_react_label_quality_e2e.py
```

`test_cleanlab_review_store.py` 為第 2.1 項的預定測試檔。規格編寫時，既有 `tests/test_react_label_quality.py` 實測一項通過、一項失敗。失敗是修改原圖後以相同 k 取用快取，預期 409、實際回傳 200。實作時須將此案例一併修正並通過。
