## 1. 先確定輸入與預期輸出

- [x] 1.1 讀 [交接指引](../../cleanlab-handoff.md)、本變更 proposal、spec 和 design。定位 `review_identity`、最新覆核與撤回版本的讀取介面、公開 run 的過濾及 NativeApp 授權。執行下方 R，記錄現有通過與失敗項；缺少前置介面先回對應階段補齊。
- [x] 1.2 新增 `tests/test_cleanlab_export.py`，依下方建立 F1 與 F2，使用隔離的 `LV_CACHE_DIR`。執行 U 的 `-k fixture`，驗證原始影像、各 split 的有效框數、類別順序及沒有來源外檔案被納入。
- [x] 1.3 在 Visualize 展開物件前擷取私有清單，補公開 run 防洩漏測試。執行 U 的 `-k inventory`，確認無框圖也在清單內、同圖不重複、授權及完整路徑未出現在 API 回應。

## 2. 完成預覽和報表

- [x] 2.1 依 design 第 1 節實作快照合併、動作與統計。執行 U 的 `-k plan`，通過 C01、C02，含模型 B 無候選、超過 30 筆、撤回與版本隔離。
- [x] 2.2 實作版本計算及 GET 預覽。執行 U 的 `-k preview`，確認兩種視圖、分頁邊界、空改動、非法參數及舊頁衝突。總計須符合 F1。
- [x] 2.3 實作 POST 下載的 CSV、JSON，共用同一序列化來源。執行 U 的 `-k report`，通過 C03，解析檔案逐欄比對，另測非 ASCII、逗號、引號、公式字首與空值。分類資料仍能取得報表。

## 3. 完成 YOLO 版本

- [x] 3.1 實作格式、類別、路徑、原始列對應和授權檢查。執行 U 的 `-k unsupported`，通過 C07，逐一涵蓋多根、混合格式、COCO、預測列、壞框、同名映射衝突、覆蓋層歧義、符號連結、路徑跳脫與碰撞。對每項同時檢查預覽及略過 UI 直接請求 ZIP。
- [x] 3.2 實作逐檔改標、排除與保留。執行 U 的 `-k rewrite`，通過 C04、C05。另測同圖先排除前框、再改後框、CRLF、無尾端換行與重複框座標，逐位元比較未修改部分。
- [x] 3.3 實作 ZIP、版本清單及附件端點。執行 U 的 `-k roundtrip`，通過 C06。實際解壓 F1 並經 `run_image_visualization` 重跑，核對五個輸出框、來源以外的解壓位置與清單雜湊。
- [x] 3.4 補預覽後、打包中與回應前的驗證和清理。執行 U 的 `-k safety`，通過 C08、C09。依次變更 revision、撤回決定、替換原圖、重排標註、新增圖片、變更空標註或類別表、切換 run、撤銷測試授權，斷言對應錯誤。注入寫入錯誤和中斷下載，確認無殘留、無原檔變更，重試成功。

## 4. 串接與驗收

- [x] 4.1 在 `api.ts` 與兩個入口串接共用預覽面板，加入中英文字、可存取的狀態與下載處理。執行 B，再新增 `tests/e2e/test_cleanlab_export_e2e.py` 並執行 E。C10 須從實際按鈕取得三種檔案，使用 Playwright 的下載事件讀檔，核對內容與預覽、原檔雜湊、返回焦點與草稿。
- [ ] 4.2 同一 E 補測無候選入口、鍵盤、窄版、資料格式不支援、版本過期、失敗重試和防重複送出。重跑 U、R、B、E，記錄各自 passed / failed / skipped 數量。
- [ ] 4.3 在 NativeApp 執行下方 N，通過 C06、C10 的實機部分。沒有可用授權、只在瀏覽器測過或無法取回下載檔時，本項保持未勾。
- [ ] 4.4 執行 S，逐項填寫 C01–C10 的命令、結果、證據與未驗證原因。僅通過的項目勾選，未執行、略過或逾時不得算通過。依 [交接指引](../../cleanlab-handoff.md) 回報。

## 最小可重現資料

**F1** 使用測試暫存根目錄建立五張不同色的 96 × 96 PNG，路徑為 `images/<split>/<name>.png`，配對 `labels/<split>/<name>.txt`。根目錄 `classes.txt` 依序為 dog、cat、bird、unused，每行一類。以相同順序建立 `data.yaml` 的 names 和相對 train、val、test 目錄。不按字母重新排序。下表每個 ID 後接一組座標，第一框為 `0.250 0.50 0.2 0.4`，第二框為 `0.750 0.50 0.2 0.4`，兩框之間插入空行。

| 路徑主幹 | 原始 ID | 依原始框順序給定的有效決定 | ZIP 期望 ID |
| --- | --- | --- | --- |
| train/a | 0、1 | 接受建議 cat、保留原標籤 | 1、1 |
| train/b | 1 | 排除物件 | 空 TXT，保留影像 |
| val/a | 1、0 | 改為 bird、留待覆核 | 2、0 |
| test/c | 2 | 未覆核 | 2 |
| test/empty | 空 TXT | 無物件紀錄 | 原始空 TXT，保留影像 |

F1 使用真實解析結果及快照鍵，在測試專用 SQLite 透過儲存介面建立決定，避免依賴模型剛好給定某個建議。預期 6 筆紀錄，已定案 4、未覆核 1、留待覆核 1。動作為 keep 3、relabel 2、exclude_object 1、exclude_image 0。僅看改動共 3 筆。原始與輸出都為 5 張圖，原始 6 框、輸出 5 框，輸出 train / val / test 分別 2 / 2 / 1 框。test/c 未覆核，須保留原框。另建整圖 run 確認排除 train/a 不影響 val/a，整圖對多框改標須被拒絕。

**F2** 使用既有 `tests/test_cleanlab_review_store.py` 的 31 筆候選資料或等價固定向量，對第 31 筆在模型 A 儲存後用同一快照切到無候選的模型 B。另將一筆決定撤回至未審。預期下載列數等於完整 run 的紀錄數，包含非候選；第 31 筆決定仍在、撤回筆不套用舊值。瀏覽器可重用 `tests/e2e/test_react_label_quality_e2e.py` 的 `_cleanlab_yolo_fixture` 和 `_worker_object_fixture_model`，須經真實 UI 儲存及下載，不能用預製檔案冒充下載結果。

## 驗證命令與操作

從 LV 根目錄執行。U 與 E 的測試檔為本階段新增；U 各測試函式名稱須含對應的英文關鍵字。每步先執行指定子集，例如 `python -m pytest -q tests/test_cleanlab_export.py -k plan`，確認實際收集到案例，最後執行完整命令。

| 代號 | 命令 |
| --- | --- |
| R | `python -m pytest -q tests/test_cleanlab_review_store.py tests/test_react_label_quality.py`，另依第二階段指引執行既有覆核回歸 |
| U | `python -m pytest -q tests/test_cleanlab_export.py` |
| B | `npm --prefix web run build` |
| E | `python -m pytest -q -rs -m e2e tests/e2e/test_cleanlab_export_e2e.py tests/e2e/test_react_label_quality_e2e.py` |
| S | `npm exec --yes -- @fission-ai/openspec@2.4.1 validate add-cleanlab-cleanset-export --type change --strict` |

**N** 在已載入此次建置的 NativeApp 中，記錄應用版本與來源 commit。準備合法的 YOLO 測試副本及來源相對路徑與 SHA-256 清單。透過選擇器授權，物件級分析後在實際候選上改標一框、排除另一框、留待覆核一筆。若樣本不足請更換有候選的測試副本並記錄實際筆數。核對預覽、實際下載 CSV / JSON / ZIP 至來源外，解壓至空目錄，重新授權該目錄並重跑物件分析。逐一比對改標、排除、保留、分割與影像雜湊，確認原資料清單完全一致。若外殼攔截下載，保留錯誤、版本與未完成步驟，不得以 API 呼叫取代實機驗收。

## 5. 執行紀錄（2026-12-19）

起始 commit `ef6b353`，使用隔離合成測資及 QA Python 3.10，命令代號見上表。

- 1.1　R 與 `tests/test_cleanlab_workspace.py` 合跑 35 passed。`review_identity` 提供快照及 record_id → index，`snapshot_state` 同次查詢決定和撤回後的版本。`get_run` 隱藏 `_` 前綴及 image_paths，`_resolve_nativeapp_folder_list` 可重查原有授權。

- 1.2　U -k fixture 2 passed。F1 實際解析 5 圖、6 框，train/val/test 各 3/2/1，保留 unused。F2 共 341 筆、31 候選，切至 0 候選，讀回第 31 筆 v1 與撤回筆 v2。

- 1.3　U -k inventory 初測缺少 `_cleanlab_inventory`。加入私有清單後 1 passed，清單含 5 張不重複影像和全部 12 檔雜湊。公開 run 不含來源路徑、授權、標註欄位。

- 2.1　U -k plan 初測缺少計畫介面，實作後 4 passed。C01 取得全部 341 筆含已撤回及第 31 筆；C02 的動作與狀態符合 F1。另確認快照切換隔離、不相符的已存 ID 及原標籤會阻擋匯出。

- 2.2　U -k preview 初測 404，新增 GET 後 2 passed。以 100 筆分頁走完全部 341 筆，無重複。F1 只看改動 3 筆、全域計數不變，舊版翻頁 409，非法參數 422，沒有改動 0 筆。ZIP 可用性與檔案計數由 3.1–3.3 補驗。

- 2.3　U -k report 原端點 405，新增後 2 passed。C03 由僅看改動頁下載全量 CSV/JSON，逐欄比對 6 筆、附件標頭、公式防護、中文與引號及 341 筆分類空值，拒絕額外目的地和非法格式。

- 3.1　U -k unsupported 初測 31 failed，加入檔案、類別、座標、映射與路徑驗證後 31 passed。C07 逐案確認預覽原因、直接 POST ZIP 422 及 JSON 可取。另測大小寫、Unicode、反斜線、絕對與父層路徑。原授權與中途撤銷見 3.4。

- 3.2　U -k rewrite 初測缺少 rewrite，新增後 3 passed。C04 先排除第一框再改相同座標的第二框，CRLF、空白與無尾端換行均逐位元正確。C05 整圖排除只移除目標配對，單框改標通過，多框改標阻擋。

- 3.3　U -k roundtrip 原本無 ZIP 序列化，實作後 3 passed。C06 實際由下載附件解壓至新目錄，核對清單全部檔案雜湊、三筆變更與來源未變。重新用 run_image_visualization 取得 5 張原圖及 train 1/1、val 2/0、test 2 共五框，分類順序不變，新快照無舊決定。另測整圖排除與重建缺失或含絕對路徑、下載指令的 YAML。

- 3.4　U -k safety 初測 16 passed、損壞 ZIP 回應缺 JSON 1 failed，統一例外處理後 17 passed。C08 包含決定、撤回、影像、標註、負樣本、類別、檔案新增刪除、切換分析及授權失效。C09 模擬打包中修改、回應前切換、暫存寫入失敗、損壞 ZIP、ASGI 傳送中斷。驗證暫存 handle 已關閉、重試副本內容一致、比對決定版本及原始雜湊。

- 4.1　Playwright 初測找不到 Preview and export。兩個入口共用雙語 dialog，B 成功後 `python -m pytest -q --tb=short -rs -m e2e tests/e2e/test_cleanlab_export_e2e.py` 1 passed。C10 瀏覽器實際操作改標、排除、留待與未存草稿，預覽僅看兩筆差異，真實下載 44 列 CSV/JSON 與 43 框 ZIP，核對版本、檔案雜湊及 fox 類別，返回保留草稿、篩選、#4 和按鈕焦點。
