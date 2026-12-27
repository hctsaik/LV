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
- [x] 4.2 同一 E 補測無候選入口、鍵盤、窄版、資料格式不支援、版本過期、失敗重試和防重複送出。重跑 U、R、B、E，記錄各自 passed / failed / skipped 數量。
- [x] 4.3 在 NativeApp 執行下方 N，通過 C06、C10 的實機部分。沒有可用授權、只在瀏覽器測過或無法取回下載檔時，本項保持未勾。
- [x] 4.4 執行 S，逐項填寫 C01–C10 的命令、結果、證據與未驗證原因。僅通過的項目勾選，未執行、略過或逾時不得算通過。依 [交接指引](../../cleanlab-handoff.md) 回報。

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

- 4.3　N 實機通過。NativeApp Desktop 0.1.0 開發主機（`28b8d44f`）、隔離 Store，VisualLatent 0.2.0-dev `261219_0420 · dbbe67e9*`，health 200、release commit `dbbe67e9`。兩次由主視窗使用 macOS 選擇器，均 `grant-response 200 has_grant=true`。實機使用第一階段第 7 節三檔相同 SHA-256 測資。下列為本次操作，未使用 API 取代主機下載。
  1. DINOv2 ViT-S/14、監督式 UMAP，1 圖、44 個 train 物件、4 候選。第 11 框 dog 改 fox，排除第 22 框 cat，第 33 框 dog 留待，44 未審。SQLite 三筆 revision 1。預覽版本前綴 `01b0cc6d35ed`，已定案 2、留待 1、未審 41，保留 42、改標 1、排除物件 1、排除影像 0。僅看改動為 22 與 11，當時建議 dog 與 cat。確認視窗列出 1 → 1 圖、44 → 43 框。
  2. 從介面分別儲存 CSV（16310 B）、JSON（33120 B）、ZIP（8622 B）至來源外，關閉預覽後焦點回到入口。逐欄比對 44 筆 CSV 和 JSON，檢查 ZIP CRC、版本、兩筆變更、所有檔案雜湊、classes.txt 及圖片逐位元未變。原始 TXT 僅改第一個目標類別並移除第二個目標列，逐位元一致。副本 TXT SHA-256 為 `02c882929d19f83a619cd1843a5ae630a8ffba0593a8fe760335e91a03bc1ca4`，新產生的相對路徑 data.yaml 依序為 cat、dog、fox。
  3. 解壓至全新目錄，改選副本重新授權、重跑物件級分析。畫面 43 個物件，11 為 fox。由疑似標錯頁再下載新 JSON（版本前綴 `1a0f3381cdda`）。逐列對照原報表排除後的輸出類別、順序、bbox 及 train 分割，43 筆均相符，皆未覆核 v0。快照由 `60b805` 變為 `a8005a`。來源在下載前後與副本重跑後完整清單和 SHA-256 相同。
- 4.2 初次整合回歸　U 67、R 含工作區 35、回讀 7（7 deselected）、E 9 通過。第二階段 E 的中英文 Tab 檢查 2 failed、10 passed，新增入口搶走覆核紀錄的第一個 Tab 位置，已將按鈕移到覆核紀錄之後，另行重跑。N 上述實測版本為調整按鈕順序前，匯出行為相同。

- 4.2、4.4　首次預覽 500 的重試按鈕被當成版本更新，改後繁中窄版單測 1 passed。調整 Tab 順序後 B 成功（既有 Vite chunk 警告），第二階段 E -k responsive 2 passed，再完整 E 工作區 12 passed、匯出與第一階段 E 9 passed，包含固定 DINOv2 權重。連同同版後端 U 67、R 9、工作區 26、標註回讀 7（另 7 deselected），共 130 passed、0 failed、0 skipped。S、四個變更 strict 和 git diff --check 均通過。
### C01–C10 驗收索引

U 為 `tests/test_cleanlab_export.py`，E 匯出案例為 `tests/e2e/test_cleanlab_export_e2e.py`，N 為上方原生操作紀錄。測試產物、資料集與資料庫均未加入 Git。

| 案例 | 狀態 | 命令或操作與證據 |
| --- | --- | --- |
| C01 | 通過 | U -k 'plan or preview'、E -k no_candidates。模型 B 零候選仍看得到第 31 筆，341 筆各一次，撤回保留 v2。 |
| C02 | 通過 | U -k 'plan or preview'、N。F1 6 筆狀態 4/1/1，動作 3/2/1/0，差異 3 筆。 |
| C03 | 通過 | U -k report、N。依相同 record_id 比對 CSV/JSON 欄位，含 null、中文、分隔字元與公式防護。 |
| C04 | 通過 | U -k 'rewrite or roundtrip'、N。原始列編號、座標精度、空行、負樣本及改後空標註正確。 |
| C05 | 通過 | U -k 'rewrite or roundtrip'。略過 train/a 整組、保留 val/a，單框可改、多框阻擋。 |
| C06 | 通過 | U -k roundtrip、N。實際解壓重跑，比對分割、逐框類別、影像雜湊與新快照版本。 |
| C07 | 通過 | U -k unsupported、E -k no_candidates。ZIP 阻擋與後端拒絕，分類報表可用。 |
| C08 | 通過 | U -k safety、E -k narrow。舊頁與過期附件不交付，授權失效 403、變更 409。追加在最後核對 TXT 時寫入，初測 200，改在鎖內再次查詢版本後 409。 |
| C09 | 通過 | U -k safety、E -k narrow。寫入、損壞、斷線均關閉暫存，重試一致。 |
| C10 | 通過 | E 三案及 N。兩入口、雙語、390×844、鍵盤、過期、重試、防連點、草稿與三個實際附件。 |
