## 1. 先做資料與評分

依 [交接指引](../../cleanlab-handoff.md) 讀完本變更的 [提案](proposal.md)、[需求](specs/cleanlab-model-assisted-review/spec.md) 與 [設計](design.md)。從 LV 根目錄執行，下方兩個 `test_cleanlab_model_assisted*` 檔案及 `scripts/cleanlab_model_assisted.py` 均待新增。每項先寫對應測試，再實作並執行。每個測試函式名稱使用小寫案例前綴，例如 `test_m02_group_isolation`，確保下方 `-k` 選到案例。勾選時在該行附上命令、結果及證據位置。

- [x] 1.1 先跑命令 R 記錄既有行為。核對共用的快照、排名版本、證據、批次、復原與匯出介面。若前階段尚未交付，列出受影響項目。可先完成不依賴介面的純函式。 2026-12-19，R 9 passed，基線 `d5b8bdf`。已核對 `review_identity`、`cleanlab_current_candidates`、`cleanlab_evidence`、`cleanlab_batch_plan`、`CleanLabReviewStore.restore` 和 `cleanlab_export.build_plan`。目前 API 限 knn，歷史已存來源與版本，尚需新增分數。
- [x] 1.2 新增純函式、測試資料及 `tests/test_cleanlab_model_assisted.py`。先做資料資格、分割隔離和分組。以命令 U 加 `-k 'm02 or m03'` 驗證合格集合及錯誤原因。 `U -k 'm02 or m03'` 初測缺模組，新增後 16 passed。F1 27 筆中排除 3 筆保留集及 1 筆重複，F2 26 框、12 組。詳見 `test_m02_training_scope_and_folds`、`test_m02_unsplit_requires_confirmation` 與 `test_m03_invalid_input`。
- [x] 1.3 實作三折訓練、機率映射、候選排序和版本摘要。以 U 加 `-k 'm02 or m04'` 驗證真實分類器、折外覆蓋和固定分數邊界。 `U -k 'm02 or m04'` 初測缺少 train/rank_predictions，新增後 6 passed。`test_m02_m04_real_fits_and_permutation` 檢查兩組真實三折 fit、預測分數及重排後一致性。`test_m04_fixed_probabilities_ties_boundary_and_reverse_columns` 是 F3 模擬機率測試，符合 32 筆、同分排序、反轉類別欄與門檻。

## 2. 本機工作、排名與人工決定

- [x] 2.1 在 `scripts/react_web_shell.py` 增加建立、查詢和取消工作，沿用工作互斥機制、來源校驗及錯誤格式。以 U 加 `-k 'm01 or m05'` 驗證成功、取消、失敗與重試。 `U -k 'm01 or m05'` 初測 405，新增本機工作後 9 passed。`test_m01_job_explicit_local_and_read_only` 及 `test_m05_*` 驗證 202、0→3 折、互斥、取消、錯誤與重試，舊排名未變且 SQLite 無決定。
- [x] 2.2 讓分頁、篩選、統計、證據、單筆和批次共用排名版本驗證，保留原 kNN API。以 U 加 `-k 'm04 or m06'` 驗證跨頁、模式獨立與舊寫入拒絕。 `U -k 'm04 or m06'` 初次 10 failed、4 passed，新增獨立 OOF 排名後 14 passed。`test_m04_simulated_cross_page_independent_of_empty_knn` 以模擬機率在空近鄰排名上取得 32 個候選和第 31 筆證據。`test_m06_*` 驗證訓練中換圖及七種過期請求拒絕。
- [x] 2.3 遷移 SQLite 現行決定和歷史，延伸復原及第三階段匯出。以 U 加 `-k m07` 驗證舊資料、並行寫入、重送、跨模式和完整快照報表，接著執行完整 U、R。 `U -k m07` 首次 5 failed、2 passed，完成 SQLite v4、分數與報表 schema 2 後 7 passed。`test_m07_*` 涵蓋遷移、兩模式競爭、重送、過期批次、復原及 CSV/JSON/ZIP。完整 U、R、工作區與匯出合跑 148 passed。

## 3. 介面與驗收

- [x] 3.1 在 `web/src/api.ts`、`LabelQualityWorkspace.tsx`、`CleanLabWorkspace.tsx` 接上模式、確認、進度、取消、查詢錯誤及重試。新增 `tests/e2e/test_cleanlab_model_assisted_e2e.py`，執行 B 後執行 E 加 `-k m08`。 `B && E -k m08` 初測缺模式選項 4 failed。接上工作狀態後 4 passed、0 skipped。`test_m08_*` 實跑 F1，驗證未分割確認、空近鄰與空評分、取消、查詢重試、連點和舊回應。
- [x] 3.2 接上分數、原圖、框、近鄰、歷史、批次限制、匯出及切換草稿提示。執行 B 後執行完整 E，確認 M8、M9 皆有通過案例。英文與繁中各至少跑一次核心操作。 `B && E` 通過，8 passed、0 skipped。M9 初測 3 failed，補分數、批次限制與跨模式確認後中英文 F2 皆通過。三類固定影像特徵加實際三折分類器重現近鄰 B、模型 C，復原後 v3 匯出 B。收合後仍輪詢的失敗亦已修正並重測。
- [x] 3.3 依 M10 在已載入這一版程式的 NativeApp 操作。紀錄外殼與 LV 版本、影像／物件數、可評分數、候選數、儲存結果、重啟結果和來源雜湊。無可用環境、授權失敗、無法完成任一必要步驟均保留未勾。 M10 通過。macOS 上以 NativeApp Desktop 0.1.0 開發主機、LV `40b8d6a6` 完成 F1 整圖 24、F2 物件 26 的三折評分，兩者各 2 候選。F2 物件 2 接受 B，切回近鄰、重啟、重訓均保留。見下方實機紀錄。
- [x] 3.4 執行 S、U、R、B、E、L 並重跑前兩階段擴充與第三階段的整合驗收。依案例 M1–M10 回報通過、失敗或未驗證，將略過與逾時分列。原始資料、訓練權重或本機資料庫不得加入 git。 S、U、R、B、E、L、回讀、工作區、匯出及全專案 strict 均通過。完整回歸 185 passed、0 failed、0 skipped、0 逾時，回讀另有 7 deselected。R5 首輪失敗與修正後證據見下方。

## 最小資料與可判定結果

- **F1 整圖。** 在獨立暫存目錄產生 `train/A`、`train/B` 各 12 張 PNG。用兩種明顯不同的圖樣，例如紅色直條與藍色橫條，每張角落加不同色碼確保 SHA-256 不同。兩類各交換一張圖片的標籤。測試特徵使用依實際圖樣決定的單位向量 `[1,0,0]`、`[0,1,0]`，不可依資料夾名稱產生。保留三欄供現有 PCA 投影使用。讓本機分類器真的執行三次 fit。另造兩個全新保留樣本分別置於 val 和 test，並在 test 放一張未交換的 train 副本。保留樣本也放入對應的 A 或 B 子目錄。整圖分析須分別選取 `train`、`val`、`test` 三個資料夾，`discover_images_classifier` 以所選資料夾名稱判斷 split。共 27 筆，3 筆非訓練、1 筆跨分割重複、23 筆評分。測試未辨識分割時，另複製 `train` 為 `unsplit` 並只選該資料夾，確認後評分 24 筆。
- **F2 物件。** 依既有 `tests/e2e/test_react_label_quality_e2e.py` 產生真實 YOLO 圖檔、TXT 及類別表。使用單一根目錄、`images/train` 和 `labels/train`，建立 12 張不同 SHA-256 的原圖。每張左右兩框分別為 A、B 圖樣，挑一張互換兩框標籤。另將一張未互換的圖與標註複製到另一檔名。共 26 筆、12 個影像組。自動測試依每框內的圖樣給定與 F1 相同的三維特徵。原本單圖多框的測資只適用於資格失敗案例。
- **F3 固定預測。** 單獨測排序時，令原標籤皆為 A，機率欄順序為 A、B、C。建立 31 筆不同 ID 的 `[0.12,0.88,0]` 及一筆 `[0.30,0.70,0]`，預期 32 筆候選，末筆品質為 0.30。另加 `[0,0.5,0.5]`、`[0.3,0.45,0.25]`、`[0.6,0.4,0]` 三筆，均不列入。再把機率和欄名一起反轉，結果須相同。需明確標記使用模擬輸出的案例。F3 不可取代真實 fit 或 NativeApp 實測。
- 每次測試用獨立 `LV_CACHE_DIR`。比對執行前後的原圖、標註、類別表清單與 SHA-256。測試改檔只在暫存副本進行。可重用現有 `_start_api`、`create_app` 和測試模型載入器。NativeApp 改用正式可用的本機特徵模型。

## 驗收矩陣

| 案例 | 操作與通過條件 |
| --- | --- |
| M1 | 開啟近鄰清單，確認沒有啟動訓練，舊請求排名及前 30 筆不變。近鄰為空時仍有模型入口。手動啟動後收到 202，完成折數由 0 到 3，未寫入決定，無外部服務請求。 |
| M2 | 用 F1、F2 記錄各折實際 fit／預測索引。每折原圖組交集為空，合格紀錄各預測一次，保留與跨分割重複影像零次。未辨識單一 split 需確認，多個未知 split 或單獨 val/test 不可強制啟用。 |
| M3 | 用單類、少於三個原圖組、只有同一圖多框、缺類折、空標籤、NaN、零向量及列數錯置測失敗。前置驗證回 422，若背景中才發現則為 failed。原因可讀，不能取得部分模型結果。 |
| M4 | F1 的互換樣本應出現在候選中，核對每筆品質等於該折的原類別輸出。同一環境將輸入行序打亂後重算，同一紀錄的分數誤差不超過 1e-6，排序與版本相同。F3 測 0.12 排在 0.30 前、同分依 ID、跨 30／31 筆、空結果和無明確建議時不列候選。 |
| M5 | 用事件屏障暫停一折，第二次啟動回 409，取消後無結果發布。分別模擬不收斂、無效機率、工作例外與一次進度查詢失敗。重查沿用同一 job，重訓成功才發布完整結果，近鄰仍可用。 |
| M6 | 訓練途中替換暫存來源、完成後變更標註／類別表／回讀標籤／run，分案測試。對舊排名讀頁、證據、單筆寫入及批次提交皆不得成功，驗證原 revision 不變。用另一模型或來源的版本交叉請求回 409，OOF 缺版本回 422。 |
| M7 | 先以舊資料庫與已存 kNN 決定啟動，再新增 OOF 決定。重送不多寫，兩模式搶同 revision 只有一方成功。批次接受在預覽與提交都拒絕，其他過期預覽整批拒絕。復原後 revision 遞增。下載 CSV／JSON，核對當時來源與分數、未在本次排名的舊決定和空值。F2 的 ZIP 只改人工指定框。 |
| M8 | Playwright 用 F1 真實訓練，驗證預設近鄰、單一未知分割的確認、防連點、進度、取消、查詢失敗重試、無候選和切回近鄰。對晚到的舊工作回應做斷言，確保未蓋掉目前畫面。 |
| M9 | Playwright 用 F2 看指定框及獨立分數。另用三類固定測資製造同一筆近鄰建議 B、OOF 建議 C。檢查舊決定可見，未重新選擇不能覆寫。用鍵盤測保留／捨棄草稿、明確接受、返回、復原、跨模式進度和匯出。 |
| M10 | 在 NativeApp 透過授權選擇器只載入 F1 的 train 做整圖分析（24 筆評分），另載入 F2 的根目錄做物件分析（26 筆評分、12 個影像組）。以真實特徵完成三折，核對筆數與分數，至少在一筆物件候選檢查正確原圖和唯一框、儲存、切回近鄰、重啟 worker 後同源重跑、重訓並讀回原決定及來源。真實模型若無候選，記錄空態並另用有明顯錯標且合格的副本完成覆核，未操作到的項目不得勾選。 |

## 驗證命令

| 代號 | 從 LV 根目錄執行 |
| --- | --- |
| S | `npm exec --yes -- @fission-ai/openspec@2.4.1 validate add-cleanlab-model-assisted-review --type change --strict` |
| U | `python -m pytest -q -rs tests/test_cleanlab_model_assisted.py` |
| R | `python -m pytest -q -rs tests/test_react_label_quality.py tests/test_cleanlab_review_store.py` |
| B | `npm --prefix web run build` |
| E | `python -m pytest -q -rs -m e2e tests/e2e/test_cleanlab_model_assisted_e2e.py` |
| L | `python -m pytest -q -rs -m e2e tests/e2e/test_react_label_quality_e2e.py` |

只跑 S 能確認規格格式。每組測試需檢查通過數、略過原因與實際案例，選到 0 項不算通過。實作完成後在本檔末尾按「案例｜狀態｜命令或操作｜實測結果與證據」記錄。

## 2026-12-19 開發與驗收紀錄

從 `d5b8bdf` 接手。核心和工作 API 見 `58f80cd`，React 與瀏覽器驗收見 `40b8d6a`。U 在 `tests/test_cleanlab_model_assisted.py`，E 在 `tests/e2e/test_cleanlab_model_assisted_e2e.py`，共用測資與雜湊在 `tests/e2e/cleanlab_model_fixtures.py`。每個測試使用隔離資料與快取。

| 案例 | 狀態 | 命令或操作、實測結果與證據 |
| --- | --- | --- |
| M1 | 通過 | U 的 `test_m01_*`、R、E 的 `test_m08_*`。預設未呼叫 fit，空近鄰仍能啟動，POST 202，三次 fit，前後近鄰結果相同，無對外連線或自動決定。 |
| M2 | 通過 | U 的 `test_m02_*`。F1 27 筆，排除 3 筆保留資料及 1 筆相同內容，23 筆評分。未知分割須確認後評分 24 筆。F2 26 框、12 組。核對訓練與留出索引，無組別交集，每筆合格資料只評一次。 |
| M3 | 通過 | U 的 `test_m03_*`。13 種無效輸入及 API 前置檢查。單一原圖兩框回 422 NEED_GROUPS，無效特徵回 422 INVALID_FEATURES，無工作或排名。 |
| M4 | 通過 | U 的 `test_m04_*` 及 `test_m02_m04_*`。F1/F2 使用真實三折分類器，核對原類別分數、重排與版本。F3 模擬輸出驗證同分、門檻、反轉類別欄及第 30／31 筆。空近鄰仍得到獨立的 32 筆模擬排名。 |
| M5 | 通過 | U 的 `test_m05_*` 及 E 的 `test_m08_*`。互斥 409、取消、fit 不收斂警告、無效機率、工作失敗都未發布部分結果。查詢失敗重查原工作，重訓才新增工作。 |
| M6 | 通過 | U 的 `test_m06_*`。訓練期間更換影像，完成後換 TXT、類別表、回讀標籤、run、模型、特徵或版本，驗證讀頁、證據、單筆、批次均受阻且版本不變。 |
| M7 | 通過 | U 的 `test_m07_*`。舊資料庫遷移、跨模式搶寫、冪等、批次拒絕、歷史復原、CSV／JSON／YOLO ZIP 均核對當時證據和人工決定。 |
| M8 | 通過 | E 的 5 個 `test_m08_*` 案例。實測 F1、未分割、零候選、取消、重試、防連點、晚到回應和收合後接續。首次收合仍掛載進度元件，修正後重跑通過。 |
| M9 | 通過 | E 的 3 個 `test_m09_*` 案例。中英文 F2 目標框、獨立分數及近鄰票數、單筆接受、跨模式不預選。另以紅、藍、青三類固定特徵實際訓練，同一筆近鄰 10/10 建議 B、模型建議 C。鍵盤保留與捨棄草稿，接受 C 後 JSON 顯示 v2，復原 B 後為 v3、knn、模型分數空白。 |
| M10 | 通過 | 以下實機紀錄。使用真實本機 DINOv2 及三折分類器，未使用模擬向量。 |

### M10 實機紀錄

- macOS arm64，NativeApp Desktop 0.1.0 開發主機（`28b8d44f`）、VisualLatent 0.2.0-dev，隔離 Store 與 profile。畫面版本 `261219_0441 · 40b8d6a6*`，兩次 health 的 release commit 前綴均為 `40b8d6a6`。使用主視窗 VisualLatent 分頁，三次 macOS 資料夾選擇器都取得 `grant-response 200 has_grant=true`。
- 以 `fixture_images` 和 `fixture_objects` 產生 F1、F2。F1 只授權 train，選 Image Classifier，F2 選根目錄、Object Detector 物件級。特徵模型均為 `dinov2_vits14`，顯示投影為監督式 UMAP。從標錯偵測進入疑似標錯、本機模型輔助、開始訓練、檢視模型候選。
- F1 完成 3/3 折，24 張、24 筆評分、排除 0、2 候選。item-12.png B→A 及 item-00.png A→B 均顯示原標籤品質 0.41、建議分數 0.59。
- F2 的 13 張圖依位元組 SHA-256 計 12 組。26 個物件完成 3/3 折，26 筆評分、排除 0、2 候選。pair-00.png 的物件 2 A→B 及物件 1 B→A 均顯示 0.39、0.61。放大原圖 320×160，僅右側藍白橫條出現一個框。接受物件 2 的 B，切回近鄰確認 1 已定案、1 未覆核，近鄰 B 100% 與當時模型分數分列，未預選接受。
- 已儲存後退出隔離主機，確認舊連接埠關閉。用同一 Store 再啟動，worker 識別前綴從 `98c72d35` 變成 `46ea880a`。重新授權 F2 並分析，畫面提示需重新訓練。重訓後仍為 26 筆、2 候選，先開未覆核物件 1。再開物件 2，顯示本機模型輔助、接受 B、0.39／0.61。唯讀查詢 SQLite，重啟前後都只有一筆 `oof / accept_suggestion / A → B / revision 1 / grouped-logistic-v1`，分數 0.3862297953 和 0.6137702047。
- 比對授權前、儲存後、重啟後的相對路徑及逐檔 SHA-256，F1 27 檔、F2 27 檔全部相同。將各自的 `hashes(root)` 以 Python `json.dumps(..., sort_keys=True)` 編碼成 UTF-8 後取 SHA-256，前綴分別為 `eae9150f6db8` 與 `baeaa0d10678`。實機使用隔離開發版，未覆蓋安裝版。實機建置後僅調換標題列兩個按鈕的順序，該順序由瀏覽器回歸驗證。

### 完整回歸與交付

本輪第一次跑 L 有 1 failed、5 passed。R5 鍵盤反向 Tab 會停在新增的模式切換按鈕，原本的返回動作因此離開近鄰清單。把模式切換移到返回之前，保留覆核紀錄在最前、返回在最後。重新 B 後 L 加 `-k cleanlab_r5` 為 1 passed、5 deselected，再跑 L、E 與前兩組瀏覽器回歸。未修改舊測試。以下以各組最後一次完整結果計算，單項重試不重複計數。

| 命令 | 通過 | 失敗 | 略過 | 逾時 |
| --- | ---: | ---: | ---: | ---: |
| U | 47 | 0 | 0 | 0 |
| R | 9 | 0 | 0 | 0 |
| `python -m pytest -q -rs tests/test_react_curation_handoff.py -k readback` | 7 | 0 | 0 | 0 |
| `python -m pytest -q -rs tests/test_cleanlab_workspace.py tests/test_cleanlab_export.py` | 93 | 0 | 0 | 0 |
| E | 8 | 0 | 0 | 0 |
| L（含固定 DINOv2 的 Streamlit／React 一致性） | 6 | 0 | 0 | 0 |
| `python -m pytest -q -rs --tb=short -m e2e tests/e2e/test_cleanlab_workspace_e2e.py tests/e2e/test_cleanlab_export_e2e.py` | 15 | 0 | 0 | 0 |
| 合計 | 185 | 0 | 0 | 0 |

回讀命令另有 7 個非 readback 案例未選入。瀏覽器命令使用 `--tb=short`。B 通過，有既有 chunk 大小警告。S 通過，`npm exec --yes -- @fission-ai/openspec@2.4.1 validate --all --strict --no-interactive` 4 passed、0 failed，`git diff --check` 通過。M1–M10 無未驗證項目。限上述實機範圍，未另外驗證舊安裝包。
