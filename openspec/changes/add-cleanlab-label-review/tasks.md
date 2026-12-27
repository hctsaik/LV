# 第一階段 · CleanLab 標籤覆核

先讀[交接指引](../../cleanlab-handoff.md)、[提案](proposal.md)、[需求](specs/cleanlab-label-review/spec.md)和[設計](design.md)。第 1–4 節保留前次驗收紀錄，勾選僅代表所列操作的結果。4.2 的兩個固定向量案例未覆蓋瀏覽器跨頁、完整鍵盤流程或真實模型。先核對 4.3 的環境，再逐項執行第 5 節。外部環境受阻時，保留未勾和錯誤證據，繼續其他獨立項目。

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
- [x] 4.2 Playwright 歷史基線。固定向量搭配分類圖及實際 YOLO 格式標註的 2 個流程通過。完整命令另有 1 項真實 DINOv2 parity 因缺少權重略過，交由 5.6 驗收。Playwright 曾使用 Annotation workspace 已安裝的套件路徑。
- [x] 4.3 NativeApp 實機操作驗收已於第 7 節完成。以下保留舊版部分驗收紀錄。已匯入並啟動 VisualLatent 0.2.3；視窗顯示 build `261213_1006`、來源 commit `7251eac8`。附圖中的 NativeApp 外殼 build `261212_2138` 曾回報 `WORKER_START_FAILED`／`Connection refused`；本次先停止再從管理中心重開 VisualLatent，管理中心回報「已開啟 VisualLatent」，`/running` 列出一個 0.2.3 instance，重啟後 `/api/v1/health` 回 200（release commit `6ee603a`）。這證明本次啟動與重啟成功，但附圖中的歷史錯誤根因尚未查明。NativeApp 內 8 張影像範例完成分析，CleanLab 顯示 8 筆候選，已查看原圖並成功保存四種決定各一筆。物件級 YOLO NativeApp 驗收仍未完成：NativeApp 的 `/__nativeapp/host/pick-folder` 回 503（DevTools 記錄三次），沒有取得資料夾授權；手動加入的暫存 YOLO 資料夾因此不能分析，未驗證實際框線顯示與物件級覆核。此限制不影響瀏覽器端 B2 的固定向量 YOLO 框線驗收。
- [x] 4.4 記錄最終結果：OpenSpec strict 驗證有效、React build 成功、API／SQLite 7 passed、Playwright 2 passed／1 skipped。NativeApp 啟動、重啟及影像級 CleanLab 操作通過；NativeApp 物件級 YOLO 尚未驗證，資料夾授權端點回 503；附圖中的歷史啟動錯誤沒有在本次重啟中重現，但其根因未驗證。真實 DINOv2 parity 測試因缺少模型權重略過。

## 5. 收尾與補驗

以下為收尾操作指引，最新結果見第 7 節。R1–R5 先在指定測試檔加對應案例，記下修正前結果，若未通過再依設計修正，重跑同一案例並記錄結果。測試名稱包含表內指定的 `cleanlab_rN`，便於單獨重跑。測試目錄、快取與回讀收件匣使用隔離副本。

- [x] 5.1 R1 重現並排除公開 run 回傳來源路徑的風險，驗證來源檢查仍然有效。
- [x] 5.2 R2 處理標註回饋後兩份快取的失效與晚到的結果，驗證舊快照寫入被拒。
- [x] 5.3 R3 補 B1 瀏覽器跨頁與續做，覆蓋有指定候選和無指定候選兩種入口。
- [x] 5.4 R4 補跨模型重新確認，驗證同一紀錄的兩個建議與兩次明確儲存。
- [x] 5.5 R5 補 B4、B5 的上層草稿保護、鍵盤、焦點、錯誤重試與空態。
- [x] 5.6 R6 執行固定權重的 Streamlit／React 真實模型一致性驗收，僅在該案例實際通過後勾選。
- [x] 5.7 執行下方完整命令，逐項附上 A1–A6、B1–B5、R1–R7 結果、命令或操作及證據位置。4.3 由 R7 單獨判定。未驗證項目須保留未勾，回報中說明阻礙與重跑步驟。第 5.7 項僅代表完成核對及記錄。

### R1–R5 最小測試資料與判定

R1、R2 在 `tests/test_cleanlab_review_store.py` 擴充，R3–R5 在 `tests/e2e/test_react_label_quality_e2e.py` 擴充，沿用 `_start_api`、Chromium 與原有 worker。可固定特徵向量，保留真實的候選計算和覆核讀寫，僅針對指定的錯誤與延遲情境攔截請求。

| 案例與測試名稱片段 | 操作 | 必須觀察到的結果 |
| --- | --- | --- |
| R1 `cleanlab_r1` | 用 `_seed_object_run` 建立含真實標註及類別表路徑的 run。依序取 `GET /api/v1/runs/{run_id}`、摘要、候選、寫入決定。再改測試副本的標註。 | 前四個 JSON 均無測試根目錄絕對路徑、兩個 `_cleanlab_*_dependencies` 或私有快取版本。公開檔名和框仍可讀。修改後候選及舊寫入回 409。 |
| R2 `cleanlab_r2` | 用 `_seed_image_run(groups=4)` 建兩個模型，先查 k=5、10 並儲存第一筆。參照 `tests/test_react_curation_handoff.py` 的回讀測試，透過 `POST /api/v1/labeling/handoffs/{handoff_id}/readback` 把第一組唯一 dog 改為 cat。另用 `threading.Event` 暫停一次未命中快取的近鄰計算，等回讀完成才放行，設逾時避免死鎖。 | 兩模型的 k=10 候選均從 4 降為 3，k=5 摘要也符合新標籤，首組已消失。新快照與舊快照不同，舊 PUT 回 409。晚到請求回 409 或得到新結果，再查也不能恢復舊排名。 |
| R3 `cleanlab_r3` | 依 `_seed_image_run` 規則建 31 組分類影像，每組 10 cat、1 dog。依類別放在 `train/cat` 和 `train/dog`，依檔名組號產生 31 維獨熱向量，不依讀檔先後。選取 `train`，用 PCA 執行分析。以 API 預存前 29 筆，其中一筆 defer。從第 30 張卡片進入，儲存、前進、後退、返回，再從頁首續做。 | 摘要 30 張，總數 31。第 30、31 筆的檔名與原圖 URL 對應各自 index，兩者 record ID 不同。第 30 筆保留決定，第 31 筆停用下一筆。頁首直接開第 31 筆，存完再開回第一筆。 |
| R4 `cleanlab_r4` | 同一來源用兩模型。目標原標 A，另各放 11 張 B 和 C，各類用正交向量。模型甲將目標嵌入 B 群，乙嵌入 C 群。在甲接受 B 並儲存，切至乙開同筆，離開再開，最後明確接受 C 並儲存。 | 相同 snapshot 和 record ID。畫面並列原決定 B、當時建議 B 及新建議 C。重新選擇前無預選接受、儲存不可用、無離開警告、無額外 PUT。重新確認後只多一次 PUT，送乙、C、expected_revision=1，成功後 revision=2。 |
| R5 `cleanlab_r5` | 用 R4 雙模型或 `_cleanlab_yolo_fixture`。分成多個測試。另補 B3 成功修改已存決定的流程，將已留待覆核的一筆改為保留原標籤，重新開啟確認版本只增加一次、其他三筆不變。窄版從清單只用 Tab、Shift+Tab、方向鍵、空白及 Enter 開指定卡片、改標、儲存、前後切換和返回。另測頁首入口、分析失敗後重試、空清單。編輯草稿後分別切換模型、工具、重新分析，測繼續及捨棄，再延遲 PUT 並模擬 500。 | 鍵盤流程不可用程式直接聚焦或滑鼠跳步。進入時標題有焦點，返回時原入口有焦點。狀態可讀，空態無假候選，重試可恢復。繼續時保留原候選、草稿和所在工具，捨棄後只執行一次切換。送出中無法離開或重送，失敗後仍可重試。 |

### R6 真實模型及 R7 NativeApp

**R6 對應 5.6。** 先建置 React。依 `tests/e2e/test_react_web_shell_e2e.py::_pinned_dinov2_models_dir`，以 `LV_TEST_MODELS_DIR` 指向包含 `dinov2_vits14/dinov2_vits14.pth` 或 `dinov2_vits14.pth` 的模型根目錄。也可使用該函式支援的 Torch 快取。保留 `DINOV2_VITS14_SHA256` 驗證。缺權重時記錄 skip 原因，雜湊錯誤時記為失敗。兩個 UI 須在同一批 23 張圖上完成真實模型分析，依現有測試核對候選、比例、混淆矩陣色階及來源雜湊，固定向量結果另列。

**R7 對應 4.3。** 勾選前須在實際 NativeApp 內完成以下流程，保留先前歷史紀錄並追加此次證據。

1. 用本次程式建置並載入 LV，記下 NativeApp 與 LV 版本、來源 commit、worker 識別及健康狀態。以同一個測試資料目錄完成整圖覆核，再準備含 `images/train`、`labels/train`、`classes.txt` 和同圖多框的 YOLO 測試副本。記錄來源檔案雜湊。
2. 由 NativeApp 的「從裝置選擇資料夾」授權資料集根目錄，以物件級模式和實際模型分析。資料需產生至少四個候選，其中兩個來自同一張圖。必要時在另一份測試副本準備四組相似物件、每組至少 11 筆並各留一個異類標籤。以實際候選結果為準。若仍回 503，核對目前的執行個體、資料夾選擇路由、授權與 worker 日誌，記下失敗步驟。不可用手填路徑、模擬授權或瀏覽器測試代替。
3. 從指定候選檢查原圖和目前／建議類別，核對每筆只畫對應框，寬窄與放大後均對齊。同圖兩框分別接受建議、改標，確認儲存後停在當前筆，回清單重開仍各自正確。保留原標籤及留待覆核亦各存一次，記錄四筆結果。
4. 由管理中心重啟 worker，確認識別改變。使用相同本機資料目錄、同一來源路徑，重新授權並重跑，依檔名與物件序號核對決定，確認來源雜湊不變。最後僅修改測試副本的標註並重跑，確認新快照不沿用舊決定。保留去除私人路徑的操作紀錄及框線截圖。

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

從 LV 根目錄執行。若沒有全域 `openspec`，可用 `npm exec --yes -- @fission-ai/openspec@2.4.1` 取代命令開頭的 `openspec`。使用安裝過專案相依套件的 Python 環境，確認可匯入 Playwright 且已安裝 Chromium。變更前端時先重建再測。以下單項命令中的 R1–R5 篩選可逐次替換為該列的測試名稱片段。沒有收集到測試不算通過。

```sh
python -m pytest -q -rs tests/test_cleanlab_review_store.py -k 'cleanlab_r1 or cleanlab_r2'
npm --prefix web run build
python -m pytest -q -rs -m e2e tests/e2e/test_react_label_quality_e2e.py -k 'cleanlab_r3 or cleanlab_r4 or cleanlab_r5'
python -m pytest -q -rs -m e2e tests/e2e/test_react_label_quality_e2e.py::test_lv_web_01_lq_01_visible_streamlit_react_real_model_parity
```

收尾時執行完整回歸，分開記錄失敗與略過。

```sh
openspec validate add-cleanlab-label-review --type change --strict
python -m pytest -q tests/test_react_label_quality.py tests/test_cleanlab_review_store.py
python -m pytest -q tests/test_react_curation_handoff.py -k readback
npm --prefix web run build
python -m pytest -q -rs -m e2e tests/e2e/test_react_label_quality_e2e.py
```

## 6. 2026-12-19 本輪補驗結果

本輪從起始 commit `3cf6066` 的工作樹執行。React 產物由 `npm --prefix web run build` 建置。API／Playwright 使用專案 Python 3.10 環境；真實模型測試使用隔離 QA 環境、測試固定權重，並由 `_pinned_dinov2_models_dir` 驗證 DINOv2 權重雜湊。UI 案例使用隔離生成的影像與 YOLO 測資，來源檔案 SHA-256 在測試前後比對相同。

| 編號 | 結果 | 實際證據 |
| --- | --- | --- |
| A1 | 通過 | `test_cleanlab_api_preserves_top_30_and_paginates_complete_stable_ranking` 驗證舊摘要前 30 筆、新端點 31 筆完整穩定分頁及路徑私有。 |
| A2 | 通過 | `test_cleanlab_four_decisions_revision_conflict_and_idempotent_retry` 驗證四種決定、非法改標、revision 衝突及相同操作重送。 |
| A3 | 通過 | `test_cleanlab_isolates_objects_persists_across_worker_and_rejects_changed_annotations` 驗證同圖兩框隔離、跨 worker 讀回及快照綁定。 |
| A4 | 通過 | `test_label_quality_api_uses_full_embeddings_and_keeps_paths_private`、`test_cleanlab_isolates_objects_persists_across_worker_and_rejects_changed_annotations`、R1/R2 驗證圖片、標註、類別表、物件排序及回饋變更的失效處理。 |
| A5 | 通過 | 四種決定 API 測試及 `test_review_store_rolls_back_on_failure_and_serializes_competing_writes` 驗證衝突、冪等重送、競爭寫入及 rollback。 |
| A6 | 通過 | `test_review_store_rolls_back_on_failure_and_serializes_competing_writes` 與跨 worker 讀回測試驗證失敗回滾、重試讀回；測試前後來源 hash 相同。 |
| B1 | 通過 | R3 `test_cleanlab_r3_crosses_candidate_30_and_resumes_first_unreviewed` 驗證第 30／31 筆、指定候選入口、回清單和未覆核續做。 |
| B2 | 通過 | `test_cleanlab_object_review_decisions_retry_guard_and_bbox_responsive` 驗證 YOLO 目標框、窄版與放大檢視對齊。 |
| B3 | 通過 | 物件級覆核瀏覽器測試驗證四種決定、已存決定修改與重新開啟。 |
| B4 | 通過 | 物件級覆核瀏覽器測試模擬原圖 404、儲存 500、revision 409、保留草稿與重試。 |
| B5 | 通過 | `test_cleanlab_r5_keyboard_review_and_focus_return` 及既有空態路由案例驗證鍵盤流程、狀態文字和返回焦點。 |
| R1 | 通過 | `test_cleanlab_r1_public_run_hides_private_source_dependencies_and_rejects_stale_review`：公開 run 無私有欄位／絕對路徑，標註改動後候選及寫入為 409。 |
| R2 | 通過 | `test_cleanlab_r2_label_readback_invalidates_all_rankings_and_blocks_late_computation`：兩模型、k=5/10 快取失效，晚到計算為 409，舊快照寫入為 409。 |
| R3 | 通過 | 31 組、341 張生成影像；第 30 筆保存、續做第 31 筆、回清單後重開正確候選。 |
| R4 | 通過 | `test_cleanlab_r4_requires_confirmation_when_model_suggestion_changes`：模型切換後清除接受預選，不送出額外 PUT，明確重選後 revision 從 1 到 2。 |
| R5 | 通過 | `test_cleanlab_r5_keyboard_review_and_focus_return` 與物件級瀏覽器流程驗證鍵盤、焦點、草稿保護、重試及錯誤狀態。 |
| R6 | 通過 | `test_lv_web_01_lq_01_visible_streamlit_react_real_model_parity`：同一 23 張測試影像以固定 DINOv2 權重跑 Streamlit 與 React，候選、近鄰比例、混淆矩陣數值及色階一致，來源 hash 不變。 |
| R7 | 未驗證 | NativeApp 管理中心仍載入舊版 `6ee603a`；本輪來源 `3cf6066` 加工作樹修改尚未載入 NativeApp。管理中心只接受 `.napkg.zip`，在 Downloads、Desktop、runtime 目錄未找到可用套件，也未找到可從本輪來源產生套件的指令。歷史 4.3 曾在舊版整圖流程存檔成功，但資料夾 picker 回 503，因此不得推論本輪 build 或物件級流程通過。 |

本輪實際命令結果：

```text
R1/R2 API 子集：2 passed, 5 deselected
R3/R4/R5 Playwright 子集：3 passed, 3 deselected
R6 固定權重 Streamlit／React：1 passed
API／SQLite 回歸：9 passed
標註回讀回歸：7 passed, 7 deselected
第一階段完整 Playwright：6 passed
React build：成功（Vite 6.4.5；有既有 500 KB chunk 警告）
OpenSpec strict（全部 4 個變更）：4 passed, 0 failed
git diff --check：通過
```

完整 Playwright 初次重跑曾因 R3 測試在 response callback 讀取已關閉頁面的 body 而失敗；改用 `expect_response` 等待並讀取該回應後，R3 單項及完整 6 項回歸均通過。NativeApp 仍為第 4.3/R7 唯一未驗證項目。重跑 R7 需先用本輪 LV 來源建立並匯入 NativeApp `.napkg.zip`，載入確認 build 與 commit，再以 NativeApp 主機資料夾選擇器實測整圖和 YOLO 物件覆核及 worker 重啟讀回。

### 2026-12-19 驗收覆查（基準 aad76fe）

前一輪的 R3、R5 測試未完整涵蓋卡片返回焦點、鍵盤改標及儲存中離開。補測後重現第 30 張返回焦點錯位，另以 macOS headless Chromium 確認下拉選單無法用方向鍵選取，改用可直接鍵選的類別清單。修正後執行 React build 和 `python -m pytest -q --tb=short -m e2e tests/e2e/test_react_label_quality_e2e.py -k 'cleanlab_r or cleanlab_object'`，4 passed、2 deselected。涵蓋第 30→31→30 筆、全數已存回第一筆、兩種入口焦點、390×844 鍵盤改標與前後導覽、改寫留待並核對其他三筆、分析失敗重試、切模型時重開、重新分析取消、延遲儲存禁止離開及 500 原操作重送。R1／R2 子集 2 passed，另核對四份回應及兩模型的快照和剩餘候選。重新分析確認捨棄後的工作次數尚待獨立斷言。另發現相鄰 NativeApp 專案有開發主機與 macOS 附掛環境，將以隔離 Store 續查 R7。

## 7. 2026-12-19 第一階段收尾與實機補驗

本節更新第 6 節的未驗證項目。實機使用 LV `0222b15`，最終回歸使用同一 commit 的隔離副本加上本節的測試斷言。未載入第二階段尚未提交的工作。原先只有安裝包的判斷已更正，本機開發主機可用隔離 Store 附掛本輪原始碼。

### 4.3 / R7 通過（macOS 開發主機）

- **版本和啟動**　NativeApp Desktop 0.1.0（`28b8d44f`），VisualLatent 0.2.0-dev，獨立 Store、使用者設定與 LV 測試資料。介面顯示 `261219_0334 · aad76fe2*`，為提交成 `0222b15` 前建置。用執行中程序的工作目錄、該目錄 Git HEAD 和實際回傳的 `index-Dj6rh0nh.js` 核對來源。舊 launcher 固定注入 `LV_RELEASE_COMMIT=6ee603a…`，故 health 的 release_commit 不可單獨用作版本證據。前後兩次 health 均為 200，worker 識別前綴由 `96c25447` 變為 `eaa016f0`。
- **整圖**　同一 Store 的一鍵體驗實跑 8 張圖，8 筆候選。第 1 筆選保留原標籤，唯讀查詢 SQLite 確認 `keep_original / spot / revision 1`。
- **授權與物件**　回到主視窗 VisualLatent 分頁，從裝置選擇資料夾，透過 macOS 選擇器授權 YOLO 根目錄。首次和重啟後的主機日誌均為 `instance-check-finished 200 active=true`、`grant-response 200 has_grant=true`。實際 DINOv2 ViT-S/14、監督式 UMAP，scene.png 1584×576、4 列 × 11 欄共 44 個物件，取得 4 筆候選。每筆儲存後停在該筆，前兩筆由清單重開分別核對，重啟後四筆再逐筆核對。
- **框線**　本次對話的 NativeApp 截圖保留 11 號右上角放大檢視，以及 44 號的寬版（2800×1800 像素）、窄版（1324×1800 像素）和窄版放大檢視。第 44 號在三張圖均只有第 4 列第 11 欄被框選，切換各筆均只出現一個目標框。截圖保留在操作紀錄，未將資料集或桌面截圖提交到 Git。
- **重啟**　管理中心停止後重新開啟，回主視窗按 VisualLatent 連接新 worker，再以「重新選擇 yolo」授權相同目錄、重新分析，未覆核 0、留待 1、已定案 3。管理中心另外開的獨立視窗點選資料夾時沒有跳出系統選擇器，改由主視窗完成授權。既有安裝版 0.2.3 的 503 和歷史啟動失敗根因仍未確認，不把開發主機結果推論至該安裝版。

| scene.png 物件 | 原標 → 建議 | SQLite 決定 / 最終類別 | 重啟回讀 | 僅改標註後 |
| --- | --- | --- | --- | --- |
| 11 | dog → cat | accept_suggestion / cat | 接受建議，v1 | 未覆核 |
| 22 | cat → dog | relabel / fox | 改標，fox 仍選取，v1 | 未覆核 |
| 33 | dog → cat | keep_original / dog | 保留原標籤，v1 | 未覆核 |
| 44 | cat → dog | defer / 空值 | 留待覆核，v1 | 未覆核 |

**來源保護**　以唯讀 SQLite 查詢核對同一物件快照前綴 `cbe62c` 的四筆 revision 均為 1。授權前、四次寫入後、重啟並重跑後的 SHA-256 全值逐檔相同。僅在隔離副本的 TXT 末尾加一換行，雜湊前綴變為 `b08e74391700`。同一路徑重新分析後仍為 44 個物件與相同 4 個候選，逐筆均未覆核，舊決定仍在資料庫。還原測試副本後完整雜湊再次相符。下列為原始比對清單。

| 相對路徑 | SHA-256 |
| --- | --- |
| classes.txt | `8e76b6a6605f605c34f56edf5c5134eb7ac7a80b591303dedf3df1eff42ebc93` |
| images/train/scene.png | `1b52902b2eb2f887cd7cd12146eeed7c449e68c85e855f4afd46c7b340e3705e` |
| labels/train/scene.txt | `b7b4045a2848be56b76ec33bd201930f8469e688b729b3d51d46a639cd1818d7` |

### 5.7 完整回歸

第 6 節逐項案例對照仍適用。A2 增加空字串、全空白及類別表外輸入，均 422。A4 增加類別表變更後的舊 PUT，回 409。A5 增加相同操作的完整回應比對及較新版寫入後再送原請求，回 409 且新版不變。R4 加入兩次 PUT 的 record ID 相等斷言。R5 確認取消重新分析沒有新工作，選擇捨棄才新增恰好一個工作、run ID 改變、沒送 PUT，重開沒有舊草稿。這些補測均通過。

| 實際命令 | 判定 |
| --- | --- |
| `npm --prefix web run build` | 通過，Vite 既有大型 chunk 警告 |
| `python -m pytest -q -rs tests/test_react_label_quality.py tests/test_cleanlab_review_store.py` | A1–A6、R1–R2 通過，9 passed。追加上述 API 斷言後以 `-q --tb=short` 重跑亦 9 passed |
| `python -m pytest -q -rs tests/test_react_curation_handoff.py -k readback` | 7 passed，7 deselected |
| `python -m pytest -q -rs -m e2e tests/e2e/test_react_label_quality_e2e.py` | B1–B5、R3–R6 通過，6 passed，0 skipped。包含固定權重及 23 張影像的 Streamlit／React 實跑 |
| `npm exec --yes -- @fission-ai/openspec@2.4.1 validate add-cleanlab-label-review --type change --strict` | 有效 |
| `npm exec --yes -- @fission-ai/openspec@2.4.1 validate --all --strict --no-interactive` | 4 個變更規格有效，0 failed |
| `git diff --check` | 通過 |

第一階段 A1–A6、B1–B5、R1–R7 全部通過。實機驗收範圍限上述開發主機。下一階段由 `enhance-cleanlab-review-workspace` 1.1 核對基線及效能。
