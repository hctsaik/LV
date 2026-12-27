# LV CleanLab 開發與驗收交接

## 2026-12-19 驗收摘要

| 階段 | 已通過案例 | 驗收紀錄 |
| --- | --- | --- |
| 1 標籤覆核 | A1–A6、B1–B5、R1–R7 | [第 6 節逐案對照與第 7 節實機補驗](changes/add-cleanlab-label-review/tasks.md)。R7 在 macOS 開發主機通過。 |
| 2 工作區 | W1–W6 和 NativeApp | [進度、近鄰、復原、批次和效能](changes/enhance-cleanlab-review-workspace/tasks.md) |
| 3 匯出 | C01–C10 | [CSV、JSON、YOLO 副本解壓與重跑](changes/add-cleanlab-cleanset-export/tasks.md) |
| 4 本機模型輔助 | M1–M10 | [分組、評分、跨模式覆核及重啟](changes/add-cleanlab-model-assisted-review/tasks.md) |
| 5 資料品質檢查 | COCO 初核、框與影像檢查、Annotation 回讀、排名比較與重評 | [安裝版驗收與資料限制](changes/add-cleanlab-dataset-audit/tasks.md) |
| 6 優先覆核 | 多模型共識與分類別門檻只改排序，完整清單連續覆核 | [COCO 對照、14 筆回復及 0.2.9 安裝紀錄](changes/add-cleanlab-review-priority/tasks.md) |

前四階段的實機紀錄來自隔離的 NativeApp Desktop 開發主機。第五階段已更新本機既有安裝版，並在 0.2.5 完成原生選擇器授權、COCO 影像分析和 Annotation 往返。0.2.6 修正貼邊框儲存，已核對前後端版本、重新掃描、覆核讀寫與同一份 Annotation 回傳檔。先前 0.2.3 的啟動及選擇器問題在此次流程未重現，歷史根因仍未確認。

## 直接貼給實作 AI

每輪交付一個階段。下列提示詞可重複貼用。若要指定階段，把第一句的「自動續做」換成表內的變更名稱。

```text
請在 LV 儲存庫依 openspec/cleanlab-handoff.md「自動續做」一個階段，完成該階段能執行的開發與驗收。
先讀交接指引、該變更的 proposal.md、specs 內的 spec.md、design.md 和 tasks.md，再檢查 git status 與現有程式。
列出這一輪的變更名稱、第一個待辦編號、前置條件，接著直接動手。第一階段先檢查 4.3 的環境，再從 5.1 依序做。
每次只處理一個未勾任務。先依指定資料和案例補測試，記錄修正前結果，做最小修改，再跑指定測試及相關回歸。改前端後先 build 再跑 Playwright。
每完成一項就更新該 tasks.md，附實際命令、結果和證據。保留歷史紀錄、使用者既有修改及來源資料。不要刪減需求、停用測試或自行降低通過條件。
遇到失敗先查明並修正。若缺少實機、授權或權重，保留未勾，寫下阻礙和重跑方法，繼續所有不依賴它的項目。
最後跑本階段完整回歸及 OpenSpec strict，逐項回報通過、失敗、未驗證、證據位置與下一個任務。只完成規格驗證不能宣稱產品驗收通過。
```

要讓同一個 AI 連續完成全部工作，可在提示詞末尾加上「本輪範圍改為六個階段。每階段先記錄結果，再依交接條件繼續下一階段，全部做完後給一份總表。」

## 順序與接手位置

| 順序與變更名稱 | 主要交付 | 接手與驗收 |
| --- | --- | --- |
| 1. [add-cleanlab-label-review](changes/add-cleanlab-label-review/tasks.md) | 修正公開資料、快取與跨模型決定，補跨頁、鍵盤和草稿保護 | 先查 4.3，執行 5.1–5.5，補 5.6、4.3，最後 5.7。核對 A1–A6、B1–B5、R1–R7。 |
| 2. [enhance-cleanlab-review-workspace](changes/enhance-cleanlab-review-workspace/tasks.md) | 篩選進度、近鄰證據、排除、歷史復原、連續及批次覆核、效能 | 從 1.1 建測資和量效能，先後端再 GUI。核對 W1–W6 與 4.3 實機。 |
| 3. [add-cleanlab-cleanset-export](changes/add-cleanlab-cleanset-export/tasks.md) | 完整報表、預覽、另存修正版 YOLO ZIP | 從 1.1 確認版本及來源盤點。核對 C01–C10，須下載、解壓並重新分析。 |
| 4. [add-cleanlab-model-assisted-review](changes/add-cleanlab-model-assisted-review/tasks.md) | 選用本機三折分類器，依折外分數排序，沿用人工覆核及匯出 | 從 1.1 確認共用介面。核對 M1–M10，須實際訓練、驗證分組隔離及跨模式回讀。 |
| 5. [add-cleanlab-dataset-audit](changes/add-cleanlab-dataset-audit/tasks.md) | 全圖框檢查、重複與跨分割配對、Annotation、進度與重評 | 準備原圖及含信心值的 YOLO 預測。依 1.1–1.6 核對，再依 2.1–2.4 執行回歸與安裝版複驗。 |
| 6. [add-cleanlab-review-priority](changes/add-cleanlab-review-priority/tasks.md) | 原始近鄰清單、多模型共識和自動門檻 | 依 1.1–1.6 及第 3 節驗收。按紀錄鍵比對完整排名，確認跨頁、同筆重選及原始排序讀回。 |

**自動續做方式**　按表格順序檢查各 `tasks.md` 的未勾項和上次結果。先重查外部阻礙是否解除。取第一個仍有可執行工作的階段，從尚未完成的步驟繼續。已完成的項目保留原紀錄，回歸失敗則另記失敗並修復。每個階段的 F1、F2 等測資名稱只在該階段有效。

**階段交接條件**　後續工作需要前階段的實際程式和通過的相關測試。第一階段須交付可信的來源快照、決定讀寫與舊 API。第二階段須交付逐筆版本、撤回及完整歷史。第三階段須交付共用匯出計畫和報表。第四階段沿用前三階段的介面。第五階段依賴來源盤點、人工決定、模型分組及原生標註交接。第六階段沿用同一批原始特徵與覆核快照，優先排序只改變順序。無論設定如何，每個原始候選在同一清單內都只出現一次。若僅剩外部環境阻礙，可繼續不依賴該環境的項目，保留之前的缺口。若所需介面缺失或測試失敗，先處理前置問題，不得用假回應作為整合通過的證據。

**原始交接時的缺口（歷史紀錄）**　第一階段第 1–4 節有歷史結果。先前 NativeApp 已能啟動並覆核整圖，物件級選擇資料夾曾回 503。真實 DINOv2 一致性測試曾因權重缺失略過。重跑後追加日期、版本和實測結果。`/api/v1/health` 回 200 只能證明 worker 有回應。資料夾授權、框線、儲存及重啟讀回都要分別確認。

## 每輪執行方式

1. 在 LV 根目錄執行下方檢查，記下分支、起始 commit 及原有修改。`list` 只統計勾選。`validate` 只驗證規格。以 `spec.md` 的各個 Scenario 作為產品通過條件，以 `design.md` 查介面和資料限制，以 `tasks.md` 安排實作順序。若文件或實作有矛盾，先記下對應需求和可重現案例，保持資料保護及已列通過條件。
2. 用本階段的最小資料寫測試，檢查樣本數、候選數、類別與排序。先跑指定子集。若原程式已符合需求，保留回歸測試和證據即可。每次只改解決這一項所需的程式。驗證失敗時保留錯誤，再修正並重跑同一命令。
3. 逐項對照 UI 文字、實際操作、API 回應、SQLite 版本或下載內容。需要真實視窗、真實模型、NativeApp 的案例分開記錄。對同一個案例若只完成部分操作，列明成功步驟和未驗證部分，暫不勾選。
4. 在 `tasks.md` 末尾追加本輪結果。成功項目才由 `- [ ]` 改為 `- [x]`。報告型任務可在完整記錄後勾選，不會連帶通過其中失敗或未驗證的產品案例。最後檢查差異，只交付程式、測試與去識別的必要證據。

```sh
git status --short --branch
git rev-parse --short HEAD
npm exec --yes -- @fission-ai/openspec@2.4.1 list --json
npm exec --yes -- @fission-ai/openspec@2.4.1 validate --all --strict --no-interactive
```

### 測試環境

優先使用已能執行 LV 的 Python 虛擬環境與現有前端套件。缺相依套件時，在專案專用虛擬環境執行所需的安裝步驟。`npm ci` 會重建前端相依套件，僅在需要時執行。

```sh
python -m pip install -r requirements-streamlit-reference.txt pytest httpx playwright
python -m playwright install chromium
npm --prefix web ci
npm --prefix web run build
```

- 每個案例用獨立的暫存資料及 `LV_CACHE_DIR`。只有同一案例的重啟測試重用該目錄。記錄測試前後來源相對路徑及 SHA-256 清單。僅可在隔離副本模擬來源變更。不要提交資料集、權重、快取、授權碼、完整本機路徑或資料庫。
- 權重位置見 [MODELS.md](../MODELS.md) 及第一階段 R6。`LV_TEST_MODELS_DIR` 交給測試，`LV_MODELS_DIR` 交給實際 worker。保留測試內建的權重雜湊檢查。Playwright 缺 Chromium、缺建置或跳過測試時，查 `-rs` 的原因後補齊環境再試。Browser 測試透過介面切換語言，或在導覽前按 `useUiLanguage` 的實際設定初始化。現有前端使用 `lv.interfaceLanguage.v2`（`zh-Hant` 或 `en`），不能假設舊測試的預設語言仍適用。
- NativeApp 須確認已載入本輪建置，從主機選擇器取得資料夾授權。若失敗，記錄外殼、LV 版本與來源 commit、失敗步驟、狀態碼、去識別日誌及可重跑步驟。另列可正常執行的瀏覽器測試。

### 回歸範圍

每階段先跑各自 `tasks.md` 的命令與實機流程，再跑已交付階段的回歸。下方為全部六階段程式和測試都已建立時的合併清單。尚未到該階段的測試檔不用提前建立。已到該階段卻缺檔或測試數為零，須補測。

```sh
python -m pytest -q -rs tests/test_react_label_quality.py tests/test_cleanlab_review_store.py
python -m pytest -q -rs tests/test_react_curation_handoff.py -k readback
python -m pytest -q -rs tests/test_cleanlab_workspace.py tests/test_cleanlab_export.py tests/test_cleanlab_model_assisted.py tests/test_cleanlab_audit.py tests/test_cleanlab_priority.py
npm --prefix web run build
python -m pytest -q -rs -m e2e tests/e2e/test_react_label_quality_e2e.py
python -m pytest -q -rs -m e2e tests/e2e/test_cleanlab_workspace_e2e.py tests/e2e/test_cleanlab_export_e2e.py tests/e2e/test_cleanlab_model_assisted_e2e.py tests/e2e/test_cleanlab_audit_e2e.py tests/e2e/test_cleanlab_priority_e2e.py
npm exec --yes -- @fission-ai/openspec@2.4.1 validate --all --strict --no-interactive
git diff --check
```

## 跨階段必須一致的規則

| 項目 | 實作及檢查重點 |
| --- | --- |
| 來源與紀錄 | `run_id` 識別這次分析。`snapshot_id` 綁定來源與有效標籤。`record_id` 區分同名圖及同圖不同框。相同來源重跑可讀回，來源改變不得沿用過期決定。 |
| 排名與進度 | 舊摘要仍是前 30 筆。工作區使用所選模型與 `ranking_source` 的完整排名。`ranking_id` 識別排名版本。計數涵蓋整份排名，篩選只改可見結果，報表涵蓋整個來源快照。 |
| 決定與復原 | 未覆核和留待覆核分開。接受、保留、改標、排除才算定案。復原會新增版本，撤回至未審仍保留 `record_revision`。過期寫入須拒絕，同一操作重送不得新增版本。 |
| 批次與匯出 | 批次先明選再預覽，確認時重新驗證，整批成功或回滾。匯出使用 `export_version` 核對完整快照與決定，僅另存副本。兩種預覽不能共用憑證。 |
| 證據與模型 | 近鄰票數、對照圖和模型分數分開。批次接受僅限過半的近鄰建議。模型分數由本機三折訓練產生，驗證及測試資料不得參與。任何建議都須經人工確認才成為決定。 |

## 每輪回報範本

```text
日期／變更名稱／起始 commit／實測建置版本
已修改的程式、測試與文件
任務編號｜案例編號｜通過／失敗／未驗證｜實際命令或操作｜預期與實際結果｜證據位置
自動測試各組的 passed、failed、skipped 數量與略過原因
NativeApp 整圖／物件、真實模型、固定向量瀏覽器測試各自的結果
來源雜湊前後比對、效能前後數字或匯出重跑結果（依本階段適用項目）
尚未勾選的編號、阻礙、重跑命令或實機步驟
下一輪先讀的變更名稱、任務編號與第一個操作
```

已執行且斷言不符、程式報錯或超過明定時限，記為「失敗」。未執行、略過、沒有收集到案例，或因環境中斷而無法判定，記為「未驗證」。例如選擇資料夾回 503，該操作記為失敗，後面的實機畫框與重啟回讀記為未驗證。兩者都須保留未勾。
