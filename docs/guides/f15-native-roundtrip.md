# F15 四端交接驗收
## 2026-12-26 自動同步（本機開發版，未發布）

**使用方式**　在支援同步的 NativeApp 開啟 LV，授權一個 YOLO 資料集，完成偵測物件分析並保存基準 S1。開啟同一個 NativeApp 的受信任 Viewer，載入相同資料與綁定 S1 的偵測結果。先排入本批所有交辦，再逐筆交給 Annotation。儲存會將候選送回 Viewer。接受後 LV 自動記錄進度，整批接受後自動建立 LV V2 與資料集中心的新版本。Viewer 會顯示 NativeApp 版本識別前 12 碼。無須下載 ZIP、轉換 JSON 或另存修正檔。

**支援範圍**　此次驗收以乾淨的來源版本、classes.txt、正向影像、每圖一個 Annotation 矩形修訂或補標為限。Viewer 的 line-a/001.png 對應 LV 的 images/train/line-a/001.png。需保留相對路徑與類別順序。現有手動模式保留。尚未驗收連續多批疊加到已修訂的版本、跨機多人、強制斷電、分割、正式網站或正式安裝組合。測試使用路線圖指定的兩張 640 × 480 PNG 與固定外部偵測，不是 COCO 或現場模型推論。

### 契約與失敗處理

- NativeApp 用實際編輯器回執核對接受的矩形。只對開啟且授權相符的 LV 工作階段送出 `NATIVEAPP_VIEWER_SYNC_V1`。LV 的 `POST /api/v1/runs/{run_id}/cleanlab/versions/viewer-sync` 接收 evidence v1、commit 與 expected_revision。先預覽，再核對版本與來源並寫入。回覆包括 status、number、revision、batch、items。原有 labeling_task v1 保持不變。
- 只有基準時，NativeApp 會在需要時建立原始快照。尚有待辦就保留 pending，沒有修訂版。當 LV 回覆 applied，NativeApp 用同一批次、修訂與修改前後的框另建不可變版本。原始影像、標註與缺檔狀態不動。
- 兩端分步寫入。若 LV 已完成而 Host 寫入失敗，Viewer 保留同批待送，重試沿用 LV 回執。收到 NativeApp 版本識別才顯示成功。若來源或基準不符，先恢復正確的資料與授權，在同一份 Viewer 資料開啟時等待重試。相衝突的修訂不會被強制覆蓋。

### 四端實測與重跑

使用安裝版 Evaluation 的隔離副本，置入 NativeApp 開發原始碼、LV React 建置及受管 API、Viewer 本機 trusted-web 建置和既有 Annotation。測試程式指定隔離的選檔路徑、開啟工作區、完成 LV 基準設定並核對 API。自動流程沒有用驗收程式轉檔、呼叫同步端點或代建 V2。最後一輪四次啟停都通過，下載目錄為空。測試結束未發布或修改使用者安裝。

| 實測項目 | 結果 |
| --- | --- |
| 兩張同名異圖 | A 有兩框，B 缺標註且外部偵測為零。未標池起始 1 張。 |
| 退回、重送、取消 | A 退回沒有新增版本，重送接受後記錄進度。B 取消、取消退出、關閉再重開都保留同一批，只需續辦 B。 |
| 衝突與自動重試 | 接受 B 前暫時調換測試副本的類別順序。Viewer 保留決定，NativeApp 停在 V1。恢復後自動完成，未再點接受或重試。 |
| 兩端版本與畫面 | LV 已開啟的清單自動顯示 V2。LV 修訂 c177bffcc196 與 NativeApp 版本 4e98ac994f64 的 revision 相同，Viewer 顯示的 NativeApp 識別相符。版本與發布面板顯示 Viewer 自動同步與兩張差異。 |
| 原框和新增框 | A 改一框，另一框不動。B 新增一框。逐框比對編輯器回執，共三框，未標池歸零。 |
| 還原與重開 | 分別在兩端還原 S1 得 S3，S2 保留。再次重啟後 S1 與 S3 無差異，B 回到未標池。四輪均釋放租約和控制埠。 |

單端與契約回歸共 240 項通過（LV Python 60、Viewer Node 90、NativeApp Python 32、桌面 Node 58）。含回執不符、未授權、變更工作階段、重送及原生版本寫入失敗。LV 測試另有一項 Starlette 相依棄用警告。跨程序中途寫入失敗以測試注入，未在四端實機強制斷電。

沿用下方重跑所需環境，在 LV 根目錄用 macOS 的新隔離副本執行。H 指向含本次修改的 NativeApp 工作樹。指令完成後可清掉本次 mktemp 目錄，驗收證據另存於 output/vision-f15/journey-*/qa/evidence，包含 autoA、autoCancel、autoB、failed、lv-synced、native-synced、native-diff 和兩端三版資料。

```sh
set -e
H="$HOME/code/nativeApp_v2-daily-vision"
qa=$(mktemp -d)
export APP="$qa/NativeApp Sync QA.app" LV_QA_DIST="$qa/lv-dist"
cp -cR "$HOME/Applications/NativeApp Evaluation.app" "$APP"
cp -R "$H/apps/desktop/" "$APP/Contents/Resources/app/"
cp -R "$H/python/nativeapp_platform/" "$APP/Contents/Resources/python/nativeapp_platform/"
(cd web && npm run build -- --outDir "$LV_QA_DIST")
python verify/f15_native/run.py --auto-sync
```

## 舊版相容流程與先前驗收

2026-12-26 在 macOS 使用已安裝的 NativeApp Evaluation 261225_0235，搭配隔離的開發註冊與測試資料。LV 0.2.29 取自工作樹 be5e1a3 加本機變更，Annotation 0.2.0-dev 取自 3b19d004 加本機變更。Viewer 取自 fe6ca6f 加本機變更，在測試目錄編譯 trusted-web。驗收以[路線圖第 6.1 節](../product/vision-ai-platform-roadmap.md#journeys)的兩張 640 × 480 PNG、固定外部偵測檔及 YOLO 標註進行。LV 物件分析使用本機 DINOv2 ViT-S/14 與 PCA。

### 檔案交接方式

1. 在 LV 對同一份 YOLO 訓練資料做物件分析，建立 S1。從 CleanLab「資料集版本與獨立評估」下載 V1 選取清單，另存為 `s1.json`。Viewer 讀取的 `line-a/001.png` 對應 LV 的 `images/train/line-a/001.png`，B 同理。請保留原本的 `detections.json`。
2. Viewer 選取問題與物件，經 NativeApp 直接交給 Annotation。儲存會回到 Viewer，候選仍須接受或退回。匯出「已接受標註」ZIP，並在交辦清單匯出同一時刻的「選取對照」JSON。
3. 在 LV 的 Python 環境執行以下指令。若 B 已取消，必須一併提供完整對照檔，否則 ZIP 只含已接受的 A，會被視為單筆批次。工具只輸出新檔，遇到同名檔停止。請保留原 ZIP、對照與預測檔供稽核。

```sh
python scripts/cleanlab_viewer_import.py acceptedA.zip detections.json s1.json partial.json --evidence evidenceCancel.json
python scripts/cleanlab_viewer_import.py accepted.zip detections.json s1.json review.json --evidence evidenceFinal.json
```

4. 在 LV 選擇 V1 和「預覽覆核 JSON」。可先確認匯入 `partial.json` 保存中斷進度，這時不會建立 S2。續辦 B 後用同一份 S1、最新 ZIP 與對照產生 `review.json`，檢查原框、新框及兩筆狀態後確認匯入。兩次批次識別相同，B 的嘗試識別必須不同。已接受的 A 不得被悄悄修改。
5. LV 和 NativeApp 資料集中心各自管理版本。驗收程式從 LV S2 的公開選取結果，按相對路徑和影像雜湊核對後，在資料集中心的獨立測試副本中寫入 YOLO 框，保留 A 第二行原標註。透過 Host 的資料集操作建立快照、比較、重新連結與還原。S2、S3 的名稱含 LV 修訂識別。還原建立新版，來源檔案維持原狀。

轉換工具只涵蓋 S1、正向影像、訓練集、每圖一個交辦目標與矩形標註。取消只支援未標註的補標交辦。重複或不明確的物件、不同批次的選取對照、類別不明、預測與原始紀錄不符都會被拒。沒有擴充 labeling_task v1 的頂層欄位。

### 重跑檔案交接

在 LV 根目錄執行。macOS 須已安裝 NativeApp Evaluation、受管環境、LV 的 DINOv2 權重與三個已註冊項目 visuallatent、annotation-standalone 和 yolo-provider。使用有 LV 相依套件及 Python Playwright 的虛擬環境，先建置 LV 與 Annotation 的 web/dist，Viewer 和 Annotation 的 web/node_modules 須可用。預設路徑為 LV 上層的 Annotation、其同層的 YOLO_Image_Viewer，以及使用者 Applications 內的 NativeApp Evaluation.app。可用環境變數 A、V、APP、N 指定 Annotation、Viewer、Host 和已安裝的 Store。

```sh
python -m pytest -q tests/test_cleanlab_viewer_import.py tests/test_cleanlab_versions.py tests/test_cleanlab_active.py tests/test_cleanlab_unified.py
python verify/f15_native/run.py
```

程式建立全新目錄 `output/vision-f15/journey-*/`。會啟動可見視窗並切換焦點，請讓它操作至結束。測試只在獨立的 Electron 工作階段提供本機 Viewer 靜態檔，選檔與確認視窗由測試程式操作。實際由 Host 核發授權、啟動工作程序、處理前景檢查與交辦。Annotation 候選回應在編輯器關閉前讀取並原樣轉交。LV 使用 React 預覽與確認，版本及選樣核對另走受管 HTTP API。沒有改動既有安裝、發布網站或替換權重。

### 原有檔案交接驗收紀錄

最後一輪 Viewer 建置為 261226_0947。四階段實測與關閉均通過，回歸測試 57 項通過，另有一項 Starlette TestClient 相依套件棄用警告。下表保留這一輪的識別前 12 碼，重跑時以新產生的完整對照為準。

| 修訂 | NativeApp | LV |
| --- | --- | --- |
| S1 | d845592df118 | 5af5d21320af |
| S2 | 1ae2e76b224e | eeedc5e772be |
| S3 | 989e5df1b86a | 414fa1387d8b |

| 項目 | 實測結果 |
| --- | --- |
| 初始分流 | A 兩框，可修訂。B 缺 TXT，外部推論成功且零框，未標池 1 張。兩張同名圖的指紋不同。 |
| A 退回再接受 | 原始偵測框保留小數，ROI 為 [10, 20, 111, 81)。第一個候選退回，第二個接受，校正後約 [38, 36, 126, 94]。另一個物件的識別及座標不變。 |
| B 取消和中斷 | 實際畫框後放棄，沒有送出候選。部分匯入後仍只有 S1。關閉再開後逐欄比對 Viewer 清單，LV 仍記得同一批。只重送 B，接受 [272, 162, 368, 222]。 |
| 驗證失敗 | 測試副本替換圖片、改類別表、改原標註、覆核檔使用錯誤雜湊、以不同批次識別送出過期 S1 均回 409。取消預覽沒有寫入。 |
| S2、重送及回讀 | 兩端比較各得一框修改和一框新增，共三框。未標池歸零。重開和同批重送均讀回原回執，沒有額外版本。 |
| S3 和搬移 | NativeApp 拒絕同名異內容副本。重新授權正確搬移副本後保留既有識別。兩端 S1 與 S3 無差異，B 回到未標池，重開仍可查 S2。 |
| 原始資料 | Viewer 測資與來源逐檔比對，LV 原圖、原標註、缺標狀態保留。只有獨立的資料集中心測試副本接收 S2 檔案。 |
| 關閉 | 第一次取消退出後仍查得到原批次。四輪啟停後都檢查受管租約為空、Host 控制埠已釋放。 |

每次執行的 `qa/evidence/crosswalk.json` 將 Viewer 任務、各次嘗試、Annotation 候選、LV 物件和 NativeApp 版本串在一起。另有 `evidenceReopened.json`、`receipt.json`、`native-diff.json`、三版選取清單和操作截圖。不要公開整個測試 Store 或瀏覽器設定檔。

**當時的檔案流程邊界**　跨端實測使用本機建置、隔離授權與固定外部預測。Viewer 到 LV 需檔案轉換，LV 到資料集中心需另外建立版本。未驗證線上網站、正式安裝組合的自動同步、真實 YOLO 推論與分割模型、多人同時操作四端或硬斷電。相同位元組的不同項目、索引重排、並行重送、資料庫失敗回滾及保留集隔離另有 LV 測試，未逐一套用至四端。
