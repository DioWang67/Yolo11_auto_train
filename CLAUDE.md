# Yolo11_auto_train：給 AI 協作者的專案規則

本檔補充使用者的全域設定，不取代它。系統全貌見工作區的 `docs/SYSTEM_SPEC.md` 與本 repo 的
`docs/ARCHITECTURE.md`（跨專案合約在 §1）。

## 1. 範圍：先把在用的路徑做穩，不擴充沒人用的

- **主路徑**：檢測站送來的補訓與新模型工作（交接檔 → 背景訓練 → 部署關卡 → 交易式部署）。改動以這條路徑為優先。
- **凍結**：維持可用、會修 bug，但不加功能、不擴充。
  - autotrain 自動訓練（`configs/autonomous_training.yaml` 出貨為 `enabled: false`）
  - `scripts/` 下的實驗腳本（`autotrain_*`、`vision_*`、`golden_*`、`bootstrap_poc.py` 等）
- **將啟用、尚未完整（不急）**：PCBA1 的訓練，包含 anomalib 訓練與部署、位置檢測補訓。anomalib 的訓練和打包
  （含相容性戳記與 `input_transform`）能跑；報告標為不可部署的結果，`deploy`／`package` 會拒絕（LIF-09），部署也有鎖。
  但部署沒有版本號、會直接覆寫，也沒有驗收重播（規格書 LIF-08、TBD-06）。預設模型 Padim/layer1 分不出 Cable1/A
  的板子；PatchCore 加 `--pre-trained`（resnet18 權重隨 repo 附上，離線可訓練）在沙盒的 AUROC 0.98 是依影像
  切分測的，偏樂觀；依板子切分時平均只有 0.75（2026-12-28），還不能說分得出好壞板。只用 07-29 影像訓練時，11-30 之後的畫面
  幾乎全被判異常，要用近期多天、多片板子的影像重訓，並依板子切分評估。改到這條路徑前，先確認相關缺口處理了沒有，不要在缺口上再疊新功能。
- **新功能動手前先回答**：誰會用？什麼時候開始用？答不出來就先問使用者，不要先做。

## 2. 完成定義：測試全綠不等於完成

回報「完成」前，下面四項都要做，回報裡附上指令與結果。做不到的項目要明寫「未驗證」和原因。

1. **靜態檢查**（和 CI 的 quality job 相同）
   - `python -m ruff check src tests`
   - `python scripts/lint_ratchet.py`（見第 3 節）
   - `python -m mypy src/picture_tool`
2. **測試**：`python -m pytest --ignore=src/picture_tool/libs/labelImg`
3. **真的跑一次**，依改動的位置選：
   - **訓練、評估、部署、交接檔**：在工作區的沙盒複本裡（把 `workspace.yaml` 指到的資料夾複製一份，不要動正式的
     `data/` 和 `models/`），用啟動器實際使用的 `yolo_train_py311` 環境跑一次。epochs 可以調小，但要真的呼叫 Ultralytics
     和 MLflow。確認：`pipeline.log` 走到最後一步；工作的 `status.json` 進入終態，沒有停在 training；有部署的話，
     沙盒裡 `models/<產品>/<區域>/yolo/deployment_manifest.yaml` 的版本有更新。
   - **畫面**（訓練工具、LabelImg）：實際開起來操作一次。
   - 假的 runner 和 mock 只能證明接線正確，不算「跑過」。
4. **版本文件**：在同一個變更裡記錄，不要留到切版。
   - `CHANGELOG.md` 的 `[Unreleased]` 加一條（本專案沒有修訂 Excel；版本號在 `pyproject.toml`）。
   - 改動會影響整合系統時（訓練、部署、交接檔、模型包格式），也在 yolo11_inference 的
     `docs/yolo_inference_RevisionNote.xlsx` 與 `_ZH_TW.xlsx` 各加一列，版本欄寫 `Unreleased`，Commit 證據寫
     `訓練：<sha>`，兩版逐列對應。
   - 驗證證據當下填：commit、CI run ID、測試數、環境、沙盒實際執行的結果。沒有的寫 `NOT RECORDED`，不要猜。
   - **升版**：會改到訓練、部署或交接行為的 PR 合併進 main 後，當天切版：改 `pyproject.toml`，把 CHANGELOG 的
     `[Unreleased]` 改成版本號（0.x 階段：修正 → PATCH，新能力或不相容 → MINOR）。只改文件、測試或 CI 的變更不升版。

由來：2026-10-19 升級 ML 套件後，mlflow 3.17 讓每個 YOLO 訓練工作在第一步靜默結束，狀態永遠停在「訓練中」。
假 runner 的測試一直全綠，12-01 在沙盒裡真的訓練一次才發現。本專案的 CHANGELOG 從 2026-03-10 的 0.4.0 之後
沒有再切版，09 月的 autotrain 工作完全沒有寫進去。

## 3. 程式碼守則

CI 用 `scripts/lint_ratchet.py` 守住下列規則：每個檔案、每條規則的違規數只能減少，不能增加。2026-12-02 既有的
171 筆記在 `scripts/lint_baseline.json`，分批清掉。

| 規則 | 擋什麼 |
|---|---|
| `BLE001`、`S110`、`S112`、`E722` | 吞掉例外 |
| `C901`、`PLR0912`、`PLR0915` | 過大的函式（複雜度 > 10、分支 > 12、敘述 > 50） |
| `S105`、`S106`、`S107` | 寫死的密碼或 token（測試檔不算） |

- `# noqa` 繞不過它，工具刻意忽略 noqa。真的需要例外時，用 `--update` 提高基準線，並在 commit 訊息寫理由。
  修掉舊的違規後，也要用 `--update` 把降下來的數字鎖住，否則 CI 會提醒。
- **例外處理**：寫具體的例外型別。只有執行緒、子程序、外部呼叫的邊界可以接住所有例外，而且必須
  `logger.exception`（留下 traceback），並把失敗回報出去（Signal、`status.json`）。只記 log 就繼續不算回報。
  範例：`src/picture_tool/gui/task_thread.py` 的 `WorkerThread.run()`。
- **不可靜默降級**：設定、模型或必要資料缺失時，要明確失敗並讓工作標成失敗。不可只寫一行 warning，然後
  跳過一個步驟繼續訓練或部署。
- **測試**：不可為了讓測試通過而刪除或放寬既有的斷言和預期值。修 bug 先寫一個會失敗的測試。改到既有測試時，
  回報裡逐一說明原因。
- **相依套件**：不新增 requirements 以外的套件，除非使用者同意。ML 套件（torch、anomalib、lightning、
  ultralytics 等）整組鎖定，只能一起升級。
