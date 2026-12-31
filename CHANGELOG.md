# Changelog

All notable changes to this project will be documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

---

## [Unreleased]

---

## [0.10.2] — 2026-12-31

0.10.1 上的 PATCH，#74 合併當天切版。部署中斷留下的鎖會自動清掉，停止不再強制終止。和 yolo11_inference 2.8.4 一起或分開更新都可以。
訓練本身與交接檔（schema 7）沒有改變。

### Fixed
- 部署程序被強制結束後，下一次部署不會再一直逾時。站點鎖 `.deploy.lock/` 現在有 `owner.json`，記錄是哪個程序上的鎖。
  確定那個程序已經不在這台電腦上時，下一次部署會清掉殘留的鎖、寫一筆警告，然後繼續。
  主人還在執行、沒有記錄主人（檢測程式或舊版上的鎖）、別台電腦、記錄損壞或查不出狀態的鎖，一律不清。
- 一般部署、runtime pair、anomalib 三條部署路徑改用同一份上鎖程式（`deploy_lock.py`）。
- 工程視窗按停止或關閉時，不再於 10 秒後強制終止執行緒；那會把鎖留在站點，也可能讓程式當掉。
  現在會等目前的步驟到安全點才停，狀態列顯示「正在停止，完成目前步驟後結束」，視窗在停好之後才關。
  停止後顯示 `Pipeline Stopped`，不再顯示成錯誤。關卡 5 進行中按停止，最久要等它跑完（約 1～2 分鐘）。
- 停止得太晚、部署其實已經完成時，紀錄不再說「部署完成前已停止」，改為請人看紀錄裡最後完成的步驟。

### Changed
- 只有 YOLO 訓練和部署會在中途檢查停止。anomalib 訓練、評估、影像增強、批次推論按停止後，會做完目前這一步才停；
  以前是 10 秒後強制終止。不想等或真的當住時，從工作管理員結束程式；留下的鎖由下一次部署清掉。
- 清過殘留的鎖之後，模型資料夾會留下一個很小的 `.deploy.clearing`，用來防止兩個程序同時清鎖，不用刪。

---

## [0.10.1] — 2026-12-30

0.10.0 上的 PATCH，#72 合併當天切版。補訓的驗收關卡改用產線正在用的顏色判定。要和 yolo11_inference 2.8.3 一起更新。
訓練本身與交接檔（schema 7）沒有改變。

### Fixed
- 補訓的驗收關卡（Gate 5）改用產線正在用的顏色。以前用模型資料夾的 `color_stats.json`；產線用的是啟用中發版裡的
  顏色基準，Cable1/A 的資料夾是較舊的一份，所以連產線現用的 1.0.6 也過不了（250 張誤殺 51、退步 43），補訓一定被擋。
  現在 1.0.6 通過（誤殺 2、退步 0），較舊的 1.0.5 仍被擋下（誤殺 12、退步 10）。部署設定多一個
  `inspection_releases_root`，由交接檔的站點資料夾推得，交接檔格式不變（schema 7）。沒有發版的產品照舊。
  要和 yolo11_inference 2.8.3 一起更新：配舊版推論端時，這一關會因為不認得參數而不通過，不會誤放。
- 訓練產生的顏色檔如果沒有被關卡判定過，部署時不會寫進站點，站點的 `color_stats.json` 維持原樣。
- 通過關卡後、寫入站點前，如果產線換了發版，部署會停止並說明原因。
- 驗收程式還沒寫出報告就停止時，錯誤訊息會寫出真正的原因，不再只說找不到報告。中文原因不會變成亂碼。

---

## [0.10.0] — 2026-12-29

0.9.0 上的 MINOR，#70 合併當天切版。訓練工具的視窗出現後會通知推論端。要和 yolo11_inference 2.8.0 一起更新：
配 0.9.0 時，推論端的「訓練工具」按鈕要等 60 秒才恢復。訓練、部署與交接檔（schema 7）沒有改變。

### Added
- 訓練工具的視窗出現後，在標準輸出印一行 `WINDOW_READY <視窗代碼>`，讓開啟它的推論端知道已經開好，並能把視窗帶到最前面。
  從按下到視窗出現約 9～13 秒（環境檢查和載入程式各約 4 秒），推論端以前沒有任何提示，操作的人會重複按，開出好幾個。
  背景補訓（`--background`）不印。推論端已關閉、沒有人接收時照常執行。舊版推論端只會把這一行寫進 log。

---

## [0.9.0] — 2026-12-29

0.8.0 上的 MINOR，#68 合併當天切版；也包含 12-28 移除的舊模型檔（#66）與 PatchCore 更正（#67）。補標存檔後核對框數，
沒做完會暫停而不是卡住，LabelImg 看得到草稿框、存好的標註也會加入訓練。要和 yolo11_inference 2.6.0 一起更新：
應有框數由推論端帶過來，舊版推論端送來的工作照舊處理，畫面顯示沒有檢查。交接檔維持 schema 7。

### Added
- 補標存檔後核對框數。每個類別的框數和產品設定（推論端 `expected_items`，經待標註清單的 `expected_class_counts_json` 帶過來）
  不同時，這張不會加入訓練資料，改為逐張開視窗詢問（`gui/label_count_dialog.py`）：畫出影像與框，寫明少了或多了什麼。
  「回去修正」是預設，會自動重新開啟標註工具；「板子真的是這樣，照用」才會加入，並把時間、樣本、
  標註雜湊與差異寫進工作資料夾的 `label_count_confirmations.jsonl`。確認只對那一份標註有效，標註再改過會重新詢問。
  按 Esc 或關閉視窗是「晚點再處理」：這一輪不加入任何標註，背景程式結束，工作記為 `cancelled`，之後從補訓進度的
  「開啟／繼續補標」接著做。詢問途中從推論端要求停止也一樣，不會再改寫停止後的狀態。
  沒有應有數量的案件（舊工作、沒設定 `expected_items` 的產品）照舊處理，畫面顯示有幾張沒有檢查。
- 「確認 NG」的影像有人改過框時，算成有修正的資料，會啟動補訓。補訓至少要有一張修正過的資料才開始，
  而「確認 NG」原本一律算「AI 本來就對」；現在這種影像也可能先補框，照舊算的話，整批只有確認 NG 時
  補了框也不會訓練，訊息還說「本批只有原本就辨識正確的照片」。有人改過框的樣本在晉升時寫進工作資料夾的
  `label_corrections.jsonl`（樣本、標註雜湊、時間）；選「照用」而沒有改框的不算。

### Fixed
- 補標沒做完就關閉 LabelImg，工作會卡住：背景程式還在跑，狀態停在 `waiting_annotation`，推論端因此不讓人繼續，只能取消。
  2026-12-28 試用時遇到。現在會跳出最上層的訊息，寫明各原因還有幾張，然後把工作記為 `cancelled`，從補訓進度的
  「開啟／繼續補標」接著做；已完成的標註先加入。LabelImg 沒安裝、打不開、當掉，或標註讀不到、加不進去時也一樣，
  原因會寫進工作的 `error`。有視窗的操作方式不變。
  暫停或安全停止後，`status.json` 不再留著已結束程式的編號：Windows 會重複使用編號，留著會讓推論端以為補訓視窗還開著，
  不能繼續。暫停前還沒讀到的停止要求當場處理，不會停掉下一次。重新開始補標時清掉上次的 `error`。
- 畫面說「預填框確認正確也要按 Ctrl+S」，但 LabelImg 只存改過的標註，照做沒有作用。改寫為「也要動一下再按 Ctrl+S」。
- LabelImg 看不到預填的草稿框，存好的標註也不會加入訓練資料。2026-08-17（`0bc5a4d`）起工作影像的檔名加了動作前綴
  （`1-補框-…`），但 LabelImg 依影像檔名找標註，草稿與晉升用的卻是沒有前綴的檔名。現在每個工作有自己的標註資料夾
  `annotation_labels/`，草稿以影像的檔名放入，存檔後再收回原來的檔名。只開啟、沒有存檔的草稿仍然不算完成。
  `annotation_labels/.synced.json` 記著每個檔上次交換時的內容，內容變了才算有人存過；同一張影像有多份存檔時
  （存在影像旁邊、或同時屬於兩個工作），以最後存的為準，沒存過的草稿不會蓋掉它。

### Documentation
- 更正 Cable1/A PatchCore 的舊評估數字（AUROC 0.983–0.987、「分得出好壞板」）。那些測試依影像切分，同一片板子
  同時在訓練與測試裡，模型有一大部分是在認「沒看過的板子」。2026-12-28 在離線沙盒用相同設定（整張畫面、resnet18
  layer2+layer3）重驗：線序接錯的板子和訓練過的良品板比，AUROC 0.94–0.97；和沒看過的良品板比，平均 0.75
  （4 片良品板輪流留出，0.43–1.00）。更正 `CLAUDE.md`、`anomalib_trainer.py` 與 `pretrained_weights.py` 的說明、測試的說明文字，
  以及 0.6.0、0.6.1 的紀錄。之後評估 anomalib 一律依板子切分。程式行為與預設值不變，不升版。

### Removed
- 移除 `models/PCBA.pt`、`models/best.pt`、`models/best.onnx`（2025-09 的舊模型，共 21 MB）。程式、設定、腳本、CI 都沒有引用；
  文件和測試裡的 `best.pt`／`best.onnx` 指的是訓練輸出或站點模型資料夾裡的檔，不是這三個。`models/yolo11n.pt`（新模型訓練的起點）
  與 `models/yolo/`、`models/led_qc/` 保留。需要時可從 git 歷史取回（`95cd58e`）。訓練與部署行為不變，不升版。

---

## [0.8.0] — 2026-12-23

0.7.1 上的 MINOR，#64 合併當天切版；也包含 12-23 上午的套件安全升級（#63）。補訓只換模型：類別取自站上模型、部署以產線實際在用的檢測規則為底，Cable1 以外的產品（之後用新模型建的產品）可以補訓
（GAP-20、GAP-21）；操作員工作不再熱重載（架構審查問題 2）。交接檔改為 schema 7，需要 yolo11_inference 2.4.0，
兩邊要一起更新：只更新一邊時，補訓工作會被另一邊拒絕。

### Added
- 交接檔 schema 7：站上已有設定的 target 帶 `station_rules`（推論端算出的產線規則、來源與指紋）。
  `station_rules.py` 重算指紋（排序鍵 JSON 的 sha256，兩邊用同一組固定測試值），不符就拒絕。可攜補訓包匯入時照樣保留。
- 部署以產線規則為底（`tasks/deploy.py` 的 `_compose_deploy_config`），只換 `MODEL_OWNED_FIELDS`：
  `weights`、`model_version`、`imgsz`、`current_product`、`current_area`、`position_config`（取自訓練輸出，沒有就刪，
  所以位置契約與模型身分的行為不變）。顏色判斷也用這份，沒開顏色檢查的產品不會再因為設定檔開著顏色檢查而被拒
  （12-23 沙盒 DemoPCB 補訓就是這樣被擋）。Gate 5 用同一份設定重播。`detection_config.yaml` 本身不改，位置 Gate 照舊比對它的雜湊。

### Changed
- Dependabot 不再自動重新產生 Python 鎖定檔，兩個 pip 設定都改為忽略 `"*"`；安全警告照常顯示。原因是它在 Linux 上跑
  pip-compile，torch 會帶進約 38 個沒有平台條件的 CUDA 套件（cuda-toolkit、nvidia-*），並拿掉 pywin32，Windows CI
  因此裝不起來（#13、#15、#20、#32～#35、#43、#61 都卡在 `nvidia-cufile`）。`docs/CONTRIBUTING.md` 補上手動在
  Windows 上重新產生的步驟。
- 已合併 #18（actions/setup-python 7.1.0）；已關閉 #32、#33、#35、#61。#13、#15、#20、#34、#43 的修正已包含在這次
  變更裡，合併後如果 Dependabot 沒有自動關閉，就手動關閉。
- 補訓的類別一律取交接檔（站上模型的類別合約），不再和設定檔的 `class_names` 比對；標註仍須符合類別合約。
- 補訓評估的 conf 取產線規則的 `conf_thres`（Cable1 是 0.4，數值不變）。
- 站上已有設定、交接檔卻沒帶規則（例如 schema 6 的舊工作）時，在訓練前拒絕（`station_rules_missing`，操作員看到
  「請在檢測端重新送出」）；部署時站上才出現設定，同樣拒絕。不會退回設定檔的規則。
- 規則上記的產品或工位（`current_product`、`current_area`、`expected_items` 的產品鍵）跟部署目標不符時，部署前就拒絕，不寫入。
- 「只訓練 YOLO」補訓遇到站上沒有位置設定（新模型建的產品沒寫到「位置檢測關閉」）時，改報 `position_setting_missing`，
  請工程人員到工程頁關閉位置檢測，工作記失敗；之前誤報成缺位置樣本、記「等待補資料」，收集資料也解決不了。

### Fixed
- 操作員工作（補訓、新模型）把準備好的設定凍結成 `jobs/<id>/pipeline_config.yaml`，sha256 記在 `status.json` 的
  `pipeline_config_sha256`，以 `reload_config=False` 執行；途中有人改原始 YAML 也不影響這個工作。工程模式照舊熱重載。
- Cable1 補訓不會再拿掉站上另加的 `cross_class_duplicate_filter`，也不會把產線發版的 `suppress` 換成 `config.yaml` 的
  `report_only`（之前部署用設定檔重建規則）。
- 驗證：單元測試先失敗再通過；`yolo_train_py311` 完整套件 1915 通過、5 跳過（含最終審查後的修正）；ruff、lint ratchet 171、mypy 都沒有問題。沙盒實跑（真的啟動器）：
  - S1：用工位存下的 PCBA1/B 照片走新模型建 `RulesDemo/A`，訓練 1637 秒後等待同意，同意後 20 秒部署 1.0.0，寫入位置關閉；第 7 版補訓交接檔（規則來源 `live_config`），**不需要再暫時改沙盒的類別清單**；訓練開始時故意改原始 YAML，照樣跑完並部署 1.0.1（1093 秒，Gate 5 通過），站上設定只有 `weights` 改變，位置維持關閉。
  - S2：Cable1/A（生效發版 inspection-v1.0.10、stats 顏色檢查），規則取自發版，重複過濾 `suppress`；補訓跑到部署，Gate 5 用同一份規則重播（候選設定的每條規則都和產線相同），因 1 張良品被新模型判「顏色不符」（fp 1、退步 1）拒絕部署，站上設定與顏色基準檔都沒變。這張正是顏色漂移風險（新框量到的顏色偏移），由關卡擋下；Cable1 成功發布這一步沒有走到。

### Security
- 修掉目前開著的 Dependabot 警告（ee3ae18）：`requirements/requirements.txt` 與 `requirements-dev.txt` 在 Windows 上
  用 pip-tools 7.6.2 重新產生，只對有警告的套件下 `-P`：
  - Pillow 12.3.0 → 13.0.0
  - filelock 3.32.7 → 4.7.0
  - aiohttp 3.14.3 → 3.14.5（連同 yarl 1.22.0 → 1.25.1）
  - pyasn1 0.6.4 → 0.6.5
  - mlflow（含 skinny、tracing）3.17.1 → 3.19.0
  - certifi 2026.1.4 → 2026.11.20

  mlflow 3.19 不再需要 importlib-metadata 與 zipp，正式鎖定檔多了 python-multipart。沒有任何只在 Linux 才有的套件，
  pywin32 仍保留 win32 條件。
- 驗證：以站上 `yolo_train_py311` 為底、只換這些套件的疊加環境，`pip check` 無衝突。
  - 完整測試 1885 通過、5 跳過，與原環境相同。本 repo 開著 `filterwarnings=error`，代表新版本沒有多出警告。
  - ruff、lint ratchet 171、mypy 都沒有問題。
  - 沙盒實跑（DemoPCB/A，用真的啟動器，`PICTURE_TOOL_PYTHON` 指向疊加環境）：20 個 epoch 跑完，MLflow 3.19 寫入
    run 記錄與 metrics；之後依序跑完 evaluation、position_validation、batch_inference、qc_summary、generate_report。
    最後在 deploy 的顏色統計關卡被拒絕，沙盒站點沒有變動。這和 12-22 用原環境跑的同一個工作結果相同：訊息一字
    不差，耗時 1289 秒對 1281 秒。
- 站上目前執行中的環境不受影響；要等 `yolo_train_py311` 照鎖定檔重建，才會用到這些版本。

---

## [0.7.1] — 2026-12-22

補訓（模型補訓）改成最後才部署：冒煙推論、品質彙整與報告都在部署之前，任一失敗站點都不動；工作最後的狀態跟著站點
的部署清單，不再在模型已換掉時顯示失敗或已停止、或沒部署卻顯示部署完成。合併於 #59；推論端只補手冊與修訂紀錄
（yolo11_inference #106），不需要更新程式。新模型流程不變。

### Fixed
- 補訓（`YOLO: train and deploy`）改成最後才部署。冒煙推論（`batch_inference`，用新權重跑測試圖）、品質彙整
  （`qc_summary`）與報告（`generate_report`）都在 `deploy` 之前，任一失敗就不部署，站點不動。之前
  `TASK_DISPLAY_ORDER` 把 `deploy` 排在它們前面，2026-12-17、12-21 的沙盒實跑紀錄（`Resolved task order`）都是先部署。
  結果是冒煙推論擋不住部署；部署之後的步驟一失敗，工作就記成失敗，但站點的模型其實已經換了。新模型的兩段流程不受影響。
  `gui/workflows.py`、`tests/test_workflow_task_order.py`。
- 工作最後的狀態跟著站點實況，由 `operator_job.decide_operator_outcome` 決定，`on_pipeline_finished` 與
  `on_pipeline_error` 都用它：
  - 只有站點清單記錄了這個工作的部署，才記 `deployed`。
  - 流程跑完卻沒有部署紀錄（例如部署被關掉），記 `failed`，原因是「部署沒有留下屬於本工作的紀錄」。
  - 開始寫入站點前收到停止要求就不寫（`DeploymentCancelledError`），記 `cancelled`。
  - 開始寫入後才收到的停止要求，不中斷寫入，工作記 `deployed`，訊息寫「收到停止要求時已在寫入站點，模型已部署完成」。

  之前只要有人要求停止，一律記 `cancelled`；流程跑完，一律記 `deployed`。所以部署途中按取消，新模型已經上了站點，
  工作卻顯示已取消。`operator_job.py`、`tasks/deploy.py`、`gui/main_window.py`；測試在
  `tests/test_operator_job_deployed_record.py`、`tests/test_deploy_cancel.py`、`tests/test_unloadable_handoff_window.py`。
- 推論端看到的進度改成依實際順序遞增：資料檢查 15、增強 20、切分 30、訓練 40、評估 78、位置驗證 84、冒煙推論 88、
  品質彙整 91、報告 93、部署 95。之前部署後會從 95 退回 87，前段也有兩處倒退。進度對照表 `OPERATOR_TASK_STATES`
  從 `main_window` 的區域變數移到 `gui/workflows.py`。`tests/test_operator_workflow_panel.py` 改從新位置讀這張表，
  繼續確認每個狀態在推論端都有畫面。
- `docs/ARCHITECTURE.md` 的補訓順序改成實際順序。

---

## [0.7.0] — 2026-12-22

新模型工作在部署前停下，等工程同意：評估關卡通過時停在 `awaiting_approval`，推論端按「同意部署」後只部署評估過的
那份權重（sha256 相符才部署）。評估結果與報告記下評估的是哪份權重、各類別指標，以及評估用了幾張原圖。合併於 #56，
必須和 yolo11_inference 2.3.0（#104）一起上；只上一邊，工作會停在另一邊讀不懂的狀態。補訓不變。
`docs/SEAMLESS_WORKFLOW.md` 的新模型段同步補上這一步。

### Added
- 新模型工作在部署前停下，等工程同意。第一段照舊做增強、訓練、評估、產生報告，但不部署：評估關卡通過時，工作停在
  `awaiting_approval`（推論端顯示「等待同意部署」），狀態檔記下候選（評估的權重、sha256、評估結果、報告路徑）。
  推論端寫入 `control.json` 的 `approve_deploy`（指名那份權重的 sha256）並再啟動一次訓練程序後，第二段**只部署那份
  權重**：設定釘在評估過的權重上，而且只跑 `deploy`、不收集相依任務（`deploy` 相依評估與訓練，收集的話會重新訓練、
  部署另一份）。同意的不是那份權重、或權重在評估後被改過，就標成失敗並寫明原因；沒有同意請求就不動工作。不同意
  （`decline_deploy`）由推論端記錄，訓練端不用再跑。補訓（`retrain`）不變：它已經有「部署後驗收才上線」。
  `src/picture_tool/operator_approval.py`、`gui/main_window.py`、`gui/workflows.py`（`YOLO: train and evaluate`、
  `YOLO: deploy approved candidate`）、`pipeline/core.py`（`include_dependencies`）。
- 評估結果 `evaluation_gate.json` 記下它判的是哪一份權重（路徑與 sha256）、切分、信心門檻、門檻值與每個類別的
  precision／recall／mAP。之前評估結果沒有綁定權重（規格書 GAP-12），部署只能再依修改時間找「最新的一次」。
- 報告加上「部署判斷」：能不能部署、評估的權重、各指標與門檻、目前上線模型、沒過的原因、各類別表；讀的是和部署
  關卡、同意步驟同一份 `evaluation_gate.json`。原本只列訓練最後一輪的驗證集數字。
- 評估結果與報告寫出評估用了幾張**原圖**（`evaluated_originals`），不只是含增強圖的總張數（`evaluated_images`）。
  增強圖跟原圖在同一組，不是獨立證據：2026-12-21 的 TrialPCB 沙盒訓練，報告寫 `test=99`，實際是 10 張原圖各帶約
  9 張增強圖。原圖數依切分用的同一分組規則（去掉 `_aug_N`）從 `training_provenance.json` 計算
  （`split/dataset_splitter.py` 的 `split_source_counts`）；報告的張數行每組都標原圖數，「部署判斷」段並寫明原圖
  拍自幾片板子系統無法確認。資料集沒有 provenance 時寫「原圖數沒有記錄」。候選紀錄（`status.json` 的
  `candidate.evaluation`）帶著這兩個數字給推論端。同一次查核也確認：兩次沙盒訓練的訓練、驗證、測試三組原圖互不重疊。

---

## [0.6.4] — 2026-12-21

模型補訓和新模型的工作，如果訓練程式在接手前就停下（交接檔沒通過檢查、訓練環境檢查失敗、訓練視窗先結束或當掉），
現在會標成「失敗」並寫明原因，不再在推論端永遠顯示「等待處理」。只改訓練端；推論端只補工程手冊第 9 節與修訂紀錄
（yolo11_inference #101），不需要更新程式。

### Fixed
- 訓練端在接手工作前就停下時，工作會標成失敗並寫明原因，不再永遠停在「等待處理」。檢測端建立工作時把
  `status.json` 寫成 `queued`，在訓練視窗讀進交接檔之前沒有人再寫它；而 `queued` 的工作沒有記錄訓練行程，檢測端
  也無從檢查它是否還活著。補訓和新模型都走這條路。現在：
  - 交接檔讀不進來（沒通過檢查）：訓練視窗把工作改成 `failed`，`error` 是檢查失敗的原因，背景模式以結束碼 1 結束
    （之前只寫進看不到的視窗 log，結束碼 0）。資料不足（`waiting_feedback`）仍以 0 結束。
  - 啟動器的環境檢查（`picture_tool.doctor --runtime-only`）失敗：`open_operator_training.bat` 把工作改成
    `failed`，提示在這台電腦執行 `open_operator_training.bat --check`。
  - 訓練視窗在接手前以非 0 結束：工作仍是 `queued` 時由啟動器改成 `failed`。啟動器改判「結束碼不是 0」：原本的
    `if errorlevel 1` 把原生當掉的負數結束碼當成成功，以 0 結束。
  寫入前只認 `.operator_handoff/jobs/<id>/status.json` 且記錄同一個 job，只取代 `queued`／`failed`／`cancelled`／
  `waiting_feedback`；其他狀態有訓練行程在記錄，由檢測端的行程檢查處理（`operator_job.fail_unloadable_job`）。
  Python 本身找不到、或載入不了 `picture_tool` 時仍無法標記。2026-12-17 在沙盒導入新產品時發現（當時是 epochs 超出
  範圍的交接檔）。
- 驗證（2026-12-21，分支 `fix/unloadable-handoff-fails-job`，yolo_train_py311：Python 3.11.17、torch 2.13.0+cpu、
  ultralytics 8.3.253）：新測試修正前失敗（視窗測試：狀態停在 `queued`）、修正後通過；pytest 1834 passed、5 skipped；
  ruff、lint ratchet 171、mypy 通過。沙盒（`D:\tmp\newprod_1217`）照推論端的方式啟動真的
  `open_operator_training.bat`：epochs 10 的交接檔，修正前結束碼 0、`queued`、輸出沒有任何錯誤，修正後結束碼 1、
  `failed`、error 為 `training_options.epochs must be between 20 and 300.`（推論端 e0f168d 的工作清單顯示為「失敗」
  與這個原因）；環境檢查失敗（base Python）、Qt 平台無法啟動、接手前模擬原生當掉（修正前結束碼 0、`queued`）都變成
  `failed`；正常交接檔（新產品，20 epochs，真的 Ultralytics 與 MLflow）照常部署 v1.0.0、結束碼 0，約 28 分鐘。

---

## [0.6.3] — 2026-12-17

站上的 YOLO 訓練（模型補訓、新模型）會把結果存回評估與部署去找的位置。2026-10-19 升級 ML 套件後，訓練結果被
存到另一個資料夾：新產品會在評估失敗，而已經訓練過的站別（Cable1/A）補訓時，評估和部署會拿到舊的權重、
把現役模型當成新模型重新部署，而且不會報錯。這台機器 10-19 之後沒有補訓過，所以還沒有發生。推論端不需要更新。

### Fixed
- YOLO 訓練存放結果的位置，和評估、部署、重試去找的位置又一致了。2026-10-19 起鎖定的 ultralytics 8.3.253
  會把「多層的相對專案路徑」當成巢狀專案（`cfg.get_save_dir`），所以設定為 `runs/<產品>/<區域>` 的訓練，
  實際寫到 `runs/detect/runs/<產品>/<區域>/train`。評估卻照舊到 `runs/<產品>/<區域>/train*` 找最新的權重：
  新產品因此在評估時失敗（「Could not detect any existing model weights」），而**已有舊訓練紀錄的站別會拿到
  舊的權重**——唯讀重現顯示，在這台機器上做 Cable1/A 的模型補訓，評估會選到
  `runs/Cable1/A/train10/weights/best.onnx`（2026-07-27，也就是現役 v1.0.6），並把它當成新模型部署，
  不會有任何錯誤。10-19 之後這台機器沒有實際補訓過，所以還沒有發生。現在交給 ultralytics 的專案路徑一律先轉成
  絕對路徑（和 `dataset_dir` 一樣），訓練會寫回 `runs/<產品>/<區域>/trainN`。2026-12-17 用「新模型」流程在沙盒
  導入新產品時發現。
- 驗證（2026-12-17，分支 `fix/train-project-absolute`，commit NOT RECORDED）：新測試
  `tests/test_yolo_train_project_path.py` 3 個（用真的 `ultralytics.cfg.get_save_dir`，修正前 3 個都失敗，其中一個
  重現「評估選到舊的 train10」）；pytest 1811 passed、6 skipped（排除 1 項：本機設定為啟用）；ruff、
  `lint_ratchet.py`（171）、mypy 通過；CI run ID NOT RECORDED。沙盒（兩個 repo 的 main worktree，
  `yolo_train_py311`、ultralytics 8.3.253）以「新模型」的服務流程導入新產品 DemoPCB/A（PCBA1/B 的 31 張原圖，
  標註由現有 PCBA1/B 模型預標並人工看圖確認）：修正前 50 epochs 訓練完在評估失敗；修正後 20 epochs →
  評估用的是 `runs/DemoPCB/A/train` → 關卡通過（mAP50 0.995）→ 部署 v1.0.0，manifest 的訓練權重雜湊等於本次
  `best.pt`；工位判定流程重播：2 張未參與訓練的實拍 PASS，2 張合成缺件（拿掉 J2-1）DETECTION_FAIL
  `missing=J2-1`；站上產品選單出現 DemoPCB。

---

## [0.6.2] — 2026-12-17

訓練端的兩個修正，都是 2026-12-16 真的跑一次 autotrain 才找到的。資料擴增遇到貼著影像邊緣的框，不再讓整個
步驟失敗；操作員補訓走的也是這一步，只是目前的補訓資料還沒踩到。autotrain 的 cycle 失敗後不再靜默，之後每次
執行都會回報，直到用 `--retry-failed` 重跑。推論端不需要更新，以前訓練的模型不受影響。

### Fixed
- YOLO 資料擴增遇到貼著影像邊緣的框，不再讓整個步驟失敗。標註只寫到小數 6 位，貼邊的框換算後會超出
  影像一點點（`cx 0.045312, w 0.090625` → `x_min -0.0000005`），albumentations 一律拒絕，整個
  `yolo_augmentation` 跟著失敗，訓練也就停了。操作員補訓和 autotrain 走的是同一個步驟。現在超出 0.001
  以內（640 px 下約 0.6 px）視為四捨五入，裁回邊緣，而且只重算超出的那一軸；超出更多仍然停止，錯誤
  訊息會寫明是哪個標註檔的第幾行。2026-12-16 在 autotrain 沙盒用公開資料集 african-wildlife 實際觸發。
  唯讀掃描本機 10,824 個真實標註檔，有 3 個框超出約 1e-6，全部在 golden v1（只用來評分，不做擴增），
  所以目前的補訓資料不會踩到，屬於潛在問題。
- autotrain：cycle 切好資料集版本後失敗（或卡在 `BLOCKED`），之後每次 `run` 都回報「沒有要訓練的」並以 0
  結束，那批標註從此不會被訓練，排程也看不出異常。現在每次 `run` 都會在 `unresolved` 列出這個 cycle 和
  原因，並以 1 結束。修好原因後，用 `run_autotrain.bat --retry-failed`（`picture-tool-autotrain run
  --retry-failed` 亦可）以同一批標註開新的 cycle。不會自動重試：失敗的候選在 registry 是終態，而且
  每次重試都會多複製一份完整的資料集版本。
- 驗證（上面兩項，2026-12-16／17）：`yolo_train_py311`（Python 3.11.17、ultralytics 8.3.253、
  albumentations 2.0.8）；pytest 1810 passed、4 skipped，另排除 `test_shipped_default_config_is_disabled_and_valid`，
  因為本機設定刻意 `enabled: true`；ruff、`lint_ratchet.py`（171，未超過基準線）、mypy 通過。以
  `run_autotrain.bat` 在沙盒實跑：
  - 公開資料集 african-wildlife：第 1 輪 400 張正確標註 → PROMOTION_CANDIDATE（golden mAP50 0.288 → 0.861）；
    第 2 輪 300 張故意把 buffalo/rhino 標反，修正前在資料擴增失敗，之後 `run` 回報 `unresolved` 並以 1
    結束，`--retry-failed` 後完成 → REJECTED（golden mAP50 0.861 → 0.778，漏檢 +19），下一次 `run` 以 0 結束。
  - Cable1/A 複本（現役 v1.0.6、07-27 交接的 46 張、golden v1、出貨設定 10 epochs／640／20 倍擴增）：
    1305 秒跑完、未當機 → REJECTED，只被 golden 擋下（漏檢 57 → 62、mAP50 −0.012；hard_case 的 Red recall
    −13、Orange +11）。新模型重學的是現役模型自己的訓練資料，只是移動 Red/Orange 的分界，與 10-07
    在舊環境的結果同一模式。

---

## [0.6.1] — 2026-12-07

anomalib 訓練可以重現了：同一批影像訓練兩次，會得到同一個模型。以前每重訓一次，門檻 0.5 下被判 NG 的
板子都會不一樣。推論端不需要更新，以前訓練的模型照樣可以載入。不過用 0.6.1 重新訓練的模型，分數和舊模型
不同，部署前仍要重播驗收。

### Fixed
- anomalib 訓練可以重現了：同一批影像訓練兩次，會得到同一個模型。以前設定裡的 `seed`（預設 42）只用在
  資料切分；PatchCore 挑記憶庫的隨機起點、降維用的隨機投影，以及未預訓練 backbone 的初始值都沒有固定。
  2026-12-07 用同一批 Cable1/A 影像訓練兩次，經推論站路徑重播，分數整體差約 0.14（最多 0.25），門檻 0.5
  時 149 張有 13 張判定翻轉。也就是說，每重訓一次，被判 NG 的板子就不一樣。現在 `train_anomalib` 在建立
  模型前，用同一個 `seed` 固定 Python、numpy、torch 的亂數；設成 `null` 時會明確警告每次訓練結果不同。
  修正後在相同條件下訓練兩次：99 個模型張量完全相同，重播 149 張的分數全部相同，判定翻轉 0。checkpoint
  檔案的雜湊仍然不同，因為檔內記錄了各自的輸出路徑。固定種子後重做 Cable1/A PatchCore 的離線評估：
  12-01 開線校正後的影像依拍攝批次分三組輪流留出，沒參與訓練的 30 張正常品誤判 1 張（0.65，線的走向和
  訓練資料都不同），12-01 的 3 片線序對調板 3/3 抓到，2026-07-29 驗收集 AUROC 0.983–0.987
  （2026-12-28 更正：依影像切分，偏樂觀，見 `[Unreleased]`）。開線校正後只有一天的影像，仍不能上線。

---

## [0.6.0] — 2026-12-03

PatchCore／PaDiM 可以在離線工位用預訓練的 resnet18 訓練（權重隨 repo 附上），`train-folder` 可以
選 backbone 與 layer。以預訓練 backbone 訓練的模型，要 yolo11_inference 2.0.2 以上的工位才載得起來。

用 2026-07-29 影像訓練的 Cable1/A PatchCore，在驗收集上分得出好壞板
（2026-12-28 更正：依影像切分，偏樂觀，見 `[Unreleased]`），但 11-30 之後的正常畫面幾乎
全被判異常；上線前要用近期多天的影像重新訓練。

### Added
- 預訓練的 resnet18 權重隨 repo 附上（`pre_trained/huggingface/hub`，Git LFS；
  `timm/resnet18.a1_in1k`，revision `491b427b`，SHA-256 `80c49dee…`，Apache-2.0，見該資料夾的
  README 與授權全文）。PatchCore／PaDiM 用 `--pre-trained` 訓練前，`train/pretrained_weights.py`
  會把它複製進 Hugging Face hub 快取，所以離線工位也能訓練；檔案缺少、只是 LFS 指標或
  SHA-256 不符時，明確報錯並說明要 `git lfs pull`，不會改用隨機 backbone。2026-12-03 在
  `HF_HUB_OFFLINE=1`、快取全空的環境用正式 CLI 訓練 Cable1/A PatchCore 成功（約 5 分鐘），
  部署後經推論站路徑重播：AUROC 0.987（NG 77、OK 53），門檻 0.46 抓到 62/77、OK 誤判 0/53
  （2026-12-28 更正：依影像切分，偏樂觀，見 `[Unreleased]`）。
- `train-folder` 新增 `--backbone` 與 `--layers`（例：`--layers layer2,layer3`）；未指定時用
  各模型的預設值，而不是一律 resnet18／layer1／16。

### Changed
- PatchCore 的預設 layer 改為 `layer2,layer3`（anomalib 本身的預設，也是 2026-12-02 沙盒中分得出
  Cable1/A 好壞板的設定（2026-12-28 更正：依影像切分，偏樂觀，見 `[Unreleased]`））。PaDiM 的預設不變。

---

## [0.5.0] — 2026-12-03

把 0.4.0（2026-03-10）之後累積的內容切成一版。本版打包的 anomalib 模型帶有相容性戳記
（含 `input_transform`），這是 yolo11_inference 2.0.0 載入 anomalib 模型的前提：以前打包的
anomalib 1.x 模型，2.0.0 的檢測站會拒絕載入，必須用本版重新訓練、打包。執行環境只剩
Python 3.11（conda `yolo_train_py311`）。

autotrain 與 anomalib 部署在本版都沒有在產線工位上啟用。

### Added
- lint 棘輪：CI 依「檔案 × 規則」計算吞掉例外（`BLE001`、`S110`、`S112`、`E722`）、
  過大函式（`C901`、`PLR0912`、`PLR0915`）與寫死密鑰（`S105`–`S107`）的筆數，任何一項
  超過 `scripts/lint_baseline.json`（2026-12-02 為 171 筆）就失敗。`# noqa` 不算修好。
  清掉舊違規後執行 `python scripts/lint_ratchet.py --update` 鎖住較低的數字。
- `CLAUDE.md`：本專案的範圍（主路徑與凍結項目）、要求「真的跑一次」的完成定義
  （沙盒裡用實際環境訓練，確認 `status.json` 進入終態）、隨變更一起記錄的版本文件（`[Unreleased]`
  條目；改到訓練、部署或交接行為的 PR 合併後當天升版），以及棘輪檢查不到的例外處理與測試守則。
- 新增 `new_model` 工作類型（schema-6 handoff 的 `job_kind`），由推論站工程控制台的
  「新模型」頁送出：用工程人員自己挑選、標註的圖片，從 `models/yolo11n.pt` 訓練一個
  全新模型。訓練參數改用從頭訓練的設定（`apply_fresh_training`：不凍結層、使用預設
  學習率；色相、飽和度、明度與左右翻轉仍關閉），類別以這筆工作送來的清單為準，也不再
  強制所有圖片進訓練集。站上從沒跑過的產品不需要站點設定、驗收資料或現役模型；現有
  產品的新模型仍要贏過目前部署的模型並通過驗收資料；站點已啟用位置檢測時，在訓練前
  就拒絕。站上沒有設定的新產品，第一次部署的偵測設定只做數量檢查：預期項目由標註推算，
  不再沿用 Cable1 的預期項目、線序與顏色檢查。新模型工作中斷後重試，會從訓練專案的
  `runs/` 找回進度。`open_operator_training.bat --label <request.json>` 可讓其他程式開啟
  LabelImg（`python -m picture_tool.annotate`）。
- 補訓工作標成「部署完成」時，`status.json` 會記下這次部署的 `deployed_version`
  與 `deployed_weight_sha256`。只有部署清單的 `training_job_id` 就是這筆工作時才
  記錄，避免把之後的部署或工程匯入的權重算到這筆頭上
  （`picture_tool.operator_job.deployed_model_record`）。推論站據此判斷「這筆」
  補訓的模型是否已上線，不必再假設最新一筆就是站上的那一份。
- 顏色關卡與推論端執行期之間新增跨實作一致性測試。兩者是各自獨立的程式碼，
  卻在把關同一個產品，任何一邊的判定規則移動而另一邊沒有，就會讓模型通過關卡
  卻在產線表現不同，而兩個 repo 各自都看不到。兩邊共用一份逐位元相同的
  `tests/data/color_conformance.json`（顏色模型直接內嵌，所以各自的測試不需要
  對方的 checkout 就能跑），各自把自己釘在案例上；workspace CI 比對兩份副本
  是否相同。已知的合理差異記錄在 `known_divergences` 並附理由，而不是被抹掉。
- 自動補訓（autotrain）平行路徑：把已標註的圖片放進 inbox，或由唯讀收集器挑出沒人覆核的
  失敗檢測，用現役模型的訓練配方訓練挑戰者模型，在鎖定的 golden set 上與現役模型比較，最後
  產出附建議的報告；`run_autotrain.bat` 執行一輪，訓練中途崩潰可續跑。它從不部署，採用挑戰者
  仍是推論端發版流程中的具名人工操作。冷啟動時可由視覺模型草擬標註，所有對外呼叫都要通過
  預設拒絕的 `PICTURE_TOOL_VISION_CALLS` 閘門，且視覺模型的判定不能讓失敗變成通過。出貨的
  `configs/autonomous_training.yaml` 為 `enabled: false`，此時所有入口在碰到檔案系統前就拒絕；
  目前沒有工位啟用（`src/picture_tool/autotrain/`、`docs/AUTONOMOUS_TRAINING.md`）。
- Operator review handoff for confirmed OK, overkill, missed detections,
  annotation repair and color-only calibration routes with stable SHA-256
  sample identities.
- Explicit per-job position retraining, calibration, Golden Set validation and
  Position Gate; activation remains a separate non-persistent operator choice.
- Versioned deployment transaction that pairs runtime ONNX with its training
  PT, preserves station settings and publishes `config.yaml` last.
- Dataset readiness and family-aware train/validation/test separation,
  including reviewed-sample routing and leakage checks.
- Runtime profile diagnostics (`doctor.py`) for the supported dependency set.
  Since the 2026-10 ML stack upgrade only the Python 3.11 profile remains
  (see Changed).
- `_find_latest_run_dir()` helper in `tasks/training.py` — finds the most recently modified run directory matching the Ultralytics version pattern (`^<name>\d*$`).
- 6 new tests in `tests/test_pipeline_skip.py` covering versioned directory detection and skip behaviour.

### Changed
- 訓練工具的配色與字型跟著推論端改用公司 CIS：主要按鈕由綠色改為 SINBON Blue
  （綠色只代表 OK），OK / 警告 / NG / 資訊的文字、底色與邊框改用推論端
  `app/gui/theme.py` 的同一組值，字型改為 Calibri + 微軟正黑體（應用程式字型用
  family 清單設定，避免 Calibri 沒有中文字時落到系統的明體）。只改
  `gui/theme.py` 的數值，各畫面仍只引用 token。
- `docs/SEAMLESS_WORKFLOW.md` 不再宣稱部署後下一次檢測就載入新模型：有生效中
  檢測發版的產品，檢測讀的是發版固定的設定，要在主 GUI「工程控制台 → 模型補訓」
  驗收候選發版並上線後才會切換。
- ML 套件整組升級（2026-10）：Python 3.11、torch 2.13.0／torchvision 0.28.0、lightning 2.6.6、
  anomalib 1.2.0 → 2.7.0、ultralytics 8.3.253、OpenCV（含 headless）4.11.0.86；numpy 維持 1.26.4，
  onnxruntime 維持 1.23.2。imgaug（無修補版的 CVE，只有 anomalib 1.x 需要）與 onnxsim 移除，改用
  ultralytics 實際使用的 onnxslim。先以 spike 驗證：用新版本重新匯出 Cable1/A v1.0.6，原始輸出與現役
  ONNX 完全相同。
  - `anomalib_trainer` 移植到 2.x：影像尺寸改由模型的 PreProcessor 處理，`Folder` 不再接受
    `task`／`image_size`（設定裡的 `task` 保留但不再使用）。2.x 改從使用者快取讀 EfficientAD 的
    teacher 權重，訓練前會把 repo 的 `pre_trained/` 複製過去，維持離線訓練。
  - deploy／package 寫入相容性戳記（`train/anomalib_compat.py`），推論站載入前比對；無法以
    `weights_only=True` 載入的 checkpoint（所有 1.x 檔案）不准打包。新增一個在獨立直譯器裡真的
    訓練、打包、重新載入 Padim 的測試——CI 其他地方都以假物件代替 torch／anomalib。
  - `doctor.py` 只剩一組版本組合；兩組舊組合（torch 2.4.1、手建的 torch 2.5.1）在新版 anomalib
    下都已經無法匯入。CI 的 ubuntu 改用 3.11 並照 lockfile 安裝，`constraints-ci-py310.txt` 移除。
  - 啟動腳本改找 conda `yolo_train_py311`，不再退回 `anomalib_env`／`yolo_anomalib`。
  - lockfile 補上 pyserial、openpyxl：部署 Gate 5 在這個環境裡執行推論端的程式。
- `picture_tool.color` 的中心裁切統一為 `strategies.base.center_crop()`。
  原本評分路徑用逐軸 15%、規則路徑用 `min(h, w)`、黃色快速判定又是另一種，
  同一張圖的三個判定看的不是同一批像素。
- 色相環形平均、色相區間比對、權重正規化與安全比值抽到
  `strategies/base.py`，與推論端 `core/stats_color_checker.py` 的對應實作
  對齊。兩者仍是各自獨立的程式碼，但把關的是同一個產品——判定規則不一致
  會讓模型通過訓練關卡卻在產線表現不同。
- Operator training opens from the inference application's PIN-protected
  engineering settings and reports the existing terminal job instead of
  silently starting a duplicate.
- Training continues only from a manifest-verified PT matching the deployed
  runtime model; missing lineage now fails closed.
- Position calibration uses reviewed label evidence and a disjoint holdout
  instead of calibrating from candidate predictions.
- 依賴宣告對齊：`requirements.in` 與 `pyproject.toml` 原本對不上（fastapi、
  uvicorn、dvc、mlflow 在前者被註解、在後者是必要依賴；anomalib 與 typer 只在
  其中一邊），已提交的 lockfile 無法從 `.in` 重現，Dependabot 每次重編都會刪掉
  94 個套件、讓 serve 測試在 Windows 失敗。
  - 移除 dvc：沒有任何環境安裝它、沒有 `.dvc` 倉庫，`data_sync` 只呼叫外部
    CLI 且本來就處理未安裝的情況。它單獨帶進 gitpython、dulwich、asyncssh、
    hydra-core 與整個 s3 依賴樹。
  - mlflow 保留並加入 `requirements.in`：管線設定的 `tracking.enabled` 為 true，
    實際訓練環境有安裝並持續寫入 `mlruns/`。
  - HTTP serve（fastapi、uvicorn、python-multipart）改為選用的 `serve` extra；
    `requirements-dev.in` 與 Python 3.10 CI 安裝它，測試照跑。
  - lockfile 以 `--upgrade-package` 只升有安全警報的套件，大版本維持不變
    （pillow 12.3、protobuf 6.33、filelock 3.x）。starlette 停在 1.7.0，因為
    1.8 起需要 Python 3.11；Dependabot 也略過該範圍。torch／anomalib 這組釘住
    的套件不動。
  - 測試依賴加入 `httpx2`：starlette 1.3 起的 TestClient 改用 httpx2，搭舊
    httpx 會發 deprecation 警告，在 `filterwarnings = error` 下成為收集錯誤。
  - `pywin32` 以 `sys_platform == "win32"` 標記寫進 `requirements.in`（docker
    經 mlflow 帶入），否則在 Windows 產生的 lockfile 會在 Linux CI 安裝失敗。

### Fixed
- anomalib 訓練改用站上實際送給模型的影像：檢測站會先把相機畫面縮成 640×640、
  上下補黑邊、存成 JPEG 才交給 anomalib，訓練端以前直接用資料夾裡的原檔。
  兩邊不一致時，模型對站上每一張畫面都打 1.0 分（Cable1/A 實測 AUROC 0.49；
  PCBA1/B 模型對相機原圖全判 NG）。現在訓練前會照同樣步驟轉換（原始資料夾不動），
  並把轉換方式寫進訓練 metadata 與相容性戳記（`input_transform`）。
- anomalib 資料夾偵測不再默默拿 YOLO 的 `split/train/images`（那是 YOLO 處理過的圖），
  也不再把整個產品資料夾遞迴當成良品；找不到 `anomalib/train/good` 就明確報錯。
- 訓練報告標為不可部署（沒有異常樣本，或不是用站上格式訓練）的模型，`deploy` 與
  `package` 都會拒絕（規格書 LIF-09）；沙盒實驗需明確加 `--allow-unvalidated`。
  anomalib 部署也改用和 YOLO 部署相同的 `.deploy.lock`。
- 鎖定的訓練環境自 2026-10-19 升級 ML 套件後（mlflow 3.17），每個 YOLO 訓練工作
  （含補訓）一進入 `yolo_train` 就靜默結束：mlflow 3.x 預設拒絕本專案使用的
  `./mlruns` 檔案式追蹤，丟出 `TrackingInfrastructureError`；這個例外不在工作執行緒
  攔截的範圍內，執行緒直接結束，背景程序以代碼 0 退出，工作狀態卻停在「訓練中」。
  現在追蹤器會明確設定 `MLFLOW_ALLOW_FILE_STORE=true` 繼續使用原本的 `./mlruns`，
  工作執行緒最外層也會攔下任何未預期的例外並把工作標為失敗、寫出原因
  （`tracking/experiment_tracker.py`、`gui/task_thread.py`）。
- 內建的 LabelImg 在鎖定的訓練環境中無法啟動：Pascal VOC 模組在載入時就要求 `lxml`，
  而環境裡沒有這個套件，連只存 YOLO 格式的標註也開不起來（補訓的補框也受影響）。
  現在沒有 `lxml` 時改用標準函式庫處理 VOC 檔。
- `picture_tool.annotate` 在 LabelImg 異常結束時，會把 LabelImg 啟動記錄的最後幾行
  （最後一行是例外）印到標準錯誤，呼叫端看到的是真正原因，而不是環境檢查的最後一行。
- The color gate is measured over the whole detection box now, restricted to
  its largest connected match, mirroring the inference runtime's
  `stats-robust-v6` contract. Every strategy's `match_ratio` used to receive a
  pre-flattened, pre-cropped pixel list from a fixed geometric center-crop; it
  now receives the whole 2D box and does its own saturation-gating and
  connected-component selection (`measure_color_region`/
  `largest_matching_blob` in `strategies/base.py`), because a wire's position
  and curve vary board to board and a fixed crop assumed a fixed position.
  Black drops `coverage_mean` -- a figure that recorded how much of a
  *differently framed* crop matched during calibration -- and scores its
  matched region's own share of the whole box instead; a region already
  isolated by connectivity does not need a geometry-coupled number to
  normalize away contamination it no longer contains. `lab_ratio` shares
  `hsv_ratio`'s denominator (the whole candidate pool) rather than the
  matched region's own size, which would have let an internally-consistent
  minority region outscore a legitimate majority whose exact LAB rendering
  missed its own recorded envelope by a hair -- caught by the shared
  conformance fixture, not assumed. When nothing forms a connected region at
  all, LAB and hue-mean terms fall back to the whole saturation-gated pool
  rather than a hard zero, reproducing the previous behavior for a genuinely
  weak (not contaminated) hue signal such as real desaturation.

  Verified against the shared conformance fixture: 19 of 21 cases agree with
  the runtime outright, and the one recorded divergence (`desaturated red`)
  still diverges for its already-documented reason, not a new one.

- The training color gate now measures what the runtime measures. Three
  differences had it reaching different verdicts on the same part, and the
  shared conformance fixture could not see any of them because every one of its
  cases was square:
  - `strategies/base.py` `center_crop` derived one margin from `min(h, w)`
    while the runtime crops each axis independently. On a square patch the two
    are the same crop, which is why the suite stayed green; on an elongated
    wire ROI they are not. A 384x96 red strip with an orange end came back Red
    from the runtime and Orange from the gate.
  - The `fast_detect` loop returned on the first color it recognized, reporting
    that color with its own confidence and every other color zeroed -- so a 40%
    yellow band beat a 60% green one. The indicators are still recorded in
    debug info, and no longer adjust any score. The dead
    `_extract_center_pixels`, a third copy of the old crop, is gone.
  - `GreenStrategy.post_correction` flipped a Red verdict to Green whenever
    bare hue pixels in [70, 100] exceeded 0.3 of the crop -- no saturation or
    value filter, so unlit pixels counted -- and replaced the confidence with
    that raw ratio. It manufactured confidence from a disambiguation step,
    which the orange/red tie-break was already fixed not to do, and the runtime
    has no counterpart. Green now competes on its score.
- `color_decision_tuning` survives a detector deployment. v5 binds a baseline
  to all of its resolved tuning keys, so reverting a station's tuning
  invalidates its approved baseline and fails the color check closed under
  strict enforcement -- the same reason `color_roi_policy` was already
  preserved.
- `tests/test_color_integration.py` no longer leaves a `MagicMock` standing in
  for the color verifier. It replaced the module in `sys.modules` at import
  time and never restored it, so whichever suite ran afterwards tested the mock
  instead of the real gate -- silently, as passes. The conformance guard was
  among them, which means it could be switched off by test ordering.
- Detector deployment and portable bundles no longer publish training
  `quality/color/stats.json` as a runtime `stats` baseline. Training records SAM
  mask coverage, while the runtime records coverage in the station ROI; treating
  them as interchangeable silently shifts Black scores. Deployments now preserve
  the existing station baseline or fail when none exists, bundles omit the
  incompatible file and require strict station calibration, and detector deploys
  preserve the station's provenance-enforcement setting.
- Black 改為與推論端相同的 learned S/V + LAB 聯合匹配，並用基準的
  `coverage_mean` 正規化；手寫的 `s < 50 & v < 80` shortcut 移除。缺少或無效的
  `coverage_mean` 會 fail closed，而非對著不存在的參考值計分。這個 shortcut
  原本兩頭不到岸 —— 既不是學出來的，也不是乾淨的規則 —— 而它的統計基準在自己的
  holdout 上只有 3.6% 準確率。
- 部署會保留已簽核的 `color_roi_policy`，不讓訓練輸出默默覆蓋站點的取樣幾何。
  顏色基準是在特定 ROI 幾何下校正的，換掉幾何等於換掉基準的意義。
- 顏色決勝不再憑空製造信心。Orange/Red tie-break 會把勝方分數乘上 1.3（或
  1.1），於是一個「只負責區分橘或紅」的步驟可以讓勝方超車一個本來分數更高
  的無關顏色——這正是黑色被報成橘色的成因。現在改為把該配對原本的最佳分數
  轉移給勝方，不創造任何新分數，與推論端 `_separate_orange_red` 一致。
- Black 不再無條件白拿 0.2 分。`BlackStrategy` 把 hue 相似度硬寫成 1.0 再乘
  0.2 權重，註解說是「忽略」但實際是「給滿分」，任何區域（包含完全不黑的
  區域）都能拿到這 0.2。現在該項目直接不參與計分，其餘權重重新正規化。
- 色相改用環形平均。OpenCV 色相在 0/179 環繞，但評分端與基準產出端都用線性
  平均，紅色像素 3 與 178 會平均成 ~90（綠色）。這同時修在三處：策略評分的
  `mean_hue`、`compute_hsv_lab_stats()` 的逐張 `hsv_mean`、以及
  `RunningStats` 跨張聚合（改為累積單位向量，否則逐張修好仍會在聚合層重現）。
- 統計缺失不再變成加分。缺少 `hsv_mean` / `lab_mean` 的顏色，其相似度項目
  原本預設為完美的 1.0 且仍計入完整權重，導致統計不完整的顏色贏過統計完整
  的顏色。現在缺失的項目直接排除、其餘權重重新正規化（統計齊全時為無變化）。
- 空區域不再讓流程崩潰。`BlackStrategy.fast_detect` 與
  `YellowStrategy.fast_detect` 以遮罩大小為分母卻未防零，空裁切會拋
  `ZeroDivisionError`。
- 有效像素過少時不再捏造 Black 判定。`_evaluate_image_improved()` 原本直接
  給 `Black = 0.7`（高於 Black 自己的 0.45 門檻），使曝光不足或洗白的影像
  「通過」顏色關卡。現在回報 `insufficient_pixels` 並讓所有分數為 0，
  fail closed；後校正在此情況下一併跳過，否則所有 ratio 皆為 0 會讓橘/紅
  決勝的「差距 < margin」條件恆成立而憑空生出預測。
- 未特別處理的顏色，其色相區間比對現在能跨 0/179 環繞，因此 margin 把區間
  推出邊界、或未來出現校正於色相 0 附近的顏色（粉紅、洋紅），不再被判成
  「永不匹配」。
- Black 快速判定回報的信心值現在對應實際觸發的規則。原本一律回報 coverage，
  但判定可由 mean 或 median 規則觸發，此時 coverage 與被比較的門檻無因果
  關係，會出現「這是黑色，而黑色不合格」的自相矛盾結果。
- Promotion and deployment now publish artifacts atomically, verify portable
  package receipts, and bind position-gate evidence to the canonical target
  configuration and recomputed metrics.
- Python 3.10 exception notes and cross-platform lock handling now preserve the
  original failure context without breaking Linux or Windows type checks.
- Pytest now runs in an isolated workspace and rejects dynamic attempts to
  redirect tests into live station data.
- `yolo_train` skip logic now checks the **latest versioned run directory** (`train`, `train2`, …) instead of always checking the base `train/` directory. This prevented the skip message from correctly reflecting which run was current after force-runs.
- Changed `exist_ok=False` in YOLO trainer so each forced retrain creates a new versioned run directory instead of overwriting the previous one.

---

## [0.4.0] — 2026-03-10

### Added
- `deploy` task: copies training artefacts directly to yolo11_inference `models/` directory.
- `artifact_bundle` task: zips training artefacts for archival.
- `DetectionConfigExporter`: generates `detection_config.yaml` embeddable by yolo11_inference.
- Async pipeline support (`stop_event`) — GUI can cancel a running training gracefully.
- `--describe-task <name>` CLI flag to print task description and dependencies.

### Changed
- `position_validation` task dependency removed from `yolo_train` hard chain; now resolved at runtime via weight detection.

---

## [0.3.0] — 2026-02-11

### Added
- Experiment tracker integration (`get_tracker`) — logs params, metrics, artefacts to local YAML or MLflow.
- `write_experiment()` utility — writes structured experiment log after each training run.
- Hash-based skip logic (`compute_dir_hash`, `compute_config_hash`) — avoids redundant training when dataset and config are unchanged.
- `last_run_metadata.json` written to each run directory to persist hash state.
- `OnnxExporter` — auto-exports `best.onnx` after training when `export_onnx.enabled: true`.
- `PositionConfigGenerator` — auto-generates `auto_position_config.yaml` from training sample inferences.

### Changed
- `dataset_splitter` task now also generates `classes.txt` for class name auto-detection.

---

## [0.2.0] — 2026-01-15

### Added
- `color_inspection` and `color_verification` tasks for LED colour QC.
- `qc_summary` task — aggregates colour/position/inference results into a single JSON.
- `position_validation` task — offline position validation using trained weights and sample images.
- `batch_inference` task.
- `dataset_lint` and `aug_preview` tasks.
- GUI: log viewer, style manager, annotation tracker.
- `picture-tool-doctor` CLI for environment health checks.
- DVC integration via `data_sync` task.

### Changed
- Pipeline refactored to DAG-based executor (`pipeline/core.py`) with topological sort and `skip_fn` support.
- All task implementations moved to `tasks/` package.

---

## [0.1.0] — 2025-12-10

### Added
- Initial release.
- `format_conversion`, `yolo_augmentation`, `image_augmentation`, `dataset_splitter` tasks.
- `yolo_train`, `yolo_evaluation` tasks (Ultralytics YOLO11).
- `generate_report` task.
- PyQt5 GUI (`picture-tool-gui`).
- CLI entry point (`picture-tool-pipeline`).
- Pydantic config validation.
