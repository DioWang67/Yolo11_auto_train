# 自動訓練 Phase 1 — 接手紀錄（2026-09-10）

這份是**接手用**的工作紀錄，不是操作手冊。要知道這套東西怎麼用，看
[`AUTONOMOUS_TRAINING.md`](../AUTONOMOUS_TRAINING.md)；要知道**做到哪、下一步做什麼、
有哪些坑**，看這裡。

---

## 0. 先確認你在正確的狀態

```powershell
cd D:\Git\robotlearning\yolo11_workspace

git -C Yolo11_auto_train branch --show-current
#   應為 feature/autonomous-training-phase1

git -C yolo11_inference branch --show-current
#   應為 fix/restore-color-verification-and-duplicate-suppression
```

### 這個工作樹裡有**兩批互不相干**的工作

`git add -A` 會把它們黏成一坨，**不要這樣做**。

| 位置 | 內容 | 狀態 |
| --- | --- | --- |
| `Yolo11_auto_train` | `autotrain/` 全套 + 2 個既有檔案的小改動 | **已提交**（2026-09-11，見 §3(1)），未 push |
| `yolo11_inference` | golden sample 開線檢查（8 個未追蹤檔 + 5 個修改） | **仍未提交**，先前既有的工作，本次完全沒碰 |

`yolo11_inference` 的 `git status` 在本次工作開始前與結束後**逐字相同**，
其 2247 個測試也全數通過。那批工作請獨立處理。

---

## 1. 做完了什麼

在 `Yolo11_auto_train` 新增 `src/picture_tool/autotrain/`，一條與產線並行、
可完全停用、不會部署的自動訓練路徑。

| 模組 | 狀態 | 備註 |
| --- | --- | --- |
| `config.py` / `paths.py` | 完成 | feature flag、路徑守衛（寫入落進 `yolo11_inference/` 會丟例外） |
| `collector.py` / `image_quality.py` | 完成 | 唯讀掃 `*_config_snapshot.json` + 唯讀開 sqlite |
| `candidate_pool.py` / `selectors/` | 完成 | 3 個實作 selector，4 個保留 selector 只註冊不實作 |
| `labeling.py` | 完成 | 待標註佇列 export/import，all-or-nothing |
| `dataset_versions.py` | 完成 | `dataset_vNNN` 不可變 + lineage + `verify()` |
| `golden.py` | 完成 | 註冊／鎖定／防污染。**尚未挑資料**（刻意） |
| `trainer.py` | 完成 | 呼叫既有 `run_pipeline`，任務清單無 `deploy` |
| `evaluator.py` / `metrics.py` | 完成 | champion vs challenger 同 split，含 per-class |
| `registry.py` / `promotion.py` | 完成 | 候選狀態機；確定性決策 |
| `orchestrator.py` / `reports.py` | 完成 | 可單步、可續跑、可失敗 |
| `service.py` / `cli.py` | 完成 | 11 個 agent-facing 函式；typer CLI |
| `agent/` | 骨架 | 只有 README 寫下邊界，無實作（刻意） |

### 只改了兩個既有檔案

1. `pyproject.toml` — 加 `picture-tool-autotrain` console script。
2. `dataset_manifest_lock.py` — 加 `autotrain_store_lock()`。既有三個 wrapper 都把鎖檔
   放進 `.operator_handoff/`，自動訓練不該在操作員流程的地盤建檔案。

**`yolo11_inference` 零修改**，這是刻意的設計結果，不是還沒做。

---

## 2. 驗證到哪（2026-09-10）

提交前於 2026-09-11 重跑確認，training 端數字與下表逐項相同
（1268 passed / 6 skipped、ruff 與 mypy 全綠、coverage 82.08%）。

| 項目 | 結果 |
| --- | --- |
| training 全套 | 1268 passed / 6 skipped |
| training ruff / mypy | 全綠（mypy 是 blocking gate） |
| training coverage | 82.08%（gate 80） |
| inference 全套 | 2247 passed / 6 skipped，工作樹逐檔未變 |
| workspace | 31 passed、`validate_workspace.py` 通過 |
| 顏色 conformance | 19 agreed + 1 recorded divergence |

重跑指令：

```powershell
cd Yolo11_auto_train
python -m pytest -q
python -m ruff check src tests
python -m mypy src/picture_tool

cd ..\yolo11_inference
python -m pytest -q --basetemp=D:\tmp\pytest-autotrain

cd ..
python -m pytest -q tests
python scripts\validate_workspace.py --root .
python scripts\generate_color_conformance.py --check
```

### 沒有驗證的事

- ~~從來沒有跑過一次真的 YOLO 訓練。~~ **2026-09-11 跑過了**，見 §3(2)。
  改用 `python scripts/autotrain_smoke.py --fresh` 重跑。
- **CLI 本機一次都沒執行過。** `typer` 在本機三個 python 環境都沒安裝
  （系統 3.11、`anomalib_env`、`yolo_anomalib`），所以 `test_autotrain_cli.py`
  本機一律 skip。CI 的 `requirements-dev.txt` 有 `typer==0.21.0`，在那裡才會跑。

---

## 3. 下一步，依價值排序

### ~~(1) 先把工作提交~~ —— 已完成（2026-09-11）

已提交，未 push（沿用本 workspace 政策）。

| commit | 內容 |
| --- | --- |
| `5f0eed7` | `feat(lock): add an autotrain store lock` |
| `0d6fda5` | `feat(autotrain): add the parallel autonomous training path` |
| `c683afc` | `chore(autotrain): register the console script` |

workspace 端 `bd81783` 只推進 `Yolo11_auto_train` 一個 pointer（不是慣例的
「advance both」——因為本次對 `yolo11_inference` 零修改，它沒有東西可推進），
另有 `8e01450` 把 workspace 根目錄的 `.coverage` 加進 `.gitignore`。

**順序不可對調。** `autotrain/` 會 `import autotrain_store_lock`，所以鎖必須排在
package 之前，否則中間那個 commit 自己是壞的；console script 指向
`picture_tool.autotrain.cli:app`，必須排在 package 之後。這三個 commit 各自都能單獨
跑測試（已確認 `test_autotrain_cli.py` 是直接 import typer 的 `app` 物件、
不經過安裝的 console script，也沒有任何測試斷言 entry point 清單）。

`yolo11_inference` 的 golden sample 那批**仍未提交**，本次同樣沒碰。

### ~~(2) 跑一次真的訓練~~ —— 已完成（2026-09-11），挖出三個缺陷

用 `scripts/autotrain_smoke.py` 跑通了：真實 operator handoff job 的 46 張已標註影像
→ 增生 → 切分 → CPU 1 epoch，從真實 champion 續訓，產出 challenger。

**假 runner 測試抓不到、只有真跑才會出現的三個缺陷**（都已修）：

| commit | 缺陷 |
| --- | --- |
| `3a77dab` | 版本庫的唯讀位元經 `copy2` 傳染給工作副本，**續跑必定 `PermissionError`**，還會蓋掉原始失敗原因 |
| `7ea5985` | `read_champion()` 三處路徑／欄位名與 `deploy.py` 實際寫出的不符，**真實站別上從來無法開始訓練** |
| `6e57de5` | `build_candidate_config()` 留下失效的 `position_validation.sample_dir`，每個任務都吐 schema 警告 |

`3a109ed` 另外補上 `TrainingResult.trained_this_run`。

**原先列的三個疑點，結論與預期不同：**

- `validate_config_schema` **不是**通過，而是 `run_pipeline` 用 `strict=False` 呼叫，
  失敗降級成警告繼續跑。清掉 `sample_dir` 後只剩 `dataset_dir` 那項，屬順序性
  （split 目錄要到 `dataset_splitter` 才建），跑到 `yolo_train` 時已乾淨，不需處理。
- `minimum_source_groups` 沒有卡住（46 張原圖足夠）。
- `_resolve_run_dir()` 的「重跑會變成 `candidate2`」**至今仍未被觸發**：重跑時
  `skip_yolo_train` 會先把整個 run 跳掉，根本不會產生新目錄。要真的觸發它，
  得讓 dataset 或 config 改變。

### (2b) 還沒做：一次完整 cycle

上面只驗證了 `train_candidate` 這一段。`run_training_cycle` 的七個步驟串起來跑一次
還沒做過，而 `collect` / `select` 依賴真實產線紀錄，`evaluate` 依賴 golden（見 (3)）。

### (3) 決定 golden dataset

**在這件事完成前，每次 cycle 都會是 `REJECTED`**，即使每項指標都進步 —— 這是
fail-closed，不是 bug。

天然候選是 `station_data/yolo11_inference/acceptance/<產品>/<站別>/`：有人工真值、
不可變快照、文件明訂不可進訓練集。但它是**整體檢測組合層級的 OK/NG 真值，不是 YOLO
框標註**，直接拿來算 detection 指標需要另做對應。這是要你決定的事，我沒有替你挑。

短期替代：另外準備一份帶 `data.yaml` 與標註的 YOLO 評測集，
`picture-tool-autotrain golden register <路徑> --registered-by <姓名>`。

### (4) 走完一次完整的人在迴圈流程

`collect → select → labeling export → 真的標一批 → labeling import → cycle`。
這會驗證 `labeling.py` 的檔名慣例對實際標註工具好不好用（目前用
`<selector>-<sample_id>.jpg`，匯入時兩種檔名都接受）。

### (5) 之後才談的

- 四個保留 selector（`_planned.py` 寫了各自缺什麼）。
- 觸發政策（何時該跑 cycle）—— 應該是確定性程式碼，不是讓 agent 每次評估。
- `agent/` 的實作。邊界寫在 `agent/README.md`，動手前先讀。

---

## 4. 坑（都是查過才知道的）

- **重跑一次不代表重訓一次。** `skip_yolo_train` 比對 `dataset_hash` 與 `config_hash`，
  相符就把整條 run 跳掉（增生／lint／切分／訓練全跳），而且只寫在 log 裡。
  看 `TrainingResult.trained_this_run`，不要看有沒有產出權重。
- **`expected_items` 不是類別表，而且它「看起來可以用」。**
  Cable1/A 的 `expected_items` 是 `['Red','Green','Orange','Yellow','Black','Black']`，
  真正的契約是 `['Black','Green','Orange','Red','Yellow']`——順序全不同（每一個
  class id 都會錯），而且 `Black` 出現兩次，因為站別實體上預期兩條黑線。
  真跑的 per-class 數字證實了這點：Black 的實例數正好是其他類別的兩倍。
  `core/detector.py` 用 `set(expected_items) - detected` 對待它，語意是「預期看到的
  物件多重集合」。**2026-09-11 起這條路徑不再可能誤用它**：class schema 拒絕重複
  名稱，所以 `expected_items` 是被結構性擋掉，不是靠記得別用（見 §6）。
- **`tests/conftest.py` 的隔離 workspace 是 session 級的。** dataset 版本號、pool、
  registry 會跨測試累積，斷言變順序相依。`test_autotrain_orchestrator.py` 與
  `test_autotrain_service.py` 因此**每個測試自建一份 `WorkspacePaths`** 指向 `tmp_path`。
  新測試照抄那個 fixture，不要用 `WorkspacePaths.discover()`。
- **mypy 是 blocking gate。** selector 的 `options` 來自 YAML，必須標
  `Mapping[str, Any]`；標 `Mapping[str, object]` 會讓 `float(options.get(...))` 直接報錯。
- **命名衝突：** `yolo11_inference` 的「golden sample」是**顏色開線基準**
  （`core/services/golden_sample.py`，4×4 Lab 網格），和這裡的 golden **評測資料集**
  完全是兩回事。
- **C: 槽滿了**，跑 inference 測試要 `--basetemp=D:\tmp\...`（且不能在 workspace 內）。
- IDE 顯示的 E501（79 字元）**不是**本 repo 的規則。實際閘門是 ruff 預設 88 與
  flake8 160，`python -m ruff check src tests` 才是準的。

---

## 5. 設計上不要「順手改掉」的三件事

這三點是刻意的，看起來像未完成，其實是約束：

1. **任務清單裡沒有 `deploy`**，而且 `assert_no_forbidden_tasks` 會硬性拒絕。
   不要改成「用設定關掉」—— 這個保證不應該取決於某個 YAML 維持正確。
2. **候選一律以 `NEEDS_LABEL` 進池，預測永遠不當真值。** repo 自己就明訂
   「誤報不能直接把原推理框當正確答案」。
3. **golden 未設定 → 拒絕升級。** 「沒辦法檢查」不能讀成「通過了」。

---

## 6. Class schema（2026-09-11 新增）

`class_id -> class_name` 是這條路徑上唯一「錯了不會當掉、只會靜靜產出語意錯亂模型」
的東西，所以它被做成一個有身分的型別：`autotrain/class_schema.py`。

### Cable1/A 的真正契約

```
0=Black  1=Green  2=Orange  3=Red  4=Yellow
hash 05f915927011ba63db6d16d535e714c014b53f3f6602391688536aa5b3119df9
```

三個獨立來源完全一致：champion checkpoint 的 `model.names`、handoff manifest 的
`class_names_json` / `class_schema_hash`、以及 job 自己的 `data.yaml`。
掃過 29 個真實 manifest、9576 個 id→name 對照，**零不一致**。

雜湊直接沿用 operator handoff 既有的 `_class_schema_hash`（不是另寫一份），
所以這條路徑寫出的 schema 與 operator 流程寫出的可以直接比對。

### Source of truth 優先序

1. dataset version 記錄的 schema
2. champion checkpoint 的 `model.names`
3. 站別 `config.yaml` **明確宣告**的 `class_names` / `names`
4. 產線紀錄的 `model_info.class_names`
5. 以上皆無 → **拒絕**（fail closed）

優先序只決定「回報時標示哪個來源」，**不決定誰贏**：所有存在的來源必須一致，
不一致就停。**同名不同序算不一致**——這正是整件事存在的理由，用 set 比較會誤判相等。

### 誰在什麼時候檢查

| 位置 | 檢查什麼 | 失敗行為 |
| --- | --- | --- |
| `build_dataset` | 解析契約 | 無來源 → **BLOCK**（不是 fail，等待是合理狀態） |
| `DatasetVersionStore.create` | 標註 class_id 在範圍內 | raise（版本不可變，錯了就永久了） |
| `train`（orchestrator） | dataset + champion + 紀錄三方一致 | fail，訊息含兩邊 mapping、dataset 版本、champion 版本 |
| `train_candidate` | 版本 schema 與傳入 schema 一致；工作副本標註範圍 | raise，**runner 完全不會被呼叫** |

### 兩個之後會用到的缺口

- **deploy manifest 完全沒有 class 欄位**（48 個 key 一個都沒有）。所以 champion 的
  契約只能開 checkpoint 才讀得到。要讓它變便宜，得請 `deploy.py` 寫進去。
- **本機沒有真實產線紀錄**（`Result/` 是空的），所以「產線紀錄帶不帶 `class_names`」
  是從產生端程式碼確認的（`yolo11_inference/core/yolo_inference_model.py:441`，
  註解明寫 ordered names 是訓練資料契約的一部分），不是從真實紀錄檔。

---

## 7. Golden dataset v1 候選（2026-09-11）

### 先更正一件事

先前 §6 寫「本機沒有真實產線紀錄（`Result/` 空）」是**錯的**——查錯目錄了。
真實產線輸出在 **workspace 根目錄**的 `Result/`：43 個日期目錄、2095 張 Cable1/A 原圖、
2196 份 config snapshot。`collect` 對它實跑過，2096 筆紀錄、0 筆無法讀取。

順帶解答 §6 留下的問題：2196 份 snapshot 中 **1392 份有 `model_info.class_names`、
804 份沒有**（較舊、`model_version` 為 None 那批）。第 4 順位來源覆蓋率 63%。

### 最重要的發現：production 紀錄不能直接當真值

production 存的是「模型**找到**的框 + 人工對每個框的判定」。漏掉的物件不會留下任何痕跡。

```
每列偵測框數（共 2607 列）：
   0 框  935 列      ← 完全漏檢
 1-5 框  214 列      ← 部分漏檢
   6 框 1247 列      ← 預期（2 Black + 各 1）
  7+ 框  211 列      ← 多檢

低於 6 框：1149 列（44.1%）
```

拿它當 golden 真值 = **把每一個 false negative 都算成正確**。所以候選分兩種 status：
`ready_to_review`（71 張，有人工框）與 `needs_annotation`（production，需先標註）。

### 工具

| 檔案 | 用途 |
| --- | --- |
| `src/picture_tool/autotrain/golden_candidates.py` | 選候選、去重、統計、報告 |
| `scripts/golden_candidates.py` | CLI 進入點 |

```powershell
python scripts/golden_candidates.py --out runs/golden_candidates/v1
```

唯讀。production 影像只被引用，不複製、不移動、不修改。

### 實跑結果（Cable1/A）

1730 檢視 → 582 去重 → **1148 候選**（71 ready_to_review + 1077 needs_annotation；
871 hard_case + 277 representative）。五種 hard case 全部有樣本，無 coverage gap。

`ready_to_review` 恰為 71，與獨立量到的唯一已標註影像數相符——這個數字是修掉一個缺陷
後才對的：handoff 會把 production 影像複製進 job，同一張圖同時以「已標註」與
「production 證據」出現，原本的排序會丟掉有真值的那份。現在先**合併證據**再去重。

### 去重是兩層的

sha256 抓重複複製的檔案（本專案 510 個檔案只有 71 張唯一影像），dHash 抓「人眼看來相同
但位元不同」的。**精確重複只留 1 份**（兩份同一個檔案不是兩個樣本），近重複可留多份
（那真的是不同照片）。

### ~~尚未做~~ —— 已完成（2026-09-14），見 §8

---

## 8. 分組評測（2026-09-14）

### 先更正一件事

§7 說「evaluator 雙組指標尚未實作，golden manifest 已經有 `groups` 欄位可承載」。
前半對，後半誤導：`groups` 欄位存在，但**整條鏈斷在三個地方**，所以那個欄位在
實務上永遠是空的——`golden register` 從來沒有把分組傳進去。

| 環節 | 當時狀態 |
| --- | --- |
| `golden_candidates.py` 算出每張的 `group` | 有 |
| `golden register` 寫進 manifest | **無**（`cli.py` 沒傳 `groups=`） |
| `GoldenDataset.groups` | 有欄位，恆為空 |
| evaluator 分組量測 | **無** |
| report 顯示 | **無** |

順帶查到：`golden_comparison`（整體 golden 比較）**算出來但沒有任何人讀**，
只進了 `to_dict()`。花了兩次 val 的錢，報告與決策都沒用到。現在報告會印了。

### 做了什麼

| 檔案 | 內容 |
| --- | --- |
| `golden_candidates.py` | `read_group_assignments()`：從 `candidates.csv` 讀回分組 |
| `golden.py` | `register` 將分組與實際影像取交集；`group_counts` / `ungrouped_sample_ids` / `sample_ids_in_group` |
| `cli.py` | `golden register --groups <報告目錄或 csv>` |
| `evaluator.py` | `GroupEvaluation` + `_evaluate_golden_groups`，每組各跑一次 champion/challenger |
| `config.py` | `golden.min_group_samples`（預設 10） |
| `reports.py` | 印出 golden 整體與各組 |
| `tests/test_autotrain_reports.py` | **新檔**——報告渲染先前完全沒有測試 |

### 最容易踩的一個點：join key

候選報告的 `sample_id` 是**檔名 stem**（`golden_candidates.py` 裡是 `image.stem`），
golden 的 `sample_ids` 是**影像 bytes 的 sha256**。用 `sample_id` 去 join
**一張都對不到，而且是靜靜地對不到**。所以 `read_group_assignments()` 只讀
`image_sha256` 欄，永遠不讀 `sample_id`。

衍生的設計：一張都對不到時**拒絕註冊**。對不到多數是正常的（報告涵蓋 1148 張，
留下的遠少於此），但全部對不到代表帶錯檔案或接錯鍵——若默默註冊成無分組，
它看起來會像一個有分組的集合。

### 子集怎麼做的，以及為什麼

ultralytics `val()` 只給整體聚合，拿不到 per-image 拆解，所以分組只能**各跑一次**。
子集是一份**影像絕對路徑清單 txt**，另寫一份 `data.yaml`
把 `val` 指過去、`path` 設為 golden root、移除 `train`/`test`，
其餘（特別是 `names`）從 golden 的 `data.yaml` **原樣繼承**——
在這裡重算 names 等於多開一個讓 class 契約出錯的地方。

golden 目錄完全不被複製、搬移或寫入（有測試守這件事）。

**代價**：golden 段的 val 次數從 2 變 6（整體 2 + 每組 2 × 2）。
替代方案是從整體那一次推估分組分數——那是算術，不是量測。

### 四個「回報原因而不是給數字」的狀態

| 狀態 | 何時 | 為什麼不給數字 |
| --- | --- | --- |
| `INSUFFICIENT` | 張數 < `golden.min_group_samples` | 少量樣本的 rate 以整張為單位跳動，看起來卻像量測 |
| `NO_LABELS` | 該組沒有任何標註可定位 | 版面不對時照算，會把每個物件算成漏檢並發佈成 recall 崩盤 |
| `FAILED` | 無 `data.yaml`／描述檔無法解析／影像不在磁碟／驗證拋錯 | — |
| （無分組） | manifest 沒有 groups | 回傳空 tuple，不是回傳「兩組都 0」 |

`NO_LABELS` 的判斷是複製 ultralytics 的 `images` → `labels` 路徑規則，
**刻意複製而不是 import**：這段要在任何 ultralytics import 之前就能跑
（pytest 下禁止載入）。判準是「**至少一張**能定位到標註」——
要求每張都有會誤殺合法的背景圖，一張都不要求則擋不住版面錯誤。

### 沒有進 promotion 閘門（使用者決定）

分組指標目前只進報告。理由是現在**還沒有任何 golden set 被註冊**，
門檻只能用猜的，而這個 repo 的閘門一向是從量測定出來的確定性數值。
等第一次真跑有數字再定。`PromotionConfig` 沒有新增欄位。

### 驗證

`1384 passed / 6 skipped`（前次 1381）、ruff 全綠、mypy 全綠、coverage 82.36%（gate 80）。
`yolo11_inference` 本次完全沒碰。

**`golden register --groups` 的 CLI 路徑本機仍一次都沒執行過**——`typer` 在本機
三個 python 環境仍然都沒有，`test_autotrain_cli.py` 一律 skip（新增的三個也是）。
CLI 以外的邏輯都有測試涵蓋，包含「從候選報告讀回分組 → 註冊 → manifest
帶著分組」的端到端那一段，以及下面的真跑。

### 對真實 ultralytics 跑過了（2026-09-14），又挖到一個缺陷

`scripts/autotrain_group_smoke.py`（新增）。它**不建立正式 golden set**：
在 `runs/autotrain_group_smoke/` 下自建一份標記為 `SMOKE/TEST-ONLY` 的拋棄式
fixture，champion 與 challenger 都是**複製**出來的副本，production 權重全程沒被開啟。

素材：最新 handoff job 的 46 張已標註影像——26 張進 fixture
（hard_case 12／representative 12／`tiny_smoke` 2，最後一組刻意低於門檻），
其餘 20 張當主 split。ultralytics 8.3.156、torch 2.4.1+cpu、imgsz 320。

**第一個缺陷（我寫的，真跑才會出現）**：`_write_group_descriptor` 原本
`payload.pop("train")`，本意是「不讓分組被拿去對訓練影像評分」。但 ultralytics 的
`check_det_dataset` **要求 `train` 與 `val` 兩個 key 都在**，少一個直接
`SyntaxError`。也就是說**每一組在真實環境下都會是 `FAILED`**，而假 validator
從不解析那份 yaml，所以 1384 個測試全綠。

修法不是把 `train` 放回原值（那才真的會指向訓練影像），而是**指向同一份子集清單**：
格式要求滿足了，「這份描述檔不可能指名真訓練集」的性質也保住。
回歸測試：`test_the_subset_keeps_a_train_key_pointing_at_the_subset`。

**第二個發現（不是缺陷，是文件不實）**：ultralytics 會在標註目錄旁寫
`labels/<split>.cache`。`golden.py` 原本明寫「Never written --- nothing here
modifies the golden directory」，在真實路徑下不成立。
影響評估：衍生資料、不動任何已註冊影像、`verify_content` 只雜湊影像，
所以狀態仍是 `OK`。**這一點早於本次改動就存在**——既有的整體 golden 比較
同樣會觸發它，只是從來沒人真跑過所以沒發現。已改成據實描述。

**結果**：

| 項目 | 結果 |
| --- | --- |
| `evaluation_status` | `COMPLETED` |
| 子集 `data.yaml` 被 ultralytics 接受 | 是（修掉 `train` 之後） |
| `hard_case` | `MEASURED`，12 張，champion mAP50 0.9950 |
| `representative` | `MEASURED`，12 張，champion mAP50 0.9938 |
| `tiny_smoke` | `INSUFFICIENT`，2 張，**完全沒有呼叫 val** |
| per-class | 五類全數回收（Black/Green/Orange/Red/Yellow） |
| 標註真的有解析到 | 每組 72 instances，與離線數標註檔算出的 72 相符 |
| production 權重 | sha256 前後相同 |
| golden 目錄 | 多出 `labels/val.cache`，無既有檔案被改 |

**標註張數那一列是這次最有價值的檢查**：子集若定位不到標註，ultralytics 仍會跑完
並回傳一組漂亮的 0，看起來與「模型全漏檢」無法區分。所以腳本先離線數一次
標註框數，再跟 ultralytics 自己報的 instances 對。72 = 12 張 × 6 框，
且 Black 是 24（其他各 12）——正好是 §4 記的「站別實體上預期兩條黑線」。

**不構成缺陷但要知道**：充當 challenger 的 `runs/Cable1/train/weights/best.pt`
在 conf 0.4 下什麼都測不到，三組 mAP50 全是 0.0。所以本次真跑驗證的是**管路**，
不是任何模型表現；delta 數字沒有意義。

### 下一步

§3 的排序不變（(2b) 完整 cycle、(3) 決定 golden dataset、(4) 人在迴圈）。
分組這件事真正剩下的只有一件：**第一次有真實 golden set 之後**，
看 hard_case 與 representative 的實際差距，再決定要不要把它變成閘門規則。

---

## 9. Golden Review Pack v1（2026-09-14）

分組評測到此視為驗證完成，不再擴功能。這一節是接手 review pack 的部分。

### 做了什麼

| 檔案 | 內容 |
| --- | --- |
| `src/picture_tool/autotrain/review_pack.py` | **新** —— 排除、source 收斂、分組、多樣性挑選、配額、輸出 |
| `scripts/golden_review_pack.py` | **新** —— CLI 進入點，負責所有影像 I/O |
| `tests/test_autotrain_review_pack.py` | **新**，37 個測試 |
| `golden_candidates.py` | `thin_by_group(per_group=None)`：保留近重複叢集，讓 pack 自己挑 |

輸出：`runs/review_pack/v1/`（`review_pack.csv` + `summary.json` + `REVIEW.md` + `images/` 250 張）。
**不註冊 golden、不自動標註、不接 LLM、不碰 production inference／model／trainer。**

### 兩個只有真資料才會暴露的缺陷

**(1) 關鍵組被淹沒。** 第一版 `red_orange_critical` 是 721/1135（63%）。原因：
數量規則只看「Red 或 Orange 的驗證數量 ≠ 期望」，而這個站別有 **935 列 production
是零框**（模型什麼都沒找到），每一列的 Red 數量都是 0。那是漏檢，不是顏色混淆。
現在數量訊號**只在總框數等於期望值時**成立——也就是模型抓到六個、但 Red/Orange
分配錯了，那才是替換。關鍵組降到 311。修正組合成 `hard_case`。

**(2) 訓練影像從兩道檢查中間漏過去。** 第一版產出的 250 張裡，
**有 5 張與 handoff 訓練影像感知上完全相同**，sha 與 source-id 兩道檢查都沒攔到。

原因值得記：handoff 副本是**重新編碼且改名**的。

```
handoff    : 17b1fad3-yolo_Cable1_A_142254.jpg
production : yolo_Cable1_A_142252_433429_4f905ddf33c3.jpg
```

兩種命名結構沒有共同部分，所以 `source_image_id` 的 lineage 比對在這兩者之間
**不是比不到，是結構上不可能比到**。我一度把「source 重疊 = 0」當成獨立性的證據，
那個零其實是命名格式的產物。

加了第三道：dHash 比對，用 repo 既有的 `difference_hash`（不另寫一套，否則會與
既有去重不一致）。實跑攔下 8 列 production 候選。

**dHash 是較粗的訊號**——同一個治具的兩張不同照片可能同雜湊，這個站別確實會發生
（250 張裡有 20 組內部近重複）。所以它 fail-closed 施用並單獨記一個排除理由：
少收幾張可用候選不痛不癢，放一張模型記過的影像進尺，尺就沒意義了。

### 三道排除的分工（缺一不可）

| 檢查 | 抓什麼 | 為什麼不夠 |
| --- | --- | --- |
| sha256 | 被複製的同一個檔案 | 重新編碼就失效 |
| source lineage | 增生衍生檔（`_aug_<n>`） | 命名體系不同就失效 |
| dHash | 重新編碼＋改名的同一張照片 | 較粗，會誤傷；故 fail-closed |

### 近重複用分散而不是刪光

每個感知叢集最多貢獻 `--per-cluster`（預設 3）張，用 farthest-point 在既有量測
（時間、亮度、飽和度、模糊、信心、框數）上挑彼此最不像的。第一張挑「最有料」的
那張，所以叢集即使只剩一個名額也交出最值得看的。

實跑：**只稀釋掉 28 列**。因為這批 production 資料本來就少有近重複
（250 張裡 196 張完全沒有近鄰）。機制在，但這批資料沒怎麼用到它。

### 尚未做／已知限制

- **champion v1.0.6 自己的訓練 provenance 本機沒有任何紀錄**（deploy manifest 48 個
  key 沒有 dataset 欄位，`ChampionModel.dataset_id` 是空的）。所以「與訓練無交集」
  的強度上限就是「與 12 個 handoff job 資料集 + smoke run provenance 無交集」。
  要更強，得請 `deploy.py` 把訓練 dataset id 寫進 manifest。
- pack 內部仍有 20 組近重複（`--per-cluster 3` 允許的），人工複核時可再收斂。
- 本節工作**尚未提交**。

---

## 10. 人工標註匯入與 Golden v1 流程（2026-09-14）

Review pack selection 自此凍結為 v1，除非發現 correctness bug 不再調整。
真正的 blocker 是 ground truth，不是選樣演算法。

### 新增

| 檔案 | 內容 |
| --- | --- |
| `src/picture_tool/autotrain/label_review.py` | **新** —— 五狀態、驗證、核可、coverage、staging |
| `tests/test_autotrain_label_review.py` | **新**，36 個測試 |
| `cli.py` | `golden validate-labels` / `approve-labels` / `reject-labels` / `coverage` / `register-from-review` |

### 這個模組存在的理由只有一句

**一個 label 檔不是一次核可。** 一整個目錄的 `.txt` 只證明有人畫了框。
所以驗證從內容推出狀態（`NEEDS_LABEL` / `LABELED` / `NEEDS_REVIEW`），
人做出決定（`APPROVED` / `REJECTED`），**兩者都到齊**才是 golden eligible。

### 三個不明顯但重要的設計

**核可綁定內容雜湊。** 每個決定記下當時的影像與標註 sha256。核可後改標註，
核可不會跟著走——退回 `NEEDS_REVIEW` 並標 `approval_stale`。
沒有這個，approve-then-edit 是敞開的。這是 golden manifest 上鎖那套邏輯往前挪一步。

**身分用影像 sha256 與 review pack 對接，不是檔名。** 人一定會改名、改副檔名、
改大小寫。反過來這也讓「不在 pack 裡的影像」被抓出來——pack 正是做污染檢查的地方，
繞過它塞進來的影像等於沒檢查過。

**`register-from-review` 不採信任何 cache。** 全部從磁碟重跑：影像/標註雜湊、
source lineage、class schema、訓練污染、group、核可狀態。
昨天的核可說的是「有人看過那些位元」，不是「那些位元還在、還乾淨」。

### 框數不符不自動修

回報 `label_incomplete` 並轉 `NEEDS_REVIEW`，訊息指名缺哪一類（`Yellow 0/1`）。
語法驗證沿用與 operator handoff **同一支** `validate_yolo_label_text`
（涵蓋欄位數、數值、class id 範圍、NaN/inf、座標邊界、寬高 > 0），
兩條路不可能對「什麼叫合法標註」有不同意見。

### 真檔案上驗過

用 review pack 裡 3 張真影像跑完整條：標 2 張 → `LABELED` 2 →
核可 → `APPROVED` 2、eligible 2 → **竄改其中一份標註 → 該張退回 `NEEDS_REVIEW`
並標 `approval_stale`** → 還原重核 → stage 2 張 → `golden.register` 回報 `OK`，
群組 `{red_orange_critical: 2}`、ungrouped 0，coverage 誠實回報三組全 `INSUFFICIENT`。
（該 scratch golden 已刪除，避免被誤認為正式註冊。）

## 11. Forward-only provenance（2026-09-14）

### 先更正 §8 的一句話

§8 說「deploy manifest 完全沒有 class 欄位」——**class 那部分對，dataset 那部分錯**。
manifest 早就有 `dataset_id`、`dataset_image_count`、`training_job_id`、
`training_provenance`、`provenance_confidence`、`dataset_hash`、`training_config_hash`。
問題是 **v1.0.6 這些值全是 `None`**——欄位在，值沒填。差別很重要：
不是要加欄位，是那次 deploy 沒有東西可填。

### 改了什麼（都是 forward-only）

| 位置 | 內容 |
| --- | --- |
| `tasks/deploy.py` | manifest 新增 `class_names` 與 `class_schema_hash` |
| `autotrain/registry.py` | `CandidateModel` 新增 `base_model` 與 `training_provenance` |
| `autotrain/orchestrator.py` | 訓練後把 provenance 檔的路徑＋sha256＋張數/來源數寫進候選紀錄 |

`class_names` 取自**已驗證的 ONNX/PT pair**——那是唯一對兩個部署產物都交叉檢查過的
來源。沒有 pair verification 就留 `None`，不從站別 config 猜（那是「預期」不是「契約」）。
雜湊沿用 `pending_annotations._class_schema_hash`（`autotrain/class_schema.py` 早就這樣做），
所以 manifest、handoff、autotrain dataset version 三者可以直接比對而不是「大概一樣」。

`training_provenance` 記**雜湊**而不只是路徑：路徑在檔案被改之後仍然解析得到，
而「這個模型看過哪些影像」正是今天對 champion 無法回答的問題。

**沒有做的事**：不改現有 production model、不重新部署、不重寫舊 manifest、
不改 production inference 行為。舊 champion 的 provenance 不硬追。

---

## 12. Historical replay（2026-09-14）

驗證 AutoTrain 能否接管既有人工 dataset 走完
Dataset → Train → Evaluate → Registry → Report。**不是**驗證模型好壞。

`scripts/autotrain_historical_replay.py` + `tests/test_autotrain_historical_replay.py`。

### 歷史 dataset 是追出來的，不是猜的

champion manifest 的 `dataset_hash 4fec918397fe` → `runs/Cable1/A/train10/last_run_metadata.json`
（同一個 hash）→ `dataset_dir` =
`data/.operator_handoff/jobs/20260727T060103Z-e6d896ebb9/dataset/Cable1/A/split`，
`trained_at 2026-07-27T16:03:28`。用日期猜大概也會猜到同一個，但「大概」不是 provenance。

### Dataset 實況

882 physical / 882 unique sha（**零** exact duplicate）/ **46 distinct source** /
836 augmented（約 19×）/ 314 unique dHash。train 585、val 98、test 199。

**source 層級乾淨**：46 個 source 沒有任何一個跨 split。`_aug_<n>` 慣例有效。

**dHash 層級有洩漏**：9 組跨 split 近重複，涉及 141 個檔案、8 個 source。
這些是**不同的原始拍攝**在 8×8 灰階下無法區分。注意這是冗餘的證據，
不是同一張照片的證明——這個站別確實會有不同照片同雜湊。

### 真跑

從 champion `.training.pt` 續訓 1 epoch、imgsz 320、CPU，`trained_this_run: True`，
產出 `runs/historical_replay/registry/Cable1_A_historical_replay/weights/best.pt`。
原始 dataset 前後 1769 個檔案雜湊**逐檔相同**（0 added / 0 removed / 0 changed）。

### 一個只有真跑才會撞到的坑

第一次失敗在 `yolo_augmentation`：albumentations `std_range=(0, 6)` 超出新版要求的 0–1。
原因不是 albumentations，是**我用了 `training_project/config.yaml` 當 base config，
而訓練專案根目錄根本沒有這個檔案**——`load_config` 於是落到打包預設值，那份是舊格式。
既有 cycle 走 `_load_base_pipeline_config`（挑 `configs/default_pipeline.yaml`），改用同一支即通。
**教訓**：replay 要沿用 cycle 自己的每一個載入路徑，換一個就不是同一條路。

### 指標，以及為什麼不能拿來歸因

全部標記 `NON_INDEPENDENT`，decision 在任何量測之前就寫死為
`NOT_PROMOTABLE_NON_INDEPENDENT`。

| val set | champion mAP50-95 | challenger mAP50-95 |
| --- | --- | --- |
| 原始 historical val（98） | 0.8160 | 0.8160 |
| source-safe val（179） | 0.7399 | 0.7481 |

precision/recall 在兩邊對兩個模型**全部是 1.0000**。

**一個看似合理但錯誤的歸因，必須寫下來免得被重複**：
「原始 val 因近重複洩漏而虛高」聽起來能解釋 0.076 的差距，但查證後方向不對——
source-safe val 的 179 個檔案裡**有 58 個是 champion 當初訓練用過的**
（另有 100 個來自原始 test）。它對 champion 反而**更**污染，分數卻更低。
所以這 0.076 不能歸因於洩漏；兩個 val set 在大小（98 vs 179）與組成上都不同，
這個設計**無法分離洩漏效應**。要分離，得在 champion 訓練前就把整個 family 留出來，
而 champion 已經固定，回頭做不到。

**這次真正立得住的 dataset quality 結論**：原始 val **完全無法區分兩個不同的模型**
——precision、recall、mAP50、mAP50-95 四項的 delta 全是 0.0000，
而同樣兩個模型在另一個切分上是有差距的。一個讓兩個不同模型拿到相同分數的 val set
沒有在量測任何東西。加上 44% 的檔案與近重複相連，這份 val 不適合當升級判準。

### 沒有做的事

不改 production model／inference／trainer、不部署、不註冊 golden、
不因為數值好而產生 `PROMOTION_CANDIDATE`。

---

## 13. Known risk：Vision gateway 是內網明文 HTTP（2026-09-14）

> `<company-gateway>` 是佔位符。這個 repo 是公開的，內網位址屬於站點組態而不是
> 原始碼，一律走環境變數；實際位址請看站點的 `.env`。下面的結論與位址無關，
> 換成任何一台明文 HTTP 的 gateway 都成立。

`bootstrap/vision_client.py` 呼叫的公司 gateway 位於 `http://<company-gateway>:12808`，
**沒有 TLS**。已實測確認，過程中未關閉、未繞過任何 TLS 設定（驗證全程維持預設）：

| 探測 | 結果 |
| --- | --- |
| `https://<company-gateway>:12808` | `SSL: WRONG_VERSION_NUMBER` —— 該埠說明文 HTTP，不是 TLS |
| TLS handshake on 12808 | 同上，握手失敗 |
| `https://<company-gateway>:443` | 連線被拒，沒有 HTTPS listener |

**風險**：API key 以 `x-api-key` header 明文送出，production 影像以 base64 明文送出。
在內網同網段上可被被動側錄。這是**基礎設施層級**的問題，不是這段程式碼能修的——
程式端已經做到不 hard-code key、不寫進 log/provenance/commit，但傳輸本身無法自保。

**不要做的事**：不要為了讓 HTTPS「看起來能通」而設 `verify=False`、
自訂 `ssl.SSLContext(check_hostname=False)` 或塞自簽憑證繞過。
那會把「已知的明文」換成「假裝加密」，更糟。

**償還路徑**：請 IT 在 gateway 前面加 TLS termination，然後把 `ANTHROPIC_BASE_URL`
改成 `https://`。程式端零修改——endpoint 本來就是設定。

在那之前，這條路徑只適合內網、只適合非機密影像。Cable1/A 的產線影像是否算機密，
是需要你們判斷的事，我沒有替你們判斷。

---

## 14. YOLO26 可行性探測（2026-09-14）

**結論：部署管路接得上，五道閘門全過。** 在隔離環境
`D:/tmp/yolo26-probe/`（ultralytics 8.4.150 / torch 2.14.0+cpu / cv2 5.0.0）實測，
**主環境維持 `ultralytics==8.3.156` 未動**。

| 閘門 | 結果 |
| --- | --- |
| 取得 `yolo26n.pt` | OK，80 classes、task=detect |
| export ONNX | OK，opset 18，9.4 MB |
| `cv2.dnn.readNetFromONNX` | **OK** ←（原本預期最可能失敗的一關） |
| 單一輸出 tensor | OK，`(1, 84, 8400)` |
| PT vs ONNX 數值一致 | OK，max abs err 0.00131，allclose(1e-3/1e-4) |

`runtime_pair_deployment` 的三個假設——OpenCV DNN 讀得動、單一輸出、raw tensor
逐點可比——**全部成立，不需要動那支部署硬閘門**。
（保留：用的是 1e-3/1e-4，repo 自己的容差沒查，換版時要用實際設定再跑。）

### 一個先前寫錯、實測推翻的判斷

§13 之前的口頭評估說「NMS-free 會讓 `iou_thres` 變成失效參數」。
**對這個專案用的匯出路徑不成立**：YOLO26 的**預設 ONNX 匯出仍是傳統
`(1, 84, 8400)` 頭**，與 YOLO11 同形狀，仍需 NMS。NMS-free 是 end-to-end 模式的
性質，不是預設匯出的性質。所以 `iou_thres` 照舊有作用，
`yolo_inference_model.py` 那段不需要改。

當時是從 release note 推論就講成確定，沒有實測。這條記在這裡，
因為「從 release note 推論架構影響」這個錯誤很容易再犯。

### 仍然成立的三個成本

1. `ultralytics` 要 8.3.156 → 8.4.x，**升級本身要獨立驗證那 1487 個測試**
   （本 session 已示範過升級代價：albumentations `std_range` 格式變更，
   打包預設值沒跟上，真跑才炸）。
2. **champion 續訓會斷**：架構不同，無法從 YOLO11 checkpoint 續訓；
   換版那次必須從 YOLO26 預訓練權重重來，`parent_model` 血緣語意要重新定義。
3. 門檻要重新校準（`conf_thres` 0.4、promotion gate、bootstrapper 的 0.60）。

### 下一步該做哪個實驗（評估，不是已執行）

**不要**拿 review pack 那 250 張當「測試集」。它們沒有人工真值，
能得到的只有「YOLO26 與顏色證據的一致率」，而**一致率不是準確率**——
兩者看同一批像素，在同一批資料上訓練出來的模型很可能與顏色門檻學到同一套
光照偏差，一起錯而看起來像同意。這與 §12 那個「看似合理但方向相反」的
歸因是同一類陷阱。

**該做的是**：YOLO11 與 YOLO26 各自從預訓練權重、在 §12 建好的
**source-safe split**（train 703 / val 179，family 不跨界，有人工標註）上
訓練與評測。兩邊訓練／驗證資料相同、都沒看過 val、有真值，
所以 mAP 與 per-class recall 是實測；Red/Orange 的 per-class 數字直接可比。
限制是 882 張源自 46 個 source capture，基數小，差距要夠大才有意義。

**共同前置**：先做 ultralytics 升級驗證。升級若弄壞既有管路，後面都不用談。

---

## 15. ultralytics 8.3.156 → 8.4.152 升級驗證（2026-09-15）

**結論：runtime 全過，mypy 不過。先不要升 pin。**

### 方法：不動主環境

主環境是系統 Python 3.11，`yolo11_inference` 共用它，而那裡有使用者未提交的
golden sample 工作。所以升級裝在 overlay venv：

```
python -m venv --system-site-packages D:/tmp/autotrain-upgrade/venv84
venv84/Scripts/python -m pip install ultralytics==8.4.152
```

`pip install --dry-run` 先確認過**只有 install、沒有 uninstall**（不會把系統那份
拆掉）；裝完兩邊各查一次：venv 8.4.152、系統仍 8.3.156。

### 結果

| 閘門 | 8.3.156（基準） | 8.4.152 |
| --- | --- | --- |
| pytest | 1487 passed / 6 skipped | **1487 passed / 6 skipped** |
| coverage | 80.51% | 80.51% |
| ruff | clean | clean（ruff 不吃 ultralytics，版本無關） |
| mypy | clean, 147 files | **12 errors in 2 files** |
| `autotrain_smoke.py --fresh` | OK, `trained_this_run: True` | **OK, `trained_this_run: True`** |

**基準是自己跑出來的，不是引用文件**。沒有基準就無法分辨「本來就壞」與「升壞的」。

### 那 12 個錯誤

全部同一個成因：8.4 把 `predict()` 的回傳註記放寬成
`Iterator[Results | Tensor] | list[Results] | list[Tensor]`，`Boxes` 欄位放寬成
`Tensor | ndarray | Any`。落點：`serve.py:165`（3 個）、
`infer/batch_infer.py:73/76/77/78/103/104`（9 個）。

**是純靜態問題，不是 runtime 問題**——1487 個測試在 8.4.152 全綠，smoke 真的訓練成功。
但 `mypy src/picture_tool` 是 CI blocking gate（`ci.yml:44`），所以升級不能就這樣過。

**依指示沒有動手修**。邊升邊修會讓「升級本身壞了什麼」不可歸因。

### 一個方法上的坑（自己踩的，記下來免得重犯）

兩個環境共用同一個 `.mypy_cache` 會讓 mypy 內部崩潰
（`AssertionError: Cannot find module for google`）。更重要的是：第一次量到的
12 個錯誤**有可能是 cache 假象**，所以清掉快取、用各自的 `--cache-dir` 重跑一次
才確認是真的。以後跨環境跑 mypy 一律分開 cache。

### smoke 的指標不可比（不要拿來說版本好壞）

8.3 mAP50-95 0.777 / 8.4 0.749。**不能歸因於版本**：每次 `--fresh` 重切資料集，
augmentation 有隨機性，兩次 `dataset_id` 與張數都不同（874 vs 867）。
smoke 是管路檢查，不是指標比較。這與 §12 的歸因陷阱同類。

class schema hash 兩邊相同（`05f915927011…`），這個才是 smoke 該看的東西。

### 供應鏈變化（需要單獨判斷）

8.4.x 帶進三個 8.3.156 沒有的傳遞依賴：**`ultralytics-platform`（0.1.41，依賴
httpx）**、`polars` + `polars-runtime-32`（51.3 MB）、`nvidia-ml-py`。
一個訓練環境因為升級而多一個 HTTP client 依賴，是安全面要單獨看的事，不是純版本號問題。

### 沒有做的事

沒有改任何 pin——`pyproject.toml`、`requirements/requirements.txt`、
`requirements/requirements-dev.txt` 三處仍是 `8.3.156`。
要升的順序是：**先修那 12 個型別錯誤 → 再升 pin**，兩件事分開提交。

---

## 16. Vision review 的兩個缺陷與逐筆落盤（2026-09-15）

§13 列的兩個待修都修了，而且**在真實流量上驗證過**（見下方誠實紀錄）。

### 改了什麼

| 位置 | 內容 |
| --- | --- |
| `bootstrap/vision_client.py` | `parse_verdict` 嚴格解析失敗後改走 salvage；deadline 隨圖片數縮放 |
| `scripts/vision_review_dryrun.py` | 逐筆 append `results.jsonl`、resume、`--summary-only` |
| `scripts/vision_review_recover.py` | **新** —— 從中斷那次的 log 撈回已付費的判決 |
| `tests/test_bootstrap_vision_client.py` | **新**，16 個測試（此模組先前 0% 覆蓋） |
| `tests/test_vision_review_recover.py` | **新**，8 個測試 |

### salvage 為什麼不是「容錯 JSON parser」

失敗訊息是 `Expecting ',' delimiter`，成因是 reviewer 在 `reason` 裡引用它要反駁的
標籤（`the detector's "Green" call is wrong`）而沒有跳脫。

修法**不猜結構**：prompt 把 key 集合寫死了，所以每個 value 可以從自己的冒號讀到
**下一個 key** 為止，中間怎麼引號都無所謂。這是「已知 schema 的搶救」，不是通用寬鬆解析。

三個刻意的限制：
1. 只認 prompt 宣告的那些 key。會自己發明欄位的修復，等於把壞掉的回覆變成「看起來有答案」。
2. 搶救不到 `verdict` 就拒絕，不回傳只有 reason 的記錄。
3. **搶救出來的結果一路標記 `repaired: true` 到報告裡**。salvage 出來的 `reason`
   是重建物，讀的人有權知道哪幾筆是。

### timeout 為什麼是縮放不是調大

固定 120s 會**先殺掉最大的樣本**——生成時間隨圖片數成長。實際炸掉那筆是
「2 crop + 整圖」＝ 3 張。所以改成 `timeout_seconds + per_image × 張數`
（120 + 45×n）。調大常數只是把同一個形狀的失敗往後推。

### 逐筆落盤的一個判斷：error 不算做完

resume 只跳過**有 verdict** 的樣本。errored 的樣本是未完成的工作，要再問一次——
否則先前失敗的那 3 筆會被永久跳過，而這些修正正是為它們而做的。
（第一版寫成「有紀錄就跳過」，是錯的，改掉了。）

### 從 log 撈回已付費的判決

中斷那次的 81 筆只活在 gitignored 的 `runs/vision_full.log`。
`vision_review_recover.py` 把它們讀回 `results.jsonl`：**77 answered + 3 failed**，
ACCEPT 21 / REJECT 55 / RETRY 1 —— 與 §13 記的數字逐項相同（獨立對帳）。
第 81 筆正確判定為「送出但沒答完」，不產生記錄。

**撈回來的不等於當初送出的**：log 只有 verdict、class、reason 前 80 字。
confidence／next_action／token usage 一律寫 `null` 而不是猜，
並標 `fidelity: recovered_from_log`、`reason_truncated: true`。

### 誠實紀錄：一次非預期的真實 API 呼叫

驗證 resume 時直接跑了 `vision_review_dryrun.py`，**沒有先確認環境變數是否帶著可用的
credential**。`ANTHROPIC_BASE_URL`/`ANTHROPIC_API_KEY` 當時是通的，於是它真的開始呼叫，
處理了 14 筆才被中止。**花費：input 19,336 / output 6,351 tokens。**

這是操作錯誤，不是腳本缺陷。但它意外地變成三個修正的真實驗證：

- 先前失敗的 **3 筆全部重試成功**（2 筆 parse、1 筆 timeout），三筆都得到 REJECT；
- 14 筆之中**有 1 筆走了 salvage 路徑**（`repaired: true`）——salvage 在真流量上確實會觸發；
- 中止時**一筆都沒掉**，因為已經逐筆落盤了。這正是這次要修的東西。

事後補上 `--summary-only`：不接端點、不花錢，只從磁碟上的記錄重建 `dryrun.json`。
會踩到那個坑，正是因為先前沒有「不呼叫也能看結果」的路徑。

**目前進度**：91/213 answered（14 live + 77 recovered）、122 outstanding、failures 0。

### 仍然沒有做的事

沒有把任何 AI ACCEPT 併進 dataset，沒有訓練對應的 challenger，
bootstrap 的 11% AUTO_ACCEPT 維持原狀。**真正的 blocker 仍是 Golden v1 的人工標註**：
`runs/review_pack/v1/images/` 250 張，目前 `.txt` 標註數為 **0**。
在那之前 AUTO_ACCEPT precision 無法量測。

---

## 17. 更正 §15，以及 pin 升不動的真正原因（2026-09-15）

### 先更正 §15 的一句話

§15 說「`mypy src/picture_tool` 是 CI blocking gate，所以升級不能就這樣過」。
**那 12 個錯不會出現在 CI**，這句話是錯的。

CI 的 `quality` job（`ci.yml:20-44`）**只裝 `requirements-quality.txt`**
（mypy／ruff／types-PyYAML），**沒有 ultralytics**。配上
`ignore_missing_imports = true`，ultralytics 在 CI 眼中就是 `Any`，
union-attr 根本不會被觸發。

實測驗證（不是推論）：用 CI 完全相同的 pin（mypy 1.19.1、ruff 0.14.10、無
ultralytics）建一個乾淨 venv，對**修正前**的 worktree 跑 `mypy src/picture_tool`
—— `Success: no issues found in 147 source files`。

**推論**：CI 的型別閘門**抓不到任何 ultralytics 相關的型別錯誤**，
8.3 或 8.4 都一樣。這是閘門本身的缺口，不是這次升級的問題。
那 12 個錯是真的（本機、乾淨快取、兩次確認），只是**只有裝了 ultralytics 的地方才看得到**。

型別修正（`01ca276`）仍然值得留著：它在 8.3.156 與 8.4.152 下都 clean，
不依賴 pin 動不動。

### pin 沒有升，因為 lockfile 早就與它的輸入脫節

想照規矩走（改 `.in` → `pip-compile` 重新產生 lock），結果重新編譯
**刪掉 677 行**：`dvc[s3]`、`fastapi`、`uvicorn[standard]`、`typer`、`celery`、
`boto3` 等約 90 個套件全部消失。

**原因不是升級，是既有的脫節**：`requirements.in` 把 fastapi／uvicorn／
python-multipart／dvc 放在「===== OPTIONAL DEPENDENCIES =====」底下**註解掉**，
但 committed 的 `requirements.txt` 裡**有**它們。`requirements-dev.in` 同樣沒提到
typer／fastapi／uvicorn／dvc，而 `requirements-dev.txt` 裡也有。
兩份 lock 都是在那些行還沒被註解掉的年代產生的，之後沒有人重新編譯過。

刪掉會實際弄壞 CI，而且是可預測的：
- 少了 `typer` → `test_autotrain_cli.py` 在 CI 也變成 skip（本機本來就 skip，
  CI 是**唯一**真的跑它的地方，見 §4）。
- 少了 `fastapi`/`uvicorn` → `test_coverage_serve_edges.py` 7 個測試失敗。

**為什麼不手改 lock**：那兩個檔案的 header 寫著 autogenerated by pip-compile。
手改會讓 header 變成謊話，而且下一個人執行 pip-compile 時同樣的 677 行刪除會再發生一次
——等於把陷阱重新上膛，還埋得更深。

### 要升 pin，得先決定一件事（這是產品決定，不是技術決定）

`fastapi`／`uvicorn`／`dvc`／`mlflow` 到底**算不算**這個專案的依賴？

- **算** → 把 `requirements.in` 裡那幾行取消註解，重新編譯，lock 會回到現狀 + ultralytics 升版。
- **不算** → 接受那 677 行刪除，但要同時處理 CI 會壞掉的兩處測試。

在那之前 pin 維持 `8.3.156`，三處（`pyproject.toml`、
`requirements/requirements.in`、兩份 lock）一致，沒有半吊子狀態。

---

## 18. 第二個 vision endpoint（Qwen，本機 llama.cpp）與它的閘門（2026-09-15）

### 端點實況（實測，不是照文件抄）

| 項目 | 值 |
| --- | --- |
| 服務端 | **llama.cpp**（`owned_by: llamacpp`, build b10438） |
| 模型 | `Qwen3.8-27B-GGUF`，27.3B，Q4_K_M，17.1 GB |
| context | `n_ctx` 65536（訓練上限 262144） |
| 認證 | **完全沒有** |
| dialect | OpenAI `chat_completions` |
| 多模態 | **真的可用** |

**位址不寫進 repo**，跟 §13 的那台一樣走環境變數。理由見下。

### 有做對照組

合成圖（綠板 + 兩條色線），把上下兩條的顏色互換三次：orange → orange、
black → black、red → red，換圖答案就跟著換。**它是真的在看圖**，不是照 prompt 猜。

速度：1024px 整圖 6.1s、2 crop + 整圖 6.7s。同樣那個形狀在 §13 那台 120s 都不夠。

### 保護：預設拒絕，而不是靠設定保持正確

新增 `PICTURE_TOOL_VISION_CALLS`，**值必須等於 `allow`**，否則任何請求都不會離開行程。

- **檢查點在請求發出處**（`_post`），不在建構子——之後才寫的呼叫端也繞不過。
- **每次重讀環境變數**，長命行程不會一直握著曾經拿到的許可。
- **值是一個詞不是 `1`**：會把旗標統一設成 `1` 的部署環境，不該順手打開這個。
- 拒絕時丟 `VisionCallsDisabledError`，**刻意不繼承 `VisionClientError`**——
  後者是重試迴圈會接、呼叫端會記成「這筆失敗」的類別，而這兩件事都不對：
  重試救不了，而且剩下每一筆都會一樣失敗。**122 份同樣的拒絕不是報告。**

同樣的精神在 `trainer.assert_no_forbidden_tasks`：保證不能取決於某個 YAML 維持正確。

### 一個自己寫出來又抓到的憑證外洩

`--no-credential` 第一版仍然讓 `key_env` 預設成 `ANTHROPIC_API_KEY`，而那個變數在本機
**是設著的**。結果會是：把 Anthropic 的 key 當成 `Bearer` token、用**明文 HTTP**、
送到**別人的**內網伺服器。

修法是結構性的：**宣告 `requires_credential=False` 就代表沒有任何 key 離開行程**，
不管環境裡有什麼。不是「沒去要」而已。腳本那層也不再為無認證端點指定 key 變數。

profile 也**不帶自己的位址**——寫死在檔案裡的端點，離「某個站別指到它」只差一次複製。

### 真跑三筆挖到的事（假資料不會挖到）

第一次跑 3 筆，**2 筆失敗**，訊息是 `No JSON object in the reply:`（後面是空的）。
原因不是解析器：**它是 reasoning model，`max_tokens` 是拿來先想再答的**，
800 被推理吃光，`content` 就是空字串。實測確認：`finish_reason: length`、
`content: ''`、reasoning 516 字。成功那筆用掉 760/800，本來就貼著上限。

三處修正：profile 預設 `max_tokens` 提到 2048；**空字串不再被當成答案**；
截斷改回報「被 `max_tokens` 截斷，請調高，重試只會一樣截斷」。

**`reasoning_content` 永遠不拿來解析**——去讀模型只是在盤算的東西，會憑空生出 verdict。

修完重跑：**3/3 answered、0 failures**，而且先前失敗那 2 筆是自動被當成未完成工作重問的。

### 記錄「哪個模型答的」，並拒絕混

`VisionVerdict` 加 `model`，取自**服務端回報的**而不是我們要求的（gateway 可以改路由）。
腳本在 resume 時比對：檔案裡若有別的模型（**包含「沒記錄」**）就停下來。
既有那 91 筆全是「沒記錄」，正是這道閘門要抓的情況；放行等於漏掉它存在的理由。

**兩個 reviewer 分開放是比較，混在一起平均是資料汙染。**

usage 也對齊了：OpenAI 的 `prompt_tokens`/`completion_tokens` 映到報表在加總的
`input_tokens`/`output_tokens`，**兩種拼法都留**，記錄仍說得出服務端原本回了什麼。

### 這次沒有證明的事

Qwen 對已有 claude 判決的 3 筆重疊樣本：**verdict 3/3 相同（都 REJECT），
但 class 只有 1/3 相同**（Orange/Orange 同；Orange vs Red、Green vs Black 不同）。

**n=3，這不是測量，只是一個訊號。**而且就算 n 夠大，兩個模型互相同意也**不是準確率**
——§14 已經寫過這個陷阱。分歧的樣本值得優先人工標，因為那是資訊量最高的地方；
但誰對誰錯，沒有真值就是答不了。

合成圖測試同理：大塊純色、乾淨背景，**比真實工作簡單太多**。
它證明的是「看得到、叫得出顏色、JSON 穩」，不是「判得準」。

---

## 19. 冷啟動：LLM 標註 → 訓練（2026-09-15）

使用者的最終目標是**冷啟動**：新站別給幾張圖 + 一句描述 → 自動標註 → 訓練。
§1–§18 對的是「已有 champion 之後的持續改進」，那是暖啟動，兩回事。

### 現成的開放詞彙模型不能用（實測掉了）

| 模型 | 提示 | 結果 |
| --- | --- | --- |
| YOLO-World | 五色 wire | **0 框** |
| YOLO-World | `wire` / `cable` | **0 框** |
| YOLOE | 五色 wire | 15 框，top conf **0.093**，分布全錯 |

原因是域差距：3072×2048 微距特寫、畫面是焊點上的線頭，不是網路影像裡的「電線」。
**ultralytics 為此自動往系統環境裝了 `clip`/`ftfy`/`open_clip_torch`/`regex`**，不是人裝的。

### VLM 可以，但能力極度不對稱

實測（今天 6 張已確認影像，以及人工標註 46 張）：

| 面向 | 表現 |
| --- | --- |
| 類別、數量 | **完美**。36/36 框、6/6 正確多重集 |
| **cx（水平位置）** | **±0.005**，準到不可思議 |
| 寬度 | 對（0.045 vs 人工 0.041–0.047） |
| 高度 | **約真值的一半** |
| **cy（垂直位置）** | **壓平成常數**，不跟板子的傾斜走 |

所以架構是：**LLM 負責分類與水平定位，垂直範圍必須另外校正。**

### 兩個「描述」的差別，踩了兩次才分清楚

- 提示裡講**位置**（「y 中心約 0.62」）→ 框跟著提示走不看圖，物件在別處的畫面崩到 IoU 0.03。
- 提示裡**完全不講物件是什麼** → 它框整條線（延伸出畫面），一個都對不上。

**規格要給，答案不能給。** `VisionPrompt.object_description` 就是這條線。

### 只有真跑才會撞到的三件事

1. **`judge()` 職責錯位**：它硬要 verdict 欄位，問座標會被當協定錯誤重試兩次。
   拆成 `ask()`（傳輸＋解析）與 `judge()`（在其上驗證 verdict）。
2. **模型用自己訓練的單位回答**：回來是 **0–1000 網格**，而且**有一筆在同一個框裡混用**
   （x 像素、y 正規化）。靠數值大小無法分辨：`233` 在 0–1000 是 0.233，在 640 幀是 0.364。
   改成**用模型原生單位發問、只認那一種慣例**，超出畫面的丟棄不裁切。
3. **推理模型會吃光 `max_tokens`**：3000 仍有整張圖被截斷，預設提到 6000。

### 端到端跑通了

今天 6 張 → LLM 標註 → 校正 → 增強成 113 張 → lint → 切分 → 訓練。
`trained_this_run: True`，class schema hash 不變。

**mAP50 0.719 / mAP50-95 0.117** —— 寬鬆門檻好、嚴格門檻差，正是
「類別對、框不準」的指紋，獨立印證了標註品質的量測。

### 量測基準的三層，不要混用

| 基準 | 能回答 | 不能回答 |
| --- | --- | --- |
| 偵測器的框 | 「像不像現行偵測器」 | 對不對 |
| **驗收集 250 張** | **OK/NG 判定對不對**（人工確認） | 框對不對 |
| **handoff raw 46 張** | **框對不對**（人工標註） | —— |

**先前反覆說的「沒有人工真值」是錯的。** 兩份都在，只是回答不同問題。

### 驗收集揭露的事：headroom 只有 3 筆

`station_data/yolo11_inference/acceptance/Cable1/A/`，250 筆全部 `review_status: confirmed`。

部署模型 vs 人工真值：**accuracy 0.988、precision 0.963、recall 1.000、漏檢 0**。

三筆誤報全部**不是類別判錯**：2 筆 `SEQUENCE_MISMATCH`（顏色數量全對）、
1 筆多偵測一個框。

**推論**：`VisionLLMEvidence`（§18 建的）對著這份唯一真值的可測量效益是 **0**。
它正確、有測試、只能增加 reason 不會造成傷害，但**不要當成已驗證的改善**。

也因此，autotrain 對 Cable1/A 的價值應定位成**維持**而非提升；
冷啟動的價值在**下一個站別**。

### 一個自己提出又自己推翻的假設

曾懷疑順序檢查拿信心排序去比對空間預期。**查過程式碼，錯了**——
`core/services/detection_sequence.py` 的 `left_right_sequence` 確實依 `_center_x` 排序，
註解還特別說明為何需要單一真相來源。那 2 筆為什麼順序不符，現存資料回答不了，
要重跑推論（GUI 的「全部重新推論」）。

### 停在哪 —— 下次接手從這裡開始

對人工真值的完整量測**沒有跑完**，因為發現匹配邏輯本身有錯：

`match_by_centre` 用**二維歐氏距離**，而 cy 是三個維度裡唯一不可信的。
結果是 cx 完全正確（±0.005）、類別 6/6 全對的畫面被判成 **0/6 沒對上**。
**拿不可信的維度去否決可信的維度**，這是 bug 不是模型表現。

兩件要做的事：
1. **匹配以 cx 為主**（或給 cy 較低權重）。
2. **`BoxCalibration` 要加傾斜項** —— 誤差是位置相依的梯度（Δcy 從 −0.011 線性增到 −0.062），
   單一 `cy_shift` 常數在數學上就修不了。cy 應擬合成 cx 的線性函數，多一個參數，幾張圖就夠。

改完再跑 `derive_vision_calibration.py --reference-labels <handoff raw>`，
那才會得出「LLM 的框對人工真值到底多準」，以及「幾張手標夠用」。

## 20. 匹配修好了；傾斜項不該加（2026-09-17）

§19 結尾列的兩件事，第一件做了，**第二件經量測否決**。

### 匹配：以 cx 為準

`match_by_centre` 改成 **cx 決定匹配、cy 只在 cx 完全同分時當 tiebreak**。
新增 `vertical_radius` 參數，讓 cy 只能當**閘門**、永遠不能當排序項；
預設不啟用，Cable1/A 的物件是單排、cx 相距 0.045，本來就不需要它。

**真實數字**（舊：`runs/vision_calibration_truth/` 09-15；新：`..._v2/` 09-17 真跑）：
舊匹配器 **146/275（53.1%）** → 新匹配器 **219/275（79.6%）**。

> 本節初稿的兩個數字都來自我的模擬提案者（cx 噪聲 ±0.004、cy 寫死 0.62），**都已作廢**：
> 「18/275」高估了舊匹配器的失敗，「275/275」高估了新匹配器。
> **模擬的參數是照「記錄下來的模型行為」設的，而那份記錄只有 6 張圖。**
> §19 記的「0/6」是某一張圖，不是整場。

### 舊匹配器讓 `cy_shift` 變成無法量測（這是比匹配率更重要的事）

二維閘門 `hypot(dx,dy) <= 0.02` 只收 **cy 已經對的框**。於是那次跑出來的
`cy_shift = +0.0091` 看起來像「cy 幾乎沒偏」——但它是先把所有 cy 錯的框丟掉，
再宣布 cy 沒問題。**自我印證。** 而 IoU 只到 0.438/0.451、達到 0.5 的僅約 1/3
（fit 26/68、holdout 26/78），缺口就在被丟掉的那 129 個框裡。

改成 cx 匹配之後 275 個框全部進來，`cy_shift_spread` 與 `vertical_structure`
才會量到真的東西。

### 傾斜項：不加，而且理由是量出來的

先量人工標註自己的幾何（不涉及任何 VLM，純真值）：

| 量 | 結果 |
| --- | --- |
| **同一張圖內**，框對擬合直線的最大偏離 | 中位數 **0.0047**、p90 0.0070、最差 0.0106（框高 0.09） |
| **跨圖**，那條線的斜率 | 中位數 +0.0673、stdev **0.1166**、**46 張中 16 張變號** |
| **跨圖**，cy@0.5 | stdev 0.1010，範圍 0.309–0.760 |

**斜率的離散度是自己中位數的 1.73 倍，而且 35% 的畫面往反方向傾。**
那不是站別的 bias，是逐幀變數。而 `BoxCalibration` 用 `applies_to()` 綁死站別，
逐幀的量放進去在型別上就是錯的。所以**沒有加 `cy_tilt`**。

§19 寫的「Δcy 從 −0.011 線性增到 −0.062，單一常數修不了」前半對、後半的結論錯：
單一常數確實修不了，但補救不是站別級的第二個常數。

### 真正的好消息：垂直只剩「每幀一個數」

同一張圖內共線到 0.0047，代表**一幀的垂直資訊是 1–2 個未知數，不是 6 個**。
扣掉每幀自己的中位數之後，幀內殘差 MAD 就是 0.0047 —— 框高的 1/19。

所以冷啟動的垂直問題被壓縮成：**每張圖取得一個垂直偏移**。
來源有三個候選（影像本身的焊點列、VLM 自己那條平線的高度、少量人工種子），
**還沒有選**，因為下一節那個問題會決定選哪個。

### 新增的量測，以及它要回答的問題

`measure_vertical_structure()`（放在 `vision_evidence.py`，不是 script，
因為它是支撐 `BoxCalibration` 設計的量測，且需要進 mypy 與測試）
把垂直誤差拆成三塊：`between_frames` / `within_frames` / `frame_slopes`，
並附一句 `reading` 直接講結論。**pairs 必須保持依幀分組**——攤平之後
「站別級」與「逐幀級」在數學上無法區分，而那正是要問的問題。

`BoxCalibration` 另加 `cy_shift_spread`（dy 的 MAD）。模擬跑出來
`cy_shift -0.0275 / spread 0.0659`——**位移比自己的離散度還小**，
這個欄位存在就是為了讓這件事一眼看得到，而不是把它讀成跟旁邊的 scale 一樣硬。

### VLM 的 cy 有沒有跟著每幀走？**有**——用上界論證離線證完，不必開端點

§19 只確認「不跟傾斜走」，沒分離出「跟不跟高度走」。這題不需要端點：

1. 舊匹配器的閘門是 `hypot(dx,dy) <= 0.02`，所以**凡是匹配上的框，必然 `|dy| <= 0.02`**。
2. 那次真的匹配了 **146** 個框。
3. 若 VLM 的 cy 是**同一個全域常數 k**，則匹配數的上限就是
   「人工真值 cy 落在 k ± 0.02 內的框數」。掃遍所有 k，**最大值是 86/275（31.3%，k=0.5735）**。
4. **146 > 86，矛盾。** 故 VLM 的 cy 不可能是全域常數。

（第 3 步與「哪個提案框配到哪個目標」無關：只要所有提案 cy 都等於 k，
任何被配上的目標都滿足 `|cy_truth − k| <= 0.02`，上界成立。）

**所以垂直的「每幀偏移」大部分已經在 VLM 的回答裡了**，不必另外找來源。
剩下的是殘餘偏移與傾斜。

補一個定位數字：若每幀給一條**平的線但高度用該幀自己的中位數**（只有偏移、沒有傾斜），
**248/275（90.2%）** 的框落在 0.02 內。這是「偏移解決大部分、傾斜是尾巴」的量化。

端點跑仍然值得做，但性質變了：是**確認**，不是探索。跑
`derive_vision_calibration.py --reference-labels <handoff raw>`，看 `vertical_structure`
與重新量到的 `cy_shift_spread`。

### 環境閘門（沒開，也沒繞過）

`QWEN_URL` 未設、`PICTURE_TOOL_VISION_CALLS` 未設 → 端點這條路是關的。
`ANTHROPIC_API_KEY`/`ANTHROPIC_BASE_URL` 是通的，但那是付費路徑，**沒有碰**。

### 順手修掉一個會隨時鐘腐壞的測試（與上述無關的一批）

`tests/test_autotrain_service.py` 的 `_write_snapshot` 把紀錄寫死在日期目錄
`20260910`，而 collector 的 `lookback_days` 預設 7。視窗是「今天往回 6 天」，
所以這兩個測試 **2026-09-16 還會過、09-17 開始失敗**，repo 一行都沒改。
改成以 `datetime.now()` 產生日期目錄與 timestamp。

已在 HEAD（`4ce9c13`）的乾淨 worktree 上確認這兩個失敗**先於本次改動**存在。

### 驗證

`mypy src/picture_tool` Success（148 檔）、ruff 乾淨、
**1575 passed / 6 skipped**（修測試前是 1573 passed / 2 failed）。

## 21. 真跑確認（2026-09-17，Qwen 端點）

端點位址在 workspace 根目錄的 `qwen.env`（**未被 git 追蹤，但也沒被 ignore ——
一次 `git add -A` 就會把內網位址提交進去**，待決定）。46 張人工真值全跑，
輸出在 `runs/vision_calibration_truth_v2/`，**沒有覆蓋** 09-15 那份。

### 垂直：§20 的結論全部成立，而且更強

| | 值 | 換算成框高（0.108） |
| --- | --- | --- |
| `between_frames` MAD | **0.0185**（範圍 −0.2631..+0.1237，14/46 負） | 0.17 |
| **`within_frames` MAD** | **0.0037**（n=219） | **0.03** |
| `frame_slopes` MAD | 0.0737（中位數 +0.0297，**16/41 變號**） | —— |

1. **沒有站別級 `cy_shift`**：`cy_shift +0.0106 / spread 0.0207`，**離散是位移的兩倍**。
2. **沒有站別級傾斜**：16/41 變號、MAD 是中位數的 2.5 倍。§20 的否決成立。
3. **垂直幾乎全是「每幀一個偏移」**：扣掉之後幀內殘差只剩 **0.03 個框高**。
   離線從純人工標註算到的是 0.0047，真跑是 0.0037，兩條獨立路徑對上。
4. **VLM 的 cy 確實跟著每幀走**：若是全域常數，`between_frames` 的 MAD 會落在
   0.10 量級（幀高 stdev），實測 0.0185。**§20 的上界論證得到獨立驗證。**

### 沒預料到的：現在的瓶頸是 cx，不是 cy

匹配率只有 79.6%，缺的 56 個框是**沒通過 cx 閘門**（cy 已經不設閘）。
所以**至少 20% 的框 `|dx| > 0.02`**。而 0.02 是**半個框寬**（框寬中位數 0.0406）。

§19 記的「cx ±0.005」是從 **6 張圖**量的，**不能外推到 46 張**。

**缺口（我自己造成的）**：`BoxCalibration` 只加了 `cy_shift_spread`，沒加
`cx_shift_spread`。當初的前提是「cx 可信、cy 不可信」，這次資料說 cx 也要同樣的
檢視。下次改：補 `cx_shift_spread`，並把匹配失敗的框也記下來
（現在它們靜默消失，匹配率是唯一線索）。

### IoU 下降了，但那不是退步

| | 舊（2-D 匹配，146 框） | 新（cx 匹配，219 框） |
| --- | --- | --- |
| fit  raw → cal | 0.355 → 0.438 | 0.288 → 0.398 |
| holdout raw → cal | 0.383 → 0.451 | 0.328 → 0.381 |
| usable (IoU≥0.5) | 26/68、26/78（≈35%） | 37/104、39/115（≈35%） |

**舊的平均值是在一個被挑過的子集上算的**——2-D 閘門只收 cy 已經對的框，
那些框本來就比較容易得到高 IoU。新匹配器多收 73 個較難的框，平均自然往下。
**達標率（≈35%）幾乎沒變，達標的絕對數量從 52 升到 76。**

換句話說：舊數字比較好看，是因為它量的是比較容易的題目。

### 下一步（依價值）

1. **補 `cx_shift_spread` 與未匹配框的記錄**，重跑一次——cx 現在是主要誤差來源，
   而我們對它的離散度一無所知。
2. 每幀偏移的來源：資料說它**已經在 VLM 的回答裡**（between MAD 0.0185），
   所以不需要另建焊點列偵測。真正要處理的是那幾個離群幀（min −0.2631）。
3. IoU 0.38 對訓練夠不夠，要用「訓出來的模型」回答，不是用 IoU 門檻猜。

## 22. §19–§21 的定位結論全部作廢：問題是 max_side=640（2026-09-18）

`VisionLLMEvidence` 預設 `max_side=640`。原圖 3072×2048、線頭約 125px，
縮完只剩約 26px。**§19 到 §21 所有關於「模型定位能力」的量測都在這個條件下做的。**

10 張分層對照（同樣影像、同樣提示，只改 max_side）：

| | 640 | **3072** |
| --- | --- | --- |
| 定位成功 | 59/60 | **60/60** |
| **cy 偏移中位數** | **0.0771** | **0.0065** |
| mean IoU | 0.226 | 0.319（加像素修正高度 **0.420**） |
| 每張耗時 | 26.7s | 31.0s |

最戲劇性的一張：640 下六個框 cy 全部吐出死平的 `0.41`（真值 0.68），IoU 0.000；
3072 下 cy 是 `0.673/0.670/0.670/0.664/0.670/0.671`，緊貼真值那條線。**偏移改善 20 倍。**

**所以「VLM 把 cy 壓平成常數、不從影像推導絕對垂直位置」是降採樣的產物，不是模型能力。**
§19 的那張表、§21 的 `between_frames`、以及「垂直是每幀一個偏移」的整套推論，
前提都是錯的。§20 的匹配修正本身仍然成立（cx 決定匹配是對的），
但它解決的問題規模被這件事改變了。

### 沒有全面變好，尺度偏差反而放大

好的影格變差（0.607→0.135、0.494→0.349）。cy 偏移正常，是尺寸出問題：

| | 框寬 vs 真值 | 框高 vs 真值 |
| --- | --- | --- |
| 640 | ×0.891 | ×0.803 |
| **3072** | ×0.755 | **×0.505** |

**看得越清楚，框畫得越小** —— 它看得到線頭本體就只框那一小段。
所以 3072 的尺度修正是 寬 ×1.324 / 高 ×1.981，**舊校正（×1.497）套過去會錯**。

### 還不能宣布成功

n=10；`temperature`/`seed` 未設，同輸入兩次跑定位差 12 個百分點；
3072 下仍有 0.135、0.201 的影格。46 張全量重跑**沒有做**。

### 這次最該記住的

我用模擬估真實行為錯了三次，又拿 640 的結果推論模型能力一次。
**共同點：在沒有確認量測條件是否公平之前就開始推論。**
下次面對「模型做不到 X」的結論，先問「我給它的輸入，人自己看得出 X 嗎？」

## 23. 用公開資料真跑完整 7 步 cycle；訓練參數被丟掉的問題（2026-09-29）

**狀態（2026-09-30 已提交，未推送）：** 第 1 項 `dfa49cc`、harness `8840e02`。

### 做法

公開的線色標註資料集不存在（Roboflow 上的候選類別不符、要帳號）。改用 Ultralytics 的
african-wildlife（1504 張、4 類、AGPL、免帳號），在 `D:\tmp\autotrain_public_sandbox`
搭一個假站別 `PublicDemo/A`：自己訓練 champion、champion 真推論寫出 snapshot、
公開標註當人工標註走 `export_request` → `import_request`、test split 註冊成 golden。
所有路徑用建構子直接給（CLI 會找到真的 `workspace.yaml`），並以 sandbox 為 CWD
（pipeline 的 lint／log／MLflow 寫在 CWD）。

```powershell
python scripts\autotrain_public_e2e.py --dataset D:\tmp\datasets `
  --sandbox D:\tmp\autotrain_public_sandbox --fresh > D:\tmp\e2e.log 2>&1
```

### 結果

七步全部 `COMPLETED`，約 3 分鐘（每張 3 個變體、challenger 3 epoch）。決策
`PROMOTION_CANDIDATE`，但**沒有意義**：5 epoch 的 champion 一個框都沒畫出來，指標全 0。
要測 `REJECTED` 分支得把 champion 訓到 10 epoch 以上。出廠的 20 倍增生在 CPU 上
每 epoch 約 4 分鐘，使用者認為太久。

### 發現（都是只有真跑才會現形的）

| # | 問題 | 狀態 |
| --- | --- | --- |
| 1 | `train_yolo` 只轉交固定幾個參數，操作員配方的 `hsv_h/s/v`、`translate`、`scale`、`erasing` 全被丟掉 | **已修，未提交** |
| 2 | autotrain 完全不沿用操作員配方：無 `include_originals`（split 裡原圖 0 張、空標註負樣本整張消失）、`patience` 100（永不觸發）、`lr0` 0.01、無 freeze、fliplr 0.5、mosaic 1.0 | 未修 |
| 3 | golden 只鎖影像：註冊後改標註、加新圖，`resolve` 仍回 `OK`（在副本上實測）。`manifest_sha256` 與檔案雜湊不同（Windows CRLF） | 未修 |
| 4 | promotion 只看 golden **狀態**，golden **分數**只進報告 | 未修 |
| 5 | champion 一個框都沒畫時，`low_confidence` 一張都選不到——整張漏檢只能靠隨機或人工複核 | 未修 |

第 1 項的實證：`runs/Cable1/A/train8/9/10/92/args.yaml` 都是 hsv_s 0.7、hsv_v 0.4、
scale 0.5、erasing 0.4。**現役 champion（train10）是帶顏色抖動訓練的。**

### 第 1 項怎麼修的

- `AUGMENTATION_ARGUMENTS`：12 個增強參數，有設才轉交、逐一驗範圍；沒設的照舊用
  ultralytics 預設。
- `training_config_hash`：有設這些參數的 section 換一把快取 key，舊快取不會被當成新的；
  沒設的 key 不變，其他站別不必重訓。
- **連帶修掉一個更大的**：`skip_yolo_train` 在記錄的雜湊不符時，會落到 mtime 檢查，
  只要權重比資料新就跳過——資料沒變時**任何設定改動都被無視**。現在只有沒記錄雜湊的
  舊 metadata 才走 mtime。

驗證：新測試 11 個在修正前全失敗、修正後全過；全套 1618 passed / 6 skipped、
coverage 81.86%、ruff／mypy clean；真跑 1 epoch，ultralytics 自己的 `args.yaml` 是 0。

### 效果：未知，而且現有資料量不出來

champion 在自己的 val 上已是 P 0.999／R 1.0／mAP50 0.995，測試集是 46 個 source 的變體，
新舊模型都會頂到天花板。差異只會出現在真實產線影像上，那需要 golden。
**方向也不一定是變好**：`hsv_v` 抖動本來在幫模型扛曝光變化，而本站 9/21 前曝光約 3 倍，
所以 Red→Orange 的 109 次修正可能是曝光造成的，不一定是抖動。
這次修正讓設定「說什麼做什麼」，配方本身對不對從未被驗證過。

### 提交前要知道

1. **下一次操作員補訓等於這套配方第一次生效**，信心值分布可能改變，照常走驗收，不要預設變好。
2. 修正前開始、修正後以 ultralytics 原生 resume 續跑的那次，會沿用 checkpoint 裡的舊參數。
3. 這是操作員流程的修正，不是 autotrain 專屬；目前分支是 `feature/autonomous-training-phase1`，
   提交前要決定放哪個分支。另見 workspace 記憶的 public repo push gate：push 前先掃 diff。

### 下一步（依價值）

1. 決定第 1 項提交到哪個分支並提交。
2. 取捨實驗（約 30 分鐘 CPU）：從 `train9/last.pt`、同一份 split 各訓 5 epoch，
   A 帶抖動、B 不帶；在測試集的原圖／亮度 ×0.5 與 ×2／色相 ±5° 上比。回答的是
   「分色相更準還是對曝光更脆」，回答不了「產線會不會變好」。
3. 第 2 項：autotrain 直接沿用操作員配方，不要各寫一份。
4. 第 3、4、5 項。

## 24. 取捨實驗結果；autotrain 改用操作員配方（2026-09-30）

**狀態（已提交，未推送）：** 第 2 項 `fe89387`（新檔 `train/finetune_recipe.py`，
改 `gui/operator_handoff.py`、`autotrain/trainer.py`、`tests/test_autotrain_trainer.py`）。實驗腳本在
`D:\tmp\ab_hsv\`（`ab_hsv.py`、`ab_conf04.py`），不在 repo 裡。

分支的判斷：這條分支上已有 `fix(wizard)`、`fix(types)`、`feat(provenance)`、`build(ci)`
等與 autotrain 無關的一般修正，實際上就是整合分支，第 1、2 項放這裡符合慣例。

### 取捨實驗：配方「寫的」vs「實際跑的」

- A = `train10/args.yaml` 原樣（hsv 0.015/0.7/0.4、translate 0.1、scale 0.5、erasing 0.4）
- B = 同上，那 7 個鍵真的是 0
- C = 現役 champion（`train10/best.pt`，參考）

A、B 都從 `train9/last.pt`（train10 自己的起點）在 train10 那份 split 的**複本**上訓 5 epoch，
seed 0。兩者的 `args.yaml` 事後核對過，只差那 7 個鍵。在測試集（199 張、46 個 source）上
用程式模擬 7 種條件評估。

**原圖上三者都頂到天花板**（mAP50 0.995、全類召回率 1.0），看不出差別——這正是要做擾動的原因。

**產線門檻 conf 0.4 下，6 種擾動條件合計：**

| 模型 | 認錯類別 | 多抓 | 漏抓 |
| --- | --- | --- | --- |
| A 實際跑的（有抖動） | 35 | 28 | 4 |
| **B 寫的（無抖動）** | **17** | **8** | **3** |
| C 現役 champion | 37 | 12 | 5 |

- 主要錯誤是 **Orange→Green**，集中在色相 −10° 與亮度 ×0.5：A 20／9、B 8／6、C 21／9。
- 原圖與亮度 ×2：三者 0 錯。
- **Red↔Orange 在所有條件下都是 0**——產線那 109 次 Red→Orange 修正，這個實驗重現不出來，
  不能拿它解釋。
- B 的代價：mAP50-95 低 0.01–0.02（框略鬆）。

結論方向與 §23 的擔心**相反**：拿掉抖動沒有讓模型對光線變化更脆，模擬擾動下類別錯誤約減半。
**限制**：單一 seed、每個模型只訓一次；199 張只來自 46 個 source，錯誤彼此相關；擾動是模擬的。
它回答不了「產線會不會變好」。

### 實驗過程中挖到、但不在實驗本身的事

1. **ultralytics 8.3.156 只在 `plots=True` 時累計混淆矩陣**（`models/yolo/detect/val.py:200`）。
   第一版腳本設了 `plots=False`，混淆矩陣欄位全是空矩陣的 0，我一度據此回報「Red↔Orange 0 次」。
   上面的表是 `plots=True` 重算的。**任何用 `val()` 讀 confusion matrix 的程式都要注意這點。**
2. **現役 champion 是用 ultralytics 8.3.199 訓練的**（checkpoint 的 `version`），repo 釘的是
   8.3.156，`train10/args.yaml` 還帶著 8.3.156 不認得的 `compile` 鍵。~~看起來是在另一台機器上訓練的。~~
   **更正（§27）**：是這台機器的操作員環境 conda `anomalib_env`（Ultralytics 8.3.199），
   `picture_tool.doctor` 兩個版本都接受。
3. **這台機器上 640／batch 8 的 CPU 訓練會隨機 segfault**（兩次，分別在不同 epoch 的中途；
   其中一次沒有任何並行負載）。採樣時 python 只佔 2.4 GB，但系統 commit 在 20.4／23.2 GB，
   pagefile 自動管理且在滿的 C: 上長不大。**這是可能原因、未證實**（採樣期間沒再當）。
   **這對 autotrain 有直接影響：cycle 就在這台機器上訓練。** 實驗靠原生 resume 從 `last.pt` 續跑完成。
4. 一個計時測試（`test_five_hundred_heartbeat_refreshes_remain_atomic_and_bounded`）在 CPU 被
   訓練佔滿時會超時；單獨跑 3 次都過，無負載時全套 1619 passed。

### 第 2 項：autotrain 改用操作員配方

新模組 `train/finetune_recipe.py` 放兩個函式，操作員流程與 autotrain 都呼叫它們：
`apply_colour_safe_augmentation`（帶原圖、`target_size`、安全的離線增強）與
`apply_finetune_training`（AdamW、lr0 ≤ 0.0005、freeze 10、patience 依 epochs、
關掉所有顏色／幾何抖動、cos_lr、warmup ≤ 1）。操作員那邊逐項行為不變，既有測試全過。

順手修掉的：autotrain 的 `_force_colour_safe_augmentation` 把 hue 設成 `[1, 1]`，意圖是「不變」，
但 augmentor 把 range 當**位移**讀，實測紅色 hue 0 → 179，而且啟用 hue 會連帶打開
sat／val ±10 的抖動（p=0.3）。操作員那邊是直接移除 hue。測試
`test_colour_destroying_augmentation_is_forced_off` 原本正好把 `[1, 1]` 鎖成斷言，已改。
**`configs/default_pipeline.yaml` 的 `yolo_augmentation` 本身就寫著 hue `[1, 1]`**，
沒走操作員／autotrain 的一般訓練仍會套用那個位移——這是預設設定的決定，沒有動。

驗證：新增 `test_the_challenger_trains_on_the_champions_recipe`；全套 1619 passed／6 skipped、
coverage 81.87%、ruff／mypy clean。

### 真跑驗證第 2 項（sandbox，champion 10 epoch、每張 3 個變體）

ultralytics 自己的 `args.yaml`：AdamW、lr0 0.0005、freeze 10、patience 5（3 epoch 對應值）、
mosaic／fliplr 0、hsv／translate／scale／erasing 全 0。split 裡原圖 train 162／val 34／test 34
（9/29 那次是 0），source 仍不跨 split。

決策 **REJECTED**，兩個理由都是真的：precision −0.104（recall +0.308、mAP50 +0.132、
FN 194 → 65），以及 golden **CONTAMINATED**。後者一度令人意外：african-wildlife **本身就有
12 張 train／test 位元相同、檔名不同的影像**（另有 train／val 7 張、val／test 1 張），
其中 `4 (236).jpg`（train）＝`4 (213).jpg`（test）被選進訓練資料，golden 的內容雜湊檢查抓到了。
這是污染檢查第一次在真實資料上觸發，且判斷正確。harness 的說明原本宣稱 golden 與可選影像
不重疊，已更正為「只有檔名不重疊」。

### 「能不能順暢地用已標註的圖自動訓練」——目前的答案

流程通了，但還不順暢：
1. **沒有入口收一批已標好的圖。** pool 只由 collector 從產線紀錄餵入（`orchestrator.select`
   是唯一呼叫 `pool.add` 的地方），`dataset create` 也只凍結 pool 裡 VERIFIED 的樣本。
   外部資料夾要嘛走操作員補訓流程，要嘛 `autotrain_smoke.py --raw`（只到訓練，不比較不決策）。
2. 沒有 golden → 每輪 REJECTED（刻意的 fail-closed）。
3. 這台機器訓練會隨機 segfault；cycle 的 train 步驟中斷後能否續跑**未驗證**。
4. `picture-tool-autotrain` CLI 本機沒有 typer，從未在這台機器上執行過。
5. §23 的第 3–5 項未修。

## 25. 已標註資料夾的入口；第一次只靠 CLI 跑完（2026-09-30）

新指令 `picture-tool-autotrain labeling import-folder <資料夾>`（`labeling.import_labelled_folder`、
`AutoTrainService.import_labelled_folder`），用法與檢查項目寫在 `AUTONOMOUS_TRAINING.md` §3.1。
全有全無；golden 內的影像在入口就拒絕；類別契約永遠取站別的，不取資料夾的。
**刻意不在 `TOOL_SURFACE`**，有測試鎖住：匯入等於宣告標註是人確認過的，若 agent 能呼叫，
模型畫的框寫進資料夾就能洗成 VERIFIED。

### 使用者層級的真跑（只用 CLI）

overlay venv（`python -m venv --system-site-packages`，只加裝 `typer==0.21.0`；dry-run 確認
只 install 不 uninstall）讓 CLI **第一次在這台機器上執行**，`test_autotrain_cli.py` 本機 18 passed。
sandbox 在 `D:	mputotrain_cli_sandbox`（`setup_sandbox.py` 只搭使用者本來就會有的東西，
`cli.sh` 等同 console script）。順序：

1. `golden register` → 從 champion checkpoint 讀出契約、印出 manifest sha，照提示填進設定檔。
2. `labeling import-folder`（300 張）→ **整批拒絕**，點名 3 張與 golden 位元相同的影像，
   其中就有 §23 讓 golden 被判 CONTAMINATED 的 `4 (236).jpg`。刪掉那 3 張重跑 → 297 VERIFIED。
3. `cycle` → 產線紀錄 0 筆、挑選 0 張，資料集完全來自匯入：golden `OK`，
   內部 mAP50 0.684 → 0.862、golden mAP50 0.620 → 0.837，決策 **PROMOTION_CANDIDATE**。
   這是第一次在有真實水準的 champion、且 golden 通過的條件下走到這個分支。
4. `report`／`history`／`registry` 都正常，皆標 `deployed: false`。

驗證：全套 1634 passed／6 skipped、coverage 81.88%；overlay venv 下 labeling＋service＋CLI 76 passed。

### 「能不能順暢地用已標註的圖自動訓練」——更新後的答案

可以：`import-folder` → `cycle` 兩個指令。仍然存在的限制：沒有 golden 時每輪 REJECTED（刻意）；
這台機器 CPU 訓練會隨機 segfault，cycle 的 train 步驟中斷後能否續跑未驗證；CLI 需要 `typer`，
系統 Python 沒有裝；§23 的第 3–5 項未修。

## 26. 放進資料夾、一個指令跑完（2026-09-30）

使用者的目標：「data 放入指定路徑，可以從頭跑到尾」。三個 commit：

- `181911d`：**`device: auto` 在 ultralytics 8.3 直接報錯**（`Invalid CUDA 'device=auto'`）——
  出廠設定照跑，站別第一次訓練就會失敗；之前所有測試都手寫 `cpu` 所以沒發現。
  另外讓訓練中途當掉的 cycle 能接著跑：原本重跑同一 cycle 會卡在 registry「already registered」，
  改成沿用仍在 TRAINING 的登記；trainer 找到死在同一份 data.yaml、同樣 epoch 總數的那次
  run（有 `last.pt`、沒有 `last_run_metadata.json`），用 ultralytics 原生 resume 接續。
  工作副本保留 mtime，所以增強與切分被快取跳過，續訓用的是同一份 split。
- `a57a97f`：golden 內的影像從「整批拒絕」改為**排除並列出**（`excluded_golden`）。
  唯一的補救就是移掉它們，由匯入代做不損失任何東西；整批都是 golden 才拒絕。
- `6a63b3f`：`picture-tool-autotrain run`（無 typer 時 `python -m picture_tool.autotrain.runner`）。
  用法與每種情況的反應寫在 `AUTONOMOUS_TRAINING.md` §3.0。設計上值得記的四點：
  1. **cycle 在子程序跑**：segfault 會帶走整個程序。子程序死掉且 `cycle.json` 有步驟停在
     RUNNING（當機的痕跡）才重試；cycle 自己記下的 FAILED 是真錯誤，不重試。
  2. **觸發條件是「有已確認標註不在最新資料集版本裡」**，不是「有新批次」——
     用 `labeling import` 進來的、或某次 run 忙著續跑舊 cycle 時才匯入的，都不會漏訓。
  3. **一次只能一個 run**（`autotrain_store_lock(name="runner", timeout=0)`）：排程在長時間訓練
     中又觸發時，否則會把正在跑的 cycle 當成中斷的再續跑一次。程序死掉時 OS 會釋放鎖。
  4. 站別還收不了（沒有 champion ⇒ 沒有類別契約）的批次**留在 inbox**，不移到 rejected——
     內容沒有錯，站別準備好後下次 run 自然會處理。這是寫測試時才發現的：原本會讓整個 run 崩掉。

### 真跑驗證（公開資料 sandbox，只用 CLI）

300 張已標註影像放進 inbox → 一個 `run`：3 張 golden 重複自動排除、297 匯入並歸檔到
`processed/`；**訓練子程序在第 2 epoch 57% 被強制殺掉**；監督者看到 train 停在 RUNNING，
開第 2 次嘗試，增強與切分被快取跳過，ultralytics「Resuming … from epoch 2 to 3」寫回同一個
run 目錄；golden OK，PROMOTION_CANDIDATE，exit 0。緊接著再跑一次 `run`：3 秒、什麼都不做。
系統 Python（沒有 typer）走 `python -m picture_tool.autotrain.runner` 也正常。

全套 1658 passed／6 skipped、coverage 81.99%、ruff（src＋tests）／mypy clean；overlay venv 下 CLI 19 passed。

### 真跑驗證（真實 Cable1/A 的 sandbox 複本）

`D:	mputotrain_cable1_sandbox`：複製真實 champion（v1.0.6 的 `.training.pt`／`.onnx`、
manifest、config），inbox 放 operator handoff job `20260727T060103Z` 的 46 張已標註原圖，
設定用出廠值（**`device: auto`**、imgsz 640、batch 4），只把 epochs 降到 2、變體降到 3。
真實 store 與 `yolo11_inference` 只讀。

結果：46 張匯入，類別清單與 champion checkpoint 的 5 色契約一致；`auto` 解析成 `device=cpu`；
AdamW／lr0 0.0005／freeze 10／hsv 0；split 內原圖 32／7／7；一次完成（這次沒有 segfault）；
決策 **REJECTED**，唯一理由是 golden `NOT_CONFIGURED`——刻意的 fail-closed。
指標全在天花板（這 46 張正是 champion 自己的訓練資料），不代表任何品質結論。

### 真實站別要用起來，還差的三件事（都是人的決定，程式沒有替你做）

1. `configs/autonomous_training.yaml` 設 `enabled: true`（出廠刻意關閉，這次沒有動它）。
2. 註冊 golden（review pack 標完 → `golden register-from-review`），否則每輪都是 REJECTED。
3. 執行環境要有 `typer`（`pyproject.toml` 與 `requirements.txt` 都宣告了 `typer==0.21.0`，
   系統 Python 少裝了）；或直接用 `python -m picture_tool.autotrain.runner`，不需要 typer。

出廠訓練設定（50 epochs、20 變體、640）在這台 CPU 上一輪會是數小時等級；patience 20 可能提早停。
（同日改為 **10 epochs**：實測每張訓練圖每 epoch 約 0.24 s（640、freeze 10），與 champion `train10` 的 1722 s／11 epochs 吻合；46 張 × 20 變體一批約 27 分鐘。）

### 補驗證：出廠資料量、640 下的當機續跑（同日）

同一個 Cable1 複本，這次除了 epochs=2 之外全是出廠值（**20 變體**、640、batch 4、`device: auto`）。
46 張 → 602 張訓練圖，第 1 epoch 138 s；**第 2 epoch 開始 17 秒時強制殺掉訓練子程序**；
第 2 次嘗試跳過增強／切分（快取），從 checkpoint 續訓完成；COMPLETED、exit 0，總計 7 分 12 秒。
決策 REJECTED（golden 未設定；mAP50 −0.0004 是天花板上的雜訊）。

至此仍未實際驗證的：10 epochs 的完整長度（只是迴圈次數）、真實 workspace（仍 `enabled: false`）、
從真實產線紀錄收集（本機 `Result/` 為空）、真實站別的 PROMOTION_CANDIDATE 路徑（需要 golden）、排程器。

## 27. 補完判定的可信度，以及真正的啟動方式（2026-09-30）

使用者：「先完善整套系統」。§23 列的第 3–5 項加上途中挖到的，全部已提交：

| commit | 內容 |
| --- | --- |
| `5dd0ea2` | promotion 在 golden **分數**上再套一次同樣的四條規則（前綴 `golden:`）；golden OK 但量不到也擋。原本只看狀態。evaluator 明寫 `plots=True`——漏檢規則讀的混淆矩陣只有 plots 時才會累計 |
| `adb1ffc` | **import ultralytics 會把全域 `cv2.imread` 換成遇到壞圖就丟例外的版本**。收集器在任何訓練／評測過的程序裡，一張寫到一半的產線影像就會讓整個 pass 崩掉。改用 `np.fromfile` + `cv2.imdecode`，順便修好 Windows 非 ASCII 路徑。是一個「只在特定測試順序才失敗」的測試揭露的 |
| `5cf3e4d` | golden manifest schema 2：鎖每個影像檔**和它的標註**；改寫／刪除／補上標註、多出未註冊影像、刪掉重複影像的第二份，全部 `MISMATCH`。同一張影像兩份標註不同**拒絕註冊**。manifest 以 bytes 寫入，pin 就是檔案雜湊（`Get-FileHash` 可核對）。schema 1 需重新註冊 |
| `88fbfa6` | 新 selector `production_fail`：沒人複核的 FAIL／DETECTION_FAIL。模型整條線沒畫框時 low_confidence 看不到，但產線會因數量不足判 FAIL |
| `bb5d024` | `autotrain_smoke.py --base-model` 的 NameError（agent 先前回報，真跑確認並修好）、淺層 `--raw` 的 IndexError |
| `ff3f2c1` | **`run_autotrain.bat`**：這個 repo 不靠安裝啟動（見下），比照 `open_operator_training.bat` 找 Python、設 `PYTHONPATH=src`、跑 doctor、再 `python -m picture_tool.autotrain.runner` |

### 為什麼需要 `run_autotrain.bat`

`picture-tool-autotrain` 是 console script，需要安裝。系統 Python 的 picture-tool 是
editable 安裝，但指向 **`D:\Git\robotlearning\Yolo11_auto_train`——已經不存在的舊路徑**，
所以 `import picture_tool` 失敗；三個環境也都沒有 typer。repo 自己的慣例本來就是 `.bat`
找直譯器（`PICTURE_TOOL_PYTHON` → `.venv` → `anomalib_env` → `yolo_anomalib` → `python`）。

**今天前面所有驗證都跑在系統 Python（8.3.156／torch 2.4.1），而正式啟動用的是
`anomalib_env`（8.3.199／torch 2.5.1）。** 所以透過 bat 在那個環境再跑一次：CLI sandbox，
golden 以 schema 2 重新註冊（先移掉 3 組矛盾重複；pin 與檔案雜湊一致），inbox 放 30 張新圖 →
178 秒、exit 0；golden OK 且 `golden:` 規則都有跑（golden FN 187→49，8.3.199 下混淆矩陣也正常）；
REJECTED 是內部 split precision −0.064（只訓 1 epoch），閘門擋得對。
autotrain＋training 測試在 `anomalib_env` 內 626 passed；系統 Python 全套 1680 passed、coverage 82.09%。

### 仍然開著的

- golden v1 的人工標註（review pack 250 張，0 張）——沒有它每輪 REJECTED。
- 真實 workspace 啟用（`enabled: true`）是人的決定，這次沒動。
- `configs/default_pipeline.yaml` 的 `hue: [1, 1]`：不走操作員／autotrain 的一般訓練仍會位移色相。預設設定的決定，沒動。
- 系統 Python 的 picture-tool editable 安裝指向舊路徑；要用 console script 得在正確路徑重新 `pip install -e .`。
- segfault 的根因（commit 20.4／23.2 GB、pagefile 在滿的 C: 上長不大）未證實；resume 讓它不再致命。
- GUI：建議不整合進推論 GUI；訓練 GUI 面板延後到真實站別跑過之後。
