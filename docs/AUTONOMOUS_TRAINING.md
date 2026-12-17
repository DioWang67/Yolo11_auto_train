# 旁掛式自動訓練（Autonomous Training, Phase 1）

這是一條**與現有流程並行**的自動訓練路徑。它不取代
[`SEAMLESS_WORKFLOW.md`](SEAMLESS_WORKFLOW.md) 描述的操作員補訓閉環，也不會部署任何模型。

它做的事：讀取產線推論紀錄 → 自動挑出值得學的樣本 → 交由人工標註 →
建立不可變資料集版本 → 訓練 challenger → 與線上 champion 比較 → 依照
**確定性規則**給出建議 → 產出報告。**採用與否由人決定。**

---

## 1. 為什麼它碰不到產線

`yolo11_inference` **沒有任何一行程式 import 這個 package**。整套系統住在
`Yolo11_auto_train`，對產線只有唯讀存取。

Collector 不掛 hook、不註冊 pipeline step、不進推論執行緒。它讀的是產線**本來就會寫**
的每次檢測完整紀錄：

```
Result/<日期>/<產品>/<站別>/<狀態>/metadata/<detector>/<檔名>_config_snapshot.json
```

這份檔案已經包含 `inspection_id`、`timestamp`、`model_info`（權重、版本、
`conf_thres`、類別清單）、`detections`（類別／信心／bbox）、影像路徑、
`equipment`，以及整份 merged config（因此 `exposure_time`／`gain`／
`light_brightness` 也在內）。亮度／飽和度／模糊分數不在裡面，由本系統**離線**
從已存影像計算。

所以「collector 失敗不影響推論」不是靠 try/except 保證的 —— 是產線根本不呼叫它。

**代價（要知道）**：資料新鮮度等於 cycle 執行頻率，不是即時。且產線的保存政策
（`inspection_retention_cleanup_enabled`，PASS 影像預設 30 天）會刪圖，因此
collector 在挑中樣本的當下就**立刻把影像複製進自己的池子**。排程頻率請高於保存期。

---

## 2. 啟用與停用

設定檔：`configs/autonomous_training.yaml`

```yaml
autonomous_training:
  enabled: false        # 預設關閉
  station: {product: Cable1, area: A}
```

- `enabled: false`（預設）：所有指令在**碰任何檔案之前**直接拒絕，離開碼 `2`。
- 停用不只是旗標。產線沒有 import 這個 package，所以停用等於它在結構上不存在。
- 回退：刪掉 `data/.autotrain/` 與 `models/candidates/` 即可。產線從未依賴它們。

---

## 3. 一次完整流程

### 3.0 最簡單的用法：放進資料夾，一個指令跑完

一次性設定（之後不用再碰）：

1. `configs/autonomous_training.yaml` 裡 `enabled: true`，`station` 填好站別。
2.（建議）註冊 golden set，見第 6 節。沒有 golden 時流程照樣跑完，但決策一律 `REJECTED`。

之後每一批資料：

```powershell
# 1) 把標好的資料夾放進 inbox（預設 Yolo11_auto_train\data\.autotrain\inbox\）
#    inbox\batch_0930\images\...  labels\...  classes.txt
# 2) 雙擊，或在命令列執行
run_autotrain.bat
```

`run_autotrain.bat` 用和 `open_operator_training.bat` **同一套** Python 搜尋順序
（`PICTURE_TOOL_PYTHON` → `.venv` → conda `yolo_train_py311` → `python`），
所以訓練環境與操作員補訓完全相同；不需要安裝套件，也不需要 `typer`。
`run_autotrain.bat --check` 只做環境檢查。已經 `pip install -e .` 且裝了 `typer` 的環境，
`picture-tool-autotrain run` 是同一個動作。

`run` 依序做完：匯入 inbox 裡每一批（規則同 3.1）→ 用所有尚未進過資料集版本的
已確認標註訓練 challenger → 與 champion 比較 → 決策 → 報告。**不會部署。**

| 發生什麼 | `run` 的反應 |
| --- | --- |
| 一批通過匯入 | 移到 `inbox\processed\<時間>_<名稱>\`，旁邊放 `import_result.json` |
| 一批有問題（缺標註、類別順序不對…） | 移到 `inbox\rejected\...`，`import_result.json` 列出是哪些檔案；修好後再放回 inbox |
| 站別本身還收不了（例如還沒部署 champion） | 那批**留在 inbox**，輸出說明原因；站別準備好後下次 `run` 自動處理 |
| 資料夾還在複製中（`settle_seconds` 內有變動） | 這次跳過，下次再處理 |
| 訓練途中程序當掉（這台 CPU 會隨機 segfault） | 自動重跑同一個 cycle，**從中斷的 epoch 接著訓練**，最多 `max_attempts` 次 |
| 重試用完仍當掉 | 回報 `GAVE_UP`；下次 `run` 會先把它接著跑完 |
| cycle 切好資料集後**失敗**（程式記下的錯誤，不是當掉），或卡住（`BLOCKED`） | **不會自動重試**：記下的錯誤通常會重複，而且每次重試都會多複製一份完整的資料集版本。之後每次 `run` 都在 `unresolved` 列出這個 cycle 和原因，離開碼 `1`。修好原因後執行 `run_autotrain.bat --retry-failed`，用同一批標註開新的 cycle；或放進新的一批，新的 cycle 會連同這批一起訓練 |
| inbox 沒有新東西、沒有中斷的 cycle，最新的 cycle 也有決策 | 什麼都不做（適合排程） |
| 上一次 `run` 還在訓練 | 這次立刻拒絕，不會兩個一起跑 |

每次 `run` 的結果寫在 `data\.autotrain\runs\run_<時間>.json`，每次嘗試的完整輸出在
`data\.autotrain\cycles\<cycle_id>\run_attempt_<n>.log`。離開碼：全部正常 `0`；
有批次被拒、被擱置、cycle 沒有得到結果，或有 `unresolved` 的 cycle `1`；功能未啟用 `2`。
排程時請看離開碼：`1` 代表有事要人處理。

2026-12-16 以前，cycle 切好資料集後失敗，下一次 `run` 會說「沒有要訓練的」並以 `0` 結束，
那批標註從此不會被訓練，排程也看不出異常。

**排程**：工作排程器的「動作」直接指向 `run_autotrain.bat`（它不會停下來等按鍵，
排程不會卡住）。例如每天晚上八點：

```powershell
$bat = "D:\Git\robotlearning\yolo11_workspace\Yolo11_auto_train\run_autotrain.bat"
Register-ScheduledTask -TaskName "yolo11-autotrain" `
  -Action (New-ScheduledTaskAction -Execute $bat) `
  -Trigger (New-ScheduledTaskTrigger -Daily -At 20:00)
```

同一台機器若同時跑產線推論，排在離線時段：訓練會吃滿 CPU。

---

以下是逐步執行的方式，適合想分開檢查每一步時使用。

```powershell
# 0) 確認狀態（隨時可用，關閉時也可用）
picture-tool-autotrain status

# 1) 跑一輪。資料不足時會停在該步並說明原因，不會失敗
picture-tool-autotrain cycle --product Cable1 --area A
```

第一次跑通常會停在「沒有任何人工確認標註」。這是**正常且健康的狀態**，不是錯誤 ——
自動挑樣不等於自動標註（見第 5 節）。接著：

```powershell
# 2) 匯出待標註佇列（類別順序必須與線上模型一致）
picture-tool-autotrain labeling export --classes "Black,Green,Orange,Red,Yellow"

# 3) 用既有標註工具標完 <request>/images/，把 .txt 放進 <request>/labels/

# 4) 匯入。任一張不合法則整批不套用，修正後重跑即可
picture-tool-autotrain labeling import <request 路徑>

# 5) 再跑一次 cycle，這次會真的訓練
picture-tool-autotrain cycle
```

### 3.1 手上已經有一批標好的圖

不必先讓產線挑中。資料夾放成這樣：

```
batch/
  images/      ← 可以有子目錄（images/train/...），labels/ 要有相同的相對路徑
  labels/      ← 每張圖一個 .txt；「確認沒有物件」請放空檔
  classes.txt  ← 一行一個類別，或改放一份帶 names 的 data.yaml
```

```powershell
picture-tool-autotrain labeling import-folder D:\labelled\batch
picture-tool-autotrain cycle
```

**全部通過才寫入**，任何一項不過就整批不動、列出是哪幾個檔案：

| 檢查 | 為什麼 |
| --- | --- |
| 類別清單與站別契約同名同序 | 同樣的名字換了順序，每個框都會被當成別的類別訓練 |
| 每張圖都有標註檔 | 空檔是「確認沒有物件」；**沒有檔案**是「沒人看過」，兩者不能混 |
| 標註語法 | 與操作員流程同一支 `validate_yolo_label_text` |
| 同一張圖出現兩次 | 標註相同就去重；標註不同是衝突，要人決定（公開資料集真的有這種圖） |
| 池裡已有同一張圖 | 等待標註的會被標為已確認；已確認但標註不同、或已被人捨棄的，是衝突 |

**golden 裡的圖不會讓整批失敗**，而是自動排除、列在結果的 `excluded_golden`。
移掉它們是唯一的補救，由匯入代做不損失任何東西，也讓評測不會事後才判
`CONTAMINATED`。只有「整批**全都**是 golden 的圖」才拒絕——那多半是把 golden
目錄放錯了地方。

圖片身分以內容雜湊判斷，改檔名藏不住。匯入的樣本在池裡記為 `imported`，
與產線挑中的分得開。影像會複製進池子，之後可以刪除來源資料夾。

這個指令刻意**不在** agent 可呼叫的工具清單（`TOOL_SURFACE`）裡：匯入等於宣告
「這些標註是人確認過的」，若 agent 能呼叫，模型畫的框只要先寫進資料夾就能變成已確認。

每一步也可以單獨執行、單獨重試：

```powershell
picture-tool-autotrain collect
picture-tool-autotrain select  --cycle-id <cycle_id>
picture-tool-autotrain dataset
picture-tool-autotrain cycle   --cycle-id <cycle_id>   # 從中斷處續跑
```

查看結果：

```powershell
picture-tool-autotrain registry            # champion + 所有 candidate
picture-tool-autotrain history             # 歷次 cycle 與決策
picture-tool-autotrain report <cycle_id>   # 單次報告
```

---

## 4. 報告長什麼樣

```
Training Cycle: cycle_20260910T081500Z

Champion:    Cable1_A_v1.2.0
Challenger:  Cable1_A_cycle_20260910T081500Z_candidate
Dataset:     dataset_v018

Evaluation:
  Overall:
    Precision         +0.8%  (0.851 -> 0.859)
    Recall            +1.1%  (0.902 -> 0.913)
    mAP50             +1.2%  (0.801 -> 0.813)
    mAP50-95          +0.4%  (0.551 -> 0.555)
  Per-class recall:
    Orange Recall     +3.7%  (0.880 -> 0.917)
    Red Recall        +0.1%  (0.900 -> 0.901)
    Yellow Recall     -0.2%  (0.860 -> 0.858)

Golden Dataset:  NOT_CONFIGURED
  No golden evaluation dataset is configured, so a challenger cannot be
  recommended for promotion. Register one and set golden.dataset_path.

Decision:        REJECTED
  - golden dataset status is NOT_CONFIGURED, not a pass: No golden evaluation
    dataset is configured, ...

This is a recommendation only. Nothing has been deployed: adopting a
challenger remains a named human action in the existing inspection release
flow.
```

注意上面這個例子：**每一項指標都進步了，決策仍然是 `REJECTED`** ——
因為沒有 golden dataset 就無法確認這個進步在獨立資料上成立。這是刻意的，
不是設定錯誤。

同一份內容也寫成 `report.json`（含 `"deployed": false`），供工具或未來的 agent 讀取。
兩份都在 `data/.autotrain/cycles/<cycle_id>/`。

---

## 5. 為什麼標註不能自動化

低信心與隨機抽樣的樣本**沒有真值**，模型自己的預測**不是證據**。用預測當標註送訓，
等於教模型鞏固它原本就犯的錯 —— 這正是既有操作員流程明訂
「誤報不能直接把原推理框當正確答案」的原因。

所以候選池只產生**待標註佇列**，每筆進池時一律是 `NEEDS_LABEL`。
匯入的標註使用與操作員流程**同一支** `validate_yolo_label_text` 驗證。
只有 `VERIFIED` 的樣本會進入 dataset 版本。

空標註檔是合法的「已確認負樣本」；**檔案不存在**則不是 —— 兩者必須能區分。

---

## 6. Golden dataset（預設未設定，且刻意如此）

`golden.dataset_path` 空白時狀態是 `NOT_CONFIGURED`，而
`promotion.require_golden_pass: true` 會因此**拒絕**給出 `PROMOTION_CANDIDATE`。
這是 fail-closed：「沒辦法檢查」絕不能讀成「通過了」。

本系統**不會自己挑資料當 golden set**。哪些影像可以當一個站別的評測真值，
是有長期後果的人為判斷；由腳本隨手湊出來的 golden set 比沒有更糟，因為它看起來像證據。

由人準備好目錄後：

```powershell
picture-tool-autotrain golden register D:\golden\Cable1_A --registered-by <姓名>
# 把輸出的 manifest_sha256 填進設定檔的 golden.manifest_sha256
picture-tool-autotrain golden check
```

註冊後內容被鎖定：manifest、任何一張影像、**任何一個標註檔**變動（改寫、刪除、補上），
或目錄裡**多出一張未註冊的影像**，都會判為 `MISMATCH`——評測讀的是整個目錄，不是 manifest，
所以多出來的圖會被算進分數。同一張影像以不同檔名出現、標註卻不一樣時，**拒絕註冊**：
一把尺不能對同一個問題有兩個答案。註冊印出的 `manifest_sha256` 就是 manifest 檔本身的雜湊，
可以直接用 `Get-FileHash` 核對。舊版（schema 1，只鎖影像）的 manifest 需要重新註冊；
與訓練資料重疊（以影像 SHA-256 比對，改檔名藏不住）判為 `CONTAMINATED`。
要讓 golden set 能算 detection 指標，目錄裡需要一份 `data.yaml` 與標註；
沒有時會跳過 golden 比較並記錄原因，而不是假裝跑過。

### 6.1 representative / hard_case 分組

一個整體分數答不了這個問題：challenger 在日常影像上變好、在難例上變差，
整體數字仍可能上升。所以 golden set 可以帶一份分組，評測時**分開量**。

分組來自候選報告（`scripts/golden_candidates.py` 產出的 `candidates.csv`），
註冊時一起帶進去：

```powershell
picture-tool-autotrain golden register D:\golden\Cable1_A `
  --registered-by <姓名> `
  --groups runs\golden_candidates\v1
```

對應鍵是**影像內容的 SHA-256**（報告裡的 `image_sha256` 欄），不是 `sample_id`
（那是檔名 stem）。所以從候選池挑出來複製到別處、改了檔名，分組仍然對得上。
報告涵蓋的影像通常遠多於你實際留下的，對不到的會自動捨棄；
**一張都對不到則拒絕註冊**——那代表帶錯檔案或接錯鍵，
若默默註冊成「無分組」，它看起來會像一個有分組的集合。

輸出會同時報 `groups`（各組張數）與 `ungrouped`（沒有分組標籤的張數）。
沒帶 `--groups` 就是不分組，golden 比較照舊只有整體一組。

評測端對每一組**各跑一次 champion 與 challenger**（所以一組多兩次 val）。
子集是一份影像路徑清單，golden 目錄不會被複製、搬移或寫入。
下列情況回報原因而不是給數字：

| 狀態 | 何時 |
| --- | --- |
| `INSUFFICIENT` | 該組張數低於 `golden.min_group_samples`（預設 10） |
| `NO_LABELS` | 該組沒有任何標註可定位（ultralytics 以 `images` → `labels` 路徑對應） |
| `FAILED` | 沒有 `data.yaml`、描述檔無法解析、影像不在磁碟上，或該組驗證拋錯 |

`NO_LABELS` 特別重要：版面不對時若照算，每個物件都會被算成漏檢，
然後把那個當成 recall 崩盤發佈出去。

分組數字**目前只進報告，不進 promotion 閘門**——在第一次真跑量到數字之前，
任何門檻都只是猜的。

> **golden 目錄會多出一個檔案。** 評測時 ultralytics 會自己在標註目錄旁寫下
> `labels/<split>.cache`（對 8.3.156 實測確認，不是推測）。那是衍生資料，
> 不動任何已註冊影像，`verify_content` 只雜湊影像，所以狀態仍是 `OK`。
> 但「golden 目錄逐位元不變」在真實路徑下**不成立**，用整棵樹快照比對的人會看到它。
> golden set 放在唯讀儲存上是安全的，只是 ultralytics 每次都會警告寫不進去。

要重跑這段對真實 ultralytics 的驗證（不需要正式 golden set，會自建拋棄式 fixture）：

```powershell
python scripts\autotrain_group_smoke.py --fresh > runs\group_smoke.log 2>&1
```

### 6.2 Review Pack —— 交給人去標的那一疊

候選 pass 會產出一千多列。沒有人會標一千張，所以那份清單**實際上不可執行**，
而不可執行的清單就是 golden set 永遠建不起來的原因。Review pack 把它收斂成
一疊人做得完的影像，並且逐張說明為什麼被挑中。

```powershell
python scripts\golden_review_pack.py --out runs\review_pack\v1 `
  --trained-provenance runs\autotrain_smoke\work\split\training_provenance.json
```

它**不建立 golden set、不註冊任何東西、不產生任何標註**，
每一列都以 `NEEDS_LABEL` 離開。

三件跟「取前兩百列」不一樣的事：

**以 source 計，不以檔案計。** 同一張拍攝會以多份檔案存在（handoff job 互相複製、
增生寫出 `_aug_<n>`、production 以不同路徑保存）。按檔案數會得到「200 列其實只有
40 張照片」的一疊。所有計數都以 `source_image_id` 為鍵。

**訓練過的直接移除，不是標記。** 候選報告會保留被污染的列並附上原因，那對「給人看的
報告」是對的；對「即將花好幾天標註的一疊」是錯的——標一張永遠不能當尺的影像是白做。
衍生檔跟著它的 source 一起被排除。**handoff job 的資料集會自動納入排除**，
因為部署中的 champion 就是從那條路徑訓練出來的。

**近重複用「分散」而不是「刪光」。** 同一個治具整天被拍，感知叢集很大且多半冗餘，
但不是完全冗餘。叢集降到一張會丟掉真實變異，全留則整疊都是同一張照片。
所以每個叢集貢獻數張，用 farthest-point 在既有量測（時間、亮度、飽和度、模糊、
信心、框數）上挑出彼此**最不像**的幾張。`--per-cluster` 控制上限。

三個分組：

| 分組 | 意義 |
| --- | --- |
| `red_orange_critical` | 有人把 Red/Orange 的判定改掉，或其驗證數量與站別期望不符 |
| `hard_case` | 漏檢／多檢／低信心／人工修正／品質離群 |
| `representative` | 產線正常運作的樣子 |

`red_orange_critical` 不是憑感覺分出來的：實跑 29 份 manifest，`Red->Orange`
是全站最大宗的人工修正（109 次）。分組依據只用**已記錄的證據**
（修正紀錄、驗證後的各類數量），不從信心值反推——低信心框的類別沒有被帶到這一層，
猜它屬於哪一類會讓影像因為一個假設而進入關鍵組。

`selected_reasons` 欄逐張說明理由。`cluster_diversity_pick` 表示這張是被挑來
**跟它的近重複不一樣**的，看起來平凡不代表可以刪。

影像預設會**複製**進 pack（`--no-copy-images` 可關）。這不是方便而已：
production 的 retention cleanup 會在 30 天後刪掉 PASS 影像，
只存路徑的 pack 會在人標到一半時爛掉。

### 6.3 人工標註 → 驗證 → 核可 → Golden

**有 label 檔不等於已核可。** 一整個目錄的 `.txt` 只證明有人畫了框，
沒有說框對不對、影像該不該進尺、有沒有人看過。所以驗證從內容推出**狀態**，
人做出**決定**，兩者都到齊才算數。

| 狀態 | 意義 | 誰決定 |
| --- | --- | --- |
| `NEEDS_LABEL` | 還沒有標註檔 | 內容推導 |
| `LABELED` | 標註完整且通過所有檢查，等人確認 | 內容推導 |
| `NEEDS_REVIEW` | 有東西要人判斷（框數不符、語法錯、污染、不在 pack 裡） | 內容推導 |
| `APPROVED` | 人說這是真值 | **人** |
| `REJECTED` | 人說這張不能用 | **人** |

Golden eligible = `APPROVED` **且**無任何 validation problem。缺一不可。

目錄版面（與 evaluator、golden 註冊一致）：

```
golden_labeling/v1/
  images/      ← 從 runs/review_pack/v1/images/ 複製過來
  labels/      ← 人畫的 YOLO 標註
  review_state.json   ← 由 approve/reject 指令寫入，不要手改
```

```powershell
# 驗證（只驗證，永遠不註冊、不改標註）
picture-tool-autotrain golden validate-labels golden_labeling\v1 --pack runs\review_pack\v1

# 核可（單張或整組）
picture-tool-autotrain golden approve-labels golden_labeling\v1 `
  --pack runs\review_pack\v1 --reviewed-by <姓名> --group red_orange_critical

picture-tool-autotrain golden reject-labels golden_labeling\v1 `
  --pack runs\review_pack\v1 --reviewed-by <姓名> --sample-id <id> --note "反光看不出來"

# 看目前核可的部分能覆蓋到什麼程度
picture-tool-autotrain golden coverage golden_labeling\v1 --pack runs\review_pack\v1

# 由已核可的部分組出並鎖定 golden set
picture-tool-autotrain golden register-from-review golden_labeling\v1 `
  --pack runs\review_pack\v1 --out golden\v1 --registered-by <姓名>
```

**驗證項目**：影像有對應標註；YOLO 語法（欄位數、數值、class id 在 schema 範圍、
座標正規化且有限、寬高 > 0）——沿用與 operator handoff **同一支**
`validate_yolo_label_text`，兩條路不可能對「什麼叫合法標註」有不同意見；
class schema hash 相符；source 可追溯；不與已知訓練資料重疊；
以及框數與站別 `expected_items` 相符。

**框數不符不會被偷偷修掉。** 回報 `label_incomplete` 並轉 `NEEDS_REVIEW`，
訊息指名是哪一類少了（`Yellow 0/1`），由人決定是標到一半還是這張真的不一樣。

**核可綁定內容雜湊。** 每個決定記下當時的影像與標註 sha256。
核可之後再改標註，核可不會跟著走——它會失效（`approval_stale`）並退回待審。
這就是 golden manifest 上鎖那套邏輯往前挪一步，堵住 approve-then-edit。

**身分用影像內容雜湊與 review pack 對接**，不是檔名。人可以隨意改名；
反過來，不在 pack 裡的影像會被標記——pack 正是做污染檢查的地方。

**`register-from-review` 會把所有檢查從磁碟重跑一遍**，不採信任何先前的驗證結果：
昨天的核可說的是「有人看過那些位元」，不是「那些位元還在、還乾淨」。

**允許 partial golden**。可以先做完 `red_orange_critical` 就註冊，不必等 250 張全標完。
但註冊時一定輸出 coverage report，樣本不足的組照 evaluator 的門檻回報 `INSUFFICIENT`，
不會把單薄的集合說成完整。

> 註：本站既有的 `station_data/yolo11_inference/acceptance/` 驗收集是天然的候選 ——
> 它有人工真值、不可變快照，且文件明訂不可進訓練集。但它是「整體檢測組合」層級的
> OK/NG 真值，不是 YOLO 框標註，要轉用需要另做指標對應。這是人的決定，不在本階段。

---

## 7. Promotion 規則（確定性）

`promotion.py` 是純函式，輸入是量測到的指標、golden 狀態與設定門檻。
沒有任何模型或 agent 對「新模型是不是比較好」有發言權。

要成為 `PROMOTION_CANDIDATE`，必須全部通過：

| 規則 | 設定鍵 | 預設 |
| --- | --- | --- |
| mAP50 進步不低於 | `min_map50_delta` | `0.0` |
| 任一整體指標退步不超過 | `max_overall_regression` | `0.02` |
| 關鍵類別 recall 掉落不超過 | `max_critical_class_recall_drop` | `0.005` |
| 漏檢（FN）相對 champion 增加不超過 | `max_false_negatives` | `0` |
| Golden dataset 通過 | `require_golden_pass` | `true` |

**「Golden dataset 通過」不只是狀態 OK。** golden 目錄完整、沒被污染之後，上面四條規則
會在 golden 的分數上**再套一次**（前綴 `golden:`）。第一次的比較用的是這輪自己的測試集，
它和訓練資料出自同一個池子；golden 是唯一獨立的證據，所以只在自己測試集上變好、
在 golden 上退步的 challenger 會被擋下。規則都是和 champion 比，不需要新門檻。
golden 狀態 OK 但量不到（沒有 `data.yaml` 或標註）同樣擋下。

全部 fail-closed：**量不到的指標會擋下升級**，不會被略過 —— 「沒量到退步」和
「沒有退步」從這裡看是一樣的。漏檢是與 champion 相比，不是與 0 相比：
在 champion 本來就有漏檢的站別上，絕對門檻 0 會否決掉每一個可能的改善。

即使判為 `PROMOTION_CANDIDATE`，**也不會部署**。採用仍須走既有的
「模型組合驗收 → 建立檢測發布版本 → 具名啟用」流程。

---

## 8. 不可能部署的三道保證

1. 任務清單裡沒有 `deploy`。`deploy`／`artifact_bundle`／`anomalib_package`
   在送進 pipeline 前會被**硬性拒絕**（`trainer.assert_no_forbidden_tasks`），
   不是靠設定關掉 —— 這個保證不應該取決於某個 YAML 檔維持正確。
2. 產生的訓練 config 另外把 `deploy`／`export_onnx`／`artifact_bundle` 全部設為
   `enabled: false`。
3. 所有寫入路徑都經過 `AutoTrainPaths.assert_not_production()`，
   解析後只要落在 `yolo11_inference/` 之下就丟例外（含 `..` 逃逸）。

Registry 也不接受 `PRODUCTION` 狀態：線上跑什麼模型是讀產線自己的
`deployment_manifest.yaml`，本系統沒有第二份真相。

---

## 9. 目錄

```
Yolo11_auto_train/
  data/.autotrain/
    pool/<產品>/<站別>/          # 候選池（含已複製影像與已驗證標註）
    labeling/<request_id>/        # 待標註佇列
    datasets/<產品>/<站別>/dataset_vNNN/   # 不可變，含 lineage.json
    cycles/<cycle_id>/            # cycle 狀態、work/、report.md、report.json
  models/candidates/<產品>/<站別>/<版本>/  # challenger 權重與 manifest
```

Champion 永遠是 `yolo11_inference/models/<產品>/<站別>/yolo/` 指到的權重，唯讀。

---

## 10. 目前仍然需要人

- 決定哪份資料成為 golden dataset。
- 所有標註與複核。
- **所有部署決定。**
- 決定何時跑 cycle（本階段由人排程；見 `src/picture_tool/autotrain/agent/README.md`
  對下一階段的邊界說明）。

## 11. 已知限制

- Cycle 佔用 GPU，可能拖慢同機推論。用 `training.device` 指定其他裝置，或錯開排程。
- Golden 比較需要 golden 目錄內有 `data.yaml` 與標註；只有影像時會跳過該比較。
- 分組評測的代價是每組多兩次 val（一組 champion、一組 challenger）。兩組就是
  golden 段從 2 次變 6 次。要省，就不要帶 `--groups`。
- 分組指標只出現在報告裡，promotion 閘門還沒用它。
- 四個保留 selector（`model_disagreement`、`class_imbalance`、`embedding_novelty`、
  `distribution_drift`）已在設定與註冊表中預留，但**啟用會被拒絕**，各自缺什麼寫在
  `selectors/_planned.py`。
