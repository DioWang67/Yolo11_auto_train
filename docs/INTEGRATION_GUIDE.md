# Integration Guide: Yolo11_auto_train → yolo11_inference

> 本頁已不再維護，保留只是為了讓既有連結不失效。舊版內容（`deploy.target_dir`、
> `copy_position_config`、`configs/Cable1.yaml`、`runs/detect/<name>/`、手動複製
> `best.pt`）都已不符合現行程式，請不要照做。

現行文件：

- 訓練產物、`deploy` 任務的交易與 Gate、寫進站點的檔案：[ARCHITECTURE.md](ARCHITECTURE.md) §7
- 推論複核 → 補訓 → 部署 → 上線的完整閉環：[SEAMLESS_WORKFLOW.md](SEAMLESS_WORKFLOW.md)
- 設定鍵：[config_reference.md](config_reference.md)

重點摘要（細節以 ARCHITECTURE §7 為準）：

- 部署設定在 `configs/default_pipeline.yaml` 的 `yolo_training.deploy`
  （`enabled`、`inference_models_dir`、`product`、`area`、`version` 等）；`enabled: false` 時 `deploy` 任務直接略過。
- 以 `--product P,A` 執行時，訓練輸出在 `runs/<P>/<A>/train*/`。
- `deploy` 發布版本化的 ONNX 與成對的 `.training.pt`，最後才寫 `config.yaml`；任何一道 Gate 沒過，站點模型不會被動到。
- Anomalib 模型使用 `picture-tool-anomalib`（`train-folder`、`package`、`deploy`）。
- 部署不等於上線：產品有生效中的檢測發版時，要在推論端啟用候選發版後，產線才會改用新模型。
