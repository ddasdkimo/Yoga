# 🧘 Yoga Pose Recognition

即時瑜伽動作辨識系統 — 攝影機即時辨識 5 種瑜伽動作、評分、並提供 AI 教練建議。

## 功能

- **即時姿勢偵測**：MediaPipe BlazePose 33 關鍵點
- **動作分類**：MLP 分類器，5 類動作（下犬式、女神式、平板式、樹式、戰士二式），CV 準確率 96.6%
- **標準度評分**：基於關節角度比對的 0-100 分評分
- **即時建議**：規則引擎產生中文修正建議
- **AI 教練**：整合 Claude API 產生深度個人化指導

## 技術棧

- **後端/訓練**：Python + PyTorch + MediaPipe + scikit-learn
- **前端**：HTML + JS + MediaPipe JS + ONNX Runtime Web
- **資料集**：[Yoga Poses Dataset (Kaggle)](https://www.kaggle.com/datasets/niharika41298/yoga-poses-dataset)
- **標註工具**：CVAT（33 點 BlazePose 骨架）

## 專案結構

```
Yoga/
├── models/              # 模型模組
│   ├── features.py      # 特徵工程 (112 維)
│   ├── classifier.py    # MLP 分類器
│   ├── scorer.py        # 標準度評分器
│   ├── advisor.py       # 中文建議生成
│   └── pipeline.py      # 整合推論 Pipeline
├── scripts/             # 訓練/資料處理腳本
│   ├── pre_annotate.py  # MediaPipe 預標註
│   ├── upload_to_cvat.py # 上傳到 CVAT
│   ├── export_from_cvat.py # 從 CVAT 匯出
│   ├── train.py         # 訓練分類器
│   └── export_onnx.py   # 導出為 ONNX
├── web/                 # 瀏覽器前端
│   ├── index.html
│   ├── app.js
│   ├── api_server.py    # 含 Claude AI API 的伺服器
│   └── models/          # ONNX + MediaPipe 模型
├── configs/             # 配置檔與模型權重
└── requirements.txt
```

## 快速開始

### 1. 安裝依賴
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. 下載資料集與預訓練模型
```bash
# Kaggle 資料集
kaggle datasets download niharika41298/yoga-poses-dataset -p data/raw --unzip

# MediaPipe Pose 模型
curl -L -o configs/pose_landmarker_heavy.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task

curl -L -o web/models/pose_landmarker_lite.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task
```

### 3. 訓練流程
```bash
# 自動預標註（MediaPipe → COCO JSON）
python scripts/pre_annotate.py

# （選用）上傳到 CVAT 人工校正
python scripts/upload_to_cvat.py --user <admin> --password <pwd>

# 訓練分類器
python scripts/train.py

# 導出為 ONNX
python scripts/export_onnx.py
```

### 4. 啟動 Web 應用
```bash
python web/api_server.py
# 瀏覽器開啟 http://localhost:8888
```

## 模型表現

- **5-Fold 交叉驗證**：96.6% ± 0.7%
- **全類別 F1**：≥ 0.99
- **推論延遲**：< 100ms / 幀（含 MediaPipe）
- **模型大小**：97 KB（ONNX）

## AI 教練整合

Web UI 中的「AI 教練分析」按鈕會呼叫 `claude -p`（Claude Code CLI），根據當前姿勢的結構化資料產生自然語言指導建議。使用時機：

- 使用者手動觸發
- 維持同一動作超過 3 秒且評分 < 70 時自動提示

## License

MIT
