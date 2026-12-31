#!/bin/bash
# MiniOCR 啟動腳本

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$DIR"

# 若 venv 不存在則自動建立與安裝
if [ ! -d "venv" ]; then
    echo "正在建立 Python 虛擬環境 (venv)..."
    python3 -m venv venv
    echo "正在安裝依賴套件 (PyQt6, RapidOCR, ONNXRuntime, OpenCV)..."
    ./venv/bin/pip install -r requirements.txt
fi

# 確保離線模型存在（使用暫存檔與 -f 避免下載失敗留下損壞檔案）
mkdir -p models
if [ ! -f "models/PP-OCRv6_det_small.onnx" ]; then
    echo "正在下載 PP-OCRv6 Small 偵測模型 (約 9.5MB)..."
    curl -fL --retry 3 -o models/PP-OCRv6_det_small.onnx.tmp "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/det/PP-OCRv6_det_small.onnx" \
        && mv models/PP-OCRv6_det_small.onnx.tmp models/PP-OCRv6_det_small.onnx \
        || { rm -f models/PP-OCRv6_det_small.onnx.tmp; echo "[錯誤] 偵測模型下載失敗"; exit 1; }
fi
if [ ! -f "models/PP-OCRv6_rec_small.onnx" ]; then
    echo "正在下載 PP-OCRv6 Small 辨識模型 (約 20MB)..."
    curl -fL --retry 3 -o models/PP-OCRv6_rec_small.onnx.tmp "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/rec/PP-OCRv6_rec_small.onnx" \
        && mv models/PP-OCRv6_rec_small.onnx.tmp models/PP-OCRv6_rec_small.onnx \
        || { rm -f models/PP-OCRv6_rec_small.onnx.tmp; echo "[錯誤] 辨識模型下載失敗"; exit 1; }
fi

echo "啟動 MiniOCR (PP-OCRv6 Small 離線版)..."
./venv/bin/python app.py
