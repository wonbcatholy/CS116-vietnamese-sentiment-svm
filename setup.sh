#!/usr/bin/env bash
# setup.sh — Cài đặt môi trường và chạy toàn bộ pipeline
# Chạy: bash setup.sh

set -e
echo "========================================"
echo " Vietnamese Sentiment SVM — Setup"
echo "========================================"

# 1. Tạo virtual environment
echo ""
echo "[1/3] Tạo virtual environment Python..."
python3 -m venv venv
source venv/bin/activate

# 2. Cài thư viện
echo ""
echo "[2/3] Cài đặt thư viện từ requirements.txt..."
pip install --upgrade pip -q
pip install -r requirements.txt -q
echo "      Done."

# 3. Train model
echo ""
echo "[3/3] Huấn luyện mô hình SVM..."
python3 train.py

echo ""
echo "========================================"
echo " Setup hoàn tất!"
echo " Chạy demo: source venv/bin/activate && python3 inference.py"
echo "========================================"
