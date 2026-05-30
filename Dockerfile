# OmniVoice RunPod Serverless — Dockerfile
# Base image của RunPod đã có sẵn: Python 3.10, CUDA 12.1, PyTorch 2.x, torchaudio
FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04

# Cài đặt các thư viện hệ thống cần thiết cho xử lý âm thanh
RUN apt-get update && apt-get install -y libsndfile1 ffmpeg && rm -rf /var/lib/apt/lists/*

# Thiết lập thư mục làm việc
WORKDIR /app

# Sao chép file requirements trước
COPY requirements.txt .

# Cài đặt các thư viện Python
# --no-cache-dir: giảm kích thước image
# --upgrade pip: đảm bảo pip mới nhất
RUN pip install --upgrade pip --no-cache-dir && \
    pip install --no-cache-dir torchaudio==2.4.0 --extra-index-url https://download.pytorch.org/whl/cu124 && \
    pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir --no-deps omnivoice

# Sao chép toàn bộ code
COPY . .

# Pre-download model OmniVoice vào cache (chạy khi build image)
# Giúp worker không phải tải model mỗi khi cold start
RUN python builder.py

# Lệnh khởi động worker khi container chạy
CMD ["python", "-u", "handler.py"]
