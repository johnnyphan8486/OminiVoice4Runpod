"""
builder.py — Chạy trong quá trình Docker BUILD (RUN python builder.py trong Dockerfile)
Mục đích: Download model OmniVoice về image → worker cold start không cần tải lại.

Lưu ý: Script này chạy trong container Linux, KHÔNG có GPU thực (chỉ có CPU).
Chỉ download weights về HuggingFace cache, không khởi tạo model trên GPU.
"""

import os
import sys

print("=" * 60)
print("[BUILDER] Bắt đầu pre-download OmniVoice weights...")
print("=" * 60)

try:
    from huggingface_hub import snapshot_download

    # Tải toàn bộ repo model về /root/.cache/huggingface/ (cache mặc định)
    cache_path = snapshot_download(
        repo_id="k2-fsa/OmniVoice",
        # Bỏ qua các file không cần thiết để giảm kích thước image
        ignore_patterns=["*.msgpack", "*.h5", "flax_model*", "*.ot", "*.onnx"],
    )
    print(f"[BUILDER] ✅ Tải về thành công: {cache_path}")
    print("[BUILDER] Model đã sẵn sàng trong cache của container.")

except Exception as e:
    # Không crash build nếu download thất bại
    # handler.py sẽ tự download khi có request đầu tiên
    print(f"[BUILDER] ⚠️  Không tải được model lúc build: {e}")
    print("[BUILDER] Worker sẽ tự tải model khi nhận job đầu tiên (cold start lần đầu sẽ chậm hơn).")
    print("[BUILDER] Build tiếp tục bình thường...")

print("=" * 60)
print("[BUILDER] Build phase hoàn tất.")
print("=" * 60)
