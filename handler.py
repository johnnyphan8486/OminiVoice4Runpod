"""
handler.py — RunPod Serverless Worker Handler
==============================================
Đây là file xương sống của Backend trên RunPod.
Nhận job từ client (GUI), xử lý bằng OmniVoice, trả kết quả về.

CẤU TRÚC JOB INPUT:
{
    "input": {
        "mode": "clone" | "design" | "auto",       # Chế độ tạo giọng
        "text": "...",                              # [BẮT BUỘC] Văn bản cần đọc

        # --- Chỉ dùng cho mode = "clone" ---
        "ref_audio_base64": "...",                  # File audio mẫu (base64)
        "ref_text": "...",                          # Nội dung chữ trong audio mẫu (optional)

        # --- Chỉ dùng cho mode = "design" ---
        "instruct": "female, young adult, high pitch, british accent",

        # --- Tham số điều khiển sinh âm thanh (tất cả modes) ---
        "num_step": 32,                             # Diffusion steps (16=nhanh, 64=chất lượng cao)
        "speed": 1.0,                               # Tốc độ đọc (0.5=chậm, 2.0=nhanh)
        "duration": null,                           # Thời lượng cố định (giây), null = tự động
        "guidance_scale": 2.0,                      # CFG scale, càng cao càng bám sát instruct
        "denoise": true                             # Bật/tắt khử nhiễu
    }
}

OUTPUT (khi thành công):
{
    "audio_base64": "...",      # File WAV kết quả mã hóa base64
    "sample_rate": 24000,       # Sample rate của audio
    "duration_seconds": 3.5     # Thời lượng thực tế
}

OUTPUT (khi lỗi):
{
    "error": "Mô tả lỗi..."
}
"""

import runpod
import base64
import os
import io
import sys
import types

# --- FIX LỖI IMPORT DEVICEMESH TRÊN PYTORCH 2.4.0 ---
try:
    import torch
    # Nếu torch.distributed khả dụng, thử cấu hình alias cho DeviceMesh
    import torch.distributed.device_mesh as dm
    DeviceMesh = getattr(dm, "DeviceMesh", None)
    if DeviceMesh is not None:
        try:
            from torch.distributed.tensor.device_mesh import DeviceMesh as _test
        except ImportError:
            # Tạo module giả lập và đưa vào sys.modules
            mod = types.ModuleType("torch.distributed.tensor.device_mesh")
            mod.DeviceMesh = DeviceMesh
            sys.modules["torch.distributed.tensor.device_mesh"] = mod
            print("[PATCH] Đã vá lỗi import DeviceMesh thành công cho PyTorch 2.4.0", flush=True)
except Exception as patch_err:
    print(f"[PATCH] Không cần hoặc lỗi khi vá DeviceMesh: {patch_err}", flush=True)

import traceback
import numpy as np
import soundfile as sf

# Biến toàn cục để lưu model và lỗi tải model (nếu có)
_model = None
_init_error = None
_sample_rate = 24000  # Default fallback

def load_model_lazy():
    global _model, _init_error, _sample_rate
    if _model is not None:
        return _model
    if _init_error is not None:
        raise Exception(f"Model failed to initialize previously: {_init_error}")

    try:
        print("[WORKER] Bắt đầu tải model OmniVoice (Lazy Load)...", flush=True)
        
        # --- KIỂM TRA PHỤ THUỘC CHI TIẾT ---
        try:
            print("[WORKER] Checking core dependencies...", flush=True)
            import torch
            print(f"[WORKER] torch version: {torch.__version__} | CUDA version: {torch.version.cuda}", flush=True)
            import torchaudio
            print(f"[WORKER] torchaudio version: {torchaudio.__version__}", flush=True)
            import transformers
            print(f"[WORKER] transformers version: {transformers.__version__}", flush=True)
            from transformers import AutoFeatureExtractor
            print("[WORKER] AutoFeatureExtractor imported successfully!", flush=True)
        except Exception as dep_err:
            dep_trace = traceback.format_exc()
            print(f"[WORKER] ❌ Dependency check failed:\n{dep_trace}", flush=True)
            raise Exception(f"Dependency check failed: {str(dep_err)}\nTraceback:\n{dep_trace}")

        from omnivoice import OmniVoice
        
        # Kiểm tra CUDA
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        print(f"[WORKER] Thiết bị: {device} | Dtype: {dtype}", flush=True)
        
        # Khởi tạo model
        _model = OmniVoice.from_pretrained(
            "k2-fsa/OmniVoice",
            device_map=device,
            dtype=dtype,
        )
        _sample_rate = getattr(_model, "sampling_rate", 24000)
        print(f"[WORKER] ✅ Model đã sẵn sàng | Sample rate: {_sample_rate} Hz", flush=True)
        return _model
    except Exception as e:
        error_msg = f"{str(e)}\n{traceback.format_exc()}"
        _init_error = error_msg
        print(f"[WORKER] ❌ Lỗi khởi tạo model: {error_msg}", flush=True)
        raise e


# ============================================================
# HÀM TIỆN ÍCH
# ============================================================

def decode_audio_from_base64(audio_b64: str) -> str:
    """Giải mã audio base64 → ghi ra file tạm, trả về đường dẫn."""
    temp_path = "/tmp/ref_audio_input.wav"
    audio_bytes = base64.b64decode(audio_b64)
    with open(temp_path, "wb") as f:
        f.write(audio_bytes)
    return temp_path


def encode_audio_to_base64(audio_array: np.ndarray, sample_rate: int) -> str:
    """Mã hóa numpy array âm thanh → base64 string."""
    buffer = io.BytesIO()
    sf.write(buffer, audio_array, sample_rate, format="WAV")
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode("utf-8")


def cleanup_temp_files(*paths):
    """Xóa các file tạm sau khi xử lý xong."""
    for path in paths:
        if path and os.path.exists(path):
            try:
                os.remove(path)
            except Exception:
                pass


# ============================================================
# HANDLER CHÍNH
# ============================================================

def omnivoice_handler(job):
    """
    Hàm xử lý chính — RunPod gọi hàm này mỗi khi có job mới.
    """
    # Khởi tạo hoặc lấy model (Lazy load)
    try:
        model = load_model_lazy()
    except Exception as e:
        global _init_error
        tb_str = _init_error if _init_error else traceback.format_exc()
        return {"error": f"Không thể tải model OmniVoice: {str(e)}\n\nTraceback chi tiết:\n{tb_str}"}

    job_input = job.get("input", {})

    # --- Đọc tham số ---
    mode = job_input.get("mode", "clone").lower()
    text = job_input.get("text", "").strip()

    # Tham số điều khiển sinh âm thanh
    num_step       = int(job_input.get("num_step", 32))
    speed          = float(job_input.get("speed", 1.0))
    duration       = job_input.get("duration", None)
    guidance_scale = float(job_input.get("guidance_scale", 2.0))
    denoise        = bool(job_input.get("denoise", True))

    if duration is not None:
        duration = float(duration)

    # --- Validate đầu vào ---
    if not text:
        return {"error": "Thiếu nội dung văn bản (trường 'text' không được để trống)."}

    if mode not in ("clone", "design", "auto"):
        return {"error": f"Chế độ không hợp lệ: '{mode}'. Phải là 'clone', 'design' hoặc 'auto'."}

    print(f"[HANDLER] Job ID: {job.get('id', 'N/A')} | Mode: {mode} | Steps: {num_step}")

    ref_audio_path = None

    try:
        # --- Xây dựng tham số generate() ---
        generate_kwargs = {
            "text": text,
            "num_step": num_step,
            "guidance_scale": guidance_scale,
            "denoise": denoise,
        }

        # Duration ưu tiên hơn speed (theo tài liệu OmniVoice)
        if duration is not None:
            generate_kwargs["duration"] = duration
        else:
            generate_kwargs["speed"] = speed

        # --- Xử lý theo từng mode ---
        if mode == "clone":
            # Voice Cloning: cần file audio mẫu
            ref_audio_b64 = job_input.get("ref_audio_base64", "")
            if not ref_audio_b64:
                return {"error": "Mode 'clone' yêu cầu trường 'ref_audio_base64'."}

            ref_audio_path = decode_audio_from_base64(ref_audio_b64)
            generate_kwargs["ref_audio"] = ref_audio_path

            # ref_text optional — nếu bỏ trống, OmniVoice tự transcribe bằng Whisper
            ref_text = job_input.get("ref_text", "").strip()
            if ref_text:
                generate_kwargs["ref_text"] = ref_text

            print(f"[HANDLER] Clone mode | ref_text: '{ref_text[:50] if ref_text else '(tự động nhận dạng)'}...'")

        elif mode == "design":
            # Voice Design: dùng text mô tả giọng nói
            instruct = job_input.get("instruct", "").strip()
            if not instruct:
                return {"error": "Mode 'design' yêu cầu trường 'instruct' (mô tả giọng nói)."}
            generate_kwargs["instruct"] = instruct
            print(f"[HANDLER] Design mode | instruct: '{instruct}'")

        else:  # mode == "auto"
            # Auto Voice: không cần ref_audio hay instruct
            print("[HANDLER] Auto voice mode")

        # --- Sinh âm thanh ---
        print(f"[HANDLER] Đang sinh âm thanh... (text: '{text[:60]}...')")
        audio_array = model.generate(**generate_kwargs)

        # Nếu kết quả trả về là list hoặc tuple, lấy phần tử đầu tiên
        if isinstance(audio_array, (list, tuple)):
            if len(audio_array) > 0:
                audio_array = audio_array[0]
            else:
                return {"error": "Model returned an empty list of audio waveforms."}

        # OmniVoice có thể trả về tensor hoặc numpy array
        if hasattr(audio_array, "cpu"):
            audio_array = audio_array.cpu().numpy()
        if hasattr(audio_array, "numpy"):
            audio_array = audio_array.numpy()

        # Đảm bảo là 1D array
        if hasattr(audio_array, "ndim") and audio_array.ndim > 1:
            audio_array = audio_array.squeeze()

        actual_duration = len(audio_array) / _sample_rate
        print(f"[HANDLER] ✅ Sinh xong | Thời lượng: {actual_duration:.2f}s | Samples: {len(audio_array)}")

        # --- Mã hóa kết quả ---
        result_b64 = encode_audio_to_base64(audio_array, _sample_rate)

        return {
            "audio_base64": result_b64,
            "sample_rate": _sample_rate,
            "duration_seconds": round(actual_duration, 3),
        }

    except Exception as e:
        import traceback
        error_detail = traceback.format_exc()
        print(f"[HANDLER] ❌ Lỗi: {e}\n{error_detail}")
        return {"error": f"Lỗi xử lý tạo âm thanh: {str(e)}"}

    finally:
        # Dọn dẹp file tạm dù thành công hay thất bại
        cleanup_temp_files(ref_audio_path)


# ============================================================
# KHỞI ĐỘNG WORKER
# ============================================================
print("[WORKER] Đăng ký handler và bắt đầu lắng nghe job...")
runpod.serverless.start({"handler": omnivoice_handler})
