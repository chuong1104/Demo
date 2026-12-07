def hardware_settings(gpu_name, ram_gb, cpu_count):
    """Giá trị khởi điểm cho Colab; không tự thay GPU của runtime."""
    gpu = gpu_name.upper()
    if "L4" in gpu:
        profile = "l4"
    elif "T4" in gpu:
        profile = "t4_high_ram"
    else:
        raise ValueError(f"GPU {gpu_name} chưa có cấu hình; kết nối runtime T4 hoặc L4")
    return {
        "hardware_profile": profile,
        "batch_size": 64 if profile == "t4_high_ram" else 128,
        "num_workers": min(4, max(1, cpu_count or 1)),
        "prefetch_factor": 2,
        "persistent_workers": True,
        "cache_images": ram_gb >= 20,
        "cache_max_mb": 2048,
        "amp": True,
        "channels_last": True,
        "cudnn_benchmark": True,
        "log_every": 20,
    }
