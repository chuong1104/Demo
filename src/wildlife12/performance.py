def hardware_settings(gpu_name, ram_gb, cpu_count, profile="auto"):
    """Giá trị khởi điểm cho Colab; không tự thay GPU của runtime."""
    gpu = gpu_name.upper()
    if profile == "auto":
        if "L4" in gpu:
            profile = "l4"
        elif "T4" in gpu:
            profile = "t4_high_ram"
        else:
            raise ValueError("Chọn runtime T4 hoặc L4 trước khi chạy notebook")
    if profile not in {"t4_high_ram", "l4"}:
        raise ValueError("HARDWARE phải là auto, t4_high_ram hoặc l4")
    expected = "T4" if profile == "t4_high_ram" else "L4"
    if expected not in gpu:
        raise ValueError(f"Profile {profile} cần GPU {expected}, runtime hiện tại là {gpu_name}")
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
