"""
Device detection and CUDA utilities.
"""

import torch


def get_device(prefer_cuda=True):
    """
    Auto-detect best available compute device.
    Returns torch.device.
    """
    if prefer_cuda and torch.cuda.is_available():
        device = torch.device("cuda")
        props = torch.cuda.get_device_properties(0)
        print(f"[CUDA] Using GPU: {props.name} | VRAM: {props.total_memory / 1e9:.1f} GB")
        return device
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        print("[Device] Using Apple MPS (Metal).")
        return torch.device("mps")
    else:
        print("[Device] Using CPU (no CUDA GPU detected).")
        return torch.device("cpu")


def get_device_info():
    """Return a dict with device information for display."""
    info = {
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "gpu_name": None,
        "vram_gb": None,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
    }

    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = props.name
        info["vram_gb"] = round(props.total_memory / 1e9, 1)

    return info
