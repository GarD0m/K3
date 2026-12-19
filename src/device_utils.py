import contextlib
import random
import numpy as np
import torch


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device_info():
    """Detect native PyTorch PrivateUse1 'tpu' backend, CUDA, or CPU."""
    if hasattr(torch, "tpu"):
        try:
            dev = torch.device("tpu")
            _ = torch.zeros(1, device=dev)
            return dev, "tpu", torch.bfloat16
        except Exception as e:
            print(f"[device_utils] torch.tpu init failed: {e}")

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        return torch.device("cuda"), "cuda", torch.bfloat16

    return torch.device("cpu"), "cpu", torch.float32


def mark_step(backend: str):
    """Sync helper (no-op for native eager torch.tpu, CUDA, and CPU)."""
    return


def empty_cache(backend: str):
    if backend == "cuda":
        torch.cuda.empty_cache()
    elif backend == "tpu" and hasattr(torch.tpu, "empty_cache"):
        torch.tpu.empty_cache()


def reset_peak_mem(backend: str):
    if backend == "cuda":
        torch.cuda.reset_peak_memory_stats()
    elif backend == "tpu" and hasattr(torch.tpu, "reset_peak_memory_stats"):
        torch.tpu.reset_peak_memory_stats()


def get_peak_mem_gb(backend: str, device=None) -> float:
    if backend == "cuda":
        return torch.cuda.max_memory_allocated() / 1e9
    if backend == "tpu":
        try:
            if hasattr(torch.tpu, "max_memory_allocated"):
                return torch.tpu.max_memory_allocated() / 1e9
            if hasattr(torch.tpu, "memory_allocated"):
                return torch.tpu.memory_allocated() / 1e9
        except Exception:
            pass
        return 0.0
    return 0.0


def autocast_ctx(backend: str, amp_dtype: torch.dtype):
    if backend == "cuda":
        return torch.amp.autocast("cuda", dtype=amp_dtype)
    return contextlib.nullcontext()
