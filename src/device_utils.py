import contextlib
import torch


def get_device_info():
    """Detect TPU (PyTorch/XLA), CUDA, or CPU and return (device, backend, dtype)."""
    try:
        import torch_xla
        import torch_xla.core.xla_model as xm

        try:
            dev = torch_xla.device()
        except Exception:
            dev = xm.xla_device()
        # Newer torch_xla uses PrivateUse1 backend named 'tpu' (device(type='tpu')), older uses 'xla'
        if any(k in str(dev).lower() for k in ("xla", "tpu")):
            return dev, "xla", torch.bfloat16
    except Exception:
        pass

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        return torch.device("cuda"), "cuda", torch.bfloat16

    return torch.device("cpu"), "cpu", torch.float32


def mark_step(backend: str):
    """Execute XLA graph step on TPU; no-op on CUDA/CPU."""
    if backend == "xla":
        try:
            import torch_xla

            torch_xla.sync()
        except Exception:
            import torch_xla.core.xla_model as xm

            xm.mark_step()


def empty_cache(backend: str):
    if backend == "cuda":
        torch.cuda.empty_cache()


def reset_peak_mem(backend: str):
    if backend == "cuda":
        torch.cuda.reset_peak_memory_stats()


def get_peak_mem_gb(backend: str, device=None) -> float:
    if backend == "cuda":
        return torch.cuda.max_memory_allocated() / 1e9
    if backend == "xla":
        try:
            import torch_xla.core.xla_model as xm

            info = xm.get_memory_info(device)
            # xm.get_memory_info returns dict with bytes_used / peak_bytes_used
            peak = info.get("peak_bytes_used") or info.get("bytes_used") or 0
            return peak / 1e9
        except Exception:
            return 0.0
    return 0.0


def autocast_ctx(backend: str, amp_dtype: torch.dtype):
    if backend == "cuda":
        return torch.amp.autocast("cuda", dtype=amp_dtype)
    return contextlib.nullcontext()
