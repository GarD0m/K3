import contextlib
import sys
import torch


def get_device_info():
    """Detect TPU (native torch.tpu PrivateUse1 or PyTorch/XLA), CUDA, or CPU."""
    # 1. Native PrivateUse1 'tpu' backend (registered by newer torch_xla / libtpu)
    if hasattr(torch, "tpu"):
        try:
            dev = torch.device("tpu")
            _ = torch.zeros(1, device=dev)
            return dev, "tpu", torch.bfloat16
        except Exception as e:
            print(f"[device_utils] torch.tpu probe failed: {e}")

    # 2. Classic torch_xla API
    try:
        import torch_xla

        try:
            dev = torch_xla.device()
        except Exception:
            import torch_xla.core.xla_model as xm

            dev = xm.xla_device()
        if any(k in str(dev).lower() for k in ("xla", "tpu")):
            return dev, "xla", torch.bfloat16
    except Exception as e:
        print(f"[device_utils] torch_xla probe failed: {e}")

    # 3. CUDA
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        return torch.device("cuda"), "cuda", torch.bfloat16

    # 4. CPU fallback
    return torch.device("cpu"), "cpu", torch.float32


def mark_step(backend: str):
    """Execute XLA graph step on TPU/XLA; no-op on CUDA/CPU."""
    if backend == "xla":
        try:
            import torch_xla

            torch_xla.sync()
        except Exception:
            import torch_xla.core.xla_model as xm

            xm.mark_step()
    elif backend == "tpu":
        mod = sys.modules.get("torch_xla")
        if mod is not None and hasattr(mod, "sync"):
            mod.sync()


def empty_cache(backend: str):
    if backend == "cuda":
        torch.cuda.empty_cache()


def reset_peak_mem(backend: str):
    if backend == "cuda":
        torch.cuda.reset_peak_memory_stats()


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
    if backend == "xla":
        try:
            import torch_xla.core.xla_model as xm

            info = xm.get_memory_info(device)
            peak = info.get("peak_bytes_used") or info.get("bytes_used") or 0
            return peak / 1e9
        except Exception:
            return 0.0
    return 0.0


def autocast_ctx(backend: str, amp_dtype: torch.dtype):
    if backend == "cuda":
        return torch.amp.autocast("cuda", dtype=amp_dtype)
    return contextlib.nullcontext()
