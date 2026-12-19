import os
import torch


def _apply_row_norm(X: torch.Tensor, row_norm: str) -> torch.Tensor:
    if row_norm == "none":
        return X
    norms = X.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    if row_norm == "p0.5":
        return X / norms.sqrt()
    if row_norm == "full":
        return X / norms
    raise ValueError(f"Unknown row_norm={row_norm!r}, expected 'none', 'p0.5', or 'full'")


def load_stat_matrices(
    name: str,
    alpha: float = 0.5,
    normalize: str = "rms",
    row_norm: str = "none",
    stats_dir: str = "artifacts/stats",
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
):
    path = os.path.join(stats_dir, f"{name}.pt")
    data = torch.load(path, map_location="cpu", weights_only=True)
    U = data["U"].float()
    S = data["S"].float()
    V = data["V"].float()
    unigram_logp = data["unigram_logp"].float()

    # Clamp singular values for numerical safety when raising to powers
    S_safe = torch.clamp(S, min=1e-12)
    E = U * (S_safe ** alpha).unsqueeze(0)
    W_head = V * (S_safe ** (1.0 - alpha)).unsqueeze(0)

    E = _apply_row_norm(E, row_norm)
    W_head = _apply_row_norm(W_head, row_norm)

    if normalize == "rms":
        E = E / (E.pow(2).mean().sqrt() + 1e-8)
        W_head = W_head / (W_head.pow(2).mean().sqrt() + 1e-8)

    return E.to(device=device, dtype=dtype), W_head.to(device=device, dtype=dtype), unigram_logp.to(device=device)
