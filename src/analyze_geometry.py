import argparse
import json
import math
import os
import numpy as np
import torch
import torch.nn.functional as F
from device_utils import get_device_info, mark_step
from stats_utils import load_stat_matrices


def effective_rank(S: torch.Tensor) -> float:
    s2 = S.float().pow(2)
    p = s2 / (s2.sum() + 1e-12)
    p = p[p > 1e-12]
    entropy = -(p * p.log()).sum().item()
    return float(math.exp(entropy))


def anisotropy(X: torch.Tensor, num_samples: int = 2000, seed: int = 42, device="cpu", backend: str = "cpu", matmul_dtype: torch.dtype = torch.float32) -> float:
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(X.shape[0], generator=g)[:num_samples]
    sub = F.normalize(X[idx].float(), dim=-1).to(device=device, dtype=matmul_dtype)
    sim = (sub @ sub.T).float()
    mark_step(backend)
    n = sim.shape[0]
    mean_cos = (sim.sum().item() - n) / (n * (n - 1))
    return float(mean_cos)


@torch.no_grad()
def zero_shot_bigram_ppl(
    E: torch.Tensor,
    W_head: torch.Tensor,
    unigram_logp: torch.Tensor,
    val_tokens: np.ndarray,
    device,
    backend: str,
    matmul_dtype: torch.dtype,
    num_tokens: int = 20_000,
    eos_id: int = 0,
):
    """Evaluate P(w_{t+1}|w_t) = softmax(tau * (E[w_t] @ W_head.T) + b) across temperatures."""
    tok = torch.from_numpy(val_tokens[: num_tokens + 1].astype(np.int64))
    src = tok[:-1]
    dst = tok[1:]
    mask = src != eos_id
    src = src[mask]
    dst = dst[mask]

    batch_size = 2048
    n_usable = (len(src) // batch_size) * batch_size
    src = src[:n_usable].to(device)
    dst = dst[:n_usable].to(device)

    E_dev = E.to(device=device, dtype=matmul_dtype)
    W_dev = W_head.to(device=device, dtype=matmul_dtype)
    b_dev = unigram_logp.to(device=device, dtype=matmul_dtype)

    # Unigram baseline PPL on same tokens
    unigram_ce = F.cross_entropy(b_dev.unsqueeze(0).expand(batch_size, -1), dst[:batch_size]).item()
    mark_step(backend)
    unigram_ppl = math.exp(unigram_ce)

    taus = [0.0, 0.0005, 0.001, 0.002, 0.003, 0.005, 0.008, 0.01, 0.02, 0.05]
    loss_sums = [0.0 for _ in taus]
    total_n = 0

    for i in range(0, n_usable, batch_size):
        s_b = src[i : i + batch_size]
        d_b = dst[i : i + batch_size]
        h = E_dev[s_b]
        dots = h @ W_dev.T  # compute once per batch on BF16 Tensor/MXU Cores
        batch_losses = [F.cross_entropy(tau * dots + b_dev, d_b, reduction="sum") for tau in taus]
        mark_step(backend)
        for ti, bl in enumerate(batch_losses):
            loss_sums[ti] += bl.item()
        total_n += batch_size

    best_ppl = float("inf")
    best_tau = 0.0
    for tau, lsum in zip(taus, loss_sums):
        ppl = math.exp(min(lsum / total_n, 50.0))
        if ppl < best_ppl:
            best_ppl = ppl
            best_tau = tau

    return unigram_ppl, best_ppl, best_tau


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--val_bin", type=str, default="artifacts/data/val.bin")
    parser.add_argument("--stats_dir", type=str, default="artifacts/stats")
    parser.add_argument("--out_json", type=str, default="artifacts/results/geometry.json")
    args = parser.parse_args()

    val_tokens = np.memmap(args.val_bin, dtype=np.uint16, mode="r")
    device, backend, matmul_dtype = get_device_info()
    print(f"Device={device}, backend={backend}, dtype={matmul_dtype}")
    methods = ["random_ortho", "spmi_svd", "multi_horizon_svd", "hellinger_svd", "cca_svd"]

    results = {}
    for name in methods:
        raw = torch.load(os.path.join(args.stats_dir, f"{name}.pt"), map_location="cpu", weights_only=True)
        erank = effective_rank(raw["S"])
        results[name] = {"effective_rank_S": erank}

        for alpha in [0.5, 0.0]:
            E, W_head, unigram_logp = load_stat_matrices(name, alpha=alpha, normalize="rms", stats_dir=args.stats_dir)
            aniso_E = anisotropy(E, device=device, backend=backend, matmul_dtype=matmul_dtype)
            aniso_W = anisotropy(W_head, device=device, backend=backend, matmul_dtype=matmul_dtype)
            uni_ppl, bigram_ppl, best_tau = zero_shot_bigram_ppl(
                E, W_head, unigram_logp, val_tokens, device=device, backend=backend, matmul_dtype=matmul_dtype
            )
            results[name][f"alpha_{alpha}"] = {
                "anisotropy_E": aniso_E,
                "anisotropy_W": aniso_W,
                "unigram_val_ppl": uni_ppl,
                "zero_shot_bigram_ppl": bigram_ppl,
                "best_tau": best_tau,
            }
            print(
                f"[{name:18s} | alpha={alpha}] erank={erank:7.1f} | "
                f"aniso_E={aniso_E:+.4f} | unigram_ppl={uni_ppl:8.1f} | "
                f"bigram_ppl={bigram_ppl:8.1f} (tau={best_tau})"
            )

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved geometry diagnostics to {args.out_json}")


if __name__ == "__main__":
    main()
