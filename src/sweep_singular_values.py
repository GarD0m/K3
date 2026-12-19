import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_embeddings import (
    compute_anisotropy,
    effective_rank,
    knn_overlap,
    linear_cka,
    procrustes_and_ridge,
)


def apply_row_norm(E: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "none":
        out = E
    elif mode == "p0.5":
        norms = E.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        out = E / norms.sqrt()
    elif mode == "full":
        norms = E.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        out = E / norms
    else:
        raise ValueError(f"Unknown row_norm mode: {mode}")
    return out / (out.pow(2).mean().sqrt() + 1e-8)


def apply_e2e_freq_profile(
    E: torch.Tensor,
    E_e2e: torch.Tensor,
    sorted_idx: np.ndarray,
    n_bins: int = 64,
) -> torch.Tensor:
    e2e_rms = E_e2e / (E_e2e.pow(2).mean().sqrt() + 1e-8)
    e2e_norms = e2e_rms.norm(dim=-1).numpy()
    target_norms = np.ones(E.shape[0], dtype=np.float32)
    for b in np.array_split(sorted_idx, n_bins):
        target_norms[b] = float(e2e_norms[b].mean())
    cur_norms = E.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    out = (E / cur_norms) * torch.from_numpy(target_norms).unsqueeze(1)
    return out / (out.pow(2).mean().sqrt() + 1e-8)


def eval_candidate(
    name: str,
    E_cand: torch.Tensor,
    E_e2e: torch.Tensor,
    unigram_logp: torch.Tensor,
    sorted_idx: np.ndarray,
    rank_of_token: np.ndarray,
    device: torch.device,
) -> dict:
    # Spectral stats (on CUDA if available for speed)
    Ed = E_cand.to(device)
    S_raw = torch.linalg.svdvals(Ed).cpu()
    S_cen = torch.linalg.svdvals(Ed - Ed.mean(dim=0, keepdim=True)).cpu()
    s2 = S_raw.pow(2)
    top512_energy = float((s2[:512].sum() / (s2.sum() + 1e-12)).item())

    # Row-norm & anisotropy stats
    norms = E_cand.norm(dim=-1).numpy()
    logp_np = unigram_logp.numpy()
    norm_freq_rho, _ = spearmanr(logp_np, norms)
    top_norm = float(norms[sorted_idx[:256]].mean())
    rare_norm = float(norms[sorted_idx[8192:]].mean())
    rare_vs_top = rare_norm / (top_norm + 1e-8)
    p05_norm = float(np.percentile(norms, 5))
    med_norm = float(np.median(norms))
    tail_p05_ratio = p05_norm / (med_norm + 1e-8)
    aniso_raw = compute_anisotropy(E_cand, center=False)

    # CKA (global, top1k, rare 4096-16384)
    cka_raw = linear_cka(E_cand, E_e2e)
    cka_top1k = linear_cka(E_cand[sorted_idx[:1000]], E_e2e[sorted_idx[:1000]])
    cka_rare = linear_cka(E_cand[sorted_idx[4096:]], E_e2e[sorted_idx[4096:]])

    # Procrustes & Ridge
    proc = procrustes_and_ridge(E_cand, E_e2e, rank_of_token, seed=42, ridge_alpha=1.0)

    # k-NN Recall@10
    knn_res, _, _ = knn_overlap(E_cand, E_e2e, rank_of_token, device=device, ks=(10,))

    return {
        "name": name,
        "erank_raw": effective_rank(S_raw),
        "erank_centered": effective_rank(S_cen),
        "top512_energy_raw": top512_energy,
        "anisotropy_raw": aniso_raw,
        "norm_freq_spearman": float(norm_freq_rho),
        "rare_vs_top_norm_ratio": float(rare_vs_top),
        "tail_p05_vs_median_ratio": float(tail_p05_ratio),
        "cka_raw": cka_raw,
        "cka_top1k": cka_top1k,
        "cka_rare": cka_rare,
        "procrustes_test_cos": proc["procrustes_test_cos_mean"],
        "ridge_test_cos": proc["ridge_test_cos_mean"],
        "knn_recall10_overall": knn_res["recall@10"]["overall"],
        "knn_recall10_rare": knn_res["recall@10"]["by_freq_bucket"]["8192-16384 (Rare)"],
    }


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running singular value sweep on device={device}")

    ckpt_e2e = torch.load("artifacts/checkpoints/llm/e2e_tied_final.pt", map_location="cpu", weights_only=True)
    E_e2e = ckpt_e2e["model_state"]["emb.weight"].float()
    E_e2e_cen = E_e2e.to(device) - E_e2e.to(device).mean(dim=0, keepdim=True)
    S_e2e_cen = torch.linalg.svdvals(E_e2e_cen).cpu()

    raw = torch.load("artifacts/stats/bi_multi.pt", map_location="cpu", weights_only=True)
    U = raw["U"].float()
    S = torch.clamp(raw["S"].float(), min=1e-12)
    unigram_logp = raw["unigram_logp"].float()

    sorted_idx = np.argsort(-unigram_logp.numpy())
    rank_of_token = np.empty(len(sorted_idx), dtype=np.int64)
    rank_of_token[sorted_idx] = np.arange(len(sorted_idx))

    candidates: list[tuple[str, torch.Tensor]] = []

    # 1. Power-law alpha sweep with row_norm="none"
    for alpha in [0.0, 0.25, 0.5, 0.7, 0.85, 1.0, 1.25]:
        E = apply_row_norm(U * (S ** alpha).unsqueeze(0), "none")
        candidates.append((f"alpha={alpha:.2f}_none", E))

    # 2. Selected alphas with p0.5 and full row_norm
    for alpha in [0.5, 0.7, 0.85, 1.0]:
        E_base = U * (S ** alpha).unsqueeze(0)
        for rn in ["p0.5", "full"]:
            candidates.append((f"alpha={alpha:.2f}_{rn}", apply_row_norm(E_base, rn)))

    # 3. Exact spectral match to e2e_tied centered spectrum
    E_spec = U * S_e2e_cen.unsqueeze(0)
    for rn in ["none", "p0.5", "full"]:
        candidates.append((f"e2e_spec_{rn}", apply_row_norm(E_spec, rn)))
    candidates.append(("e2e_spec_freqprof", apply_e2e_freq_profile(E_spec, E_e2e, sorted_idx)))

    results = []
    header = (
        f"{'Candidate':22s} | {'eRank':>6s} | {'Top512':>6s} | {'Rare/Top':>8s} | "
        f"{'p05/Med':>7s} | {'CKA':>6s} | {'CKA_r':>6s} | {'Proc':>6s} | {'Ridge':>6s} | {'R@10':>6s} | {'R@10_r':>6s}"
    )
    print("\n" + header)
    print("-" * len(header))

    for name, E_cand in candidates:
        res = eval_candidate(name, E_cand, E_e2e, unigram_logp, sorted_idx, rank_of_token, device)
        results.append(res)
        print(
            f"{res['name']:22s} | {res['erank_raw']:6.1f} | {res['top512_energy_raw']:6.3f} | "
            f"{res['rare_vs_top_norm_ratio']:8.3f} | {res['tail_p05_vs_median_ratio']:7.3f} | "
            f"{res['cka_raw']:6.4f} | {res['cka_rare']:6.4f} | {res['procrustes_test_cos']:6.4f} | "
            f"{res['ridge_test_cos']:6.4f} | {res['knn_recall10_overall']:6.4f} | {res['knn_recall10_rare']:6.4f}"
        )

    out_json = "artifacts/results/spectral_sweep.json"
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved {out_json} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
