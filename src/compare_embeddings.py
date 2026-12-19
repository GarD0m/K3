import json
import math
import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from tokenizers import Tokenizer

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import LLMModel
from stats_utils import load_stat_matrices


FREQ_BUCKETS = [
    ("0-256 (Top)", 0, 256),
    ("256-1024 (High)", 256, 1024),
    ("1024-4096 (Mid)", 1024, 4096),
    ("4096-8192 (Low-Mid)", 4096, 8192),
    ("8192-16384 (Rare)", 8192, 16384),
]


def effective_rank(S: torch.Tensor) -> float:
    s2 = S.float().pow(2)
    p = s2 / (s2.sum() + 1e-12)
    p = p[p > 1e-12]
    return float(math.exp(-(p * p.log()).sum().item()))


def compute_anisotropy(X: torch.Tensor, num_samples: int = 2000, seed: int = 42, center: bool = False) -> float:
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(X.shape[0], generator=g)[:num_samples]
    sub = X[idx].float()
    if center:
        sub = sub - X.float().mean(dim=0, keepdim=True)
    sub = F.normalize(sub, dim=-1)
    sim = sub @ sub.T
    n = sim.shape[0]
    return float((sim.sum().item() - n) / (n * (n - 1)))


def geometry_stats(
    X: torch.Tensor,
    unigram_logp: torch.Tensor,
    rank_of_token: np.ndarray,
    sorted_idx: np.ndarray,
) -> dict:
    Xf = X.float()
    norms = Xf.norm(dim=-1)
    rms = float(Xf.pow(2).mean().sqrt().item())
    mean_vec = Xf.mean(dim=0)
    mean_vec_norm_ratio = float(mean_vec.norm().item() / (norms.mean().item() + 1e-12))

    norms_np = norms.numpy()
    logp_np = unigram_logp.float().numpy()
    p_corr, p_pval = pearsonr(logp_np, norms_np)
    s_corr, s_pval = spearmanr(logp_np, norms_np)

    bucket_norms = {}
    for bname, lo, hi in FREQ_BUCKETS:
        idx = sorted_idx[lo:hi]
        bn = norms_np[idx]
        bucket_norms[bname] = {
            "mean": float(bn.mean()),
            "std": float(bn.std()),
            "median": float(np.median(bn)),
        }

    return {
        "shape": list(Xf.shape),
        "global_rms": rms,
        "row_norm": {
            "mean": float(norms.mean().item()),
            "std": float(norms.std().item()),
            "cv": float(norms.std().item() / (norms.mean().item() + 1e-12)),
            "min": float(norms.min().item()),
            "p10": float(torch.quantile(norms, 0.10).item()),
            "p50": float(torch.quantile(norms, 0.50).item()),
            "p90": float(torch.quantile(norms, 0.90).item()),
            "max": float(norms.max().item()),
        },
        "mean_vec_norm_ratio": mean_vec_norm_ratio,
        "anisotropy_raw": compute_anisotropy(Xf, center=False),
        "anisotropy_centered": compute_anisotropy(Xf, center=True),
        "norm_freq_corr": {
            "pearson_r": float(p_corr),
            "pearson_p": float(p_pval),
            "spearman_rho": float(s_corr),
            "spearman_p": float(s_pval),
        },
        "bucket_row_norms": bucket_norms,
    }


def spectral_stats(X: torch.Tensor) -> tuple[dict, torch.Tensor, torch.Tensor]:
    Xf = X.float()
    _, S_raw, Vh_raw = torch.linalg.svd(Xf, full_matrices=False)
    Xc = Xf - Xf.mean(dim=0, keepdim=True)
    _, S_cen, _ = torch.linalg.svd(Xc, full_matrices=False)

    s2 = S_raw.pow(2)
    total_e = float(s2.sum().item())
    cum_e = torch.cumsum(s2, dim=0) / (total_e + 1e-12)

    s2c = S_cen.pow(2)
    total_ec = float(s2c.sum().item())
    cum_ec = torch.cumsum(s2c, dim=0) / (total_ec + 1e-12)

    ks = [1, 10, 50, 100, 256, 512]
    info = {
        "effective_rank_raw": effective_rank(S_raw),
        "effective_rank_centered": effective_rank(S_cen),
        "top_singular_values_raw": [float(v) for v in S_raw[:10].tolist()],
        "cum_energy_raw": {str(k): float(cum_e[min(k - 1, len(cum_e) - 1)].item()) for k in ks},
        "cum_energy_centered": {str(k): float(cum_ec[min(k - 1, len(cum_ec) - 1)].item()) for k in ks},
    }
    return info, S_raw, Vh_raw


def projection_spectrum_alignment(
    E: torch.Tensor,
    S_E: torch.Tensor,
    Vh_E: torch.Tensor,
    proj_weight: torch.Tensor,
) -> dict:
    """Measure how much of E's singular spectrum is captured by proj_weight (shape: 512 x 1024)."""
    Ef = E.float()
    P = proj_weight.float()  # (512, 1024)
    E_proj = Ef @ P.T        # (16384, 512)
    _, S_proj, _ = torch.linalg.svd(E_proj, full_matrices=False)

    # Energy of E_proj along E's right singular vectors Vh_E (1024 x 1024)
    # E_proj = U_E @ diag(S_E) @ (Vh_E @ P.T)
    # Squared Frobenius norm along mode k is S_E[k]^2 * ||(Vh_E @ P.T)[k]||^2
    M = Vh_E @ P.T  # (1024, 512)
    mode_energy_proj = (S_E.pow(2)) * M.pow(2).sum(dim=1)
    total_proj_energy = float(mode_energy_proj.sum().item())
    cum_proj = torch.cumsum(mode_energy_proj, dim=0) / (total_proj_energy + 1e-12)

    # Subspace energy capture: fraction of E's variance captured by row-space of P
    _, _, Vh_P = torch.linalg.svd(P, full_matrices=False)  # Vh_P: (512, 1024)
    E_in_subspace = Ef @ Vh_P.T
    subspace_capture_ratio = float(E_in_subspace.pow(2).sum().item() / (Ef.pow(2).sum().item() + 1e-12))

    return {
        "projected_effective_rank": effective_rank(S_proj),
        "subspace_variance_capture_ratio": subspace_capture_ratio,
        "proj_energy_in_E_top_modes": {
            str(k): float(cum_proj[k - 1].item()) for k in [10, 50, 100, 256, 512]
        },
    }


def linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    Xf = X.float()
    Yf = Y.float()
    Xf = Xf - Xf.mean(dim=0, keepdim=True)
    Yf = Yf - Yf.mean(dim=0, keepdim=True)
    # ||Y^T X||_F^2 / (||X^T X||_F * ||Y^T Y||_F)
    num = (Yf.T @ Xf).pow(2).sum().item()
    denom_x = (Xf.T @ Xf).pow(2).sum().sqrt().item()
    denom_y = (Yf.T @ Yf).pow(2).sum().sqrt().item()
    return float(num / (denom_x * denom_y + 1e-12))


def compute_rsa(X: torch.Tensor, Y: torch.Tensor, idx: np.ndarray) -> float:
    Xn = F.normalize(X[idx].float(), dim=-1)
    Yn = F.normalize(Y[idx].float(), dim=-1)
    sx = (Xn @ Xn.T).numpy()
    sy = (Yn @ Yn.T).numpy()
    tri = np.triu_indices(len(idx), k=1)
    rho, _ = spearmanr(sx[tri], sy[tri])
    return float(rho)


def procrustes_and_ridge(
    X: torch.Tensor,
    Y: torch.Tensor,
    rank_of_token: np.ndarray,
    seed: int = 42,
    ridge_alpha: float = 1.0,
) -> dict:
    Xn = F.normalize(X.float(), dim=-1)
    Yn = F.normalize(Y.float(), dim=-1)
    n = Xn.shape[0]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    split = int(0.8 * n)
    tr, te = perm[:split], perm[split:]

    X_tr, Y_tr = Xn[tr], Yn[tr]
    X_te, Y_te = Xn[te], Yn[te]

    # Orthogonal Procrustes: min ||X_tr @ Q - Y_tr||_F
    U, _, Vt = torch.linalg.svd(X_tr.T @ Y_tr, full_matrices=False)
    Q = U @ Vt
    Y_pred_proc = X_te @ Q
    cos_proc = F.cosine_similarity(Y_pred_proc, Y_te, dim=-1)
    ss_res_p = (Y_te - Y_pred_proc).pow(2).sum().item()
    ss_tot = (Y_te - Y_te.mean(dim=0, keepdim=True)).pow(2).sum().item()
    r2_proc = 1.0 - ss_res_p / (ss_tot + 1e-12)

    # Ridge regression: W = (X^T X + alpha I)^-1 X^T Y
    d = X_tr.shape[1]
    XtX = X_tr.T @ X_tr + ridge_alpha * torch.eye(d)
    W_ridge = torch.linalg.solve(XtX, X_tr.T @ Y_tr)
    Y_pred_ridge = X_te @ W_ridge
    cos_ridge = F.cosine_similarity(Y_pred_ridge, Y_te, dim=-1)
    ss_res_r = (Y_te - Y_pred_ridge).pow(2).sum().item()
    r2_ridge = 1.0 - ss_res_r / (ss_tot + 1e-12)

    te_ranks = rank_of_token[te]
    cos_proc_np = cos_proc.numpy()
    cos_ridge_np = cos_ridge.numpy()
    bucket_res = {}
    for bname, lo, hi in FREQ_BUCKETS:
        m = (te_ranks >= lo) & (te_ranks < hi)
        bucket_res[bname] = {
            "n_test": int(m.sum()),
            "procrustes_cos": float(cos_proc_np[m].mean()) if m.any() else 0.0,
            "ridge_cos": float(cos_ridge_np[m].mean()) if m.any() else 0.0,
        }

    return {
        "procrustes_test_cos_mean": float(cos_proc.mean().item()),
        "procrustes_test_r2": float(r2_proc),
        "ridge_test_cos_mean": float(cos_ridge.mean().item()),
        "ridge_test_r2": float(r2_ridge),
        "by_freq_bucket": bucket_res,
    }


def knn_overlap(
    X: torch.Tensor,
    Y: torch.Tensor,
    rank_of_token: np.ndarray,
    device: torch.device,
    ks: tuple[int, ...] = (10, 50),
    batch_size: int = 1024,
) -> tuple[dict, torch.Tensor, torch.Tensor]:
    Xn = F.normalize(X.float(), dim=-1).to(device)
    Yn = F.normalize(Y.float(), dim=-1).to(device)
    n = Xn.shape[0]
    max_k = max(ks)

    nn_X = torch.empty((n, max_k), dtype=torch.long)
    nn_Y = torch.empty((n, max_k), dtype=torch.long)

    for i in range(0, n, batch_size):
        j = min(i + batch_size, n)
        sim_x = Xn[i:j] @ Xn.T
        sim_y = Yn[i:j] @ Yn.T
        # Exclude self
        rows = torch.arange(j - i, device=device)
        cols = torch.arange(i, j, device=device)
        sim_x[rows, cols] = -1e9
        sim_y[rows, cols] = -1e9
        nn_X[i:j] = torch.topk(sim_x, k=max_k, dim=-1).indices.cpu()
        nn_Y[i:j] = torch.topk(sim_y, k=max_k, dim=-1).indices.cpu()

    nn_X_np = nn_X.numpy()
    nn_Y_np = nn_Y.numpy()

    recalls = {}
    for k in ks:
        overlaps = np.empty(n, dtype=np.float32)
        for idx in range(n):
            overlaps[idx] = len(set(nn_X_np[idx, :k]).intersection(nn_Y_np[idx, :k])) / float(k)
        by_bucket = {}
        for bname, lo, hi in FREQ_BUCKETS:
            m = (rank_of_token >= lo) & (rank_of_token < hi)
            by_bucket[bname] = float(overlaps[m].mean())
        recalls[f"recall@{k}"] = {
            "overall": float(overlaps.mean()),
            "by_freq_bucket": by_bucket,
        }

    return recalls, nn_X, nn_Y


def select_representative_tokens(tokenizer: Tokenizer, sorted_idx: np.ndarray) -> list[tuple[int, str, str]]:
    """Pick ~12 representative tokens across frequency tiers."""
    vocab = tokenizer.get_vocab()
    # Candidate strings across categories
    candidates = [
        ("the", "Top function word"),
        ("Ġthe", "Top function word"),
        ("and", "Top conjunction"),
        ("Ġand", "Top conjunction"),
        ("Ġin", "Top preposition"),
        ("Ġis", "Top verb"),
        (",", "Top punctuation"),
        (".", "Top punctuation"),
        ("Ġ2020", "Year / number"),
        ("Ġ10", "Number"),
        ("Ġgovernment", "High-freq noun"),
        ("Ġcomputer", "Mid-freq noun"),
        ("Ġscience", "Mid-freq noun"),
        ("Ġhowever", "Discourse connective"),
        ("Ġalgorithm", "Tech / domain noun"),
        ("Ġquickly", "Adverb"),
        ("Ġbeautiful", "Adjective"),
        ("Ġrunning", "Verb (-ing)"),
    ]
    rank_lookup = np.empty(len(sorted_idx), dtype=np.int64)
    rank_lookup[sorted_idx] = np.arange(len(sorted_idx))

    picked = []
    seen_ids = set()
    for tok_str, desc in candidates:
        tid = vocab.get(tok_str)
        if tid is not None and tid not in seen_ids:
            seen_ids.add(tid)
            picked.append((tid, tok_str, f"{desc} (rank {int(rank_lookup[tid])})"))
        if len(picked) >= 12:
            break
    return picked


@torch.no_grad()
def val_loss_by_freq_bucket(
    ckpt_e2e: dict,
    ckpt_gram: dict,
    E_gram: torch.Tensor,
    unigram_logp: torch.Tensor,
    val_bin_path: str,
    rank_of_token: np.ndarray,
    device: torch.device,
    logit_scale_gram: float,
) -> dict:
    val_data = np.memmap(val_bin_path, dtype=np.uint16, mode="r")
    seq_len = 1024
    n_seqs = 32 if device.type == "cuda" else 8
    eval_bs = 8 if device.type == "cuda" else 2
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    stride = (len(val_data) - seq_len - 1) // n_seqs
    xs, ys = [], []
    for s in range(n_seqs):
        pos = s * stride
        xs.append(val_data[pos : pos + seq_len])
        ys.append(val_data[pos + 1 : pos + 1 + seq_len])
    X = torch.from_numpy(np.stack(xs).astype(np.int64))
    Y = torch.from_numpy(np.stack(ys).astype(np.int64))

    def build_and_eval(is_gram: bool) -> np.ndarray:
        if not is_gram:
            model = LLMModel(
                vocab_size=16384,
                d_io=1024,
                d_inner=512,
                n_layers=8,
                n_heads=8,
                n_kv_heads=2,
                d_ff=1280,
                max_seq_len=seq_len,
                freeze_emb=False,
                freeze_head=False,
                tied=True,
            )
            model.load_state_dict(ckpt_e2e["model_state"], strict=True)
        else:
            scaled_E = E_gram * logit_scale_gram
            model = LLMModel(
                vocab_size=16384,
                d_io=1024,
                d_inner=512,
                n_layers=8,
                n_heads=8,
                n_kv_heads=2,
                d_ff=1280,
                max_seq_len=seq_len,
                init_E=scaled_E,
                init_W_head=scaled_E,
                unigram_logp=unigram_logp,
                freeze_emb=True,
                freeze_head=True,
                tied=True,
            )
            model.load_state_dict(ckpt_gram["model_state"], strict=False)

        model = model.to(device=device, dtype=amp_dtype).eval()
        losses = []
        for i in range(0, n_seqs, eval_bs):
            xb = X[i : i + eval_bs].to(device)
            yb = Y[i : i + eval_bs].to(device)
            logits, _ = model(xb, targets=None)
            ce = F.cross_entropy(
                logits.float().view(-1, logits.size(-1)),
                yb.view(-1),
                reduction="none",
            )
            losses.append(ce.cpu().numpy())
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return np.concatenate(losses, axis=0)

    loss_e2e = build_and_eval(is_gram=False)
    loss_gram = build_and_eval(is_gram=True)
    targets_np = Y.view(-1).numpy()
    target_ranks = rank_of_token[targets_np]

    by_bucket = {}
    total_tokens = len(targets_np)
    for bname, lo, hi in FREQ_BUCKETS:
        m = (target_ranks >= lo) & (target_ranks < hi)
        cnt = int(m.sum())
        me = float(loss_e2e[m].mean()) if cnt > 0 else 0.0
        mg = float(loss_gram[m].mean()) if cnt > 0 else 0.0
        by_bucket[bname] = {
            "count": cnt,
            "share": float(cnt / total_tokens),
            "e2e_ce": me,
            "gram_ce": mg,
            "gap_gram_minus_e2e": mg - me,
        }

    mean_e2e = float(loss_e2e.mean())
    mean_gram = float(loss_gram.mean())
    return {
        "n_tokens_evaluated": int(total_tokens),
        "e2e_mean_ce": mean_e2e,
        "e2e_ppl": float(math.exp(mean_e2e)),
        "gram_mean_ce": mean_gram,
        "gram_ppl": float(math.exp(mean_gram)),
        "gap_mean_ce": float(mean_gram - mean_e2e),
        "by_target_freq_bucket": by_bucket,
    }


def make_plot(
    S_e2e_raw: torch.Tensor,
    S_e2e_cen: torch.Tensor,
    S_gram_raw: torch.Tensor,
    S_gram_cen: torch.Tensor,
    spec_e2e: dict,
    spec_gram: dict,
    E_e2e: torch.Tensor,
    E_gram: torch.Tensor,
    sorted_idx: np.ndarray,
    procrustes_res: dict,
    knn_res: dict,
    val_breakdown: dict,
    out_png: str,
):
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.0), dpi=150)

    # Panel 1: Normalized Singular Value Spectrum
    ax = axes[0, 0]
    x_sv = np.arange(1, len(S_e2e_raw) + 1)
    ax.plot(x_sv, (S_e2e_raw / S_e2e_raw[0]).numpy(), label=f"E2E Raw (erank={spec_e2e['effective_rank_raw']:.1f})", lw=1.8)
    ax.plot(x_sv, (S_e2e_cen / S_e2e_cen[0]).numpy(), "--", label=f"E2E Centered (erank={spec_e2e['effective_rank_centered']:.1f})", lw=1.5)
    ax.plot(x_sv, (S_gram_raw / S_gram_raw[0]).numpy(), label=f"Gram Raw (erank={spec_gram['effective_rank_raw']:.1f})", lw=1.8)
    ax.plot(x_sv, (S_gram_cen / S_gram_cen[0]).numpy(), "--", label=f"Gram Centered (erank={spec_gram['effective_rank_centered']:.1f})", lw=1.5)
    ax.set_yscale("log")
    ax.set_xlabel("Singular Value Index")
    ax.set_ylabel("Normalized Singular Value (s_i / s_1)")
    ax.set_title("Singular Value Spectrum (16384 x 1024)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    # Panel 2: Row L2 Norm vs Frequency Rank (binned mean +/- std, RMS=1 normalized)
    ax = axes[0, 1]
    e2e_n = (E_e2e.float() / (E_e2e.float().pow(2).mean().sqrt() + 1e-8)).norm(dim=-1).numpy()[sorted_idx]
    gram_n = (E_gram.float() / (E_gram.float().pow(2).mean().sqrt() + 1e-8)).norm(dim=-1).numpy()[sorted_idx]
    n_bins = 64
    bins = np.array_split(np.arange(len(sorted_idx)), n_bins)
    bx = np.array([b.mean() for b in bins])
    e2e_m = np.array([e2e_n[b].mean() for b in bins])
    e2e_s = np.array([e2e_n[b].std() for b in bins])
    gram_m = np.array([gram_n[b].mean() for b in bins])
    gram_s = np.array([gram_n[b].std() for b in bins])
    ax.plot(bx, e2e_m, label="E2E Tied (RMS=1)", lw=1.8)
    ax.fill_between(bx, e2e_m - e2e_s, e2e_m + e2e_s, alpha=0.2)
    ax.plot(bx, gram_m, label="Gram Bi-Multi SVD (RMS=1)", lw=1.8)
    ax.fill_between(bx, gram_m - gram_s, gram_m + gram_s, alpha=0.2)
    ax.set_xlabel("Token Frequency Rank (0 = Most Frequent)")
    ax.set_ylabel("Row L2 Norm (mean ± std)")
    ax.set_title("Row Norm vs. Token Frequency Rank")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)

    # Panel 3: Alignment Across Frequency Buckets
    ax = axes[1, 0]
    b_labels = [b[0].split(" ")[0] for b in FREQ_BUCKETS]
    b_keys = [b[0] for b in FREQ_BUCKETS]
    proc_vals = [procrustes_res["by_freq_bucket"][k]["procrustes_cos"] for k in b_keys]
    r10_vals = [knn_res["recall@10"]["by_freq_bucket"][k] for k in b_keys]
    r50_vals = [knn_res["recall@50"]["by_freq_bucket"][k] for k in b_keys]
    x_pos = np.arange(len(b_labels))
    w = 0.26
    ax.bar(x_pos - w, proc_vals, width=w, label="Procrustes Test Cos")
    ax.bar(x_pos, r10_vals, width=w, label="k-NN Recall@10")
    ax.bar(x_pos + w, r50_vals, width=w, label="k-NN Recall@50")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(b_labels, fontsize=9)
    ax.set_ylim(0, max(max(proc_vals), max(r50_vals)) * 1.25 + 0.05)
    ax.set_ylabel("Alignment / Overlap Score")
    ax.set_title("Geometric Alignment by Token Frequency Bucket")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8.5)

    # Panel 4: Validation CE Loss Gap by Target Frequency Bucket
    ax = axes[1, 1]
    gaps = [val_breakdown["by_target_freq_bucket"][k]["gap_gram_minus_e2e"] for k in b_keys]
    shares = [val_breakdown["by_target_freq_bucket"][k]["share"] * 100.0 for k in b_keys]
    colors = ["#d9534f" if g > 0 else "#5cb85c" for g in gaps]
    bars = ax.bar(x_pos, gaps, color=colors, width=0.55)
    ax.axhline(0.0, color="black", lw=0.9)
    for bar, g, sh in zip(bars, gaps, shares):
        y_txt = g + (0.008 if g >= 0 else -0.018)
        ax.text(bar.get_x() + bar.get_width() / 2, y_txt, f"{g:+.3f}\n({sh:.1f}%)", ha="center", va="bottom" if g >= 0 else "top", fontsize=8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(b_labels, fontsize=9)
    ax.set_ylabel("Val CE Gap (Gram Frozen - E2E) [nats]")
    ax.set_title("Validation Loss Gap by Target Frequency Bucket")
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin - 0.04, ymax + 0.05)
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.savefig(out_png)
    plt.close(fig)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running embedding comparison on device={device}")

    ckpt_e2e_path = (
        "artifacts/checkpoints/llm/e2e_final.pt"
        if os.path.exists("artifacts/checkpoints/llm/e2e_final.pt")
        else "artifacts/checkpoints/llm/e2e_tied_final.pt"
    )
    ckpt_gram_path = (
        "artifacts/checkpoints/llm/bi_multi_frz_final.pt"
        if os.path.exists("artifacts/checkpoints/llm/bi_multi_frz_final.pt")
        else "artifacts/checkpoints/llm/gram_bi_multi_spmi_svd_tied_frozen_final.pt"
    )
    ckpt_e2e = torch.load(ckpt_e2e_path, map_location="cpu", weights_only=True)
    ckpt_gram = torch.load(ckpt_gram_path, map_location="cpu", weights_only=True)

    E_e2e = ckpt_e2e["model_state"]["emb.weight"].float()
    in_proj_e2e = ckpt_e2e["model_state"]["backbone.in_proj.weight"].float()
    out_proj_e2e = ckpt_e2e["model_state"]["backbone.out_proj.weight"].float()

    E_gram, _, unigram_logp = load_stat_matrices("bi_multi", alpha=0.5, normalize="rms")
    E_gram = E_gram.float()
    in_proj_gram = ckpt_gram["model_state"]["backbone.in_proj.weight"].float()
    out_proj_gram = ckpt_gram["model_state"]["backbone.out_proj.weight"].float()
    logit_scale_gram = (
        float(ckpt_gram["model_state"]["logit_scale"].float().item())
        if "logit_scale" in ckpt_gram["model_state"]
        else 1.0 / math.sqrt(1024)
    )

    # Frequency ranking from unigram_logp (descending)
    sorted_idx = np.argsort(-unigram_logp.numpy())
    rank_of_token = np.empty(len(sorted_idx), dtype=np.int64)
    rank_of_token[sorted_idx] = np.arange(len(sorted_idx))

    # Projected embeddings (16384 x 512)
    E_e2e_in = E_e2e @ in_proj_e2e.T
    E_e2e_out = E_e2e @ out_proj_e2e
    E_gram_in = E_gram @ in_proj_gram.T
    E_gram_out = E_gram @ out_proj_gram

    # 1. Geometry & Norm-Frequency Structure
    geom = {
        "logit_scale_gram_init": 1.0 / math.sqrt(1024),
        "logit_scale_gram_final": logit_scale_gram,
        "e2e_raw": geometry_stats(E_e2e, unigram_logp, rank_of_token, sorted_idx),
        "gram_raw": geometry_stats(E_gram, unigram_logp, rank_of_token, sorted_idx),
        "e2e_in_proj": geometry_stats(E_e2e_in, unigram_logp, rank_of_token, sorted_idx),
        "e2e_out_proj": geometry_stats(E_e2e_out, unigram_logp, rank_of_token, sorted_idx),
        "gram_in_proj": geometry_stats(E_gram_in, unigram_logp, rank_of_token, sorted_idx),
        "gram_out_proj": geometry_stats(E_gram_out, unigram_logp, rank_of_token, sorted_idx),
    }

    # 2. Spectral Structure
    spec_e2e, S_e2e_raw, Vh_e2e = spectral_stats(E_e2e)
    spec_gram, S_gram_raw, Vh_gram = spectral_stats(E_gram)
    _, S_e2e_cen, _ = spectral_stats(E_e2e - E_e2e.mean(dim=0, keepdim=True))
    _, S_gram_cen, _ = spectral_stats(E_gram - E_gram.mean(dim=0, keepdim=True))
    spectral = {
        "e2e_raw": spec_e2e,
        "gram_raw": spec_gram,
        "e2e_in_proj_alignment": projection_spectrum_alignment(E_e2e, S_e2e_raw, Vh_e2e, in_proj_e2e),
        "e2e_out_proj_alignment": projection_spectrum_alignment(E_e2e, S_e2e_raw, Vh_e2e, out_proj_e2e.T),
        "gram_in_proj_alignment": projection_spectrum_alignment(E_gram, S_gram_raw, Vh_gram, in_proj_gram),
        "gram_out_proj_alignment": projection_spectrum_alignment(E_gram, S_gram_raw, Vh_gram, out_proj_gram.T),
    }

    # 3. Global Alignment (CKA, RSA, Procrustes, Ridge)
    rng = np.random.default_rng(42)
    rand_2k = rng.choice(E_e2e.shape[0], size=2000, replace=False)
    top_2k = sorted_idx[:2000]
    cka_res = {
        "raw": linear_cka(E_e2e, E_gram),
        "row_normalized": linear_cka(F.normalize(E_e2e, dim=-1), F.normalize(E_gram, dim=-1)),
        "in_proj_space": linear_cka(E_e2e_in, E_gram_in),
        "out_proj_space": linear_cka(E_e2e_out, E_gram_out),
        "top_1000_freq": linear_cka(E_e2e[sorted_idx[:1000]], E_gram[sorted_idx[:1000]]),
        "mid_1000_4096_freq": linear_cka(E_e2e[sorted_idx[1000:4096]], E_gram[sorted_idx[1000:4096]]),
        "rare_4096_16384_freq": linear_cka(E_e2e[sorted_idx[4096:]], E_gram[sorted_idx[4096:]]),
    }
    rsa_res = {
        "random_2000_spearman": compute_rsa(E_e2e, E_gram, rand_2k),
        "top_2000_freq_spearman": compute_rsa(E_e2e, E_gram, top_2k),
    }
    proc_res = procrustes_and_ridge(E_gram, E_e2e, rank_of_token)

    # 4. Local Neighborhood Structure
    knn_res, nn_e2e, nn_gram = knn_overlap(E_e2e, E_gram, rank_of_token, device=device, ks=(10, 50))
    tokenizer = Tokenizer.from_file("artifacts/tokenizer.json")
    rep_tokens = select_representative_tokens(tokenizer, sorted_idx)
    qualitative_neighbors = []
    for tid, tok_str, desc in rep_tokens:
        e2e_nbrs = [tokenizer.id_to_token(int(i)) for i in nn_e2e[tid, :8].tolist()]
        gram_nbrs = [tokenizer.id_to_token(int(i)) for i in nn_gram[tid, :8].tolist()]
        qualitative_neighbors.append({
            "token_id": int(tid),
            "token": tok_str,
            "desc": desc,
            "e2e_top8": e2e_nbrs,
            "gram_top8": gram_nbrs,
        })

    # 5. Validation Loss Gap Breakdown
    val_breakdown = val_loss_by_freq_bucket(
        ckpt_e2e=ckpt_e2e,
        ckpt_gram=ckpt_gram,
        E_gram=E_gram,
        unigram_logp=unigram_logp,
        val_bin_path="artifacts/data/val.bin",
        rank_of_token=rank_of_token,
        device=device,
        logit_scale_gram=logit_scale_gram,
    )

    out = {
        "geometry": geom,
        "spectral": spectral,
        "global_alignment": {
            "linear_cka": cka_res,
            "rsa": rsa_res,
            "linear_mapping_gram_to_e2e": proc_res,
        },
        "local_neighborhood": {
            "knn_overlap": knn_res,
            "qualitative_neighbors": qualitative_neighbors,
        },
        "val_loss_breakdown": val_breakdown,
    }

    out_json = "artifacts/results/embedding_comparison.json"
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    out_png = "artifacts/results/embedding_comparison.png"
    make_plot(
        S_e2e_raw=S_e2e_raw,
        S_e2e_cen=S_e2e_cen,
        S_gram_raw=S_gram_raw,
        S_gram_cen=S_gram_cen,
        spec_e2e=spec_e2e,
        spec_gram=spec_gram,
        E_e2e=E_e2e,
        E_gram=E_gram,
        sorted_idx=sorted_idx,
        procrustes_res=proc_res,
        knn_res=knn_res,
        val_breakdown=val_breakdown,
        out_png=out_png,
    )

    print(f"Saved {out_json} and {out_png}")
    print(f"E2E RMS={geom['e2e_raw']['global_rms']:.4f}, erank={spec_e2e['effective_rank_raw']:.1f}, aniso={geom['e2e_raw']['anisotropy_raw']:.4f}, norm_freq_rho={geom['e2e_raw']['norm_freq_corr']['spearman_rho']:.4f}")
    print(f"Gram RMS={geom['gram_raw']['global_rms']:.4f}, erank={spec_gram['effective_rank_raw']:.1f}, aniso={geom['gram_raw']['anisotropy_raw']:.4f}, norm_freq_rho={geom['gram_raw']['norm_freq_corr']['spearman_rho']:.4f}")
    print(f"CKA(raw)={cka_res['raw']:.4f}, CKA(norm)={cka_res['row_normalized']:.4f}, CKA(in_proj)={cka_res['in_proj_space']:.4f}, CKA(out_proj)={cka_res['out_proj_space']:.4f}")
    print(f"RSA(rand2k)={rsa_res['random_2000_spearman']:.4f}, RSA(top2k)={rsa_res['top_2000_freq_spearman']:.4f}")
    print(f"Procrustes cos={proc_res['procrustes_test_cos_mean']:.4f} (R2={proc_res['procrustes_test_r2']:.4f}), Ridge cos={proc_res['ridge_test_cos_mean']:.4f} (R2={proc_res['ridge_test_r2']:.4f})")
    print(f"kNN Recall@10={knn_res['recall@10']['overall']:.4f}, Recall@50={knn_res['recall@50']['overall']:.4f}")
    print(f"Val sanity check: E2E CE={val_breakdown['e2e_mean_ce']:.4f} (PPL={val_breakdown['e2e_ppl']:.2f}), Gram CE={val_breakdown['gram_mean_ce']:.4f} (PPL={val_breakdown['gram_ppl']:.2f})")


if __name__ == "__main__":
    main()
