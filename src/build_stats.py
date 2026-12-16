import argparse
import os
import time
import numpy as np
import scipy.sparse as sp
import torch


def build_cooccurrence(tokens: np.ndarray, vocab_size: int, deltas: list[int], eos_id: int = 0, chunk_size: int = 2_000_000):
    """Build sparse directed co-occurrence matrices C^(delta) without crossing <|eos|>."""
    print(f"[Cooc] Counting unigrams & co-occurrences for deltas={deltas} on {len(tokens):,} tokens...")
    t0 = time.time()
    unigram = np.bincount(tokens, minlength=vocab_size).astype(np.float64)

    # Precompute cumulative eos mask so we can test if any eos falls strictly inside (t, t+delta)
    # Also exclude pairs where src == eos_id or dst == eos_id?
    # Keeping eos as a valid boundary token or excluding crossing:
    # A pair (t, t+delta) crosses a document boundary if there is an eos_id at any k in [t, t+delta-1]
    # (if src is eos_id, it's the end of prev doc; if intermediate is eos_id, it crosses docs; if dst is eos_id, predicting eos is valid).
    is_eos = (tokens == eos_id).astype(np.int32)
    eos_cumsum = np.concatenate([[0], np.cumsum(is_eos)])

    mats = {d: sp.csr_matrix((vocab_size, vocab_size), dtype=np.float64) for d in deltas}

    n = len(tokens)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        for d in deltas:
            if end - start <= d:
                continue
            src = tokens[start : end - d]
            dst = tokens[start + d : end]
            # Crosses boundary iff eos appears in [t, t+d-1], i.e. eos_cumsum[t+d] - eos_cumsum[t] > 0
            idx = np.arange(start, end - d)
            crosses = (eos_cumsum[idx + d] - eos_cumsum[idx]) > 0
            valid = ~crosses
            s_v = src[valid]
            d_v = dst[valid]
            if len(s_v) == 0:
                continue
            coo = sp.coo_matrix(
                (np.ones(len(s_v), dtype=np.float64), (s_v, d_v)),
                shape=(vocab_size, vocab_size),
            )
            mats[d] = mats[d] + coo.tocsr()

    print(f"[Cooc] Done in {time.time() - t0:.1f}s. nnz(d=1)={mats[deltas[0]].nnz:,}")
    return unigram, mats


def randomized_svd_csr(mat: sp.csr_matrix, rank: int = 2048, oversample: int = 32, n_iter: int = 2, seed: int = 42):
    """Fast float32 Randomized Truncated SVD for sparse CSR matrix using GPU QR + small SVD."""
    t0 = time.time()
    n_rows, n_cols = mat.shape
    k = rank + oversample
    rng = np.random.default_rng(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    mat_f32 = mat.astype(np.float32)
    mat_T_f32 = mat_f32.T.tocsr()

    Omega = rng.standard_normal((n_cols, k), dtype=np.float32)
    Y = mat_f32 @ Omega  # (n_rows, k) CPU sparse-dense

    Q_t = torch.from_numpy(Y).to(device)
    Q_t, _ = torch.linalg.qr(Q_t, mode="reduced")

    for _ in range(n_iter):
        Q_cpu = Q_t.cpu().numpy()
        Z_cpu = mat_T_f32 @ Q_cpu
        Z_t = torch.from_numpy(Z_cpu).to(device)
        Z_t, _ = torch.linalg.qr(Z_t, mode="reduced")
        Y_cpu = mat_f32 @ Z_t.cpu().numpy()
        Q_t = torch.from_numpy(Y_cpu).to(device)
        Q_t, _ = torch.linalg.qr(Q_t, mode="reduced")

    Q_cpu = Q_t.cpu().numpy()
    B_cpu = (mat_T_f32 @ Q_cpu).T  # (k, n_cols) = Q^T @ mat
    B_t = torch.from_numpy(B_cpu).to(device)
    U_hat, S, Vh = torch.linalg.svd(B_t, full_matrices=False)
    U = (Q_t @ U_hat)[:, :rank].cpu()
    S = S[:rank].cpu()
    V = Vh[:rank, :].T.cpu()

    print(f"  [RSVD] rank={rank}, top5 S={S[:5].tolist()}, min S={S[-1].item():.4f}, time={time.time() - t0:.1f}s")
    return U.half(), S.float(), V.half()


def spmi_transform(mat: sp.csr_matrix, beta: float = 0.75, shift: float = 1.0) -> sp.csr_matrix:
    coo = mat.tocoo()
    row_sum = np.asarray(mat.sum(axis=1)).ravel()
    col_sum = np.asarray(mat.sum(axis=0)).ravel()
    col_smooth = np.power(np.maximum(col_sum, 0.0), beta)
    Z_beta = col_smooth.sum()

    r = coo.row
    c = coo.col
    v = coo.data

    denom = np.maximum(row_sum[r], 1e-12) * np.maximum(col_smooth[c], 1e-12)
    pmi = np.log((v * Z_beta) / denom) - np.log(shift)
    pos_mask = pmi > 0.0
    out = sp.coo_matrix((pmi[pos_mask], (r[pos_mask], c[pos_mask])), shape=mat.shape, dtype=np.float32).tocsr()
    return out


def hellinger_transform(mat: sp.csr_matrix, smooth: float = 1.0) -> sp.csr_matrix:
    coo = mat.tocoo()
    row_sum = np.asarray(mat.sum(axis=1)).ravel()
    val = np.sqrt(coo.data / (row_sum[coo.row] + smooth))
    return sp.coo_matrix((val, (coo.row, coo.col)), shape=mat.shape, dtype=np.float32).tocsr()


def cca_transform(mat: sp.csr_matrix, reg: float = 10.0) -> sp.csr_matrix:
    coo = mat.tocoo()
    row_sum = np.asarray(mat.sum(axis=1)).ravel()
    col_sum = np.asarray(mat.sum(axis=0)).ravel()
    val = coo.data / np.sqrt((row_sum[coo.row] + reg) * (col_sum[coo.col] + reg))
    return sp.coo_matrix((val, (coo.row, coo.col)), shape=mat.shape, dtype=np.float32).tocsr()


def save_stat(out_dir: str, name: str, U: torch.Tensor, S: torch.Tensor, V: torch.Tensor, unigram_logp: torch.Tensor):
    assert torch.isfinite(U).all() and torch.isfinite(S).all() and torch.isfinite(V).all(), f"Non-finite values in {name}"
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}.pt")
    torch.save({"U": U, "S": S, "V": V, "unigram_logp": unigram_logp}, path)
    print(f"[Saved] {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_bin", type=str, default="artifacts/data/stats_train.bin")
    parser.add_argument("--out_dir", type=str, default="artifacts/stats")
    parser.add_argument("--vocab_size", type=int, default=32768)
    parser.add_argument("--dim", type=int, default=2048)
    args = parser.parse_args()

    train_bin = args.train_bin if os.path.exists(args.train_bin) else "artifacts/data/train.bin"
    tokens = np.memmap(train_bin, dtype=np.uint16, mode="r")
    deltas = [1, 2, 4, 8]
    unigram, mats = build_cooccurrence(tokens, args.vocab_size, deltas=deltas)

    # Smoothed unigram log-probability
    probs = (unigram + 1.0) / (unigram.sum() + args.vocab_size)
    unigram_logp = torch.from_numpy(np.log(probs).astype(np.float32))

    # 1. spmi_svd (Scheme A)
    print("\n[1/5] Building spmi_svd...")
    M_spmi = spmi_transform(mats[1], beta=0.75, shift=1.0)
    U, S, V = randomized_svd_csr(M_spmi, rank=args.dim)
    save_stat(args.out_dir, "spmi_svd", U, S, V, unigram_logp)

    # 2. multi_horizon_svd (Scheme C)
    print("\n[2/5] Building multi_horizon_svd...")
    C_multi = mats[1] + 0.5 * mats[2] + 0.25 * mats[4] + 0.125 * mats[8]
    M_multi = spmi_transform(C_multi, beta=0.75, shift=1.0)
    U, S, V = randomized_svd_csr(M_multi, rank=args.dim)
    save_stat(args.out_dir, "multi_horizon_svd", U, S, V, unigram_logp)

    # 3. hellinger_svd (Scheme D)
    print("\n[3/5] Building hellinger_svd...")
    M_hell = hellinger_transform(mats[1], smooth=1.0)
    U, S, V = randomized_svd_csr(M_hell, rank=args.dim)
    save_stat(args.out_dir, "hellinger_svd", U, S, V, unigram_logp)

    # 4. cca_svd (Scheme B)
    print("\n[4/5] Building cca_svd...")
    M_cca = cca_transform(mats[1], reg=10.0)
    U, S, V = randomized_svd_csr(M_cca, rank=args.dim)
    save_stat(args.out_dir, "cca_svd", U, S, V, unigram_logp)

    # 5. random_ortho (Control Baseline)
    print("\n[5/5] Building random_ortho...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator(device=device).manual_seed(42)
    U_rand, _ = torch.linalg.qr(torch.randn(args.vocab_size, args.dim, generator=g, device=device), mode="reduced")
    V_rand, _ = torch.linalg.qr(torch.randn(args.vocab_size, args.dim, generator=g, device=device), mode="reduced")
    S_rand = torch.ones(args.dim, dtype=torch.float32)
    save_stat(args.out_dir, "random_ortho", U_rand.cpu().half(), S_rand, V_rand.cpu().half(), unigram_logp)

    print("\nAll 5 statistical matrices built successfully!")


if __name__ == "__main__":
    main()
