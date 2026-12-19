import argparse
import os
import time
import numpy as np
import scipy.sparse as sp
import torch
from tokenizers import Tokenizer
from tqdm import tqdm
from methods import STAT_METHOD_NAMES
from stream_data import get_multi_style_shards, stream_docs_from_shards


def _accumulate_chunk_cooccurrence(
    tokens_chunk: np.ndarray,
    vocab_size: int,
    deltas: list[int],
    mats: dict[int, sp.csr_matrix],
    eos_id: int = 0,
):
    """Accumulate directed co-occurrence counts for one contiguous token chunk without crossing <|eos|>."""
    is_eos = (tokens_chunk == eos_id).astype(np.int32)
    eos_cumsum = np.concatenate([[0], np.cumsum(is_eos)])
    n = len(tokens_chunk)

    for d in deltas:
        if n <= d:
            continue
        src = tokens_chunk[: n - d]
        dst = tokens_chunk[d:]
        idx = np.arange(n - d)
        valid = (eos_cumsum[idx + d] - eos_cumsum[idx]) == 0
        s_v = src[valid]
        d_v = dst[valid]
        if len(s_v) == 0:
            continue
        coo = sp.coo_matrix(
            (np.ones(len(s_v), dtype=np.float64), (s_v, d_v)),
            shape=(vocab_size, vocab_size),
        )
        mats[d] = mats[d] + coo.tocsr()


def build_cooccurrence(tokens: np.ndarray, vocab_size: int, deltas: list[int], eos_id: int = 0, chunk_size: int = 2_000_000):
    """Build sparse directed co-occurrence matrices C^(delta) from a local memmap without crossing <|eos|>."""
    print(f"[Cooc] Counting unigrams & co-occurrences for deltas={deltas} on {len(tokens):,} tokens...")
    t0 = time.time()
    unigram = np.bincount(tokens, minlength=vocab_size).astype(np.float64)
    mats = {d: sp.csr_matrix((vocab_size, vocab_size), dtype=np.float64) for d in deltas}

    n = len(tokens)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        _accumulate_chunk_cooccurrence(tokens[start:end], vocab_size, deltas, mats, eos_id=eos_id)

    print(f"[Cooc] Done in {time.time() - t0:.1f}s. nnz(d=1)={mats[deltas[0]].nnz:,}")
    return unigram, mats


def build_cooccurrence_streaming(
    shards: list[str],
    tokenizer_path: str,
    vocab_size: int,
    deltas: list[int],
    max_tokens: int = 1_000_000_000,
    eos_id: int = 0,
    chunk_tokens: int = 2_000_000,
):
    """Stream documents directly from HuggingFace shards and accumulate sparse co-occurrence counts."""
    tokenizer = Tokenizer.from_file(tokenizer_path)
    tok_vocab = tokenizer.get_vocab_size()
    assert tok_vocab == vocab_size, f"Tokenizer vocab ({tok_vocab}) != --vocab_size ({vocab_size})"
    assert tokenizer.token_to_id("<|eos|>") == eos_id, "Expected <|eos|> id == 0"

    print(f"[Cooc-Stream] Streaming up to {max_tokens:,} tokens (vocab={vocab_size}, deltas={deltas})...")
    t0 = time.time()
    unigram = np.zeros(vocab_size, dtype=np.float64)
    mats = {d: sp.csr_matrix((vocab_size, vocab_size), dtype=np.float64) for d in deltas}

    doc_iter = stream_docs_from_shards(shards, start_doc=0, max_docs=None, shuffle_seed=42, infinite=False)
    batch_texts = []
    tokens_buf = []
    total_tokens = 0
    pbar = tqdm(total=max_tokens, desc="Stream Cooc", unit="tok", unit_scale=True)

    def flush_chunk(final: bool = False):
        if not tokens_buf:
            return
        arr = np.array(tokens_buf, dtype=np.uint16)
        tokens_buf.clear()
        unigram[:] += np.bincount(arr, minlength=vocab_size)
        _accumulate_chunk_cooccurrence(arr, vocab_size, deltas, mats, eos_id=eos_id)
        if not final and len(arr) > max(deltas):
            # Keep tail overlap so boundary co-occurrences across chunks are minimal
            pass

    for text in doc_iter:
        batch_texts.append(text)
        if len(batch_texts) >= 256:
            encodings = tokenizer.encode_batch(batch_texts)
            batch_texts.clear()
            for enc in encodings:
                ids = enc.ids
                if not ids:
                    continue
                remaining = max_tokens - total_tokens
                if remaining <= 0:
                    break
                doc_toks = ids + [eos_id]
                if len(doc_toks) > remaining:
                    doc_toks = doc_toks[:remaining]
                tokens_buf.extend(doc_toks)
                added = len(doc_toks)
                total_tokens += added
                pbar.update(added)
                if len(tokens_buf) >= chunk_tokens:
                    flush_chunk()
                if total_tokens >= max_tokens:
                    break
            if total_tokens >= max_tokens:
                break

    if batch_texts and total_tokens < max_tokens:
        encodings = tokenizer.encode_batch(batch_texts)
        for enc in encodings:
            ids = enc.ids
            if not ids:
                continue
            remaining = max_tokens - total_tokens
            if remaining <= 0:
                break
            doc_toks = ids + [eos_id]
            if len(doc_toks) > remaining:
                doc_toks = doc_toks[:remaining]
            tokens_buf.extend(doc_toks)
            added = len(doc_toks)
            total_tokens += added
            pbar.update(added)
            if total_tokens >= max_tokens:
                break

    flush_chunk(final=True)
    pbar.close()
    print(f"[Cooc-Stream] Done {total_tokens:,} tokens in {time.time() - t0:.1f}s. nnz(d=1)={mats[deltas[0]].nnz:,}")
    return unigram, mats


def randomized_svd_csr(mat: sp.csr_matrix, rank: int = 1024, oversample: int = 32, n_iter: int = 2, seed: int = 42):
    """Fast float32 Randomized Truncated SVD for sparse CSR matrix using GPU/CPU QR + small SVD."""
    t0 = time.time()
    n_rows, n_cols = mat.shape
    k = rank + oversample
    rng = np.random.default_rng(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    mat_f32 = mat.astype(np.float32)
    mat_T_f32 = mat_f32.T.tocsr()

    Omega = rng.standard_normal((n_cols, k), dtype=np.float32)
    Y = mat_f32 @ Omega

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
    B_cpu = (mat_T_f32 @ Q_cpu).T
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
    return sp.coo_matrix((pmi[pos_mask], (r[pos_mask], c[pos_mask])), shape=mat.shape, dtype=np.float32).tocsr()


def save_stat(out_dir: str, name: str, U: torch.Tensor, S: torch.Tensor, V: torch.Tensor, unigram_logp: torch.Tensor):
    assert torch.isfinite(U).all() and torch.isfinite(S).all() and torch.isfinite(V).all(), f"Non-finite values in {name}"
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}.pt")
    torch.save({"U": U, "S": S, "V": V, "unigram_logp": unigram_logp}, path)
    print(f"[Saved] {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_bin", type=str, default=None, help="Optional local uint16 bin; if omitted/missing, streams 1B tokens from HF")
    parser.add_argument("--tokenizer", type=str, default="artifacts/tokenizer.json")
    parser.add_argument("--stream_tokens", type=int, default=1_000_000_000)
    parser.add_argument("--out_dir", type=str, default="artifacts/stats")
    parser.add_argument("--vocab_size", type=int, default=16384)
    parser.add_argument("--dim", type=int, default=1024)
    parser.add_argument("--only", nargs="*", default=None, help="Optional subset of methods to build")
    args = parser.parse_args()

    all_methods = STAT_METHOD_NAMES
    selected = args.only if args.only else all_methods
    unknown = set(selected) - set(all_methods)
    if unknown:
        raise ValueError(f"Unknown method(s) in --only: {sorted(unknown)}")

    deltas = [1, 2, 4, 8] if "bi_multi" in selected else [1]

    if args.train_bin and os.path.exists(args.train_bin):
        tokens = np.memmap(args.train_bin, dtype=np.uint16, mode="r")
        unigram, mats = build_cooccurrence(tokens, args.vocab_size, deltas=deltas)
    else:
        _, train_shards = get_multi_style_shards()
        unigram, mats = build_cooccurrence_streaming(
            train_shards,
            args.tokenizer,
            args.vocab_size,
            deltas=deltas,
            max_tokens=args.stream_tokens,
        )

    # Smoothed unigram log-probability
    probs = (unigram + 1.0) / (unigram.sum() + args.vocab_size)
    unigram_logp = torch.from_numpy(np.log(probs).astype(np.float32))

    # 1 & 2. fwd (U) and/or bwd (V) share the same 1-step SPMI SVD
    if "fwd" in selected or "bwd" in selected:
        print("\n[fwd / bwd] Building 1-step SPMI SVD...")
        M1 = spmi_transform(mats[1], beta=0.75, shift=1.0)
        U1, S1, V1 = randomized_svd_csr(M1, rank=args.dim)
        if "fwd" in selected:
            save_stat(args.out_dir, "fwd", U1, S1, U1, unigram_logp)
        if "bwd" in selected:
            save_stat(args.out_dir, "bwd", V1, S1, V1, unigram_logp)

    # 3. bi: 1-step Bidirectional Gram ([M_1, M_1_bwd])
    if "bi" in selected:
        print("\n[bi] Building 1-step Bidirectional Gram SPMI...")
        M1_fwd = spmi_transform(mats[1], beta=0.75, shift=1.0)
        M1_bwd = spmi_transform(mats[1].T.tocsr(), beta=0.75, shift=1.0)
        M1_bi = sp.hstack([M1_fwd, M1_bwd], format="csr")
        U, S, _ = randomized_svd_csr(M1_bi, rank=args.dim)
        save_stat(args.out_dir, "bi", U, S, U, unigram_logp)

    # 4. bi_multi: Multi-Horizon Bidirectional Gram ([M_multi, M_multi_bwd])
    if "bi_multi" in selected:
        print("\n[bi_multi] Building Multi-Horizon Bidirectional Gram SPMI...")
        C_m = mats[1] + 0.5 * mats[2] + 0.25 * mats[4] + 0.125 * mats[8]
        Mm_fwd = spmi_transform(C_m, beta=0.75, shift=1.0)
        Mm_bwd = spmi_transform(C_m.T.tocsr(), beta=0.75, shift=1.0)
        Mm_bi = sp.hstack([Mm_fwd, Mm_bwd], format="csr")
        U, S, _ = randomized_svd_csr(Mm_bi, rank=args.dim)
        save_stat(args.out_dir, "bi_multi", U, S, U, unigram_logp)

    print(f"\nBuilt statistical matrices: {selected}")


if __name__ == "__main__":
    main()
