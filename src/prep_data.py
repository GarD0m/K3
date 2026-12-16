import argparse
import os
import time
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from tqdm import tqdm


def stream_parquet_docs(parquet_path: str, start_doc: int = 0, max_docs: int | None = None):
    pf = pq.ParquetFile(parquet_path)
    doc_idx = 0
    yielded = 0
    for batch in pf.iter_batches(batch_size=1024, columns=["content"]):
        contents = batch.column("content").to_pylist()
        for text in contents:
            if doc_idx < start_doc:
                doc_idx += 1
                continue
            if text and isinstance(text, str):
                yield text
                yielded += 1
                if max_docs is not None and yielded >= max_docs:
                    return
            doc_idx += 1


def train_tokenizer(parquet_path: str, out_path: str, vocab_size: int = 32768, num_docs: int = 50000):
    print(f"[Tokenizer] Training {vocab_size} ByteLevel BPE on {num_docs} train docs...")
    t0 = time.time()
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<|eos|>"],
        min_frequency=2,
        show_progress=True,
    )

    # Docs 5000 .. 5000+num_docs (strictly disjoint from val docs 0..4999)
    doc_iter = stream_parquet_docs(parquet_path, start_doc=5000, max_docs=num_docs)
    tokenizer.train_from_iterator(doc_iter, trainer=trainer)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tokenizer.save(out_path)
    print(f"[Tokenizer] Saved to {out_path} in {time.time() - t0:.1f}s (vocab={tokenizer.get_vocab_size()})")
    return tokenizer


def encode_split(
    parquet_path: str,
    tokenizer: Tokenizer,
    out_path: str,
    start_doc: int,
    max_docs: int | None,
    max_tokens: int,
    desc: str,
):
    eos_id = tokenizer.token_to_id("<|eos|>")
    assert eos_id == 0, f"Expected <|eos|> id 0, got {eos_id}"

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tokens_buf = []
    total_tokens = 0
    docs_used = 0
    batch_texts = []

    t0 = time.time()
    pbar = tqdm(total=max_tokens, desc=desc, unit="tok", unit_scale=True)

    for text in stream_parquet_docs(parquet_path, start_doc=start_doc, max_docs=max_docs):
        batch_texts.append(text)
        if len(batch_texts) >= 256:
            encodings = tokenizer.encode_batch(batch_texts)
            for enc in encodings:
                ids = enc.ids
                if not ids:
                    continue
                tokens_buf.extend(ids)
                tokens_buf.append(eos_id)
                docs_used += 1
                added = len(ids) + 1
                total_tokens += added
                pbar.update(added)
                if total_tokens >= max_tokens:
                    break
            batch_texts.clear()
            if total_tokens >= max_tokens:
                break

    if batch_texts and total_tokens < max_tokens:
        encodings = tokenizer.encode_batch(batch_texts)
        for enc in encodings:
            ids = enc.ids
            if not ids:
                continue
            tokens_buf.extend(ids)
            tokens_buf.append(eos_id)
            docs_used += 1
            added = len(ids) + 1
            total_tokens += added
            pbar.update(added)
            if total_tokens >= max_tokens:
                break

    pbar.close()
    arr = np.array(tokens_buf[:max_tokens], dtype=np.uint16)
    arr.tofile(out_path)
    print(f"[{desc}] Saved {len(arr):,} tokens from {docs_used:,} docs to {out_path} in {time.time() - t0:.1f}s")
    return len(arr), docs_used


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", type=str, default="part0.parquet")
    parser.add_argument("--vocab_size", type=int, default=32768)
    parser.add_argument("--bpe_docs", type=int, default=50000)
    parser.add_argument("--val_docs", type=int, default=5000)
    parser.add_argument("--max_val_tokens", type=int, default=2_000_000)
    parser.add_argument("--max_train_tokens", type=int, default=250_000_000)
    args = parser.parse_args()

    tok_path = "artifacts/tokenizer.json"
    if os.path.exists(tok_path):
        print(f"[Tokenizer] Loading existing {tok_path}")
        tokenizer = Tokenizer.from_file(tok_path)
    else:
        tokenizer = train_tokenizer(args.parquet, tok_path, args.vocab_size, args.bpe_docs)

    val_path = "artifacts/data/val.bin"
    if not os.path.exists(val_path):
        encode_split(
            args.parquet,
            tokenizer,
            val_path,
            start_doc=0,
            max_docs=args.val_docs,
            max_tokens=args.max_val_tokens,
            desc="Encode val",
        )
    else:
        print(f"[val] Exists: {val_path}")

    train_path = "artifacts/data/train.bin"
    if not os.path.exists(train_path):
        encode_split(
            args.parquet,
            tokenizer,
            train_path,
            start_doc=args.val_docs,
            max_docs=None,
            max_tokens=args.max_train_tokens,
            desc="Encode train",
        )
    else:
        print(f"[train] Exists: {train_path}")


if __name__ == "__main__":
    main()
