import argparse
import os
import time
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from tqdm import tqdm
from stream_data import get_multi_style_shards, stream_docs_from_shards


def stream_local_parquet_docs(parquet_path: str, start_doc: int = 0, max_docs: int | None = None):
    pf = pq.ParquetFile(parquet_path)
    doc_idx = 0
    yielded = 0
    for batch in pf.iter_batches(batch_size=1024, columns=["content"]):
        contents = batch.column("content").to_pylist()
        for text in contents:
            if not text or not isinstance(text, str):
                continue
            if doc_idx < start_doc:
                doc_idx += 1
                continue
            yield text
            yielded += 1
            doc_idx += 1
            if max_docs is not None and yielded >= max_docs:
                return


def train_tokenizer(doc_iter, out_path: str, vocab_size: int = 16384):
    print(f"[Tokenizer] Training {vocab_size} ByteLevel BPE...")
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

    tokenizer.train_from_iterator(doc_iter, trainer=trainer)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tokenizer.save(out_path)
    print(f"[Tokenizer] Saved to {out_path} in {time.time() - t0:.1f}s (vocab={tokenizer.get_vocab_size()})")
    return tokenizer


def encode_stream(doc_iter, tokenizer: Tokenizer, out_path: str, max_tokens: int, desc: str):
    eos_id = tokenizer.token_to_id("<|eos|>")
    assert eos_id == 0, f"Expected <|eos|> id 0, got {eos_id}"

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tokens_buf = []
    total_tokens = 0
    docs_used = 0
    batch_texts = []
    flush_threshold = 1_000_000

    t0 = time.time()
    pbar = tqdm(total=max_tokens, desc=desc, unit="tok", unit_scale=True)

    with open(out_path, "wb") as f_out:
        def flush_buf():
            if tokens_buf:
                np.array(tokens_buf, dtype=np.uint16).tofile(f_out)
                tokens_buf.clear()

        for text in doc_iter:
            batch_texts.append(text)
            if len(batch_texts) >= 256:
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
                    docs_used += 1
                    added = len(doc_toks)
                    total_tokens += added
                    pbar.update(added)
                    if total_tokens >= max_tokens:
                        break
                batch_texts.clear()
                if len(tokens_buf) >= flush_threshold:
                    flush_buf()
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
                docs_used += 1
                added = len(doc_toks)
                total_tokens += added
                pbar.update(added)
                if total_tokens >= max_tokens:
                    break

        flush_buf()

    pbar.close()
    print(f"[{desc}] Saved {total_tokens:,} tokens from {docs_used:,} docs to {out_path} in {time.time() - t0:.1f}s")
    return total_tokens, docs_used


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vocab_size", type=int, default=16384)
    parser.add_argument("--bpe_docs", type=int, default=100000)
    parser.add_argument("--val_docs", type=int, default=5000)
    parser.add_argument("--max_val_tokens", type=int, default=2_000_000)
    parser.add_argument("--max_stats_tokens", type=int, default=1_000_000_000)
    parser.add_argument("--local_parquet", type=str, default=None)
    parser.add_argument("--skip_stats_bin", action="store_true", help="Skip writing stats_train.bin (use streaming in build_stats.py)")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.local_parquet:
        print(f"[Source] Local parquet: {args.local_parquet}")
        bpe_iter = stream_local_parquet_docs(args.local_parquet, start_doc=args.val_docs, max_docs=args.bpe_docs)
        val_iter = stream_local_parquet_docs(args.local_parquet, start_doc=0, max_docs=args.val_docs)
        stats_iter = stream_local_parquet_docs(args.local_parquet, start_doc=args.val_docs, max_docs=None)
    else:
        val_shard, train_shards = get_multi_style_shards()
        print(f"[Shards] val_shard={val_shard} | train_shards={len(train_shards)} shards")
        bpe_iter = stream_docs_from_shards([val_shard], start_doc=args.val_docs, max_docs=args.bpe_docs)
        val_iter = stream_docs_from_shards([val_shard], start_doc=0, max_docs=args.val_docs)
        stats_iter = stream_docs_from_shards(train_shards, start_doc=0, max_docs=None, shuffle_seed=42)

    tok_path = "artifacts/tokenizer.json"
    if args.overwrite or not os.path.exists(tok_path):
        tokenizer = train_tokenizer(bpe_iter, tok_path, args.vocab_size)
    else:
        print(f"[Tokenizer] Loading existing {tok_path}")
        tokenizer = Tokenizer.from_file(tok_path)

    val_path = "artifacts/data/val.bin"
    if args.overwrite or not os.path.exists(val_path):
        encode_stream(val_iter, tokenizer, val_path, max_tokens=args.max_val_tokens, desc="Encode val")
    else:
        print(f"[val] Exists: {val_path}")

    if args.skip_stats_bin:
        print("[stats_train] Skipped (--skip_stats_bin)")
    else:
        stats_path = "artifacts/data/stats_train.bin"
        if args.overwrite or not os.path.exists(stats_path):
            encode_stream(stats_iter, tokenizer, stats_path, max_tokens=args.max_stats_tokens, desc="Encode stats_train")
        else:
            print(f"[stats_train] Exists: {stats_path}")


if __name__ == "__main__":
    main()
