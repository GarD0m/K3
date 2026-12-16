import argparse
import os
import time
import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from tqdm import tqdm
from stream_data import get_multi_style_shards, stream_docs_from_shards


def train_tokenizer(val_shard: str, out_path: str, vocab_size: int = 32768, start_doc: int = 5000, num_docs: int = 50000):
    print(f"[Tokenizer] Streaming {num_docs} docs from {val_shard} to train {vocab_size} ByteLevel BPE...")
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

    doc_iter = stream_docs_from_shards([val_shard], start_doc=start_doc, max_docs=num_docs)
    tokenizer.train_from_iterator(doc_iter, trainer=trainer)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tokenizer.save(out_path)
    print(f"[Tokenizer] Saved to {out_path} in {time.time() - t0:.1f}s (vocab={tokenizer.get_vocab_size()})")
    return tokenizer


def encode_stream(
    shards: list[str],
    tokenizer: Tokenizer,
    out_path: str,
    start_doc: int,
    max_docs: int | None,
    max_tokens: int,
    desc: str,
    shuffle_seed: int | None = None,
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

    for text in stream_docs_from_shards(shards, start_doc=start_doc, max_docs=max_docs, shuffle_seed=shuffle_seed):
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
    parser.add_argument("--vocab_size", type=int, default=32768)
    parser.add_argument("--bpe_docs", type=int, default=50000)
    parser.add_argument("--val_docs", type=int, default=5000)
    parser.add_argument("--max_val_tokens", type=int, default=2_000_000)
    parser.add_argument("--max_stats_tokens", type=int, default=100_000_000)
    args = parser.parse_args()

    val_shard, train_shards = get_multi_style_shards()
    print(f"[Shards] val_shard={val_shard} | train_shards={len(train_shards)} shards")

    tok_path = "artifacts/tokenizer.json"
    if os.path.exists(tok_path):
        print(f"[Tokenizer] Loading existing {tok_path}")
        tokenizer = Tokenizer.from_file(tok_path)
    else:
        tokenizer = train_tokenizer(val_shard, tok_path, args.vocab_size, start_doc=args.val_docs, num_docs=args.bpe_docs)

    val_path = "artifacts/data/val.bin"
    if not os.path.exists(val_path):
        encode_stream(
            [val_shard],
            tokenizer,
            val_path,
            start_doc=0,
            max_docs=args.val_docs,
            max_tokens=args.max_val_tokens,
            desc="Stream val",
        )
    else:
        print(f"[val] Exists: {val_path}")

    stats_path = "artifacts/data/stats_train.bin"
    if not os.path.exists(stats_path):
        encode_stream(
            train_shards,
            tokenizer,
            stats_path,
            start_doc=0,
            max_docs=None,
            max_tokens=args.max_stats_tokens,
            desc="Stream stats_train",
            shuffle_seed=42,
        )
    else:
        print(f"[stats_train] Exists: {stats_path}")


if __name__ == "__main__":
    main()
