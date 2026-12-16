import io
import json
import os
import queue
import random
import threading
import time
import urllib.request
import numpy as np
import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer

REPO_ID = "openbmb/Ultra-FineWeb-L3"
SUBSET_PATH = "data/ultrafineweb_en_l3/multi_style"


def get_multi_style_shards(cache_path: str = "artifacts/shards.json"):
    """Fetch and cache the 552 parquet shard paths for Ultra-FineWeb-L3-en-Multi-Style."""
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            shards = json.load(f)
    else:
        api_url = f"https://huggingface.co/api/datasets/{REPO_ID}/tree/main/{SUBSET_PATH}"
        with urllib.request.urlopen(api_url, timeout=30) as resp:
            entries = json.loads(resp.read().decode("utf-8"))
        shards = sorted([e["path"] for e in entries if e.get("path", "").endswith(".parquet")])
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(shards, f, indent=2)

    assert len(shards) >= 2, f"Expected >=2 shards, got {len(shards)}"
    return shards[0], shards[1:]


def shard_to_hf_url(shard_path: str) -> str:
    return f"https://huggingface.co/datasets/{REPO_ID}/resolve/main/{shard_path}"


class HttpRangeFile(io.RawIOBase):
    """Seekable HTTP Range file-like object using stdlib urllib (avoids truststore/httpx2 bugs)."""

    def __init__(self, url: str, timeout: int = 60):
        super().__init__()
        self.timeout = timeout
        self.pos = 0
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            self.url = resp.geturl()
            cr = resp.headers.get("Content-Range", "")
            if "/" in cr:
                self.size = int(cr.split("/")[-1])
            else:
                self.size = int(resp.headers.get("Content-Length", 0))

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            new_pos = offset
        elif whence == io.SEEK_CUR:
            new_pos = self.pos + offset
        elif whence == io.SEEK_END:
            new_pos = self.size + offset
        else:
            raise ValueError(f"Invalid whence: {whence}")
        if new_pos < 0:
            raise ValueError("Negative seek position")
        self.pos = new_pos
        return self.pos

    def readinto(self, b) -> int:
        if self.pos >= self.size:
            return 0
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        end = self.pos + n - 1
        for attempt in range(3):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = resp.read()
                got = len(data)
                b[:got] = data
                self.pos += got
                return got
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(1.0 * (attempt + 1))
        return 0


def stream_docs_from_shards(
    shards: list[str],
    start_doc: int = 0,
    max_docs: int | None = None,
    shuffle_seed: int | None = None,
    infinite: bool = False,
):
    """Stream text documents ('content' column) directly from HuggingFace parquet shards."""
    rng = random.Random(shuffle_seed) if shuffle_seed is not None else None
    yielded = 0
    doc_idx = 0

    while True:
        order = list(shards)
        if rng is not None:
            rng.shuffle(order)

        for shard_path in order:
            url = shard_to_hf_url(shard_path)
            for attempt in range(3):
                try:
                    raw = HttpRangeFile(url)
                    buf = io.BufferedReader(raw, buffer_size=4 * 1024 * 1024)
                    pf = pq.ParquetFile(buf)
                    for batch in pf.iter_batches(batch_size=1024, columns=["content"]):
                        for text in batch.column("content").to_pylist():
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
                    break
                except Exception as e:
                    if attempt == 2:
                        print(f"[stream warning] skipping shard {shard_path} after 3 failures: {e}")
                    else:
                        time.sleep(2.0 * (attempt + 1))

        if not infinite:
            return


class StreamingTokenBatcher:
    """Background-prefetched token stream packing contiguous (batch_size, seq_len) batches."""

    def __init__(
        self,
        shards: list[str],
        tokenizer_path: str,
        batch_size: int,
        seq_len: int,
        seed: int = 42,
        queue_size: int = 32,
        eos_id: int = 0,
    ):
        self.shards = shards
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.seed = seed
        self.eos_id = eos_id
        self.q: queue.Queue = queue.Queue(maxsize=queue_size)
        self._stop_event = threading.Event()
        self._error: Exception | None = None
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self):
        try:
            tokens_per_batch = self.batch_size * (self.seq_len + 1)
            tok_buf: list[int] = []
            doc_batch: list[str] = []

            for text in stream_docs_from_shards(self.shards, shuffle_seed=self.seed, infinite=True):
                if self._stop_event.is_set():
                    return
                doc_batch.append(text)
                if len(doc_batch) < 128:
                    continue

                encodings = self.tokenizer.encode_batch(doc_batch)
                doc_batch.clear()
                for enc in encodings:
                    if enc.ids:
                        tok_buf.extend(enc.ids)
                        tok_buf.append(self.eos_id)

                while len(tok_buf) >= tokens_per_batch:
                    if self._stop_event.is_set():
                        return
                    chunk = np.array(tok_buf[:tokens_per_batch], dtype=np.int64).reshape(
                        self.batch_size, self.seq_len + 1
                    )
                    del tok_buf[:tokens_per_batch]
                    x = chunk[:, :-1].copy()
                    y = chunk[:, 1:].copy()
                    while not self._stop_event.is_set():
                        try:
                            self.q.put((x, y), timeout=0.5)
                            break
                        except queue.Full:
                            continue
        except Exception as e:
            self._error = e

    def next_batch(self, device):
        while True:
            if self._error is not None:
                raise self._error
            try:
                x, y = self.q.get(timeout=1.0)
                return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
            except queue.Empty:
                continue

    def close(self):
        self._stop_event.set()
        while not self.q.empty():
            try:
                self.q.get_nowait()
            except queue.Empty:
                break
        self._thread.join(timeout=2.0)
