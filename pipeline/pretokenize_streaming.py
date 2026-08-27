"""
pretokenize_streaming.py — Streaming pretokenizer for Beetle-Data raw-28B repos.

Reads a HuggingFace raw-text dataset in streaming mode, tokenizes with a given
tokenizer, packs tokens into fixed-length chunks (513 = seq_len 512 + 1 label),
and pushes parquet shards incrementally to a destination HF dataset repo.

Memory-safe: never holds more than `flush_chunks` chunks in memory at once
(default 200K chunks ≈ ~1 GB peak). Resumable: lists destination repo on start
and skips already-pushed shards. Streaming offset persisted via `.skip(docs)`
in a local checkpoint so a restart picks up roughly where it stopped.

The output repo schema mirrors `Beetle-Data/en-for-ar-28B` exactly:
  - single column `input_ids: list<int32>` of length 513
  - parquet files under `data/<stem>-<NN>.parquet`
  - `data/_finalized.json` marker at the end

Usage:
    python -m pipeline.pretokenize_streaming \\
        --src-repo Beetle-Data/ar-raw-28B \\
        --tokenizer-repo Beetle-Data/tokenizer-ar-en \\
        --dst-repo Beetle-Data/ar-2_5B-ar-en \\
        --target-tokens 2500000000

Designed for a 1×A100 box (~16 vCPUs, ~128 GB RAM). Defaults stay well under
those bounds; lower `--num-workers` / `--flush-chunks` for tighter machines.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
import time
from dataclasses import dataclass, asdict
from multiprocessing import Pool, cpu_count
from pathlib import Path
from typing import List, Optional, Tuple

import psutil

logging.basicConfig(
    format="%(asctime)s | %(levelname)-8s | %(name)s — %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)
log = logging.getLogger("PretokStream")


CHUNK_LEN = 513             # seq_len(512) + 1 label token
DEFAULT_FLUSH_CHUNKS = 200_000
DEFAULT_BATCH_DOCS = 1_000  # docs per worker batch
DEFAULT_NUM_WORKERS = max(1, min(12, cpu_count() - 4))
RAM_ABORT_GB = 110          # abort if RSS pressure pushes total used past this
RAM_WARN_GB = 95            # warn earlier so the launcher can react


# ─────────────────────────────────────────────────────────────────────────────
# Worker (forked process)
# ─────────────────────────────────────────────────────────────────────────────

_worker_tokenizer = None
_worker_chunk_len: int = CHUNK_LEN


def _init_worker(tokenizer_repo: str, chunk_len: int) -> None:
    global _worker_tokenizer, _worker_chunk_len
    from transformers import PreTrainedTokenizerFast
    _worker_tokenizer = PreTrainedTokenizerFast.from_pretrained(tokenizer_repo)
    _worker_chunk_len = chunk_len


def _tokenize_batch(texts: List[str]) -> Tuple[List[List[int]], int, int]:
    """Tokenize a batch of documents and pack into 513-token chunks.

    Returns (chunks, total_tokens, discarded_remainder_tokens).
    No cross-document bleeding: any partial buffer at end-of-doc is dropped,
    matching beetlelm/src/bilingual/data/pretokenize.py.
    """
    chunks: List[List[int]] = []
    total = 0
    discarded = 0
    cl = _worker_chunk_len
    enc = _worker_tokenizer.encode

    for text in texts:
        if not text or not text.strip():
            continue
        ids = enc(text, add_special_tokens=False)
        n = len(ids)
        total += n
        # Pack into fixed-size chunks; drop tail at doc boundary.
        full = n // cl
        for i in range(full):
            start = i * cl
            chunks.append(ids[start:start + cl])
        discarded += n - full * cl

    return chunks, total, discarded


# ─────────────────────────────────────────────────────────────────────────────
# Checkpoint
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Checkpoint:
    src_repo: str
    tokenizer_repo: str
    dst_repo: str
    target_tokens: int
    chunk_len: int
    docs_consumed: int = 0          # streaming offset for `.skip()`
    chunks_committed: int = 0
    tokens_committed: int = 0
    parts_pushed: List[str] = None  # path_in_repo strings

    def __post_init__(self) -> None:
        if self.parts_pushed is None:
            self.parts_pushed = []


def _ckpt_path(local_dir: Path) -> Path:
    return local_dir / "checkpoint.json"


def _load_checkpoint(local_dir: Path, default: Checkpoint) -> Checkpoint:
    p = _ckpt_path(local_dir)
    if not p.exists():
        return default
    try:
        with open(p) as f:
            data = json.load(f)
        return Checkpoint(**data)
    except Exception as e:
        log.warning("Could not parse checkpoint %s (%s); ignoring", p, e)
        return default


def _save_checkpoint_atomic(local_dir: Path, ckpt: Checkpoint) -> None:
    local_dir.mkdir(parents=True, exist_ok=True)
    p = _ckpt_path(local_dir)
    tmp = p.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        json.dump(asdict(ckpt), f, indent=2)
    os.replace(tmp, p)


# ─────────────────────────────────────────────────────────────────────────────
# HF helpers
# ─────────────────────────────────────────────────────────────────────────────

def _hf_token() -> Optional[str]:
    return os.environ.get("HF_TOKEN") or None


def _list_remote_files(repo_id: str) -> set:
    from huggingface_hub import HfApi
    from huggingface_hub.utils import RepositoryNotFoundError
    api = HfApi(token=_hf_token())
    try:
        return set(api.list_repo_files(repo_id, repo_type="dataset"))
    except RepositoryNotFoundError:
        return set()
    except Exception as e:
        log.warning("list_repo_files failed for %s: %s", repo_id, e)
        return set()


def _ensure_repo(repo_id: str) -> None:
    from huggingface_hub import HfApi
    api = HfApi(token=_hf_token())
    api.create_repo(repo_id, repo_type="dataset", exist_ok=True)


def _push_part(local_path: Path, path_in_repo: str, repo_id: str,
               include_readme: bool) -> None:
    from huggingface_hub import HfApi, CommitOperationAdd
    api = HfApi(token=_hf_token())
    ops: List[CommitOperationAdd] = [CommitOperationAdd(
        path_in_repo=path_in_repo,
        path_or_fileobj=str(local_path),
    )]
    if include_readme:
        readme = (
            "---\n"
            "configs:\n"
            "- config_name: default\n"
            "  data_files: 'data/*.parquet'\n"
            "---\n"
            f"# {repo_id}\n\n"
            "Pretokenized chunks (`input_ids` = 513-token packed sequences,\n"
            "no cross-document bleeding). Produced by\n"
            "`pipeline/pretokenize_streaming.py`.\n"
        )
        ops.append(CommitOperationAdd(
            path_in_repo="README.md",
            path_or_fileobj=readme.encode("utf-8"),
        ))
    api.create_commit(
        repo_id=repo_id, repo_type="dataset", operations=ops,
        commit_message=f"Add {path_in_repo}",
    )


def _push_finalize(repo_id: str, summary: dict) -> None:
    from huggingface_hub import HfApi, CommitOperationAdd
    existing = _list_remote_files(repo_id)
    if "data/_finalized.json" in existing:
        log.info("Repo %s already has _finalized marker; skipping", repo_id)
        return
    api = HfApi(token=_hf_token())
    api.create_commit(
        repo_id=repo_id, repo_type="dataset",
        operations=[CommitOperationAdd(
            path_in_repo="data/_finalized.json",
            path_or_fileobj=json.dumps(summary, indent=2).encode("utf-8"),
        )],
        commit_message="Finalize: target tokens reached",
    )


# ─────────────────────────────────────────────────────────────────────────────
# Safety: RAM check
# ─────────────────────────────────────────────────────────────────────────────

def _ram_used_gb() -> float:
    return (psutil.virtual_memory().total - psutil.virtual_memory().available) / 1e9


def _abort_if_ram_unsafe() -> None:
    used = _ram_used_gb()
    if used >= RAM_ABORT_GB:
        log.error("RAM USED %.1f GB ≥ %.1f GB — aborting to avoid OOM kill",
                  used, RAM_ABORT_GB)
        sys.exit(2)
    elif used >= RAM_WARN_GB:
        log.warning("RAM USED %.1f GB (warn ≥ %.1f, abort ≥ %.1f)",
                    used, RAM_WARN_GB, RAM_ABORT_GB)


# ─────────────────────────────────────────────────────────────────────────────
# Main streaming pretokenizer
# ─────────────────────────────────────────────────────────────────────────────

def pretokenize_streaming(
    src_repo: str,
    tokenizer_repo: str,
    dst_repo: str,
    target_tokens: int,
    text_column: str = "text",
    flush_chunks: int = DEFAULT_FLUSH_CHUNKS,
    num_workers: int = DEFAULT_NUM_WORKERS,
    batch_docs: int = DEFAULT_BATCH_DOCS,
    local_dir: Optional[Path] = None,
    push: bool = True,
) -> dict:
    """Pretokenize `src_repo` with `tokenizer_repo` into `dst_repo` (stream + push)."""

    from datasets import load_dataset
    from transformers import PreTrainedTokenizerFast
    import pyarrow as pa
    import pyarrow.parquet as pq

    target_chunks = target_tokens // CHUNK_LEN
    if local_dir is None:
        local_dir = Path("./pretok_streaming") / dst_repo.replace("/", "__")
    local_dir.mkdir(parents=True, exist_ok=True)
    staging_dir = local_dir / "staging"
    staging_dir.mkdir(parents=True, exist_ok=True)

    # Resume state
    ckpt = _load_checkpoint(local_dir, Checkpoint(
        src_repo=src_repo, tokenizer_repo=tokenizer_repo,
        dst_repo=dst_repo, target_tokens=target_tokens, chunk_len=CHUNK_LEN,
    ))
    # If config changed, refuse to silently resume — fail loud.
    if (ckpt.src_repo, ckpt.tokenizer_repo, ckpt.dst_repo) != \
       (src_repo, tokenizer_repo, dst_repo):
        log.error(
            "Checkpoint at %s was for %s + %s → %s, but caller wants %s + %s → %s. "
            "Refusing to resume; rm -rf the local_dir to start fresh.",
            local_dir, ckpt.src_repo, ckpt.tokenizer_repo, ckpt.dst_repo,
            src_repo, tokenizer_repo, dst_repo,
        )
        sys.exit(3)
    if ckpt.target_tokens != target_tokens:
        log.warning(
            "Checkpoint target was %d, caller wants %d — using new target",
            ckpt.target_tokens, target_tokens,
        )
        ckpt.target_tokens = target_tokens

    if ckpt.tokens_committed >= target_tokens:
        log.info("Already at target (%d ≥ %d). Finalizing.",
                 ckpt.tokens_committed, target_tokens)
        if push:
            _push_finalize(dst_repo, {"tokens_committed": ckpt.tokens_committed,
                                       "chunks_committed": ckpt.chunks_committed,
                                       "parts_pushed": ckpt.parts_pushed})
        return asdict(ckpt)

    # Validate tokenizer up front (fail-fast before pulling 100s of GB).
    log.info("Loading tokenizer: %s", tokenizer_repo)
    PreTrainedTokenizerFast.from_pretrained(tokenizer_repo)

    if push:
        _ensure_repo(dst_repo)
        remote_files = _list_remote_files(dst_repo)
        # Sync checkpoint with what's actually on the remote.
        for part in list(ckpt.parts_pushed):
            if part not in remote_files:
                log.warning("Checkpoint says %s was pushed but it's missing on remote — "
                            "will re-push it", part)
                ckpt.parts_pushed.remove(part)

    # Open streaming source and skip past consumed docs (resume).
    log.info("Opening stream: %s (skip %d docs)", src_repo, ckpt.docs_consumed)
    ds = load_dataset(src_repo, split="train", streaming=True)
    if ckpt.docs_consumed:
        ds = ds.skip(ckpt.docs_consumed)

    # Graceful shutdown: persist checkpoint + flush any buffered shards.
    flushing = {"abort": False}

    def _on_signal(signum, _frame):
        log.warning("Caught signal %s — flushing checkpoint and exiting", signum)
        flushing["abort"] = True

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    # Pool of tokenization workers
    pool = Pool(
        processes=num_workers,
        initializer=_init_worker,
        initargs=(tokenizer_repo, CHUNK_LEN),
    )

    buffer: List[List[int]] = []
    part_idx = sum(1 for n in ckpt.parts_pushed if n.endswith(".parquet"))
    docs_in_pull = 0
    pulled_buffer: List[str] = []
    t_start = time.time()
    last_log = t_start

    def _flush_one_part() -> bool:
        """Write a single parquet part from `buffer` (truncating to remaining target)."""
        nonlocal part_idx
        if not buffer:
            return False
        remaining_chunks = target_chunks - ckpt.chunks_committed
        if remaining_chunks <= 0:
            buffer.clear()
            return False
        chunks_to_write = buffer[:remaining_chunks]
        del buffer[:len(chunks_to_write)]

        part_name = f"part_{part_idx:05d}.parquet"
        local_path = staging_dir / part_name
        path_in_repo = f"data/{part_name}"

        table = pa.Table.from_pydict({"input_ids": chunks_to_write})
        pq.write_table(table, str(local_path), compression="snappy")

        if push:
            include_readme = (
                part_idx == 0
                and "README.md" not in _list_remote_files(dst_repo)
            )
            _push_part(local_path, path_in_repo, dst_repo, include_readme)
            try:
                local_path.unlink()
            except OSError:
                pass

        ckpt.parts_pushed.append(path_in_repo)
        ckpt.chunks_committed += len(chunks_to_write)
        ckpt.tokens_committed += len(chunks_to_write) * CHUNK_LEN
        part_idx += 1
        _save_checkpoint_atomic(local_dir, ckpt)

        log.info(
            "Flushed %s: %d chunks (committed %d/%d chunks, %.2f / %.2f B tokens, "
            "RAM used %.1f GB)",
            path_in_repo, len(chunks_to_write),
            ckpt.chunks_committed, target_chunks,
            ckpt.tokens_committed / 1e9, target_tokens / 1e9,
            _ram_used_gb(),
        )
        return True

    try:
        stream_iter = iter(ds)
        while ckpt.tokens_committed < target_tokens and not flushing["abort"]:
            _abort_if_ram_unsafe()

            # Pull a batch of docs from the stream
            try:
                pulled_buffer.clear()
                for _ in range(batch_docs * num_workers):
                    rec = next(stream_iter)
                    text = rec.get(text_column, "")
                    if isinstance(text, str) and text.strip():
                        pulled_buffer.append(text)
                    docs_in_pull += 1
            except StopIteration:
                log.warning("Stream %s exhausted at %d docs (target not yet reached)",
                            src_repo, ckpt.docs_consumed + docs_in_pull)
                if pulled_buffer:
                    pass  # process the tail
                else:
                    break

            if not pulled_buffer:
                continue

            # Slice into per-worker batches and dispatch
            sub_batches = [
                pulled_buffer[i:i + batch_docs]
                for i in range(0, len(pulled_buffer), batch_docs)
            ]
            for chunks, _tok, _disc in pool.imap_unordered(
                _tokenize_batch, sub_batches, chunksize=1,
            ):
                buffer.extend(chunks)
                if len(buffer) >= flush_chunks:
                    _flush_one_part()
                    if ckpt.chunks_committed >= target_chunks:
                        break

            # Drain residual buffer to disk+HF before advancing docs_consumed.
            # Without this drain, a crash here would persist `docs_consumed`
            # but leave un-flushed chunks in memory — on restart we'd skip
            # those docs and produce less than target_tokens. Drain first,
            # then update the streaming offset.
            while buffer and ckpt.chunks_committed < target_chunks:
                _flush_one_part()

            ckpt.docs_consumed += docs_in_pull
            docs_in_pull = 0
            _save_checkpoint_atomic(local_dir, ckpt)

            now = time.time()
            if now - last_log > 60:
                rate = ckpt.tokens_committed / max(1, now - t_start)
                log.info(
                    "Progress: %.2f / %.2f B tokens (%.1f%%), throughput %.0f tok/s, "
                    "ETA %.1f h",
                    ckpt.tokens_committed / 1e9, target_tokens / 1e9,
                    100 * ckpt.tokens_committed / target_tokens,
                    rate,
                    max(0, (target_tokens - ckpt.tokens_committed) / max(1, rate)) / 3600,
                )
                last_log = now

        # Final flush of whatever is left in the buffer
        while buffer and ckpt.chunks_committed < target_chunks:
            _flush_one_part()

    finally:
        pool.close()
        pool.join()

    summary = {
        "src_repo": src_repo,
        "tokenizer_repo": tokenizer_repo,
        "dst_repo": dst_repo,
        "target_tokens": target_tokens,
        "tokens_committed": ckpt.tokens_committed,
        "chunks_committed": ckpt.chunks_committed,
        "parts_pushed": len(ckpt.parts_pushed),
        "docs_consumed": ckpt.docs_consumed,
        "wall_time_sec": round(time.time() - t_start, 1),
    }
    if push and ckpt.tokens_committed >= target_tokens:
        _push_finalize(dst_repo, summary)
    log.info("Done %s → %s: %s", src_repo, dst_repo, summary)
    return summary


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    p = argparse.ArgumentParser(
        description="Streaming pretokenizer for Beetle-Data raw-28B repos.",
    )
    p.add_argument("--src-repo", required=True,
                   help="HF dataset repo (e.g., Beetle-Data/ar-raw-28B)")
    p.add_argument("--tokenizer-repo", required=True,
                   help="HF tokenizer repo (e.g., Beetle-Data/tokenizer-ar-en)")
    p.add_argument("--dst-repo", required=True,
                   help="HF dataset repo to write to (e.g., Beetle-Data/ar-2_5B-ar-en)")
    p.add_argument("--target-tokens", type=int, default=2_500_000_000,
                   help="Stop after this many tokens (default 2.5B)")
    p.add_argument("--text-column", default="text")
    p.add_argument("--flush-chunks", type=int, default=DEFAULT_FLUSH_CHUNKS,
                   help="Chunks per parquet part (default 200K ≈ ~1 GB peak)")
    p.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS,
                   help=f"Parallel tokenization workers (default {DEFAULT_NUM_WORKERS})")
    p.add_argument("--batch-docs", type=int, default=DEFAULT_BATCH_DOCS)
    p.add_argument("--local-dir", default=None,
                   help="Local working/staging dir (default: ./pretok_streaming/<dst>)")
    p.add_argument("--no-push", action="store_true",
                   help="Skip HF push (write parquet to local_dir/staging only)")

    args = p.parse_args()

    if not _hf_token() and not args.no_push:
        log.error("HF_TOKEN not set and --no-push not passed; refusing to start.")
        sys.exit(4)

    pretokenize_streaming(
        src_repo=args.src_repo,
        tokenizer_repo=args.tokenizer_repo,
        dst_repo=args.dst_repo,
        target_tokens=args.target_tokens,
        text_column=args.text_column,
        flush_chunks=args.flush_chunks,
        num_workers=args.num_workers,
        batch_docs=args.batch_docs,
        local_dir=Path(args.local_dir) if args.local_dir else None,
        push=not args.no_push,
    )


if __name__ == "__main__":
    main()
