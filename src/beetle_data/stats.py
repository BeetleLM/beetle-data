"""Corpus and shard statistics helpers."""

from __future__ import annotations

import glob
from pathlib import Path
from typing import Dict, Iterable, Tuple

import pyarrow.parquet as pq


def corpus_stats(tagged_texts: Iterable[Tuple[str, str]]) -> Dict:
    """Whitespace-word and document counts for a tagged corpus."""
    docs = {"L1": 0, "L2": 0}
    words = {"L1": 0, "L2": 0}
    for text, tag in tagged_texts:
        tag = "L1" if tag == "L1" else "L2"
        docs[tag] += 1
        words[tag] += len(text.split())
    return {
        "l1_docs": docs["L1"],
        "l2_docs": docs["L2"],
        "l1_words": words["L1"],
        "l2_words": words["L2"],
        "total_docs": docs["L1"] + docs["L2"],
        "total_words": words["L1"] + words["L2"],
    }


def shard_stats(shard_dir: str | Path) -> Dict:
    """Read the Arrow/Parquet shards in ``shard_dir`` and count blocks/tokens."""
    shard_dir = Path(shard_dir)
    files = sorted(glob.glob(str(shard_dir / "*.parquet")))
    num_blocks = 0
    seq_len = None
    for f in files:
        table = pq.read_table(f)
        col = table.column("input_ids")
        num_blocks += len(col)
        if seq_len is None and len(col) > 0:
            seq_len = len(col[0].as_py())
    return {
        "num_shards": len(files),
        "num_blocks": num_blocks,
        "seq_len": seq_len,
        "tokens_in_blocks": (num_blocks * seq_len) if seq_len else 0,
    }
