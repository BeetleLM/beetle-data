"""Pretokenization: encode text and pack it into fixed-length shards.

Faithful, minimal version of the production ``pretokenize`` stage. Documents are
encoded, their token ids concatenated into a running buffer, and the buffer is
cut into ``seq_len`` blocks. Blocks are written to Arrow shards with a single
``input_ids`` column — exactly the schema the BeetleLM trainer consumes. Per-
language token budgets and the L1/L2 mix are enforced just as in production.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer


def _flush_shard(blocks: List[np.ndarray], out_dir: Path, lang: str, shard: int) -> Path:
    table = pa.Table.from_arrays([pa.array(list(blocks))], names=["input_ids"])
    fname = out_dir / f"{lang}_train_{shard:04d}.parquet"
    pq.write_table(table, fname, compression="snappy")
    return fname


def pretokenize(
    tagged_texts: Iterable[Tuple[str, str]],
    tokenizer: Tokenizer,
    out_dir: str | Path,
    seq_len: int = 128,
    shard_size: int = 200,
    l1_ratio: float = 0.5,
    token_budget: int = 0,
    lang: str = "bilingual",
) -> Dict:
    """Encode ``tagged_texts`` into packed Arrow shards and write a stats file.

    Parameters
    ----------
    tagged_texts : iterable of (text, tag) where tag is "L1" or "L2"
    tokenizer    : a trained ``tokenizers.Tokenizer``
    out_dir      : directory for shards + ``pretok_stats.json``
    seq_len      : tokens per packed block
    shard_size   : blocks per shard
    l1_ratio     : share of ``token_budget`` allocated to L1 (rest to L2)
    token_budget : total tokens to emit; 0 means consume the whole corpus
    lang         : label used in shard filenames

    Returns a stats dict (also written to ``pretok_stats.json``).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if token_budget and token_budget > 0:
        max_l1 = int(token_budget * l1_ratio)
        max_l2 = token_budget - max_l1
    else:
        max_l1 = max_l2 = None  # unbounded

    buffer: List[int] = []
    blocks: List[np.ndarray] = []
    shard = 0
    shard_paths: List[str] = []
    count = {"L1": 0, "L2": 0}
    docs = {"L1": 0, "L2": 0}
    blocks_total = 0

    for text, tag in tagged_texts:
        tag = "L1" if tag == "L1" else "L2"
        cap = max_l1 if tag == "L1" else max_l2
        if cap is not None and count[tag] >= cap:
            if (max_l1 is not None and count["L1"] >= max_l1
                    and count["L2"] >= max_l2):
                break
            continue

        ids = tokenizer.encode(text).ids
        if cap is not None:
            remaining = cap - count[tag]
            if len(ids) > remaining:
                ids = ids[:remaining]
        if not ids:
            continue
        count[tag] += len(ids)
        docs[tag] += 1
        buffer.extend(ids)

        while len(buffer) >= seq_len:
            blocks.append(np.array(buffer[:seq_len], dtype=np.int32))
            del buffer[:seq_len]
            blocks_total += 1
            if len(blocks) >= shard_size:
                shard_paths.append(str(_flush_shard(blocks, out_dir, lang, shard).name))
                blocks = []
                shard += 1

    if blocks:
        shard_paths.append(str(_flush_shard(blocks, out_dir, lang, shard).name))

    stats = {
        "lang": lang,
        "seq_len": seq_len,
        "vocab_size": tokenizer.get_vocab_size(),
        "l1_tokens": count["L1"],
        "l2_tokens": count["L2"],
        "total_tokens": count["L1"] + count["L2"],
        "l1_docs": docs["L1"],
        "l2_docs": docs["L2"],
        "num_blocks": blocks_total,
        "tokens_in_blocks": blocks_total * seq_len,
        "num_shards": len(shard_paths),
        "shards": shard_paths,
    }
    with open(out_dir / "pretok_stats.json", "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2, sort_keys=True)
    return stats
