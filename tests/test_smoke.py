"""Fast CPU smoke test for the toy pipeline.

Runs the full build -> train -> pretokenize -> stats flow on the bundled corpus
and asserts a tokenized sample and a stats file are produced with the expected
shape and vocabulary.
"""

import json
from pathlib import Path

from beetle_data import (
    PipelineConfig,
    corpus_stats,
    iter_bilingual,
    pretokenize,
    shard_stats,
    train_tokenizer,
)
from beetle_data.cli import main


def test_bundled_corpus_loads():
    tagged = list(iter_bilingual("es", "en"))
    assert len(tagged) == 1200  # 600 L1 + 600 L2
    tags = {t for _, t in tagged}
    assert tags == {"L1", "L2"}


def test_full_pipeline(tmp_path: Path):
    cfg = PipelineConfig(l1="es", l2="en", vocab_size=4000, seq_len=64, shard_size=100)
    tagged = list(iter_bilingual(cfg.l1, cfg.l2))

    cstats = corpus_stats(tagged)
    assert cstats["total_docs"] == 1200
    assert cstats["total_words"] > 0

    tok = train_tokenizer(
        (t for t, _ in tagged),
        vocab_size=cfg.vocab_size,
        special_tokens=cfg.special_tokens,
        out_path=tmp_path / "tokenizer.json",
    )
    # small toy corpus may not reach the vocab ceiling, but must exceed specials
    assert tok.get_vocab_size() > len(cfg.special_tokens)

    shard_dir = tmp_path / "pretokenized"
    stats = pretokenize(
        tagged, tok, out_dir=shard_dir,
        seq_len=cfg.seq_len, shard_size=cfg.shard_size, lang="es-en",
    )

    # a tokenized sample (Arrow shards) was produced
    shards = list(shard_dir.glob("*.parquet"))
    assert len(shards) == stats["num_shards"] >= 1
    assert (shard_dir / "pretok_stats.json").exists()

    # every block has exactly seq_len tokens
    assert stats["tokens_in_blocks"] == stats["num_blocks"] * cfg.seq_len
    assert stats["total_tokens"] > 0
    assert stats["l1_tokens"] > 0 and stats["l2_tokens"] > 0

    # re-reading the shards agrees with the reported stats
    rs = shard_stats(shard_dir)
    assert rs["num_blocks"] == stats["num_blocks"]
    assert rs["seq_len"] == cfg.seq_len


def test_cli_run(tmp_path: Path):
    out = tmp_path / "out"
    rc = main(["run", "--out-dir", str(out), "--vocab-size", "4000", "--seq-len", "64"])
    assert rc == 0
    stats = json.loads((out / "stats.json").read_text())
    assert stats["total_tokens"] > 0
    assert stats["num_blocks"] >= 1
    assert (out / "tokenizer.json").exists()


def test_change_a_variable(tmp_path: Path):
    """A smaller vocab / different mix yields a valid, different run."""
    tagged = list(iter_bilingual("es", "en"))
    tok = train_tokenizer((t for t, _ in tagged), vocab_size=2000,
                          special_tokens=PipelineConfig().special_tokens)
    stats = pretokenize(tagged, tok, out_dir=tmp_path / "p", seq_len=32,
                        l1_ratio=0.5, lang="es-en")
    assert stats["seq_len"] == 32
    assert stats["total_tokens"] > 0
