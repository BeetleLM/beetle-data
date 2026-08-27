"""Byte-pair-encoding tokenizer training and loading.

This is the same recipe as the production ``train_bilingual_bpe`` step: a
whitespace-pretokenized BPE model with four special tokens, trained on the
interleaved bilingual text. Scaled down here (smaller vocab, tiny corpus) so it
trains in a fraction of a second on CPU.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


def train_tokenizer(
    texts: Iterable[str],
    vocab_size: int = 8000,
    min_frequency: int = 2,
    special_tokens: Sequence[str] = ("<s>", "</s>", "<pad>", "<unk>"),
    out_path: str | Path | None = None,
) -> Tokenizer:
    """Train a BPE tokenizer on an iterable of texts.

    Parameters mirror ``tokenizers.trainers.BpeTrainer``. If ``out_path`` is
    given, the tokenizer is saved as a single ``tokenizer.json``.
    """
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.decoder = decoders.BPEDecoder()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=list(special_tokens),
    )
    tokenizer.train_from_iterator(list(texts), trainer=trainer)

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tokenizer.save(str(out_path))
    return tokenizer


def load_tokenizer(path: str | Path) -> Tokenizer:
    """Load a tokenizer previously saved by :func:`train_tokenizer`."""
    return Tokenizer.from_file(str(path))
