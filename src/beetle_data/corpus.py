"""Toy bilingual corpus loading.

The production pipeline streams raw documents from FineWeb-Edu (English) and
FineWeb-2 / CulturaX (the L1 language) over the network. For a minimal,
offline, reproducible run we ship a tiny synthetic bilingual corpus under
``beetle_data/data/toy`` and read it from disk. The interleaving contract is
identical: each item is ``(text, tag)`` where ``tag`` is ``"L1"`` or ``"L2"``.
"""

from __future__ import annotations

from importlib import resources
from pathlib import Path
from typing import Iterator, List, Tuple

Tagged = Tuple[str, str]  # (text, "L1" | "L2")


def _read_lines(path: Path) -> List[str]:
    with open(path, "r", encoding="utf-8") as fh:
        return [ln.strip() for ln in fh if ln.strip()]


def _bundled_toy_path(lang: str) -> Path:
    """Return the path to a bundled toy language file (en.txt / es.txt)."""
    fname = f"{lang}.txt"
    res = resources.files("beetle_data").joinpath("data", "toy", fname)
    with resources.as_file(res) as p:
        if not p.exists():
            raise FileNotFoundError(
                f"No bundled toy corpus for language '{lang}'. "
                f"Bundled languages: en, es. Pass an explicit data_dir instead."
            )
        return Path(p)


def load_lang(lang: str, data_dir: str | Path | None = None) -> List[str]:
    """Load the raw lines for one language, from ``data_dir`` or the bundle."""
    if data_dir is not None:
        return _read_lines(Path(data_dir) / f"{lang}.txt")
    return _read_lines(_bundled_toy_path(lang))


def iter_bilingual(
    l1: str = "es",
    l2: str = "en",
    data_dir: str | Path | None = None,
) -> Iterator[Tagged]:
    """Interleave L1 and English documents 1:1 as ``(text, tag)`` pairs.

    Mirrors the ``bilingual_stream`` helper in the production pipeline but reads
    from local files so it runs with zero external downloads.
    """
    l1_docs = load_lang(l1, data_dir)
    l2_docs = load_lang(l2, data_dir)
    n = max(len(l1_docs), len(l2_docs))
    for i in range(n):
        if i < len(l1_docs):
            yield l1_docs[i], "L1"
        if i < len(l2_docs):
            yield l2_docs[i], "L2"


def build_corpus(
    l1: str = "es",
    l2: str = "en",
    out_path: str | Path | None = None,
    data_dir: str | Path | None = None,
) -> Path:
    """Materialize the interleaved bilingual corpus to a text file.

    Each line is prefixed with its tag so downstream steps (and users) can see
    the language mix. Returns the path written.
    """
    out_path = Path(out_path) if out_path else Path("corpus") / f"{l1}-{l2}.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        for text, tag in iter_bilingual(l1, l2, data_dir):
            fh.write(f"{tag}\t{text}\n")
    return out_path


def iter_corpus_texts(corpus_path: str | Path) -> Iterator[Tagged]:
    """Read back a corpus file written by :func:`build_corpus`."""
    with open(corpus_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                continue
            if "\t" in line:
                tag, text = line.split("\t", 1)
            else:
                tag, text = "L1", line
            yield text, tag
