"""beetle-data: a minimal, reproducible bilingual data-preparation pipeline.

The public pipeline mirrors the four core steps used to build BeetleLM
pretraining corpora, reduced to a form that runs offline on a tiny bundled
corpus:

    build corpus  ->  train tokenizer  ->  pretokenize into shards  ->  report stats

See :mod:`beetle_data.cli` for the command-line interface and the functions
re-exported below for the Python API.
"""

from beetle_data.corpus import build_corpus, iter_bilingual
from beetle_data.tokenizer import train_tokenizer, load_tokenizer
from beetle_data.pretokenize import pretokenize
from beetle_data.stats import corpus_stats, shard_stats
from beetle_data.config import PipelineConfig

__version__ = "0.1.0"

__all__ = [
    "PipelineConfig",
    "build_corpus",
    "iter_bilingual",
    "train_tokenizer",
    "load_tokenizer",
    "pretokenize",
    "corpus_stats",
    "shard_stats",
    "__version__",
]
