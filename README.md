# beetle-data

A minimal, pip-installable, reproducible bilingual **data-preparation pipeline** for small language models. It builds a bilingual (L1 + English) corpus, trains a BPE tokenizer, pretokenizes text into fixed-length Arrow shards, and reports statistics — the same four core steps used to prepare BeetleLM pretraining data, reduced to a form that runs offline on CPU in seconds against a tiny bundled corpus.

The point is a complete, honest, end-to-end pipeline you can install and run in one command, then change one variable and produce your own artifact. Scale it up by pointing the same steps at real streamed corpora.

## Install

```bash
pip install beetle-data
```

or from source:

```bash
git clone https://github.com/BeetleLM/beetle-data
cd beetle-data
pip install -e .
```

Runtime dependencies are deliberately small: `tokenizers`, `pyarrow`, `numpy`, `pyyaml`, `tqdm`.

## Quickstart (one command)

```bash
beetle-data run --out-dir beetle_out
```

This runs the full pipeline on the bundled toy corpus (Spanish + English, synthetic) with **zero external downloads** and writes:

- `beetle_out/tokenizer.json` — the trained BPE tokenizer
- `beetle_out/pretokenized/es-en_train_0000.parquet` — the tokenized sample (Arrow/Parquet, one `input_ids` column of `seq_len`-length blocks)
- `beetle_out/stats.json` — token/block/vocab statistics

### Reproduce the headline toy artifact

With the default config you should see exactly:

| metric | value |
|---|---|
| tokenizer vocab size | 468 |
| total tokens | 9621 |
| L1 (es) / L2 (en) tokens | 4899 / 4722 |
| blocks (`seq_len`=128) | 75 |
| shards | 1 |

These numbers are deterministic. Verify your install by diffing against the committed baseline:

```bash
diff <(python -c "import json;s=json.load(open('beetle_out/stats.json'));print(s['total_tokens'],s['num_blocks'],s['vocab_size'])") \
     <(python -c "import json;s=json.load(open('baselines/toy_stats.json'));print(s['total_tokens'],s['num_blocks'],s['vocab_size'])")
```

> The tokenizer vocab is 468, not the requested 8000: the tiny toy corpus has fewer than 8000 learnable BPE merges, so training stops early. That is expected at toy scale — on a real corpus the vocab reaches the ceiling.

### Change a variable and produce your own

Shrink the vocabulary and shift the language mix to 70% L1, with shorter blocks:

```bash
beetle-data run --l1 es --vocab-size 2000 --l1-ratio 0.7 --seq-len 64 --out-dir beetle_out_v2
```

or edit `configs/toy_bilingual.yaml` and pass `--config`. Compare `beetle_out_v2/stats.json` to the baseline to see the effect.

## Pipeline steps as separate commands

```bash
beetle-data build-corpus     --l1 es --out corpus.txt          # interleave L1 + EN into a tagged corpus
beetle-data train-tokenizer  --corpus corpus.txt --out tok.json --vocab-size 8000
beetle-data pretokenize      --tokenizer tok.json --corpus corpus.txt --out-dir shards --seq-len 128
beetle-data stats            shards                            # summarize a shard directory
```

Every command falls back to the bundled toy corpus when `--corpus` / `--data-dir` is omitted. Point `--data-dir` at a folder of `<lang>.txt` files to use your own data.

## Python API

```python
from beetle_data import iter_bilingual, train_tokenizer, pretokenize, corpus_stats

tagged = list(iter_bilingual("es", "en"))          # [(text, "L1"|"L2"), ...]
tok = train_tokenizer((t for t, _ in tagged), vocab_size=8000)
stats = pretokenize(tagged, tok, out_dir="pretokenized", seq_len=128, lang="es-en")
print(stats["total_tokens"], stats["num_blocks"])
```

See `notebooks/quickstart.ipynb` for the full walkthrough including inspecting and decoding the tokenized output.

## Compute requirements

CPU only. The toy pipeline trains the tokenizer and writes all shards in a couple of seconds and a few MB of RAM — no GPU, no network. Scaling to real corpora (streaming FineWeb / CulturaX, billions of tokens) is where you would add multiprocessing, sharded uploads, and more memory; the code here is the small, correct core of that.

## Project layout

```
beetle-data/
├── src/beetle_data/
│   ├── config.py         # PipelineConfig dataclass (+ YAML loading)
│   ├── corpus.py         # bundled bilingual corpus + interleaving
│   ├── tokenizer.py      # BPE tokenizer training / loading
│   ├── pretokenize.py    # pack encoded text into Arrow shards + stats
│   ├── stats.py          # corpus / shard statistics
│   ├── cli.py            # command-line interface
│   └── data/toy/         # tiny synthetic es/en corpus (bundled)
├── configs/              # example YAML configs
├── baselines/toy_stats.json  # expected stats for the default run
├── tests/                # fast CPU smoke tests
├── notebooks/quickstart.ipynb
└── ci/ci.yml             # GitHub Actions workflow (see ci/README.md to enable)
```

## Development

```bash
pip install -e .[dev]
pytest -q
```

A GitHub Actions workflow that runs the toy pipeline and the test suite on Python 3.10–3.12 is provided in [`ci/ci.yml`](ci/ci.yml); see [`ci/README.md`](ci/README.md) to activate it.

## Citation / DOI

If you use beetle-data, please cite it using the metadata in [`CITATION.cff`](CITATION.cff).

A `.zenodo.json` is included so the maintainer can mint a DOI: connect the
`BeetleLM/beetle-data` GitHub repo on [Zenodo](https://zenodo.org), then publish
a GitHub release — Zenodo archives the release and issues a DOI automatically.
Add the DOI badge here once minted.

## License

Apache-2.0 — see [`LICENSE`](LICENSE). Author: Suchir Salhan.
