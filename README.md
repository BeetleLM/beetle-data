# beetle-data

**A bilingual data-preparation pipeline for small language models — run the whole flow end to end on a bundled corpus in seconds, then scale the same steps up to billions of tokens.**

`beetle-data` is the data component of the [Beetle](https://beetlelm.github.io) project.
It streams raw multilingual corpora (FineWeb-Edu / FineWeb-2 / CulturaX), decontaminates
against evaluation benchmarks, scores and filters, trains BPE tokenizers, and pretokenizes
into Arrow/Parquet shards ready for training. It ships the full production code **and** a
minimal, offline, reproducible path so you can install it and run the whole flow on a tiny
bundled corpus, CPU-only, with zero downloads.

- **Full pipeline** (`pipeline/`, `tok/`, `scripts/`, top-level scripts): streams and pretokenizes real corpora at scale, with static mode (3-stage: index → stream+decontaminate → pretokenize) and BeetleStream v2 curriculum mode (Stages A–D: teacher annotation, quality scoring, topic clustering, difficulty grading). Needs network + HF access, and GPUs for curriculum mode.
- **Reproducible toy path** (`beetle_data` package + `beetle-data` CLI): the same four core steps — build corpus → train tokenizer → pretokenize → stats — on a bundled synthetic corpus, CPU-only, zero downloads. Start here.

## Install

```bash
pip install beetle-data
```

or from source:

```bash
git clone https://github.com/beetlelm/beetle-data
cd beetle-data
pip install -e .                 # core pipeline (CPU, no GPU needed)
pip install -e .[curriculum]     # + BeetleStream v2 GPU stack (torch, vLLM, FAISS)
```

The core install (datasets, tokenizers, transformers, pyarrow, scikit-learn, …) is CPU-only and needs no GPU. The heavy curriculum-mode dependencies (torch, vLLM, faiss-gpu, …) are an opt-in extra so the base install stays reliable.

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

## The full pipeline (real scale)

The production code streams raw corpora from Hugging Face and pretokenizes at billion-token scale. It is run as scripts (set `HF_TOKEN` in your environment first — no credentials are stored in the repo). Configure token budgets and datasets in `pipeline/config.py`, then:

```bash
# Static mode (3 stages): benchmark index -> stream + 13-gram decontaminate -> pretokenize
python pipeline/run_pipeline.py                 # orchestrates the full static pipeline
bash   scripts/launch_full_pipeline.sh          # cluster launcher variant

# Tokenizers: train a bilingual/monolingual BPE tokenizer and push to the Hub
python tok/mono-train-tok.py
python hf_bilingual_tok.py

# Standalone streaming + pretokenization
python pretokenize.py --lang_l1 es
python culturax-fineweb.py
```

Key modules:

- `pipeline/benchmark_index.py`, `pipeline/decontaminate_stream.py` — 13-gram benchmark-contamination removal across 19 benchmarks (BLiMP, FLORES-200, XNLI, UD, …).
- `pipeline/heuristic_filters.py`, `pipeline/feature_transform.py`, `pipeline/score_and_index.py`, `pipeline/student_model.py`, `pipeline/teacher_annotate.py` — quality scoring and BeetleStream v2 curriculum stages.
- `pipeline/pretokenize_arrow.py`, `pipeline/pretokenize_streaming.py`, `pipeline/pretokenize_babybabel.py` — pretokenization into Arrow/Parquet shards.
- `tok/*.py` — per-language and multilingual tokenizer trainers.
- `data/`, `stream/` — decontamination and streaming helpers; `scripts/` — cluster launchers and verification utilities.
- `configs/fineweb_*.yaml`, `configs/beetlestream_curriculum.yaml` — real experiment configs.

Curriculum mode (Stages A–D) needs the GPU stack from `pip install -e .[curriculum]` (torch, vLLM, faiss-gpu).

## Compute requirements

- **Toy path:** CPU only, a couple of seconds, a few MB of RAM — no GPU, no network.
- **Full static pipeline:** CPU + network (HF streaming); memory scales with the token budget and shard size set in `pipeline/config.py`.
- **Curriculum mode:** GPU(s) for teacher annotation (vLLM) and FAISS k-means clustering.

## Project layout

```
beetle-data/
├── src/beetle_data/          # installable package: the reproducible toy CLI/API
│   ├── config.py  corpus.py  tokenizer.py  pretokenize.py  stats.py  cli.py
│   └── data/toy/             # tiny synthetic es/en corpus (bundled)
├── pipeline/                 # full production pipeline (static + curriculum stages)
├── tok/                      # tokenizer training scripts (per-language & multilingual)
├── scripts/                  # cluster launchers, preflight & verification utilities
├── data/  stream/            # decontamination & streaming helpers
├── configs/                  # experiment configs (fineweb_*, beetlestream_*) + toy configs
├── culturax-fineweb.py  hf_bilingual_tok.py  pretokenize.py  stream_strict_small.py
├── baselines/toy_stats.json  # expected stats for the default toy run
├── tests/                    # fast CPU smoke tests
├── notebooks/quickstart.ipynb
└── ci/ci.yml                 # GitHub Actions workflow (see ci/README.md to enable)
```

## Development

```bash
pip install -e .[dev]
pytest -q
```

A GitHub Actions workflow that runs the toy pipeline and the test suite on Python 3.10–3.12 is provided in [`ci/ci.yml`](ci/ci.yml); see [`ci/README.md`](ci/README.md) to activate it.

## Learn more

- **Tutorial:** [beetle-data walkthrough](https://beetlelm.github.io/docs.html#beetle-data) on the project docs.
- **Models & Data:** https://beetlelm.github.io/models.html
- **Project home:** https://beetlelm.github.io
- **Framework overview:** https://beetlelm.github.io/framework.html
- **Paper:** *Beetle: A Bilingual Model Suite for Modelling Second-Language Processing* (EMNLP 2026) — https://arxiv.org/abs/2609.22633

## Part of the Beetle ecosystem

- **[beetlelm](https://github.com/beetlelm/beetlelm)** — core training framework.
- **[beetle-data](https://github.com/beetlelm/beetle-data)** (this repo) — bilingual data-preparation pipeline.
- **[beetle-analyze](https://github.com/beetlelm/beetle-analyze)** — evaluation and interpretability analysis toolkit.
- **[beetle-explorer](https://github.com/beetlelm/beetle-explorer)** — no-code Colab model explorer.

## Citation / DOI

If you use beetle-data, please cite it using the metadata in [`CITATION.cff`](CITATION.cff).

A `.zenodo.json` is included so the maintainer can mint a DOI: connect the
`beetlelm/beetle-data` GitHub repo on [Zenodo](https://zenodo.org), then publish
a GitHub release — Zenodo archives the release and issues a DOI automatically.
Add the DOI badge here once minted.

## License

Apache-2.0 — see [`LICENSE`](LICENSE). Author: Suchir Salhan.
