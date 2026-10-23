# 🪲 **Beetle Data**

Beetle Data is the data-preparation pipeline behind the Beetle suite of small bilingual language models—it builds and streams corpora, trains tokenisers with equal-compression sampling, decontaminates against evaluation benchmarks, and pretokenises everything into shards in the exact order the model sees them, so every corpus and tokeniser in the suite is fully reproducible.

The **corpora and tokenisers** it produces are published on our [Hugging Face organization](https://huggingface.co/Beetle-Data), and the companion libraries—[**beetle-analyze**](https://github.com/beetlelm/beetle-analyze) for evaluation and interpretability and [**beetle-explorer**](https://github.com/beetlelm/beetle-explorer) for no-code exploration—cover the rest of the workflow.

> For a **detailed run-through**, check out the **full tutorial** on our website at [beetlelm.github.io/docs.html#beetle-data](https://beetlelm.github.io/docs.html#beetle-data).

---

## **Key Features**

1. **Equal-Compression Tokeniser Training**  
   - Trains **BPE**, **Unigram**, and **SuperBPE** tokenisers on top of Hugging Face `tokenizers`  
   - Uses **equal-compression sampling** so each language has the same compression rate and every sequence carries roughly the same information per language  
   - Produces a **shared bilingual vocabulary of 50,304 tokens** (≈50K) across L1 and English

2. **Human-Scale and Web-Scale Corpora**  
   - **Human-scale:** [BabyBabelLM](https://huggingface.co/Beetle-Data) (~100M tokens, child-oriented and developmentally plausible) for the human-scale models  
   - **Web-scale:** [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) for L1 and [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) for English, scaling to **100M / 2B / 24B** tokens

3. **Benchmark Decontamination**  
   - Removes eval-set contamination via **13-gram overlap detection** against the **19 evaluation datasets** used by the suite  
   - Preserves document ordering so decontamination stays reproducible and auditable

4. **Pretokenised in the Order the Model Sees**  
   - Data is released **already tokenised, in the order seen during training**  
   - Enables faithful **replicability** and **memorisation** studies on the exact token stream

5. **Scales from a Bundled Toy Corpus to Billions of Tokens**  
   - The production pipeline streams **~28B tokens per language** toward a **24B-token training budget** split across L1 and English  
   - A minimal, offline, zero-download toy path runs the same four steps on a bundled synthetic corpus

6. **Research Ready**  
   - Minimal, well-documented code suitable for **forking and tailoring**  
   - Deterministic toy artifacts with a committed baseline for verification  
   - Works seamlessly with [beetle-analyze](https://github.com/beetlelm/beetle-analyze) for downstream evaluation

---

## **Resources**

- **Tokenised Corpora & Tokenisers** (BabyBabelLM, FineWeb-2 / FineWeb-Edu derivatives), published on [Hugging Face](https://huggingface.co/Beetle-Data)
- **Shared Bilingual Vocabulary** of 50,304 tokens trained with equal-compression sampling
- **Decontaminated Streams** with 13-gram overlap removal against 19 evaluation datasets
- **Pretokenised Shards** released in the order seen by the model, for replicability and memorisation studies

---

## **Core Components**

- **Tokeniser Trainers** (`tok/`, `hf_bilingual_tok.py`)  
  - Per-language and multilingual BPE / Unigram / SuperBPE trainers on Hugging Face `tokenizers`  
  - Equal-compression sampling for a shared bilingual vocabulary (50,304 tokens)  
  - Trains and pushes tokenisers to the Hub

- **Production Pipeline** (`pipeline/`)  
  - `run_pipeline.py` — orchestrates the static three-stage flow: benchmark index → stream + decontaminate → pretokenize  
  - `decontaminate_stream.py` — streams FineWeb-Edu / FineWeb-2 and removes 13-gram benchmark overlaps  
  - `score_and_index.py`, `heuristic_filters.py` — quality scoring and filtering  
  - `pretokenize_arrow.py`, `pretokenize_streaming.py`, `pretokenize_babybabel.py` — pretokenisation into Arrow/Parquet shards  
  - BeetleStream v2 curriculum stages (teacher annotation, clustering, difficulty grading) via the `curriculum` extra

- **Reproducible Toy Package** (`src/beetle_data/`)  
  - `corpus.py` · `tokenizer.py` · `pretokenize.py` · `stats.py` — the same four steps, offline, on a bundled synthetic corpus  
  - Installable `beetle-data` CLI with `run`, `build-corpus`, `train-tokenizer`, `pretokenize`, and `stats` subcommands

- **Config-Driven Setup** (`configs/`)  
  - YAML configs for the real FineWeb experiments and the toy runs  
  - Straightforward to extend or modify

---

## **Quick Start**

1. **Install**

   ```bash
   pip install beetle-data
   ```

   or install the latest from GitHub (always works):

   ```bash
   pip install git+https://github.com/beetlelm/beetle-data.git
   ```

   or from source, for development and the full pipeline:

   ```bash
   git clone https://github.com/beetlelm/beetle-data
   cd beetle-data
   pip install -e .                 # core pipeline (CPU, no GPU needed)
   pip install -e ".[curriculum]"   # + BeetleStream v2 GPU stack (torch, vLLM, FAISS)
   ```

   The core install (datasets, tokenizers, transformers, pyarrow, scikit-learn, …) needs no GPU. The heavy curriculum-mode dependencies are an opt-in extra so the base install stays reliable.

2. **Run the pipeline**

   The quickest way to see the whole flow—build corpus → train tokeniser → pretokenize → stats—is the bundled toy corpus (synthetic Spanish + English, zero downloads):

   ```bash
   beetle-data run --out-dir beetle_out
   ```

   Or run the steps individually:

   ```bash
   beetle-data build-corpus     --l1 es --out corpus.txt
   beetle-data train-tokenizer  --corpus corpus.txt --out tok.json --vocab-size 8000
   beetle-data pretokenize      --tokenizer tok.json --corpus corpus.txt --out-dir shards --seq-len 128
   beetle-data stats            shards
   ```

   At real scale, the production pipeline streams raw corpora from Hugging Face (set `HF_TOKEN` first) and pretokenises at billion-token scale:

   ```bash
   # Static mode (3 stages): benchmark index -> stream + 13-gram decontaminate -> pretokenize
   python -m pipeline.run_pipeline --lang pl --project-root /path/to/PHD

   # Train a bilingual tokeniser and push it to the Hub
   python hf_bilingual_tok.py
   ```

3. **Inspect the output**

   The toy run writes a trained tokeniser, pretokenised Arrow/Parquet shards, and a `stats.json`:

   ```bash
   beetle-data stats beetle_out/pretokenized
   ```

   The default run is deterministic, so you can verify your install against the committed baseline:

   ```bash
   diff <(python -c "import json;s=json.load(open('beetle_out/stats.json'));print(s['total_tokens'],s['num_blocks'],s['vocab_size'])") \
        <(python -c "import json;s=json.load(open('baselines/toy_stats.json'));print(s['total_tokens'],s['num_blocks'],s['vocab_size'])")
   ```

   See `notebooks/quickstart.ipynb` for the full walkthrough, including decoding the tokenised output.

---

## **Repository Structure**

- **`src/beetle_data/`**  
  - Installable package: the reproducible, offline toy CLI and Python API  
  - `corpus.py`, `tokenizer.py`, `pretokenize.py`, `stats.py`, `cli.py` and a bundled synthetic `es`/`en` corpus under `data/toy/`

- **`pipeline/`**  
  - Full production pipeline  
  - `run_pipeline.py` orchestrator, `decontaminate_stream.py` (13-gram decontamination), `score_and_index.py` / `heuristic_filters.py` (scoring + filtering), `pretokenize_arrow.py` and friends (Arrow/Parquet pretokenisation), and the BeetleStream v2 curriculum stages

- **`tok/`**  
  - Per-language and multilingual tokeniser trainers (BPE / Unigram / SuperBPE) with equal-compression sampling

- **`configs/`**  
  - YAML experiment configs: `fineweb_*` for the real runs, `beetlestream_curriculum.yaml` for curriculum mode, and `toy_*` for the bundled path

- **`scripts/`**  
  - Cluster launchers, preflight checks, and output verification utilities

- **`data/`, `stream/`**  
  - Decontamination and streaming helpers shared across the pipeline

- **`baselines/toy_stats.json`**  
  - Expected statistics for the default toy run, for install verification

- **`notebooks/quickstart.ipynb`**  
  - End-to-end walkthrough, including inspecting and decoding the tokenised output

---

## **Part of the Beetle ecosystem**

- **[beetlelm](https://github.com/beetlelm/beetlelm)** — core training framework for the Beetle model suite.
- **[beetle-data](https://github.com/beetlelm/beetle-data)** (this repo) — bilingual data-preparation pipeline.
- **[beetle-analyze](https://github.com/beetlelm/beetle-analyze)** — evaluation and interpretability analysis toolkit.
- **[beetle-explorer](https://github.com/beetlelm/beetle-explorer)** — no-code Colab model explorer.

Learn more on the project website at [beetlelm.github.io](https://beetlelm.github.io), browse the published data on [Hugging Face](https://huggingface.co/Beetle-Data), or read the paper: *Beetle: A Bilingual Model Suite for Modelling Second-Language Processing* — [arxiv.org/abs/2609.22633](https://arxiv.org/abs/2609.22633).

Beetle Data is open-source under the [Apache License 2.0](LICENSE).

**Happy Preparing!** For more information and tutorials, visit our website at [beetlelm.github.io](https://beetlelm.github.io).
