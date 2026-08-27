"""Command-line interface for the beetle-data toy pipeline.

Subcommands
-----------
    beetle-data run              full pipeline on the bundled toy corpus
    beetle-data build-corpus     materialize the interleaved bilingual corpus
    beetle-data train-tokenizer  train a BPE tokenizer
    beetle-data pretokenize      pack encoded text into Arrow shards
    beetle-data stats            summarize a shard directory

Every subcommand runs offline against the bundled corpus by default.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from beetle_data import __version__
from beetle_data.config import PipelineConfig
from beetle_data.corpus import build_corpus, iter_bilingual, iter_corpus_texts
from beetle_data.pretokenize import pretokenize
from beetle_data.stats import corpus_stats, shard_stats
from beetle_data.tokenizer import load_tokenizer, train_tokenizer


def _load_config(args) -> PipelineConfig:
    cfg = PipelineConfig.from_yaml(args.config) if getattr(args, "config", None) else PipelineConfig()
    for key in ("l1", "l2", "vocab_size", "seq_len", "shard_size", "l1_ratio", "token_budget"):
        val = getattr(args, key, None)
        if val is not None:
            setattr(cfg, key, val)
    return cfg


def cmd_run(args) -> int:
    cfg = _load_config(args)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"beetle-data v{__version__}  |  {cfg.l1}-{cfg.l2}  "
          f"vocab={cfg.vocab_size} seq_len={cfg.seq_len}")

    tagged = list(iter_bilingual(cfg.l1, cfg.l2, data_dir=args.data_dir))
    cstats = corpus_stats(tagged)
    print(f"  corpus: {cstats['total_docs']} docs, {cstats['total_words']} words "
          f"(L1={cstats['l1_docs']} / L2={cstats['l2_docs']})")

    tok_path = out / "tokenizer.json"
    print("  training tokenizer ...")
    tok = train_tokenizer(
        (t for t, _ in tagged),
        vocab_size=cfg.vocab_size,
        min_frequency=cfg.min_frequency,
        special_tokens=cfg.special_tokens,
        out_path=tok_path,
    )
    print(f"    -> {tok_path.name}  (vocab_size={tok.get_vocab_size()})")

    shard_dir = out / "pretokenized"
    print("  pretokenizing ...")
    stats = pretokenize(
        tagged,
        tok,
        out_dir=shard_dir,
        seq_len=cfg.seq_len,
        shard_size=cfg.shard_size,
        l1_ratio=cfg.l1_ratio,
        token_budget=cfg.token_budget,
        lang=f"{cfg.l1}-{cfg.l2}",
    )

    stats["config"] = cfg.to_dict()
    stats["corpus"] = cstats
    stats_path = out / "stats.json"
    with open(stats_path, "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2, sort_keys=True)

    print(f"    -> {stats['num_shards']} shard(s), {stats['num_blocks']} blocks, "
          f"{stats['total_tokens']} tokens "
          f"(L1={stats['l1_tokens']} / L2={stats['l2_tokens']})")
    print(f"  wrote {stats_path}")
    return 0


def cmd_build_corpus(args) -> int:
    cfg = _load_config(args)
    path = build_corpus(cfg.l1, cfg.l2, out_path=args.out, data_dir=args.data_dir)
    stats = corpus_stats(iter_corpus_texts(path))
    print(f"wrote {path}  ({stats['total_docs']} docs, {stats['total_words']} words)")
    return 0


def cmd_train_tokenizer(args) -> int:
    cfg = _load_config(args)
    if args.corpus:
        texts = [t for t, _ in iter_corpus_texts(args.corpus)]
    else:
        texts = [t for t, _ in iter_bilingual(cfg.l1, cfg.l2, data_dir=args.data_dir)]
    tok = train_tokenizer(
        texts,
        vocab_size=cfg.vocab_size,
        min_frequency=cfg.min_frequency,
        special_tokens=cfg.special_tokens,
        out_path=args.out,
    )
    print(f"wrote {args.out}  (vocab_size={tok.get_vocab_size()})")
    return 0


def cmd_pretokenize(args) -> int:
    cfg = _load_config(args)
    tok = load_tokenizer(args.tokenizer)
    if args.corpus:
        tagged = list(iter_corpus_texts(args.corpus))
    else:
        tagged = list(iter_bilingual(cfg.l1, cfg.l2, data_dir=args.data_dir))
    stats = pretokenize(
        tagged,
        tok,
        out_dir=args.out_dir,
        seq_len=cfg.seq_len,
        shard_size=cfg.shard_size,
        l1_ratio=cfg.l1_ratio,
        token_budget=cfg.token_budget,
        lang=f"{cfg.l1}-{cfg.l2}",
    )
    print(json.dumps(stats, indent=2, sort_keys=True))
    return 0


def cmd_stats(args) -> int:
    print(json.dumps(shard_stats(args.shard_dir), indent=2, sort_keys=True))
    return 0


def _add_common(p, *, langs=True, tok=True, pretok=True) -> None:
    p.add_argument("--config", help="YAML config file (overridden by explicit flags)")
    p.add_argument("--data-dir", help="Directory with <lang>.txt files (default: bundled toy corpus)")
    if langs:
        p.add_argument("--l1", help="L1 (non-English) language code")
        p.add_argument("--l2", help="L2 (English) language code")
    if tok:
        p.add_argument("--vocab-size", type=int, dest="vocab_size")
    if pretok:
        p.add_argument("--seq-len", type=int, dest="seq_len")
        p.add_argument("--shard-size", type=int, dest="shard_size")
        p.add_argument("--l1-ratio", type=float, dest="l1_ratio")
        p.add_argument("--token-budget", type=int, dest="token_budget")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="beetle-data", description=__doc__.split("\n")[0])
    parser.add_argument("--version", action="version", version=f"beetle-data {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="run the full toy pipeline")
    _add_common(p_run)
    p_run.add_argument("--out-dir", default="beetle_out", dest="out_dir")
    p_run.set_defaults(func=cmd_run)

    p_bc = sub.add_parser("build-corpus", help="materialize the interleaved bilingual corpus")
    _add_common(p_bc, tok=False, pretok=False)
    p_bc.add_argument("--out", default="corpus.txt")
    p_bc.set_defaults(func=cmd_build_corpus)

    p_tt = sub.add_parser("train-tokenizer", help="train a BPE tokenizer")
    _add_common(p_tt, pretok=False)
    p_tt.add_argument("--corpus", help="corpus.txt from build-corpus (default: bundled toy corpus)")
    p_tt.add_argument("--out", default="tokenizer.json")
    p_tt.set_defaults(func=cmd_train_tokenizer)

    p_pt = sub.add_parser("pretokenize", help="pack encoded text into Arrow shards")
    _add_common(p_pt, tok=False)
    p_pt.add_argument("--tokenizer", required=True, help="tokenizer.json from train-tokenizer")
    p_pt.add_argument("--corpus", help="corpus.txt (default: bundled toy corpus)")
    p_pt.add_argument("--out-dir", default="pretokenized", dest="out_dir")
    p_pt.set_defaults(func=cmd_pretokenize)

    p_st = sub.add_parser("stats", help="summarize a shard directory")
    p_st.add_argument("shard_dir")
    p_st.set_defaults(func=cmd_stats)

    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
