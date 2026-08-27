#!/usr/bin/env python3
"""
preflight_a100.py — sanity checks before launching the 1×A100 run.

Validates the environment so the long-running launcher fails fast (in seconds)
rather than mid-pretok-pass (hours in). Exits non-zero with a readable
diagnosis on the first failure.

Checks:
  1. HF_TOKEN is set and works (whoami).
  2. Source raw-28B repos exist on HF and are reachable.
  3. Existing bilingual tokenizers (ar-en, ko-en) load successfully.
  4. Local Python deps importable (datasets, transformers, tokenizers, psutil).
  5. Disk free in working dir ≥ MIN_FREE_DISK_GB.
  6. RAM total ≥ MIN_TOTAL_RAM_GB and currently used ≤ START_RAM_USED_GB.
  7. CPU count ≥ MIN_CORES.

Usage:
    HF_TOKEN=hf_... python scripts/preflight_a100.py [--work-dir DIR]
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path
from typing import List, Tuple

MIN_FREE_DISK_GB = 100   # holds parquet staging across passes
MIN_TOTAL_RAM_GB = 100   # 1×A100 nodes commonly have 128 GB+; abort if smaller
START_RAM_USED_GB = 30   # if already this loaded at start, something else is running
MIN_CORES = 8

# Repos the launcher will need
RAW_REPOS = [
    "Beetle-Data/ar-raw-28B",
    "Beetle-Data/ko-raw-28B",
    "Beetle-Data/ja-raw-28B",
    "Beetle-Data/en-raw-28B",
]
EXISTING_TOKENIZERS = [
    "Beetle-Data/tokenizer-ar-en",
    "Beetle-Data/tokenizer-ko-en",
]


def _check(name: str, ok: bool, detail: str = "") -> bool:
    mark = "OK " if ok else "FAIL"
    print(f"[{mark}] {name}" + (f" — {detail}" if detail else ""))
    return ok


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--work-dir", default=".",
                   help="Where pretok staging will live (disk-free check)")
    args = p.parse_args()

    failures: List[str] = []

    # 1. HF_TOKEN
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        failures.append("HF_TOKEN not set")
        _check("HF_TOKEN set", False)
    else:
        try:
            from huggingface_hub import HfApi
            who = HfApi(token=tok).whoami()
            _check("HF_TOKEN valid", True, f"whoami: {who.get('name', '?')}")
        except Exception as e:
            failures.append(f"HF_TOKEN invalid: {e}")
            _check("HF_TOKEN valid", False, str(e))

    # 2. Python deps
    deps = ["datasets", "transformers", "tokenizers", "huggingface_hub",
            "pyarrow", "psutil", "tqdm"]
    for mod in deps:
        try:
            __import__(mod)
            _check(f"import {mod}", True)
        except Exception as e:
            failures.append(f"missing dep: {mod} ({e})")
            _check(f"import {mod}", False, str(e))

    # 3. Source repos reachable
    if tok:
        try:
            from huggingface_hub import HfApi
            api = HfApi(token=tok)
            for repo in RAW_REPOS:
                try:
                    api.dataset_info(repo)
                    _check(f"dataset {repo}", True)
                except Exception as e:
                    failures.append(f"cannot read {repo}: {e}")
                    _check(f"dataset {repo}", False, str(e))
            for repo in EXISTING_TOKENIZERS:
                try:
                    api.model_info(repo)
                    _check(f"tokenizer {repo}", True)
                except Exception as e:
                    failures.append(f"cannot read {repo}: {e}")
                    _check(f"tokenizer {repo}", False, str(e))
        except Exception as e:
            failures.append(f"HF API error: {e}")

        # 4. Tokenizers actually load (catches malformed tokenizer.json)
        try:
            from transformers import PreTrainedTokenizerFast
            for repo in EXISTING_TOKENIZERS:
                try:
                    t = PreTrainedTokenizerFast.from_pretrained(repo, token=tok)
                    vs = getattr(t, "vocab_size", None)
                    _check(f"load {repo}", True, f"vocab_size={vs}")
                except Exception as e:
                    failures.append(f"cannot load {repo}: {e}")
                    _check(f"load {repo}", False, str(e))
        except Exception as e:
            failures.append(f"transformers import broken: {e}")

    # 5. Disk free
    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(work_dir).free / 1e9
    ok = free_gb >= MIN_FREE_DISK_GB
    if not ok:
        failures.append(f"disk free {free_gb:.0f} GB < {MIN_FREE_DISK_GB}")
    _check(f"disk free ≥ {MIN_FREE_DISK_GB} GB at {work_dir}", ok,
           f"free={free_gb:.0f} GB")

    # 6. RAM
    try:
        import psutil
        vm = psutil.virtual_memory()
        total_gb = vm.total / 1e9
        used_gb = (vm.total - vm.available) / 1e9
        ok_total = total_gb >= MIN_TOTAL_RAM_GB
        ok_used = used_gb <= START_RAM_USED_GB
        if not ok_total:
            failures.append(f"RAM total {total_gb:.0f} GB < {MIN_TOTAL_RAM_GB}")
        if not ok_used:
            failures.append(f"RAM already used {used_gb:.0f} GB > {START_RAM_USED_GB}")
        _check(f"RAM total ≥ {MIN_TOTAL_RAM_GB} GB", ok_total,
               f"total={total_gb:.0f} GB")
        _check(f"RAM used ≤ {START_RAM_USED_GB} GB at start", ok_used,
               f"used={used_gb:.0f} GB")
    except Exception as e:
        failures.append(f"psutil failed: {e}")

    # 7. CPU count
    try:
        n = os.cpu_count() or 0
        ok = n >= MIN_CORES
        if not ok:
            failures.append(f"only {n} CPUs (< {MIN_CORES})")
        _check(f"CPU cores ≥ {MIN_CORES}", ok, f"cpu_count={n}")
    except Exception as e:
        failures.append(f"cpu_count failed: {e}")

    print()
    if failures:
        print("PREFLIGHT FAILED:")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("PREFLIGHT OK — safe to launch.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
