"""Pipeline configuration.

A single dataclass holds every user-tunable knob for the toy pipeline. The
production BeetleLM pipeline exposes the same concepts (language mix, vocab
size, sequence length, token budget); here they are scaled down so the whole
run finishes on a CPU in seconds.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict


@dataclass
class PipelineConfig:
    """Configuration for a single bilingual (L1 + English) pipeline run."""

    # --- languages -------------------------------------------------------
    l1: str = "es"                # non-English ("L1") language code
    l2: str = "en"               # English side, always paired

    # --- tokenizer -------------------------------------------------------
    vocab_size: int = 8000        # BPE vocabulary size
    min_frequency: int = 2        # BPE merge frequency floor
    special_tokens: tuple = ("<s>", "</s>", "<pad>", "<unk>")

    # --- pretokenization -------------------------------------------------
    seq_len: int = 128            # tokens per packed block
    shard_size: int = 200         # blocks per shard
    l1_ratio: float = 0.5         # fraction of the token budget spent on L1
    token_budget: int = 0         # 0 = consume the whole corpus

    # --- io --------------------------------------------------------------
    seed: int = 1234

    @property
    def l2_ratio(self) -> float:
        return 1.0 - self.l1_ratio

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["special_tokens"] = list(self.special_tokens)
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PipelineConfig":
        known = {f: d[f] for f in cls.__dataclass_fields__ if f in d}
        if "special_tokens" in known:
            known["special_tokens"] = tuple(known["special_tokens"])
        return cls(**known)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PipelineConfig":
        import yaml

        with open(path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        # allow a nested "config:" block or a flat mapping
        data = raw.get("config", raw)
        return cls.from_dict(data)
