"""Model registry. A "model" is v1/models/<name>/{config.json, ckpt.pt}."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NANOGPT_DIR = ROOT / "nanoGPT"
MODELS_DIR = ROOT / "models"

sys.path.insert(0, str(NANOGPT_DIR))
from model import GPTConfig  # noqa: E402

from mri_tokenizers import CHARSET, make_tokenizer  # noqa: E402


# Backwards-compat re-exports — older code in train.py imports these names.
_char_tok = make_tokenizer("char")
STOI = _char_tok.stoi
ITOS = _char_tok.itos
VOCAB_SIZE = _char_tok.vocab_size  # only valid for char-vocab models

def encode(s: str) -> list[int]:
    return _char_tok.encode(s)

def decode(ids: list[int]) -> str:
    return _char_tok.decode(ids)

def filter_text(s: str) -> str:
    return _char_tok.filter_text(s)


# -- Model registry ---------------------------------------------------------

DEFAULT_MODEL = "mri_2x2x64"
DATA_PATH = HERE / "shakespeare.txt"


@dataclass
class TracePolicy:
    """Controls which subset of a forward pass gets recorded.

    Defaults: trace everything (small models). For large models, override to
    avoid writing hundreds of MB of JSON per step.
    """
    blocks: list[int] | None = None        # None = all blocks
    heads: list[int] | None = None         # None = all heads
    max_tensor_cells: int | None = None    # skip storing tensors over this size

    @classmethod
    def from_dict(cls, d: dict | None) -> "TracePolicy":
        if not d:
            return cls()
        return cls(
            blocks=d.get("blocks"),
            heads=d.get("heads"),
            max_tensor_cells=d.get("max_tensor_cells"),
        )

    def includes_block(self, li: int) -> bool:
        return self.blocks is None or li in self.blocks

    def includes_head(self, h: int) -> bool:
        return self.heads is None or h in self.heads


@dataclass
class ModelInfo:
    name: str
    display_name: str
    description: str
    tokenizer: str           # "char" or "gpt2"
    n_layer: int
    n_head: int
    n_embd: int
    block_size: int
    dropout: float
    bias: bool
    source: str = "trained"  # "trained" (we train it) or "pretrained" (from HF)
    pretrained_id: str | None = None  # e.g. "gpt2" for GPT.from_pretrained
    max_gen_tokens: int = 50          # cap on generate.n
    trace: TracePolicy = field(default_factory=TracePolicy)

    @property
    def dir(self) -> Path: return MODELS_DIR / self.name
    @property
    def config_path(self) -> Path: return self.dir / "config.json"
    @property
    def ckpt_path(self) -> Path: return self.dir / "ckpt.pt"

    def make_tokenizer(self):
        return make_tokenizer(self.tokenizer)

    def gpt_config(self) -> GPTConfig:
        tok = self.make_tokenizer()
        return GPTConfig(
            block_size=self.block_size,
            vocab_size=tok.vocab_size,
            n_layer=self.n_layer,
            n_head=self.n_head,
            n_embd=self.n_embd,
            dropout=self.dropout,
            bias=self.bias,
        )

    def estimated_params(self) -> int:
        n = self.n_embd
        per_block = 12 * n * n + 13 * n
        tok = self.make_tokenizer()
        wte = tok.vocab_size * n
        wpe = self.block_size * n
        ln_f = 2 * n
        return wte + wpe + ln_f + self.n_layer * per_block

    def to_public_dict(self) -> dict:
        tok = self.make_tokenizer()
        return {
            "name": self.name,
            "display_name": self.display_name,
            "description": self.description,
            "tokenizer": self.tokenizer,
            "source": self.source,
            "n_layer": self.n_layer,
            "n_head": self.n_head,
            "n_embd": self.n_embd,
            "head_dim": self.n_embd // self.n_head,
            "block_size": self.block_size,
            "vocab_size": tok.vocab_size,
            "dropout": self.dropout,
            "bias": self.bias,
            "estimated_params": self.estimated_params(),
            "max_gen_tokens": self.max_gen_tokens,
            "has_ckpt": self.ckpt_path.exists(),
            "trace": {
                "blocks": self.trace.blocks,
                "heads": self.trace.heads,
                "max_tensor_cells": self.trace.max_tensor_cells,
            },
        }


def load_model_info(name: str) -> ModelInfo:
    cfg_path = MODELS_DIR / name / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(
            f"No model config at {cfg_path}.\n"
            f"Create one with: python3 train.py --create {name} --n_layer L --n_head H --n_embd D"
        )
    raw = json.loads(cfg_path.read_text())
    if raw["n_embd"] % raw["n_head"] != 0:
        raise ValueError(f"{name}: n_head ({raw['n_head']}) must divide n_embd ({raw['n_embd']})")
    return ModelInfo(
        name=raw.get("name", name),
        display_name=raw.get("display_name", name),
        description=raw.get("description", ""),
        tokenizer=raw.get("tokenizer", "char"),
        n_layer=raw["n_layer"],
        n_head=raw["n_head"],
        n_embd=raw["n_embd"],
        block_size=raw["block_size"],
        dropout=raw.get("dropout", 0.0),
        bias=raw.get("bias", True),
        source=raw.get("source", "trained"),
        pretrained_id=raw.get("pretrained_id"),
        max_gen_tokens=raw.get("max_gen_tokens", 50),
        trace=TracePolicy.from_dict(raw.get("trace")),
    )


def list_models() -> list[ModelInfo]:
    if not MODELS_DIR.exists():
        return []
    out = []
    for d in sorted(MODELS_DIR.iterdir()):
        if not d.is_dir() or not (d / "config.json").exists():
            continue
        try:
            out.append(load_model_info(d.name))
        except Exception as e:
            print(f"WARN: skipping {d.name}: {e}", file=sys.stderr)
    return out


def write_model_info(name: str, n_layer: int, n_head: int, n_embd: int,
                     block_size: int = 16, dropout: float = 0.0, bias: bool = True,
                     tokenizer: str = "char",
                     display_name: str | None = None, description: str = "") -> ModelInfo:
    if n_embd % n_head != 0:
        raise ValueError(f"n_head ({n_head}) must divide n_embd ({n_embd})")
    d = MODELS_DIR / name
    d.mkdir(parents=True, exist_ok=True)
    cfg = {
        "name": name,
        "display_name": display_name or f"{n_layer}L · {n_head}H · {n_embd}d",
        "description": description,
        "tokenizer": tokenizer,
        "n_layer": n_layer,
        "n_head": n_head,
        "n_embd": n_embd,
        "block_size": block_size,
        "dropout": dropout,
        "bias": bias,
    }
    (d / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    return load_model_info(name)
