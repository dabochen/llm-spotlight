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
    """Unified model registry entry. The `kind` field discriminates between
    LM models (nanoGPT, GPT-2 — tokens in, tokens out, autoregressive) and
    diffusion models (DiT — class label + noise in, image latent out,
    iterative denoising). LM-only fields are optional when kind="diffusion"
    and vice versa; the loader fills the right ones based on config.json."""
    name: str
    display_name: str
    description: str
    # "lm" → autoregressive transformer (existing path).
    # "diffusion" → diffusion transformer (DiT). Different forward shape,
    # different fields below, different export pipeline.
    kind: str = "lm"
    # --- LM fields (used when kind="lm") ---
    tokenizer: str = "char"  # "char" or "gpt2"
    n_layer: int = 0
    n_head: int = 0
    n_embd: int = 0
    block_size: int = 0
    dropout: float = 0.0
    bias: bool = True
    max_gen_tokens: int = 50
    pretrained_id: str | None = None     # e.g. "gpt2" for GPT.from_pretrained
    # --- Diffusion fields (used when kind="diffusion") ---
    depth: int = 0                        # number of transformer blocks
    hidden_size: int = 0                  # transformer width
    num_heads: int = 0                    # attention heads (per block)
    mlp_ratio: float = 4.0                # mlp_hidden = hidden_size * mlp_ratio
    patch_size: int = 0                   # spatial patch size (DiT-XL/2 → 2)
    input_size: int = 0                   # latent spatial dim (DiT 256x256 → 32)
    in_channels: int = 0                  # latent channels (4 for SD VAE)
    num_classes: int = 0                  # 1000 for ImageNet
    learn_sigma: bool = True              # DiT predicts (eps, var); halves output channels
    num_denoise_steps: int = 50           # default DDPM steps for the demo
    # --- Common ---
    source: str = "trained"  # "trained" (we train it) or "pretrained" (downloaded)
    trace: TracePolicy = field(default_factory=TracePolicy)

    @property
    def dir(self) -> Path: return MODELS_DIR / self.name
    @property
    def config_path(self) -> Path: return self.dir / "config.json"
    @property
    def ckpt_path(self) -> Path: return self.dir / "ckpt.pt"

    def make_tokenizer(self):
        if self.kind != "lm":
            raise ValueError(f"{self.name} is kind={self.kind}; tokenizer only valid for lm")
        return make_tokenizer(self.tokenizer)

    def gpt_config(self) -> GPTConfig:
        if self.kind != "lm":
            raise ValueError(f"{self.name} is kind={self.kind}; gpt_config only valid for lm")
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
        if self.kind == "lm":
            n = self.n_embd
            per_block = 12 * n * n + 13 * n
            tok = self.make_tokenizer()
            wte = tok.vocab_size * n
            wpe = self.block_size * n
            ln_f = 2 * n
            return wte + wpe + ln_f + self.n_layer * per_block
        # DiT: rough head count.
        # patch_embed: in_ch * patch^2 * hidden
        # t_embedder: 256→hidden→hidden = 2 small linears
        # y_embedder: num_classes × hidden
        # pos_embed: num_patches × hidden (fixed)
        # final: hidden + adaLN(2*hidden) + linear(hidden → patch^2 * out_ch)
        # per block: ~12*hidden^2 + adaLN(hidden→6*hidden) + small biases
        h = self.hidden_size
        out_ch = self.in_channels * (2 if self.learn_sigma else 1)
        num_patches = (self.input_size // self.patch_size) ** 2
        patch_embed = self.in_channels * (self.patch_size ** 2) * h
        t_embed = 256 * h + h * h
        y_embed = self.num_classes * h
        pos_embed = num_patches * h
        per_block = 12 * h * h + 6 * h * h  # attn + mlp + adaLN
        final = h * h + h * (self.patch_size ** 2) * out_ch
        return patch_embed + t_embed + y_embed + pos_embed + self.depth * per_block + final

    def to_public_dict(self) -> dict:
        common = {
            "name": self.name,
            "display_name": self.display_name,
            "description": self.description,
            "kind": self.kind,
            "source": self.source,
            "estimated_params": self.estimated_params(),
            "has_ckpt": self.ckpt_path.exists(),
            "trace": {
                "blocks": self.trace.blocks,
                "heads": self.trace.heads,
                "max_tensor_cells": self.trace.max_tensor_cells,
            },
        }
        if self.kind == "lm":
            tok = self.make_tokenizer()
            return {
                **common,
                "tokenizer": self.tokenizer,
                "n_layer": self.n_layer,
                "n_head": self.n_head,
                "n_embd": self.n_embd,
                "head_dim": self.n_embd // self.n_head,
                "block_size": self.block_size,
                "vocab_size": tok.vocab_size,
                "dropout": self.dropout,
                "bias": self.bias,
                "max_gen_tokens": self.max_gen_tokens,
            }
        # diffusion
        return {
            **common,
            "depth": self.depth,
            "hidden_size": self.hidden_size,
            "num_heads": self.num_heads,
            "head_dim": self.hidden_size // self.num_heads if self.num_heads else 0,
            "mlp_ratio": self.mlp_ratio,
            "mlp_hidden": int(self.hidden_size * self.mlp_ratio),
            "patch_size": self.patch_size,
            "input_size": self.input_size,
            "in_channels": self.in_channels,
            "num_classes": self.num_classes,
            "learn_sigma": self.learn_sigma,
            "num_denoise_steps": self.num_denoise_steps,
            "num_patches": (self.input_size // self.patch_size) ** 2,
            # Convenience aliases so the webapp can reuse "n_layer"-shaped
            # logic where it doesn't matter (e.g. config strip rendering).
            "n_layer": self.depth,
            "n_head": self.num_heads,
            "n_embd": self.hidden_size,
        }


def load_model_info(name: str) -> ModelInfo:
    cfg_path = MODELS_DIR / name / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(
            f"No model config at {cfg_path}.\n"
            f"Create one with: python3 train.py --create {name} --n_layer L --n_head H --n_embd D"
        )
    raw = json.loads(cfg_path.read_text())
    kind = raw.get("kind", "lm")
    if kind == "diffusion":
        if raw["hidden_size"] % raw["num_heads"] != 0:
            raise ValueError(
                f"{name}: num_heads ({raw['num_heads']}) must divide hidden_size ({raw['hidden_size']})"
            )
        return ModelInfo(
            name=raw.get("name", name),
            display_name=raw.get("display_name", name),
            description=raw.get("description", ""),
            kind="diffusion",
            depth=raw["depth"],
            hidden_size=raw["hidden_size"],
            num_heads=raw["num_heads"],
            mlp_ratio=raw.get("mlp_ratio", 4.0),
            patch_size=raw["patch_size"],
            input_size=raw["input_size"],
            in_channels=raw.get("in_channels", 4),
            num_classes=raw.get("num_classes", 1000),
            learn_sigma=raw.get("learn_sigma", True),
            num_denoise_steps=raw.get("num_denoise_steps", 50),
            source=raw.get("source", "pretrained"),
            trace=TracePolicy.from_dict(raw.get("trace")),
        )
    # lm (default for backward compatibility)
    if raw["n_embd"] % raw["n_head"] != 0:
        raise ValueError(f"{name}: n_head ({raw['n_head']}) must divide n_embd ({raw['n_embd']})")
    return ModelInfo(
        name=raw.get("name", name),
        display_name=raw.get("display_name", name),
        description=raw.get("description", ""),
        kind="lm",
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
