"""Per-model tokenizers. The tokenizer used by a model is declared in its
config.json under "tokenizer" and instantiated by `make_tokenizer`."""

from __future__ import annotations

from typing import Protocol


class Tokenizer(Protocol):
    name: str
    vocab_size: int

    def encode(self, s: str) -> list[int]: ...
    def decode(self, ids: list[int]) -> str: ...
    def decode_single(self, tid: int) -> str: ...
    def filter_text(self, s: str) -> str: ...
    def vocab_labels(self) -> list[str] | None: ...
    """Return labels for every vocab id (used as axis labels for logits/embeddings).
    Return None if the vocab is too large to enumerate (e.g. 50257 BPE tokens)."""


# -- Char tokenizer ---------------------------------------------------------

CHARSET = " abcdefghijklmnopqrstuvwxyz.,!?'-\n"  # 34 chars


class CharTokenizer:
    name = "char"

    def __init__(self) -> None:
        self.charset = CHARSET
        self.stoi = {c: i for i, c in enumerate(CHARSET)}
        self.itos = {i: c for c, i in self.stoi.items()}
        self.vocab_size = len(CHARSET)

    def encode(self, s: str) -> list[int]:
        return [self.stoi[c] for c in s.lower() if c in self.stoi]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids)

    def decode_single(self, tid: int) -> str:
        return self.itos.get(tid, "?")

    def filter_text(self, s: str) -> str:
        return "".join(c for c in s.lower() if c in self.stoi)

    def vocab_labels(self) -> list[str]:
        return list(CHARSET)

    def all_vocab_strings(self) -> list[str]:
        return list(CHARSET)


# -- GPT-2 BPE tokenizer ----------------------------------------------------

class BPETokenizer:
    """Wraps tiktoken's GPT-2 BPE encoding (50,257 tokens)."""

    name = "gpt2"

    def __init__(self) -> None:
        import tiktoken
        self._enc = tiktoken.get_encoding("gpt2")
        self.vocab_size = self._enc.n_vocab  # 50257

    def encode(self, s: str) -> list[int]:
        return self._enc.encode(s)

    def decode(self, ids: list[int]) -> str:
        return self._enc.decode(ids)

    def decode_single(self, tid: int) -> str:
        try:
            return self._enc.decode([tid])
        except Exception:
            return f"<{tid}>"

    def filter_text(self, s: str) -> str:
        # GPT-2 BPE handles arbitrary text; nothing to filter.
        return s

    def vocab_labels(self) -> list[str] | None:
        # 50257 is too many to ship as axis labels every render.
        # Frontend should label specific cells lazily via /api or a side fetch.
        return None

    def all_vocab_strings(self) -> list[str]:
        """Decode every vocab id once. Used to ship a vocab.json for live
        mode's predicted-token decoding."""
        return [self.decode_single(i) for i in range(self.vocab_size)]


# -- Factory ----------------------------------------------------------------

_REGISTRY: dict[str, Tokenizer] = {}


def make_tokenizer(name: str) -> Tokenizer:
    if name not in _REGISTRY:
        if name == "char":
            _REGISTRY[name] = CharTokenizer()
        elif name == "gpt2":
            _REGISTRY[name] = BPETokenizer()
        else:
            raise ValueError(f"unknown tokenizer: {name}")
    return _REGISTRY[name]
