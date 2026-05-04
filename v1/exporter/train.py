"""Train a model variant on filtered Tiny Shakespeare.

Usage:
  python3 train.py                                  # train DEFAULT_MODEL
  python3 train.py --model mri_3x3x96               # train an existing variant
  python3 train.py --create mri_3x3x96 \\
                   --n_layer 3 --n_head 3 --n_embd 96
                                                    # scaffold + train a NEW variant
"""

from __future__ import annotations

import argparse
import math
import time
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F

from mri_config import (
    CHARSET,
    DATA_PATH,
    DEFAULT_MODEL,
    encode,
    filter_text,
    load_model_info,
    write_model_info,
)
from model import GPT  # via NANOGPT_DIR sys.path injection in mri_config

DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"

SEED = 1337
BATCH_SIZE = 64
MAX_ITERS = 5000
EVAL_INTERVAL = 250
EVAL_ITERS = 50
LR = 3e-3
WEIGHT_DECAY = 0.1
WARMUP_ITERS = 200
MIN_LR = 3e-4


def get_data() -> str:
    if not DATA_PATH.exists():
        print(f"Downloading tiny shakespeare to {DATA_PATH} ...")
        urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    raw = DATA_PATH.read_text()
    text = filter_text(raw)
    print(f"Raw chars: {len(raw):,}  filtered: {len(text):,}")
    print(f"Vocab: {len(CHARSET)} chars: {CHARSET!r}")
    return text


def make_splits(ids: torch.Tensor, frac: float = 0.9):
    n = int(frac * len(ids))
    return ids[:n], ids[n:]


def get_batch(data, block_size, batch_size, device):
    ix = torch.randint(0, len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + 1 + block_size] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, splits, block_size, device):
    out = {}
    model.eval()
    for split_name, data in splits.items():
        losses = torch.zeros(EVAL_ITERS)
        for k in range(EVAL_ITERS):
            x, y = get_batch(data, block_size, BATCH_SIZE, device)
            _, loss = model(x, targets=y)
            losses[k] = loss.item()
        out[split_name] = losses.mean().item()
    model.train()
    return out


def lr_at(it: int) -> float:
    if it < WARMUP_ITERS:
        return LR * it / WARMUP_ITERS
    progress = (it - WARMUP_ITERS) / max(1, MAX_ITERS - WARMUP_ITERS)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return MIN_LR + coeff * (LR - MIN_LR)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL, help="existing model name (dir under v1/models/)")
    parser.add_argument("--create", default=None, help="scaffold a NEW model with this name and train it")
    parser.add_argument("--n_layer", type=int, default=None)
    parser.add_argument("--n_head", type=int, default=None)
    parser.add_argument("--n_embd", type=int, default=None)
    parser.add_argument("--block_size", type=int, default=16)
    parser.add_argument("--description", default="")
    args = parser.parse_args()

    if args.create:
        if args.n_layer is None or args.n_head is None or args.n_embd is None:
            parser.error("--create requires --n_layer, --n_head, --n_embd")
        info = write_model_info(
            args.create,
            n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd,
            block_size=args.block_size, description=args.description,
        )
        print(f"created config: {info.config_path}")
    else:
        info = load_model_info(args.model)

    print(f"training: {info.display_name} ({info.name})  ~{info.estimated_params():,} params")

    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"device: {device}")

    text = get_data()
    ids = torch.tensor(encode(text), dtype=torch.long)
    train_data, val_data = make_splits(ids)
    print(f"train tokens: {len(train_data):,}  val tokens: {len(val_data):,}")

    cfg = info.gpt_config()
    model = GPT(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY, betas=(0.9, 0.99))

    splits = {"train": train_data, "val": val_data}
    block_size = cfg.block_size

    best_val = float("inf")
    t0 = time.time()
    for it in range(MAX_ITERS + 1):
        for g in optimizer.param_groups:
            g["lr"] = lr_at(it)

        if it % EVAL_INTERVAL == 0 or it == MAX_ITERS:
            losses = estimate_loss(model, splits, block_size, device)
            elapsed = time.time() - t0
            print(f"step {it:5d} | train {losses['train']:.4f} | val {losses['val']:.4f} | lr {lr_at(it):.4f} | {elapsed:6.1f}s")
            if losses["val"] < best_val:
                best_val = losses["val"]
                torch.save({
                    "model_state": model.state_dict(),
                    "config": {
                        "n_layer": cfg.n_layer,
                        "n_head": cfg.n_head,
                        "n_embd": cfg.n_embd,
                        "block_size": cfg.block_size,
                        "vocab_size": cfg.vocab_size,
                    },
                    "val_loss": best_val,
                    "step": it,
                }, info.ckpt_path)

        if it == MAX_ITERS:
            break

        x, y = get_batch(train_data, block_size, BATCH_SIZE, device)
        _, loss = model(x, targets=y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    print(f"\nbest val loss: {best_val:.4f}")
    print(f"saved checkpoint -> {info.ckpt_path}")

    # Quick sanity sample
    model.eval()
    with torch.no_grad():
        prompt = "the king "
        ctx = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
        out_ids = ctx.clone()
        for _ in range(80):
            ctx_in = out_ids[:, -cfg.block_size:]
            logits, _ = model(ctx_in)
            next_id = torch.distributions.Categorical(logits=logits[:, -1, :] / 0.8).sample()
            out_ids = torch.cat([out_ids, next_id.unsqueeze(0)], dim=1)
        from mri_config import decode
        print(f"\nsample: {decode(out_ids[0].tolist())!r}")


if __name__ == "__main__":
    main()
