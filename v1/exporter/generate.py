"""Autoregressive generation that writes a session of per-step traces.

Each step i: input is (prompt + first i generated tokens), output is the (i+1)th
generated token. Token sampling is greedy by default (deterministic).

Sessions are namespaced by model under webapp/public/demo_data/<model>/.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from mri_config import DEFAULT_MODEL, list_models, load_model_info
from mri_tokenizers import make_tokenizer
from trace_utils import (
    extract_weights, forward_with_trace, load_model, write_step, write_weights,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA_ROOT = ROOT / "webapp" / "public" / "demo_data"
MODELS_MANIFEST = DATA_ROOT / "_models.json"


def _sample(logits: torch.Tensor, temperature: float, top_k: int | None) -> int:
    if temperature <= 0:
        return int(logits.argmax().item())
    logits = logits / temperature
    if top_k is not None and top_k < logits.numel():
        v, _ = torch.topk(logits, top_k)
        logits = logits.masked_fill(logits < v[-1], float("-inf"))
    probs = F.softmax(logits, dim=-1)
    return int(torch.multinomial(probs, num_samples=1).item())


def _wipe_session(out_dir: Path) -> None:
    if not out_dir.exists():
        return
    for child in out_dir.iterdir():
        if child.is_dir() and child.name.startswith("step_"):
            shutil.rmtree(child)
    f = out_dir / "session.json"
    if f.exists():
        f.unlink()


def _write_models_manifest() -> None:
    """Write a top-level demo_data/_models.json so the frontend can discover
    available models without contacting the server."""
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    entries = []
    for info in list_models():
        d = info.to_public_dict()
        d["has_session"] = (DATA_ROOT / info.name / "session.json").exists()
        entries.append(d)
    MODELS_MANIFEST.write_text(json.dumps({
        "default": DEFAULT_MODEL,
        "models": entries,
    }, indent=2) + "\n")


def generate_session(
    model_name: str,
    prompt: str,
    n_new_tokens: int,
    temperature: float = 0.0,
    top_k: int | None = None,
    use_ckpt: bool = True,
) -> dict:
    if n_new_tokens < 1:
        raise ValueError("n_new_tokens must be >= 1")

    model, weights_source, info = load_model(model_name, use_ckpt=use_ckpt)
    cfg = model.config
    block_size = cfg.block_size
    tok = info.make_tokenizer()

    if n_new_tokens > info.max_gen_tokens:
        print(f"clamping n from {n_new_tokens} to {info.max_gen_tokens} (model cap)")
        n_new_tokens = info.max_gen_tokens

    prompt_tokens = tok.encode(tok.filter_text(prompt))
    if not prompt_tokens:
        raise ValueError("prompt is empty after tokenization")

    out_dir = DATA_ROOT / model_name
    _wipe_session(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Weights are persistent across all steps in this session — extract + write
    # once. Per-step IRs reference them via ../weights/<id>.json.
    weights = extract_weights(model, info.trace)
    weights_meta = write_weights(out_dir, weights, info.trace)

    # Tokenizer vocab — used by the live view to decode predicted token IDs
    # without bundling a JS BPE library. Char models have a 34-entry list,
    # GPT-2 BPE has 50,257 (~700KB JSON, one-time fetch per session).
    vocab_strings = tok.all_vocab_strings()
    with open(out_dir / "vocab.json", "w") as f:
        json.dump({"tokenizer": info.tokenizer, "vocab": vocab_strings}, f)

    generated_tokens: list[int] = []
    steps_meta: list[dict] = []

    t0 = time.time()
    with torch.no_grad():
        for step_idx in range(n_new_tokens):
            full = prompt_tokens + generated_tokens
            window = full[-block_size:]
            input_strs = [tok.decode_single(t) for t in window]
            idx = torch.tensor(window, dtype=torch.long)

            trace = forward_with_trace(model, idx, policy=info.trace)

            last_logits = trace["logits"][-1]
            next_id = _sample(last_logits, temperature, top_k)
            next_str = tok.decode_single(next_id)
            next_prob = float(F.softmax(last_logits, dim=-1)[next_id].item())

            ir = write_step(
                out_dir, step_idx, cfg, window, input_strs, trace, weights_source,
                model_name=info.name, display_name=info.display_name,
                tokenizer_name=info.tokenizer, policy=info.trace,
                weights_meta=weights_meta,
            )

            steps_meta.append({
                "idx": step_idx,
                "input_token_ids": window,
                "input_strs": input_strs,
                "context_truncated": len(full) > block_size,
                "predicted_token_id": next_id,
                "predicted_token_str": next_str,
                "predicted_prob": next_prob,
                "argmax_token_id": ir["prediction"]["next_token_id"],
                "argmax_token_str": ir["prediction"]["next_token_str"],
                "top_k": ir["prediction"]["top_k"],
            })
            generated_tokens.append(next_id)

    elapsed = time.time() - t0

    session = {
        "model": info.to_public_dict() | {"weights_source": weights_source},
        "prompt": prompt,
        "prompt_tokens": prompt_tokens,
        "prompt_strs": [tok.decode_single(t) for t in prompt_tokens],
        "generated_tokens": generated_tokens,
        "generated_strs": [tok.decode_single(t) for t in generated_tokens],
        "completion": tok.decode(prompt_tokens + generated_tokens),
        "n_steps": n_new_tokens,
        "sampling": {"temperature": temperature, "top_k": top_k},
        "elapsed_seconds": elapsed,
        "steps": steps_meta,
    }
    with open(out_dir / "session.json", "w") as f:
        json.dump(session, f, indent=2)

    _write_models_manifest()

    return session


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL, help="model name (dir under v1/models/)")
    parser.add_argument("--prompt", default="the king is", help="text prompt")
    parser.add_argument("--n", type=int, default=20, help="number of new tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.0, help="0 = greedy")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--random", action="store_true", help="use random weights instead of ckpt")
    args = parser.parse_args()

    session = generate_session(
        args.model,
        args.prompt,
        args.n,
        temperature=args.temperature,
        top_k=args.top_k,
        use_ckpt=not args.random,
    )

    info = load_model_info(args.model)
    print(f"model:    {info.display_name} ({info.name})  ~{info.estimated_params():,} params")
    print(f"weights:  {session['model']['weights_source']}")
    print(f"prompt:   {session['prompt']!r}")
    print(f"output:   {session['completion']!r}")
    print(f"steps:    {session['n_steps']}  ({session['elapsed_seconds']:.2f}s)")


if __name__ == "__main__":
    main()
