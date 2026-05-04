"""Reusable trace utilities shared by export_trace.py, generate.py, server.py.

- forward_with_trace: runs one forward pass, captures every intermediate tensor
- make_ir: builds the IR JSON for one trace
- write_step: persists IR + per-tensor JSON files into a step_<idx>/ subdir
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from mri_config import ModelInfo, TracePolicy
from model import GPT  # via NANOGPT_DIR sys.path injection in mri_config


# -- Trace forward ----------------------------------------------------------

def forward_with_trace(
    model: GPT,
    idx: torch.Tensor,
    policy: TracePolicy | None = None,
) -> dict[str, torch.Tensor]:
    """Re-implement model.forward step by step, recording every intermediate.

    idx: shape (T,) long tensor (single sequence).
    policy: which blocks/heads to record. None = trace everything.
    Returns trace dict keyed by tensor id; values are 2D tensors.
    """
    if policy is None:
        policy = TracePolicy()
    cfg = model.config
    assert idx.dim() == 1
    T = idx.size(0)
    nh = cfg.n_head
    C = cfg.n_embd
    hs = C // nh

    trace: dict[str, torch.Tensor] = {}

    wte = model.transformer.wte.weight
    wpe = model.transformer.wpe.weight

    tok_emb = wte[idx]
    pos_ids = torch.arange(T, dtype=torch.long, device=idx.device)
    pos_emb = wpe[pos_ids]
    x = tok_emb + pos_emb

    trace["token_embedding"] = tok_emb
    trace["position_embedding"] = pos_emb
    trace["x_embedded"] = x

    for li, block in enumerate(model.transformer.h):
        prefix = f"block_{li}"
        keep_block = policy.includes_block(li)

        ln1_w = block.ln_1.weight
        ln1_b = block.ln_1.bias if block.ln_1.bias is not None else torch.zeros_like(ln1_w)
        x_ln1 = F.layer_norm(x, ln1_w.shape, ln1_w, ln1_b, eps=1e-5)
        if keep_block: trace[f"{prefix}.ln1"] = x_ln1

        c_attn = block.attn.c_attn
        qkv = x_ln1 @ c_attn.weight.t()
        if c_attn.bias is not None:
            qkv = qkv + c_attn.bias
        q_all, k_all, v_all = qkv.split(C, dim=-1)

        q_heads = q_all.view(T, nh, hs).transpose(0, 1).contiguous()
        k_heads = k_all.view(T, nh, hs).transpose(0, 1).contiguous()
        v_heads = v_all.view(T, nh, hs).transpose(0, 1).contiguous()

        causal = torch.tril(torch.ones(T, T, device=idx.device))

        head_outputs = []
        for h in range(nh):
            q = q_heads[h]
            k = k_heads[h]
            v = v_heads[h]
            scores = (q @ k.t()) / math.sqrt(hs)
            scores_masked = scores.masked_fill(causal == 0, float("-inf"))
            probs = F.softmax(scores_masked, dim=-1)
            out = probs @ v

            if keep_block and policy.includes_head(h):
                trace[f"{prefix}.attn.h{h}.q"] = q
                trace[f"{prefix}.attn.h{h}.k"] = k
                trace[f"{prefix}.attn.h{h}.v"] = v
                trace[f"{prefix}.attn.h{h}.scores"] = scores
                trace[f"{prefix}.attn.h{h}.scores_masked"] = scores_masked
                trace[f"{prefix}.attn.h{h}.probs"] = probs
                trace[f"{prefix}.attn.h{h}.output"] = out
            head_outputs.append(out)

        concat = torch.cat(head_outputs, dim=-1)
        if keep_block: trace[f"{prefix}.attn.concat"] = concat

        c_proj = block.attn.c_proj
        attn_proj = concat @ c_proj.weight.t()
        if c_proj.bias is not None:
            attn_proj = attn_proj + c_proj.bias
        if keep_block: trace[f"{prefix}.attn.proj"] = attn_proj

        x = x + attn_proj
        if keep_block: trace[f"{prefix}.resid1"] = x

        ln2_w = block.ln_2.weight
        ln2_b = block.ln_2.bias if block.ln_2.bias is not None else torch.zeros_like(ln2_w)
        x_ln2 = F.layer_norm(x, ln2_w.shape, ln2_w, ln2_b, eps=1e-5)
        if keep_block: trace[f"{prefix}.ln2"] = x_ln2

        mlp = block.mlp
        h_fc = x_ln2 @ mlp.c_fc.weight.t()
        if mlp.c_fc.bias is not None:
            h_fc = h_fc + mlp.c_fc.bias
        if keep_block: trace[f"{prefix}.mlp.fc"] = h_fc

        h_gelu = F.gelu(h_fc)
        if keep_block: trace[f"{prefix}.mlp.gelu"] = h_gelu

        h_proj = h_gelu @ mlp.c_proj.weight.t()
        if mlp.c_proj.bias is not None:
            h_proj = h_proj + mlp.c_proj.bias
        if keep_block: trace[f"{prefix}.mlp.proj"] = h_proj

        x = x + h_proj
        if keep_block: trace[f"{prefix}.resid2"] = x

    lnf_w = model.transformer.ln_f.weight
    lnf_b = model.transformer.ln_f.bias if model.transformer.ln_f.bias is not None else torch.zeros_like(lnf_w)
    x_final = F.layer_norm(x, lnf_w.shape, lnf_w, lnf_b, eps=1e-5)
    trace["ln_f"] = x_final

    logits = x_final @ model.lm_head.weight.t()
    trace["logits"] = logits

    return trace


# -- IR construction --------------------------------------------------------

def make_ir(
    cfg: Any,
    tokens: list[int],
    token_strs: list[str],
    trace: dict[str, torch.Tensor],
    weights_source: str,
    model_name: str = "",
    display_name: str = "",
    tokenizer_name: str = "char",
    policy: TracePolicy | None = None,
    weights_meta: dict[str, dict] | None = None,
) -> dict:
    if policy is None:
        policy = TracePolicy()
    if weights_meta is None:
        weights_meta = {}
    nodes = []

    def node(id_, type_, label, inputs, formula, shape, axes, view="heatmap"):
        """Activation node — per-step value computed during the forward pass."""
        nodes.append({
            "id": id_,
            "type": type_,
            "label": label,
            "inputs": inputs,
            "formula_template": formula,
            "shape": list(shape),
            "axes": axes,
            "data_ref": f"tensors/{id_}.json",
            "data_kind": "activation",
            "visual": {"default_view": view},
        })

    def wnode(id_, label, shape, axes, type_="weight"):
        """Weight node — persistent learnable parameter, shared across steps."""
        meta = weights_meta.get(id_, {})
        skipped = meta.get("skipped")
        nodes.append({
            "id": id_,
            "type": type_,
            "label": label,
            "inputs": [],
            "formula_template": "(learned parameter)",
            "shape": list(shape),
            "axes": axes,
            "data_ref": None if skipped else f"../weights/{id_}.json",
            "data_kind": "weight",
            "skipped": skipped,
            "visual": {"default_view": "heatmap"},
        })

    T = len(tokens)
    C = cfg.n_embd
    nh = cfg.n_head
    hs = C // nh
    V = cfg.vocab_size

    # Vocab labels: only included for small vocabs (char-level). For BPE we
    # leave them out to avoid 50K-element axis label arrays.
    from mri_tokenizers import make_tokenizer
    tok = make_tokenizer(tokenizer_name)
    vocab_labels_full = tok.vocab_labels()

    seq_axis = {"name": "pos", "labels": token_strs}
    embd_axis = {"name": "channel", "size": C}
    head_axis = {"name": "channel", "size": hs}
    mlp_axis = {"name": "channel", "size": 4 * C}
    vocab_axis = (
        {"name": "vocab", "labels": vocab_labels_full}
        if vocab_labels_full is not None else
        {"name": "vocab", "size": V}
    )
    vocab_idx_axis = {"name": "vocab_idx", "size": cfg.vocab_size}
    pos_idx_axis = {"name": "pos_idx", "size": cfg.block_size}

    # --- Embedding tables (weights) ---
    wnode("wte", "Token Embedding Table",
          (cfg.vocab_size, C), [vocab_idx_axis, embd_axis])
    wnode("wpe", "Position Embedding Table",
          (cfg.block_size, C), [pos_idx_axis, embd_axis])

    node("token_embedding", "embedding_lookup", "Token Embedding",
         ["wte", "token_ids"],
         "tok_emb[t, j] = wte[token_ids[t], j]",
         (T, C), [seq_axis, embd_axis])
    node("position_embedding", "embedding_lookup", "Position Embedding",
         ["wpe", "pos_ids"],
         "pos_emb[t, j] = wpe[t, j]",
         (T, C), [seq_axis, embd_axis])
    node("x_embedded", "add", "Add Embeddings",
         ["token_embedding", "position_embedding"],
         "x[t, j] = tok_emb[t, j] + pos_emb[t, j]",
         (T, C), [seq_axis, embd_axis])

    prev_resid = "x_embedded"
    for li in range(cfg.n_layer):
        p = f"block_{li}"
        if not policy.includes_block(li):
            continue
        # --- LN1 weights + activation ---
        wnode(f"{p}.ln1.gamma", f"Block {li} · LN1 γ",
              (1, C), [{"name": "_", "size": 1}, embd_axis])
        wnode(f"{p}.ln1.beta", f"Block {li} · LN1 β",
              (1, C), [{"name": "_", "size": 1}, embd_axis])
        node(f"{p}.ln1", "layernorm", f"Block {li} · LayerNorm 1",
             [prev_resid, f"{p}.ln1.gamma", f"{p}.ln1.beta"],
             "y[t, j] = gamma[j] * (x[t, j] - mean_t) / sqrt(var_t + eps) + beta[j]",
             (T, C), [seq_axis, embd_axis])
        for h in range(nh):
            if not policy.includes_head(h):
                continue
            wnode(f"{p}.attn.h{h}.Wq", f"Block {li} · Head {h} · Wq",
                  (C, hs), [embd_axis, head_axis])
            wnode(f"{p}.attn.h{h}.Wk", f"Block {li} · Head {h} · Wk",
                  (C, hs), [embd_axis, head_axis])
            wnode(f"{p}.attn.h{h}.Wv", f"Block {li} · Head {h} · Wv",
                  (C, hs), [embd_axis, head_axis])
            node(f"{p}.attn.h{h}.q", "matmul", f"Block {li} · Head {h} · Q",
                 [f"{p}.ln1", f"{p}.attn.h{h}.Wq"],
                 f"Q[t, j] = sum_k X[t, k] * Wq_h{h}[k, j]",
                 (T, hs), [seq_axis, head_axis])
            node(f"{p}.attn.h{h}.k", "matmul", f"Block {li} · Head {h} · K",
                 [f"{p}.ln1", f"{p}.attn.h{h}.Wk"],
                 f"K[t, j] = sum_k X[t, k] * Wk_h{h}[k, j]",
                 (T, hs), [seq_axis, head_axis])
            node(f"{p}.attn.h{h}.v", "matmul", f"Block {li} · Head {h} · V",
                 [f"{p}.ln1", f"{p}.attn.h{h}.Wv"],
                 f"V[t, j] = sum_k X[t, k] * Wv_h{h}[k, j]",
                 (T, hs), [seq_axis, head_axis])
            node(f"{p}.attn.h{h}.scores", "attention_score", f"Block {li} · Head {h} · Scores",
                 [f"{p}.attn.h{h}.q", f"{p}.attn.h{h}.k"],
                 f"S[i, j] = (sum_k Q[i, k] * K[j, k]) / sqrt({hs})",
                 (T, T), [seq_axis, seq_axis])
            node(f"{p}.attn.h{h}.scores_masked", "causal_mask",
                 f"Block {li} · Head {h} · Scores (masked)",
                 [f"{p}.attn.h{h}.scores"],
                 "S'[i, j] = S[i, j] if j <= i else -inf",
                 (T, T), [seq_axis, seq_axis])
            node(f"{p}.attn.h{h}.probs", "softmax", f"Block {li} · Head {h} · Attention",
                 [f"{p}.attn.h{h}.scores_masked"],
                 "P[i, j] = exp(S'[i, j]) / sum_k exp(S'[i, k])",
                 (T, T), [seq_axis, seq_axis])
            node(f"{p}.attn.h{h}.output", "matmul", f"Block {li} · Head {h} · Output",
                 [f"{p}.attn.h{h}.probs", f"{p}.attn.h{h}.v"],
                 "O[i, j] = sum_k P[i, k] * V[k, j]",
                 (T, hs), [seq_axis, head_axis])

        traced_heads = [h for h in range(nh) if policy.includes_head(h)]
        node(f"{p}.attn.concat", "concat", f"Block {li} · Concat Heads",
             [f"{p}.attn.h{h}.output" for h in traced_heads],
             "C[t, h*hs + j] = O_h[t, j]",
             (T, C), [seq_axis, embd_axis])
        wnode(f"{p}.attn.Wo", f"Block {li} · Wo (output proj)",
              (C, C), [embd_axis, embd_axis])
        node(f"{p}.attn.proj", "matmul", f"Block {li} · Output Projection",
             [f"{p}.attn.concat", f"{p}.attn.Wo"],
             "Y[t, j] = sum_k C[t, k] * Wo[k, j]",
             (T, C), [seq_axis, embd_axis])
        node(f"{p}.resid1", "add", f"Block {li} · Residual 1",
             [prev_resid, f"{p}.attn.proj"],
             "y[t, j] = x[t, j] + attn_out[t, j]",
             (T, C), [seq_axis, embd_axis])
        wnode(f"{p}.ln2.gamma", f"Block {li} · LN2 γ",
              (1, C), [{"name": "_", "size": 1}, embd_axis])
        wnode(f"{p}.ln2.beta", f"Block {li} · LN2 β",
              (1, C), [{"name": "_", "size": 1}, embd_axis])
        node(f"{p}.ln2", "layernorm", f"Block {li} · LayerNorm 2",
             [f"{p}.resid1", f"{p}.ln2.gamma", f"{p}.ln2.beta"],
             "y[t, j] = gamma[j] * (x[t, j] - mean_t) / sqrt(var_t + eps) + beta[j]",
             (T, C), [seq_axis, embd_axis])
        wnode(f"{p}.mlp.Wfc", f"Block {li} · Wfc (MLP up)",
              (C, 4 * C), [embd_axis, mlp_axis])
        node(f"{p}.mlp.fc", "matmul", f"Block {li} · MLP fc (4x)",
             [f"{p}.ln2", f"{p}.mlp.Wfc"],
             "h[t, j] = sum_k X[t, k] * Wfc[k, j]",
             (T, 4 * C), [seq_axis, mlp_axis])
        node(f"{p}.mlp.gelu", "gelu", f"Block {li} · GELU",
             [f"{p}.mlp.fc"],
             "y[t, j] = GELU(h[t, j])",
             (T, 4 * C), [seq_axis, mlp_axis])
        wnode(f"{p}.mlp.Wproj", f"Block {li} · Wproj (MLP down)",
              (4 * C, C), [mlp_axis, embd_axis])
        node(f"{p}.mlp.proj", "matmul", f"Block {li} · MLP proj",
             [f"{p}.mlp.gelu", f"{p}.mlp.Wproj"],
             "y[t, j] = sum_k h[t, k] * Wproj[k, j]",
             (T, C), [seq_axis, embd_axis])
        node(f"{p}.resid2", "add", f"Block {li} · Residual 2",
             [f"{p}.resid1", f"{p}.mlp.proj"],
             "y[t, j] = x[t, j] + mlp_out[t, j]",
             (T, C), [seq_axis, embd_axis])
        prev_resid = f"{p}.resid2"

    wnode("ln_f.gamma", "Final LN γ",
          (1, C), [{"name": "_", "size": 1}, embd_axis])
    wnode("ln_f.beta", "Final LN β",
          (1, C), [{"name": "_", "size": 1}, embd_axis])
    node("ln_f", "layernorm", "Final LayerNorm",
         [prev_resid, "ln_f.gamma", "ln_f.beta"],
         "y[t, j] = gamma[j] * (x[t, j] - mean_t) / sqrt(var_t + eps) + beta[j]",
         (T, C), [seq_axis, embd_axis])
    node("logits", "matmul", "Logits",
         ["ln_f", "wte"],  # lm_head weights are tied to wte
         "logits[t, v] = sum_k x[t, k] * wte[v, k]",
         (T, V), [seq_axis, vocab_axis])

    edges = []
    node_ids = {n["id"] for n in nodes}
    for n in nodes:
        for inp in n["inputs"]:
            if inp in node_ids:
                edges.append({"from": inp, "to": n["id"]})

    last_logits = trace["logits"][-1]
    probs_t = F.softmax(last_logits, dim=-1)
    topk = torch.topk(probs_t, k=min(5, probs_t.numel()))
    top_preds = [
        {"token_id": int(i.item()), "token_str": tok.decode_single(int(i.item())),
         "prob": float(p.item())}
        for p, i in zip(topk.values, topk.indices)
    ]
    pred_id = int(last_logits.argmax().item())
    pred_str = tok.decode_single(pred_id)

    return {
        "model": {
            "name": model_name or "nanoGPT-mri-v1",
            "display_name": display_name or model_name or "nanoGPT-mri-v1",
            "type": "decoder-only-transformer",
            "tokenizer": tokenizer_name,
            "n_layer": cfg.n_layer,
            "n_head": cfg.n_head,
            "n_embd": cfg.n_embd,
            "head_dim": cfg.n_embd // cfg.n_head,
            "block_size": cfg.block_size,
            "vocab_size": cfg.vocab_size,
            "weights_source": weights_source,
        },
        "input": {
            "prompt": tok.decode(tokens),
            "tokens": tokens,
            "token_strs": token_strs,
        },
        "prediction": {
            "next_token_id": pred_id,
            "next_token_str": pred_str,
            "top_k": top_preds,
        },
        "vocab": vocab_labels_full,  # null for big-vocab models
        "nodes": nodes,
        "edges": edges,
    }


# -- Tensor serialization ---------------------------------------------------

def _sanitize_floats(arr) -> list:
    """Convert numpy array to list, replacing inf/nan with None."""
    flat = arr.flatten().tolist()
    return [None if (isinstance(v, float) and (math.isinf(v) or math.isnan(v))) else v for v in flat]


def write_tensor(path: Path, t: torch.Tensor) -> None:
    arr = t.detach().cpu().numpy()
    payload = {
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "data": _sanitize_floats(arr),
    }
    with open(path, "w") as f:
        json.dump(payload, f, separators=(",", ":"))


# -- Weight extraction ------------------------------------------------------

def extract_weights(model: GPT, policy: TracePolicy | None = None) -> dict[str, torch.Tensor]:
    """Pull EVERY learnable parameter out of the model, organized by node id.

    The trace policy intentionally does NOT restrict extraction here. Live mode
    (WebGPU forward pass) needs the full weight set even when only a few blocks
    are visualized in static mode. Visualization-side restrictions live in
    make_ir (which weight nodes appear) and write_weights (which weights get
    JSON for cell-level display).
    """
    # `policy` is accepted for signature compatibility but ignored here.
    _ = policy
    cfg = model.config
    nh = cfg.n_head
    C = cfg.n_embd
    hs = C // nh
    out: dict[str, torch.Tensor] = {}

    def as_2d(t: torch.Tensor) -> torch.Tensor:
        return t.unsqueeze(0) if t.dim() == 1 else t

    out["wte"] = model.transformer.wte.weight.detach()
    out["wpe"] = model.transformer.wpe.weight.detach()

    for li, block in enumerate(model.transformer.h):
        p = f"block_{li}"

        out[f"{p}.ln1.gamma"] = as_2d(block.ln_1.weight.detach())
        if block.ln_1.bias is not None:
            out[f"{p}.ln1.beta"] = as_2d(block.ln_1.bias.detach())

        # c_attn weight is (3*C, C). Linear y = x @ W^T; we transpose to
        # (C, 3*C) for display and split into Wq/Wk/Wv each (C, C). The same
        # split applies to the c_attn bias (3*C,) → bq/bk/bv each (C,).
        c_attn_W = block.attn.c_attn.weight.detach().t()  # (C, 3*C)
        Wq, Wk, Wv = c_attn_W.split(C, dim=-1)            # each (C, C)
        c_attn_b = block.attn.c_attn.bias.detach() if block.attn.c_attn.bias is not None else None
        if c_attn_b is not None:
            bq_full, bk_full, bv_full = c_attn_b.split(C, dim=-1)  # each (C,)
        for h in range(nh):
            cs = slice(h * hs, (h + 1) * hs)
            out[f"{p}.attn.h{h}.Wq"] = Wq[:, cs]  # (C, hs)
            out[f"{p}.attn.h{h}.Wk"] = Wk[:, cs]
            out[f"{p}.attn.h{h}.Wv"] = Wv[:, cs]
            if c_attn_b is not None:
                out[f"{p}.attn.h{h}.bq"] = as_2d(bq_full[cs])  # (1, hs)
                out[f"{p}.attn.h{h}.bk"] = as_2d(bk_full[cs])
                out[f"{p}.attn.h{h}.bv"] = as_2d(bv_full[cs])

        out[f"{p}.attn.Wo"] = block.attn.c_proj.weight.detach().t()  # (C, C)
        if block.attn.c_proj.bias is not None:
            out[f"{p}.attn.bo"] = as_2d(block.attn.c_proj.bias.detach())  # (1, C)

        out[f"{p}.ln2.gamma"] = as_2d(block.ln_2.weight.detach())
        if block.ln_2.bias is not None:
            out[f"{p}.ln2.beta"] = as_2d(block.ln_2.bias.detach())

        out[f"{p}.mlp.Wfc"] = block.mlp.c_fc.weight.detach().t()    # (C, 4C)
        out[f"{p}.mlp.Wproj"] = block.mlp.c_proj.weight.detach().t() # (4C, C)
        if block.mlp.c_fc.bias is not None:
            out[f"{p}.mlp.bfc"] = as_2d(block.mlp.c_fc.bias.detach())   # (1, 4C)
        if block.mlp.c_proj.bias is not None:
            out[f"{p}.mlp.bproj"] = as_2d(block.mlp.c_proj.bias.detach()) # (1, C)

    out["ln_f.gamma"] = as_2d(model.transformer.ln_f.weight.detach())
    if model.transformer.ln_f.bias is not None:
        out["ln_f.beta"] = as_2d(model.transformer.ln_f.bias.detach())

    return out


def write_weights(
    session_dir: Path,
    weights: dict[str, torch.Tensor],
    policy: TracePolicy | None = None,
) -> dict[str, dict]:
    """Write all weight tensors under session_dir/weights/ once per session.

    Each tensor is emitted both as JSON (for the existing static viewer) and
    as a raw float32 little-endian .bin (for WebGPU live mode). A
    weights_manifest.json lists every weight with shape + dtype + size so the
    browser can fetch them without parsing JSON.
    """
    if policy is None:
        policy = TracePolicy()
    weights_dir = session_dir / "weights"
    if weights_dir.exists():
        shutil.rmtree(weights_dir)
    weights_dir.mkdir(parents=True, exist_ok=True)

    meta: dict[str, dict] = {}
    manifest_entries: list[dict] = []
    for wid, t in weights.items():
        cells = int(t.numel())
        entry = {"shape": list(t.shape)}

        # JSON is only for the cell-level viewer (capped to keep payloads small).
        if policy.max_tensor_cells is not None and cells > policy.max_tensor_cells:
            entry["skipped"] = f"too_large ({cells:,} cells > cap {policy.max_tensor_cells:,})"
        else:
            write_tensor(weights_dir / f"{wid}.json", t)

        # BIN is always written — live mode (WebGPU) needs every weight in
        # the model regardless of which ones are visualized.
        arr = t.detach().cpu().to(torch.float32).contiguous().numpy()
        arr.tofile(weights_dir / f"{wid}.bin")
        manifest_entries.append({
            "id": wid,
            "shape": list(t.shape),
            "dtype": "float32",
            "byte_size": int(arr.nbytes),
            "bin_ref": f"{wid}.bin",
        })
        meta[wid] = entry

    # weights_manifest.json — single fetch tells the browser everything it
    # needs to load all weights for this model.
    with open(weights_dir / "weights_manifest.json", "w") as f:
        json.dump({
            "dtype": "float32",
            "endianness": "little",
            "weights": manifest_entries,
        }, f, indent=2)

    return meta


def write_step(
    session_dir: Path,
    step_idx: int,
    cfg: Any,
    tokens: list[int],
    token_strs: list[str],
    trace: dict[str, torch.Tensor],
    weights_source: str,
    model_name: str = "",
    display_name: str = "",
    tokenizer_name: str = "char",
    policy: TracePolicy | None = None,
    weights_meta: dict[str, dict] | None = None,
) -> dict:
    """Write step_<idx>/model_ir.json and step_<idx>/tensors/* under session_dir."""
    if policy is None:
        policy = TracePolicy()
    step_dir = session_dir / f"step_{step_idx}"
    tensor_dir = step_dir / "tensors"
    if step_dir.exists():
        shutil.rmtree(step_dir)
    tensor_dir.mkdir(parents=True, exist_ok=True)

    ir = make_ir(cfg, tokens, token_strs, trace, weights_source,
                 model_name, display_name, tokenizer_name, policy, weights_meta)

    # Write tensors that the trace recorded AND fit under the size cap.
    # Weight nodes are written separately (write_weights) and skip this loop.
    skipped: list[str] = []
    for n in ir["nodes"]:
        if n.get("data_kind") == "weight":
            continue
        tid = n["id"]
        if tid not in trace:
            n["data_ref"] = None
            n["skipped"] = "not_traced"
            continue
        cells = int(trace[tid].numel())
        if policy.max_tensor_cells is not None and cells > policy.max_tensor_cells:
            n["data_ref"] = None
            n["skipped"] = f"too_large ({cells:,} cells > cap {policy.max_tensor_cells:,})"
            skipped.append(tid)
            continue
        write_tensor(tensor_dir / f"{tid}.json", trace[tid])

    # Re-write IR after annotating skips.
    with open(step_dir / "model_ir.json", "w") as f:
        json.dump(ir, f, indent=2)

    if skipped and step_idx == 0:
        print(f"  step 0: skipped {len(skipped)} oversized tensor(s) "
              f"(cap = {policy.max_tensor_cells:,} cells)")

    return ir


# -- Model loading ----------------------------------------------------------

def load_model(model_name: str, use_ckpt: bool = True) -> tuple[GPT, str, "ModelInfo"]:
    """Build the named model and load its weights.

    For source="pretrained" models, fetches HF weights via GPT.from_pretrained
    on first use and caches them as ckpt.pt.
    """
    from mri_config import ModelInfo, load_model_info

    info: ModelInfo = load_model_info(model_name)
    cfg = info.gpt_config()

    # Pretrained path: fetch from HF if we don't have a ckpt yet.
    if info.source == "pretrained":
        if not info.ckpt_path.exists():
            if not info.pretrained_id:
                raise RuntimeError(f"{model_name}: source=pretrained but no pretrained_id set")
            print(f"fetching pretrained '{info.pretrained_id}' from HuggingFace (first run, ~500MB)…")
            model = GPT.from_pretrained(info.pretrained_id)
            info.dir.mkdir(parents=True, exist_ok=True)
            torch.save({
                "model_state": model.state_dict(),
                "config": {
                    "n_layer": cfg.n_layer, "n_head": cfg.n_head, "n_embd": cfg.n_embd,
                    "block_size": cfg.block_size, "vocab_size": cfg.vocab_size,
                },
                "source": "pretrained", "pretrained_id": info.pretrained_id,
            }, info.ckpt_path)
            model.eval()
            return model, f"pretrained ({info.pretrained_id})", info
        # else fall through to ckpt load below

    model = GPT(cfg)
    if use_ckpt and info.ckpt_path.exists():
        ckpt = torch.load(info.ckpt_path, map_location="cpu")
        ck_cfg = ckpt.get("config", {})
        for k in ("n_layer", "n_head", "n_embd", "block_size", "vocab_size"):
            if k in ck_cfg and ck_cfg[k] != getattr(cfg, k):
                raise RuntimeError(
                    f"{model_name}: ckpt config mismatch on {k}: "
                    f"ckpt={ck_cfg[k]} vs config.json={getattr(cfg, k)}"
                )
        model.load_state_dict(ckpt["model_state"])
        if info.source == "pretrained":
            weights_source = f"pretrained ({info.pretrained_id})"
        else:
            weights_source = (
                f"trained (val_loss={ckpt.get('val_loss', float('nan')):.4f}, "
                f"step={ckpt.get('step', '?')})"
            )
    else:
        weights_source = "random" if not use_ckpt else "random (no ckpt found — run train.py first)"
    model.eval()
    return model, weights_source, info
