"""DiT diffusion-trace exporter.

Parallel to generate.py but for DiT (class-conditioned image diffusion).
Each "step" here is one denoising step (not one generated token), and the
session captures the full 50-step DDPM trajectory so the user can scrub
between steps and inspect every intermediate.

Per step we capture:

    Model-level:
      x_t              [4, 32, 32]   noisy latent at this step
      timestep         [1, 1]        scalar t (e.g. 980, 960, ...)
      class_label      [1, 1]        class id (e.g. 207 = golden retriever)
      t_emb            [1, hidden]   sinusoidal + MLP timestep embedding
      y_emb            [1, hidden]   class embedding lookup
      c                [1, hidden]   conditioning vector (t_emb + y_emb)
      x_patched        [num_patches, hidden]  PatchEmbed output
      x_pos            [num_patches, hidden]  + sin-cos pos embed
      x_after_blocks   [num_patches, hidden]  last block output
      eps_pred         [4, 32, 32]   model's predicted noise
      next_x           [4, 32, 32]   one DDPM step of denoising

    Per kept block (default = first + last per trace policy):
      block_<i>.x_in         [num_patches, hidden]
      block_<i>.norm1_out    [num_patches, hidden]
      block_<i>.modulated1   [num_patches, hidden]   shift+scale applied to norm1
      block_<i>.attn_out     [num_patches, hidden]   self-attention output
      block_<i>.x_post_attn  [num_patches, hidden]   x + gate_msa * attn_out
      block_<i>.norm2_out    [num_patches, hidden]
      block_<i>.modulated2   [num_patches, hidden]
      block_<i>.mlp_out      [num_patches, hidden]
      block_<i>.x_out        [num_patches, hidden]   block output

The 3-D image latents (4 × 32 × 32) are stored as flattened (4, 1024)
tiles — channels-as-rows. A future UX pass can split into 4 separate
channel tiles or add a dedicated image preview pane.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from mri_config import DEFAULT_MODEL, load_model_info, TracePolicy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA_ROOT = ROOT / "webapp" / "public" / "demo_data"

sys.path.insert(0, str(ROOT / "DiT"))


# ---------------------------------------------------------------------------
# Hook installer: monkey-patches DiT block forward to capture intermediates.
# We re-implement the block's forward with the same math but stash each
# substep's tensor in a dict that we read out per denoising step.
# ---------------------------------------------------------------------------

def _install_block_hooks(model, blocks_to_trace: list[int]):
    """Returns a `captures` dict that gets refilled on each model forward,
    plus a `restore` callback that puts the original forwards back. The dict
    is keyed by block index → dict of intermediate-name → tensor (CPU clone).
    Only blocks listed in `blocks_to_trace` populate; others are no-ops."""
    # `modulate(x, shift, scale) = x * (1 + scale) + shift` — same as upstream.
    def modulate(x, shift, scale):
        return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

    captures: dict[int, dict[str, torch.Tensor]] = {}
    originals: list[tuple[nn.Module, callable]] = []

    for bi, block in enumerate(model.blocks):
        if bi not in blocks_to_trace:
            continue
        orig = block.forward

        def make_traced_forward(bi=bi, block=block):
            def traced(x, c):
                """Mirror DiTBlock.forward but stash each intermediate."""
                rec = {}
                rec["x_in"] = x.detach().clone().cpu()
                # adaLN modulation: c → 6 × hidden, chunked into 6 × (1, hidden)
                ada = block.adaLN_modulation(c)
                shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = ada.chunk(6, dim=1)
                rec["adaLN_out"] = ada.detach().clone().cpu()
                # Attention path
                norm1 = block.norm1(x)
                rec["norm1_out"] = norm1.detach().clone().cpu()
                modulated1 = modulate(norm1, shift_msa, scale_msa)
                rec["modulated1"] = modulated1.detach().clone().cpu()
                attn = block.attn(modulated1)
                rec["attn_out"] = attn.detach().clone().cpu()
                x = x + gate_msa.unsqueeze(1) * attn
                rec["x_post_attn"] = x.detach().clone().cpu()
                # MLP path
                norm2 = block.norm2(x)
                rec["norm2_out"] = norm2.detach().clone().cpu()
                modulated2 = modulate(norm2, shift_mlp, scale_mlp)
                rec["modulated2"] = modulated2.detach().clone().cpu()
                mlp = block.mlp(modulated2)
                rec["mlp_out"] = mlp.detach().clone().cpu()
                x = x + gate_mlp.unsqueeze(1) * mlp
                rec["x_out"] = x.detach().clone().cpu()
                captures[bi] = rec
                return x
            return traced

        block.forward = make_traced_forward()
        originals.append((block, orig))

    def restore():
        for blk, orig in originals:
            blk.forward = orig

    return captures, restore


def _install_model_hooks(model):
    """Forward hooks on the embedders so we can capture model-level
    intermediates (t_emb, y_emb, x_patched). Returns captures dict + remover."""
    captures: dict[str, torch.Tensor] = {}
    handles = []

    def make_save(name):
        def hook(_module, _inputs, output):
            captures[name] = output.detach().clone().cpu()
        return hook

    handles.append(model.t_embedder.register_forward_hook(make_save("t_emb")))
    handles.append(model.y_embedder.register_forward_hook(make_save("y_emb")))
    handles.append(model.x_embedder.register_forward_hook(make_save("x_patched")))

    def remove():
        for h in handles:
            h.remove()

    return captures, remove


# ---------------------------------------------------------------------------
# IR builder. Produces the model_ir.json shape the webapp expects.
# Mirrors trace_utils.py's make_ir but built for DiT's adaLN block layout.
# ---------------------------------------------------------------------------

def _build_dit_ir(info, step_idx: int, timestep_value: int, class_label: int,
                  blocks_traced: list[int]) -> dict:
    """Construct the per-step IR. Activation nodes will be filled with
    real tensor data by `write_step_dit`; weight nodes are placeholders for
    now (Phase 2 wires them up from the model state dict)."""
    nodes: list[dict] = []
    n = info.hidden_size
    P = (info.input_size // info.patch_size) ** 2   # number of patches
    out_ch = info.in_channels * (2 if info.learn_sigma else 1)

    seq_axis = {"name": "patch", "labels": [f"p{i}" for i in range(P)]} if P <= 64 else {"name": "patch"}
    hidden_axis = {"name": "hidden", "size": n}
    channel_axis = {"name": "ch_x_pixel", "size": info.in_channels * info.input_size}
    pixel_axis = {"name": "pixel_row", "size": info.input_size}

    def anode(id_, label, shape, axes, formula, inputs, op_type="activation"):
        """Activation node: per-step tensor. `op_type` is the operator
        semantics (drives the contribution-highlight rules in the webapp's
        util/contributions.ts and the operator-symbol map in layouts.ts).
        Defaults to 'activation' for nodes that aren't a single op (e.g.
        plain pass-through values like timestep, class_label)."""
        nodes.append({
            "id": id_,
            "type": op_type,
            "label": label,
            "inputs": inputs,
            "formula_template": formula,
            "shape": list(shape),
            "axes": axes,
            "data_ref": f"tensors/{id_}.json",
            "data_kind": "activation",
            "visual": {"default_view": "heatmap"},
        })

    # Model-level conditioning + I/O
    anode("timestep", "timestep t",
          [1, 1], [{"name": "scalar"}, {"name": "scalar"}],
          f"t = {timestep_value} (denoising step {step_idx + 1}/{info.num_denoise_steps})",
          [])
    anode("class_label", "class label y",
          [1, 1], [{"name": "scalar"}, {"name": "scalar"}],
          f"y = {class_label} (ImageNet class)", [])
    anode("x_t", "noisy latent x_t",
          [info.in_channels * info.input_size, info.input_size],
          [channel_axis, pixel_axis],
          "Current latent at step t. Shape (4, 32, 32) flattened to (128, 32) — "
          "the 4 channels are stacked vertically, so rows 0-31 = channel 0, "
          "32-63 = channel 1, 64-95 = channel 2, 96-127 = channel 3. "
          "Drag the denoising slider above to watch this evolve from pure noise "
          "(t=999) toward the structured latent that decodes to your image (t≈0).",
          [])
    anode("t_emb", "timestep embedding",
          [1, n], [{"name": "scalar"}, hidden_axis],
          "TimestepEmbedder(t) = MLP(sinusoidal(t))",
          ["timestep"])
    anode("y_emb", "class embedding",
          [1, n], [{"name": "scalar"}, hidden_axis],
          "LabelEmbedder.embedding[y]",
          ["class_label"])
    anode("c", "conditioning c",
          [1, n], [{"name": "scalar"}, hidden_axis],
          "c = t_emb + y_emb",
          ["t_emb", "y_emb"], op_type="add")
    anode("x_patched", "patched latent",
          [P, n], [seq_axis, hidden_axis],
          "PatchEmbed(x_t): 32×32×4 → 16×16 patches → flatten → linear → hidden",
          ["x_t"], op_type="dit_patch_embed")
    anode("x_pos", "patched + pos_embed",
          [P, n], [seq_axis, hidden_axis],
          "x_patched + pos_embed (sin-cos 2D)",
          ["x_patched"], op_type="add")

    # Per-block intermediates (only for blocks in trace policy). The
    # op_type strings drive both the operator-symbol display (layouts.ts
    # OP_SYMBOL map) and the contribution-overlay rules (computeContributions
    # in util/contributions.ts). Names prefixed with "dit_" are
    # diffusion-transformer-specific; "add" / "layernorm" reuse the existing
    # LM-mode contribution semantics.
    last_block_out = "x_pos"
    for bi in blocks_traced:
        p = f"block_{bi}"
        anode(f"{p}.x_in", f"block {bi} input",
              [P, n], [seq_axis, hidden_axis],
              "(residual from previous block)",
              [last_block_out])
        anode(f"{p}.adaLN_out", f"block {bi} adaLN(c)",
              [1, 6 * n], [{"name": "scalar"}, {"name": "param", "size": 6 * n}],
              "adaLN_modulation(c) = SiLU then Linear → 6 × hidden, "
              "then chunked into [shift_msa, scale_msa, gate_msa, "
              "shift_mlp, scale_mlp, gate_mlp].",
              ["c"], op_type="dit_adaln")
        anode(f"{p}.norm1_out", f"block {bi} LN1(x)",
              [P, n], [seq_axis, hidden_axis],
              "LayerNorm without affine: x' = (x - μ) / σ. Each row is "
              "normalized independently, so output[i, j] depends on the "
              "whole input row i.",
              [f"{p}.x_in"], op_type="layernorm")
        anode(f"{p}.modulated1", f"block {bi} modulated LN1",
              [P, n], [seq_axis, hidden_axis],
              "modulate(norm1_out, shift_msa, scale_msa) = "
              "norm1_out * (1 + scale_msa) + shift_msa. Hover a cell to see "
              "norm1[i, j] + the scale_msa / shift_msa columns within adaLN_out.",
              [f"{p}.norm1_out", f"{p}.adaLN_out"], op_type="dit_modulate_msa")
        anode(f"{p}.attn_out", f"block {bi} attention output",
              [P, n], [seq_axis, hidden_axis],
              "Multi-head self-attention over patches (no causal mask): "
              "every output position attends to every input position. So "
              "output[i, j] depends on all (i', j') of the input.",
              [f"{p}.modulated1"], op_type="dit_attention")
        anode(f"{p}.x_post_attn", f"block {bi} post-attn residual",
              [P, n], [seq_axis, hidden_axis],
              "x_in + gate_msa * attn_out. Element-wise + per-column gate "
              "(gate_msa is a row vector broadcast across all patches).",
              [f"{p}.x_in", f"{p}.attn_out", f"{p}.adaLN_out"],
              op_type="dit_residual_msa")
        anode(f"{p}.norm2_out", f"block {bi} LN2(x)",
              [P, n], [seq_axis, hidden_axis],
              "LayerNorm without affine. Each row is normalized independently.",
              [f"{p}.x_post_attn"], op_type="layernorm")
        anode(f"{p}.modulated2", f"block {bi} modulated LN2",
              [P, n], [seq_axis, hidden_axis],
              "modulate(norm2_out, shift_mlp, scale_mlp) = "
              "norm2_out * (1 + scale_mlp) + shift_mlp.",
              [f"{p}.norm2_out", f"{p}.adaLN_out"], op_type="dit_modulate_mlp")
        anode(f"{p}.mlp_out", f"block {bi} MLP output",
              [P, n], [seq_axis, hidden_axis],
              "MLP: Linear(hidden→4*hidden) → GELU → Linear(4*hidden→hidden). "
              "Each output row is computed only from the corresponding input row.",
              [f"{p}.modulated2"], op_type="dit_mlp")
        anode(f"{p}.x_out", f"block {bi} output",
              [P, n], [seq_axis, hidden_axis],
              "x_post_attn + gate_mlp * mlp_out. Element-wise + per-column gate.",
              [f"{p}.x_post_attn", f"{p}.mlp_out", f"{p}.adaLN_out"],
              op_type="dit_residual_mlp")
        last_block_out = f"{p}.x_out"

    # Final layer + denoising step output
    anode("eps_pred", "predicted noise ε",
          [info.in_channels * info.input_size, info.input_size],
          [channel_axis, pixel_axis],
          "What the model thinks the noise IN x_t is. "
          "FinalLayer(x_after_blocks): adaLN(c) → modulated norm → linear → unpatch. "
          "Same (4, 32, 32) layout as x_t.",
          [last_block_out, "c"], op_type="dit_final")
    anode("next_x", "x_{t-1}",
          [info.in_channels * info.input_size, info.input_size],
          [channel_axis, pixel_axis],
          "One DDPM denoising step: posterior_mean(x_t, eps_pred, t). "
          "This becomes the next step's x_t. After 50 steps, decode via SD VAE.",
          ["x_t", "eps_pred"], op_type="dit_ddpm_step")

    # The final RGB image — terminal node of the whole pipeline. Same data
    # on every step (it's the VAE decode of x_0, computed once at the end
    # of the denoising loop), but listing it on every step lets the user
    # always navigate to it without scrubbing to the last step. The single
    # mode viewer special-cases `data_kind === "image"` to render the PNG
    # inline instead of as a heatmap. In flow mode it's the last panel:
    # `next_x   --[VAE.decode]-->   decoded_image`.
    nodes.append({
        "id": "decoded_image",
        "type": "vae_decode",
        "label": "decoded image (RGB)",
        "inputs": ["next_x"],
        "formula_template": (
            "VAE.decode(x_0 / 0.18215). The Stable Diffusion VAE upsamples "
            "the 4×32×32 latent into a 3×256×256 RGB image. Computed once "
            "at the end of the 50-step denoising — shown on every step for "
            "convenience, the data is the same."
        ),
        "shape": [info.input_size * 8, info.input_size * 8],
        "axes": [{"name": "y_pixel"}, {"name": "x_pixel"}],
        # data_ref points UP one level to the session-level final.png since
        # the image isn't tied to this step. The webapp resolves data_ref
        # relative to the step directory.
        "data_ref": "../final.png",
        "data_kind": "image",
        "visual": {"default_view": "image"},
    })

    return {
        "model": {
            "name": info.name,
            "type": "diffusion",
            "kind": "diffusion",
            "depth": info.depth,
            "hidden_size": info.hidden_size,
            "num_heads": info.num_heads,
            "patch_size": info.patch_size,
            "input_size": info.input_size,
            "num_classes": info.num_classes,
            "display_name": info.display_name,
        },
        "denoising_step": step_idx,
        "timestep_value": int(timestep_value),
        "class_label": int(class_label),
        "nodes": nodes,
        "vocab": None,   # diffusion has no vocab; kept for shape-compat
    }


# ---------------------------------------------------------------------------
# Tensor I/O. Reuses the same JSON shape as nanoGPT's exporter.
# ---------------------------------------------------------------------------

def _flatten_to_2d(t: torch.Tensor) -> torch.Tensor:
    """The webapp viewer expects 2D tensors. Flatten higher-dim tensors:
    - (B, T, H) → (T, H) for B=1
    - (B, C, H, W) → (C*H, W) for B=1 (channels stacked vertically)
    - (C, H, W)   → (C*H, W) (image-latent path: out["sample"][0])
    - (C, H, W)   handled the same — channels stacked vertically
    - 1-D scalar → (1, 1)"""
    t = t.detach()
    if t.dim() == 0:
        return t.reshape(1, 1)
    if t.dim() == 1:
        return t.reshape(1, -1)
    if t.dim() == 2:
        return t
    if t.dim() == 3 and t.shape[0] == 1:
        return t.squeeze(0)                        # (1, T, H) → (T, H)
    if t.dim() == 3:
        c, h, w = t.shape
        return t.reshape(c * h, w)                 # (C, H, W) → (C*H, W)
    if t.dim() == 4 and t.shape[0] == 1:
        c, h, w = t.shape[1], t.shape[2], t.shape[3]
        return t.squeeze(0).reshape(c * h, w)      # (1, C, H, W) → (C*H, W)
    raise ValueError(f"Unhandled tensor shape {tuple(t.shape)}")


def _write_tensor_json(path: Path, t: torch.Tensor) -> None:
    arr = _flatten_to_2d(t)
    arr_np = arr.float().cpu().numpy()
    # Use null for non-finite to preserve compatibility with the LM JSON
    # format (which uses null for masked attention cells).
    flat = arr_np.flatten()
    data = [None if not np.isfinite(v) else float(v) for v in flat]
    with open(path, "w") as f:
        json.dump({
            "shape": list(arr.shape),
            "dtype": "float32",
            "data": data,
        }, f)


def _wipe_session(out_dir: Path) -> None:
    if not out_dir.exists():
        return
    for child in out_dir.iterdir():
        if child.is_dir() and child.name.startswith("step_"):
            shutil.rmtree(child)
    # Wipe both the session JSON and the final-image PNG so a follow-up
    # generate that fails at the VAE step doesn't leave a stale image
    # behind that no longer matches the current run.
    for f in (out_dir / "session.json", out_dir / "vocab.json", out_dir / "final.png"):
        if f.exists():
            f.unlink()


# ---------------------------------------------------------------------------
# Main entry point.
# ---------------------------------------------------------------------------

def generate_dit_session(
    model_name: str,
    class_label: int = 207,            # 207 = golden retriever
    num_denoise_steps: int | None = None,
    seed: int = 0,
    device: str | None = None,
) -> dict:
    """Run DiT inference end-to-end, capturing per-step intermediates.

    Writes:
        v1/webapp/public/demo_data/<model>/session.json
        v1/webapp/public/demo_data/<model>/step_<i>/model_ir.json
        v1/webapp/public/demo_data/<model>/step_<i>/tensors/*.json

    Returns the session dict (same JSON written to session.json).
    """
    info = load_model_info(model_name)
    if info.kind != "diffusion":
        raise ValueError(f"{model_name} is kind={info.kind}; use generate.py for LM models")

    if num_denoise_steps is None:
        num_denoise_steps = info.num_denoise_steps
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)

    # Lazy imports — these need timm + the vendored DiT/diffusion code.
    from dit_loader import load_dit
    from diffusion import create_diffusion

    print(f"[generate_dit] loading {info.display_name} on {device}…", file=sys.stderr)
    model = load_dit(info, info.dir / "ckpt.pt", device=device)
    diffusion = create_diffusion(str(num_denoise_steps))

    out_dir = DATA_ROOT / model_name
    _wipe_session(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    blocks_traced = info.trace.blocks if info.trace.blocks is not None else list(range(info.depth))

    # Initial noise
    latent = torch.randn(1, info.in_channels, info.input_size, info.input_size, device=device)
    y = torch.tensor([class_label], device=device)
    model_kwargs = dict(y=y)

    block_caps, restore_blocks = _install_block_hooks(model, blocks_traced)
    model_caps, remove_model_hooks = _install_model_hooks(model)

    print(f"[generate_dit] running {num_denoise_steps}-step DDPM (class={class_label})…", file=sys.stderr)
    t0 = time.time()
    steps_meta: list[dict] = []
    try:
        gen = diffusion.p_sample_loop_progressive(
            model, latent.shape, latent, clip_denoised=False,
            model_kwargs=model_kwargs, device=device, progress=False,
        )
        # The progressive loop runs from the LAST timestep down to 0. The
        # reverse list of timesteps is in `diffusion.timestep_map` (after
        # space_timesteps respacing).
        timesteps_desc = list(range(diffusion.num_timesteps))[::-1]
        for step_idx, out in enumerate(gen):
            t_value_internal = timesteps_desc[step_idx]
            # Map the internal index back to the original 1000-step timestep
            # for display purposes.
            t_display = diffusion.timestep_map[t_value_internal] if hasattr(diffusion, "timestep_map") else t_value_internal

            # Extract this step's captures: model_caps was overwritten each
            # forward; block_caps[bi] was overwritten per kept block.
            step_dir = out_dir / f"step_{step_idx}"
            tensor_dir = step_dir / "tensors"
            tensor_dir.mkdir(parents=True, exist_ok=True)

            # Build IR for this step
            ir = _build_dit_ir(info, step_idx, t_display, class_label, blocks_traced)

            # Collect all tensors that will go to disk
            tensors: dict[str, torch.Tensor] = {
                "timestep": torch.tensor([[float(t_display)]]),
                "class_label": torch.tensor([[float(class_label)]]),
                "x_t": latent.squeeze(0).cpu(),    # before this step's forward
                "t_emb": model_caps.get("t_emb"),
                "y_emb": model_caps.get("y_emb"),
                "x_patched": model_caps.get("x_patched"),
                "eps_pred": out["eps"][0].cpu() if "eps" in out else out["pred_xstart"][0].cpu(),
                "next_x": out["sample"][0].cpu(),
            }
            # c = t_emb + y_emb (DiT computes this internally; we mirror)
            if model_caps.get("t_emb") is not None and model_caps.get("y_emb") is not None:
                tensors["c"] = model_caps["t_emb"] + model_caps["y_emb"]
            # x_pos isn't separately captured — it's x_patched + pos_embed.
            # Reconstruct from x_patched + model.pos_embed.
            if model_caps.get("x_patched") is not None:
                tensors["x_pos"] = model_caps["x_patched"] + model.pos_embed.detach().cpu()

            # Per-block intermediates
            for bi in blocks_traced:
                rec = block_caps.get(bi, {})
                for k, v in rec.items():
                    tensors[f"block_{bi}.{k}"] = v

            # Apply trace policy size cap and write
            cap = info.trace.max_tensor_cells
            for n in ir["nodes"]:
                if n.get("data_kind") == "weight":
                    continue
                # Image nodes carry their own static data_ref (the PNG path);
                # don't overwrite it with the tensor-loop's not_traced bookkeeping.
                if n.get("data_kind") == "image":
                    continue
                tid = n["id"]
                t = tensors.get(tid)
                if t is None:
                    n["data_ref"] = None
                    n["skipped"] = "not_traced"
                    continue
                arr = _flatten_to_2d(t)
                if cap is not None and arr.numel() > cap:
                    n["data_ref"] = None
                    n["skipped"] = f"too_large ({arr.numel():,} cells > cap {cap:,})"
                    continue
                _write_tensor_json(tensor_dir / f"{tid}.json", t)

            with open(step_dir / "model_ir.json", "w") as f:
                json.dump(ir, f, indent=2)

            steps_meta.append({
                "idx": step_idx,
                "denoising_step": step_idx,
                "timestep_value": int(t_display),
                "input_token_ids": [],     # diffusion has no tokens; field kept for shape-compat
                "input_strs": [],
                "context_truncated": False,
                "predicted_token_id": class_label,
                "predicted_token_str": str(class_label),
                "predicted_prob": 1.0,     # not meaningful for diffusion
                "argmax_token_id": class_label,
                "argmax_token_str": str(class_label),
                "top_k": [],
            })

            # Advance the latent for the next step
            latent = out["sample"]
            if step_idx % 10 == 0:
                print(f"[generate_dit]   step {step_idx}/{num_denoise_steps} (t={int(t_display)})", file=sys.stderr)

    finally:
        restore_blocks()
        remove_model_hooks()

    elapsed = time.time() - t0

    # Empty vocab.json so the webapp's vocab loader doesn't 404
    with open(out_dir / "vocab.json", "w") as f:
        json.dump({"tokenizer": "diffusion", "vocab": []}, f)

    # Decode the final latent → RGB image via our minimal SD VAE. This is
    # what makes the result actually look like an image of the requested class
    # instead of just a 4-channel latent. Best-effort: skip the image step
    # if the VAE can't load (the trace itself is still useful).
    final_image_path: str | None = None
    try:
        from sd_vae import load_sd_vae, latent_to_pil
        print(f"[generate_dit] decoding final latent via SD VAE…", file=sys.stderr)
        t_vae = time.time()
        vae = load_sd_vae(local_dir=info.dir / "vae", device=device)
        # `latent` here is x_0 (after the last denoising step). p_sample_loop
        # returns it in the model's output range; we just decode without rescaling.
        img = latent_to_pil(latent[0].cpu(), vae)
        img.save(out_dir / "final.png")
        final_image_path = "final.png"
        print(f"[generate_dit]   image saved ({time.time() - t_vae:.1f}s)", file=sys.stderr)
    except Exception as e:
        print(f"[generate_dit] VAE decode skipped: {e}", file=sys.stderr)

    session = {
        "kind": "diffusion",
        "model": info.to_public_dict() | {"weights_source": "pretrained"},
        "prompt": f"class:{class_label}",
        "prompt_tokens": [class_label],
        "prompt_strs": [f"class:{class_label}"],
        "generated_tokens": [],
        "generated_strs": [],
        "completion": f"image of class {class_label}",
        "n_steps": num_denoise_steps,
        "class_label": class_label,
        "num_denoise_steps": num_denoise_steps,
        "final_image": final_image_path,
        "sampling": {"sampler": "ddpm", "num_steps": num_denoise_steps, "seed": seed},
        "elapsed_seconds": elapsed,
        "steps": steps_meta,
    }

    with open(out_dir / "session.json", "w") as f:
        json.dump(session, f, indent=2)

    # Update the static models manifest so `_models.json` reflects has_session.
    _write_models_manifest()

    print(f"[generate_dit] done in {elapsed:.1f}s — wrote {num_denoise_steps} steps to {out_dir}", file=sys.stderr)
    return session


def _write_models_manifest() -> None:
    """Same logic as generate.py's helper; duplicated here to avoid a
    circular import. Writes demo_data/_models.json so the static fallback
    in the webapp picks up the new session."""
    from mri_config import list_models
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    entries = []
    for info in list_models():
        d = info.to_public_dict()
        d["has_session"] = (DATA_ROOT / info.name / "session.json").exists()
        entries.append(d)
    (DATA_ROOT / "_models.json").write_text(json.dumps({
        "default": DEFAULT_MODEL,
        "models": entries,
    }, indent=2) + "\n")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Run DiT inference and dump per-step traces.")
    p.add_argument("--model", default="dit_xl_2", help="model name (must be kind=diffusion)")
    p.add_argument("--class-label", type=int, default=207, help="ImageNet class id")
    p.add_argument("--steps", type=int, default=None, help="override num_denoise_steps")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    generate_dit_session(args.model, args.class_label, args.steps, args.seed)
