"""Extract DiT-XL/2 weights from ckpt.pt → per-tensor .bin files.

Matches the layout the LM exporter uses for GPT-2 (see trace_utils.write_weights):
each tensor written as flat float32 little-endian, plus a weights_manifest.json
indexing them by id, shape, byte size, and bin file path.

Usage:
    python3 dit_extract_weights.py --model dit_xl_2

This is split out from generate_dit.py because:
  - It only needs to run ONCE per checkpoint (weights don't change with class
    label or seed), whereas generate_dit_session re-runs inference every time.
  - Output (~2.7 GB) goes under demo_data/<model>/weights/ — the gpu/weights_dit
    JS loader fetches from there.

Naming convention: the keys we write to disk are the IR-friendly names
(e.g. `block_0.attn.qkv` instead of `blocks.0.attn.qkv.weight`). This way
the JS loader and the IR generator agree on a single namespace.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from mri_config import load_model_info
from dit_loader import load_dit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA_ROOT = ROOT / "webapp" / "public" / "demo_data"


def _ir_name(state_key: str) -> str | None:
    """Map a state_dict key to our IR-friendly name. Return None to skip
    (e.g. for tensors we don't need at inference, like training masks)."""
    # Patch embedder
    if state_key == "x_embedder.proj.weight":
        return "x_embedder.proj.weight"      # Conv2d weight: (hidden, in_ch, p, p)
    if state_key == "x_embedder.proj.bias":
        return "x_embedder.proj.bias"
    # Position embedding (fixed sin-cos but stored as a parameter)
    if state_key == "pos_embed":
        return "pos_embed"                   # (1, num_patches, hidden)
    # Timestep embedder (Linear → SiLU → Linear)
    if state_key == "t_embedder.mlp.0.weight":
        return "t_embedder.fc1.weight"       # (hidden, freq_embed=256)
    if state_key == "t_embedder.mlp.0.bias":
        return "t_embedder.fc1.bias"
    if state_key == "t_embedder.mlp.2.weight":
        return "t_embedder.fc2.weight"       # (hidden, hidden)
    if state_key == "t_embedder.mlp.2.bias":
        return "t_embedder.fc2.bias"
    # Label embedder (lookup + dropout). The "+1" extra row at index num_classes
    # is the unconditional / null embedding for CFG; we keep it.
    if state_key == "y_embedder.embedding_table.weight":
        return "y_embedder.table"            # (num_classes+1, hidden)
    # Per-block weights
    if state_key.startswith("blocks."):
        # Strip "blocks." prefix and re-namespace as block_<i>
        rest = state_key[len("blocks."):]
        # rest looks like "0.attn.qkv.weight" or "27.adaLN_modulation.1.weight"
        i_str, _, sub = rest.partition(".")
        block_idx = int(i_str)
        prefix = f"block_{block_idx}"
        if sub == "attn.qkv.weight":  return f"{prefix}.attn.qkv.weight"
        if sub == "attn.qkv.bias":    return f"{prefix}.attn.qkv.bias"
        if sub == "attn.proj.weight": return f"{prefix}.attn.proj.weight"
        if sub == "attn.proj.bias":   return f"{prefix}.attn.proj.bias"
        if sub == "mlp.fc1.weight":   return f"{prefix}.mlp.fc1.weight"
        if sub == "mlp.fc1.bias":     return f"{prefix}.mlp.fc1.bias"
        if sub == "mlp.fc2.weight":   return f"{prefix}.mlp.fc2.weight"
        if sub == "mlp.fc2.bias":     return f"{prefix}.mlp.fc2.bias"
        # adaLN: nn.Sequential(SiLU, Linear) — index 1 is the Linear
        if sub == "adaLN_modulation.1.weight": return f"{prefix}.adaLN.weight"
        if sub == "adaLN_modulation.1.bias":   return f"{prefix}.adaLN.bias"
    # Final layer
    if state_key == "final_layer.linear.weight":
        return "final_layer.linear.weight"   # (patch²·out_ch, hidden)
    if state_key == "final_layer.linear.bias":
        return "final_layer.linear.bias"
    if state_key == "final_layer.adaLN_modulation.1.weight":
        return "final_layer.adaLN.weight"    # (2·hidden, hidden)
    if state_key == "final_layer.adaLN_modulation.1.bias":
        return "final_layer.adaLN.bias"
    return None


def extract(model_name: str, *, device: str = "cpu") -> dict:
    info = load_model_info(model_name)
    if info.kind != "diffusion":
        raise ValueError(f"{model_name} is kind={info.kind}; this script is DiT-only")

    print(f"[dit_extract] loading {info.display_name} ckpt…", file=sys.stderr)
    model = load_dit(info, info.dir / "ckpt.pt", device=device)

    out_dir = DATA_ROOT / model_name / "weights"
    out_dir.mkdir(parents=True, exist_ok=True)

    state = model.state_dict()
    manifest: list[dict] = []
    skipped: list[str] = []
    total_bytes = 0

    for key, tensor in state.items():
        ir_key = _ir_name(key)
        if ir_key is None:
            skipped.append(key)
            continue
        # Float32 little-endian. PyTorch's numpy() preserves layout.
        arr = tensor.detach().to(torch.float32).cpu().contiguous().numpy()
        bin_path = out_dir / f"{ir_key}.bin"
        bin_path.write_bytes(arr.tobytes(order="C"))
        manifest.append({
            "id": ir_key,
            "shape": list(tensor.shape),
            "dtype": "float32",
            "byte_size": int(arr.nbytes),
            "bin_ref": f"{ir_key}.bin",
        })
        total_bytes += int(arr.nbytes)

    manifest.sort(key=lambda e: e["id"])
    (out_dir / "weights_manifest.json").write_text(json.dumps({
        "dtype": "float32",
        "endianness": "little",
        "weights": manifest,
    }, indent=2) + "\n")

    print(
        f"[dit_extract] wrote {len(manifest)} tensors "
        f"({total_bytes / 1024 / 1024:.1f} MB) to {out_dir}",
        file=sys.stderr,
    )
    if skipped:
        print(f"[dit_extract] skipped {len(skipped)} state-dict keys (not "
              f"needed at inference): {skipped[:5]}{'…' if len(skipped) > 5 else ''}",
              file=sys.stderr)
    return {"count": len(manifest), "total_bytes": total_bytes}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="dit_xl_2")
    args = p.parse_args()
    extract(args.model)
