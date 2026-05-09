"""Loaders for the DiT (diffusion transformer) model + Stable Diffusion VAE.

Bundled separately from the nanoGPT loader because:
- DiT comes from `v1/DiT/models.py` (vendored upstream), not nanoGPT.
- Weights are fetched at runtime (~2.7 GB DiT + ~80 MB SD VAE), not bundled.
- Inference is iterative (50 denoising steps), not autoregressive.

Functions:
    download_dit_xl2(ckpt_path)   — fetch DiT-XL/2 256×256 checkpoint
    download_vae(vae_dir)         — fetch SD VAE (stabilityai/sd-vae-ft-mse)
    load_dit(info)                — instantiate DiT-XL/2 + load ckpt
    load_vae(vae_dir)             — instantiate AutoencoderKL + load weights
"""

from __future__ import annotations

import sys
import time
import urllib.request
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DIT_DIR = ROOT / "DiT"
sys.path.insert(0, str(DIT_DIR))   # so `from models import DiT_XL_2` works

# DiT-XL/2 256×256 weights (Facebook official, CC BY-NC 4.0).
# This is the only public DiT checkpoint that exists — DiT-S/B/L weren't
# released. See docs/dit-integration-plan.md Phase 0 for the full picture.
DIT_XL2_URL = "https://dl.fbaipublicfiles.com/DiT/models/DiT-XL-2-256x256.pt"
DIT_XL2_BYTES = 2_710_000_000   # ~2.7 GB; rough estimate for progress display

# Stable Diffusion VAE — encodes RGB images to 4-channel latents and back.
# DiT operates entirely in latent space; we use the VAE only to decode the
# final denoised latent to an image we can show in the UI.
SD_VAE_REPO = "stabilityai/sd-vae-ft-mse"


def _download_with_progress(url: str, dst: Path, expected_bytes: int | None = None,
                             on_progress=None) -> None:
    """Stream a file to disk with a progress callback. Atomic via a `.part`
    suffix so an interrupted download doesn't leave a half-written ckpt."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_suffix(dst.suffix + ".part")
    if part.exists():
        part.unlink()

    print(f"[dit_loader] fetching {url}", file=sys.stderr)
    t0 = time.time()
    last_log = t0
    with urllib.request.urlopen(url) as resp, open(part, "wb") as f:
        total = int(resp.headers.get("Content-Length") or expected_bytes or 0)
        done = 0
        chunk = 1 << 20  # 1 MB
        while True:
            buf = resp.read(chunk)
            if not buf:
                break
            f.write(buf)
            done += len(buf)
            now = time.time()
            if now - last_log >= 1.0:
                pct = (done / total * 100) if total else 0
                rate = done / (1024 * 1024) / max(0.001, now - t0)
                print(
                    f"[dit_loader]   {done / 1024 / 1024:.1f} / "
                    f"{total / 1024 / 1024:.1f} MB ({pct:.1f}%) at {rate:.1f} MB/s",
                    file=sys.stderr,
                )
                last_log = now
                if on_progress:
                    on_progress(done, total)

    part.rename(dst)
    print(
        f"[dit_loader] done: {dst.name} ({dst.stat().st_size / 1024 / 1024:.1f} MB, "
        f"{time.time() - t0:.1f}s)",
        file=sys.stderr,
    )


def download_dit_xl2(ckpt_path: Path, on_progress=None) -> Path:
    """Fetch the DiT-XL/2 256×256 checkpoint to `ckpt_path` if missing.
    Returns the path of the on-disk ckpt (whether newly downloaded or
    already present). Raises on download failure (interrupted, 404, etc.)."""
    ckpt_path = Path(ckpt_path)
    if ckpt_path.exists() and ckpt_path.stat().st_size > 1_000_000_000:
        # Already on disk and at least roughly the right size — trust it.
        return ckpt_path
    _download_with_progress(DIT_XL2_URL, ckpt_path, DIT_XL2_BYTES, on_progress)
    return ckpt_path


def download_vae(vae_dir: Path, on_progress=None) -> Path:
    """Fetch the Stable Diffusion VAE to `vae_dir` if missing. Uses
    huggingface_hub via diffusers' AutoencoderKL.from_pretrained, which
    caches to ~/.cache/huggingface and saves a clean copy to `vae_dir`.
    Returns the directory path (suitable for AutoencoderKL.from_pretrained).

    Raises RuntimeError if `diffusers` (or its transitive deps) can't
    import in the current environment. The caller can decide whether
    that's fatal — Phase 1 of the integration runs the trace WITHOUT the
    VAE (we only need it to decode the final latent to an RGB image,
    which is a Phase-2 feature)."""
    vae_dir = Path(vae_dir)
    if (vae_dir / "config.json").exists():
        return vae_dir
    try:
        from diffusers import AutoencoderKL
    except (ImportError, RuntimeError) as e:
        # Catch RuntimeError too: diffusers' lazy-loaded modules raise
        # RuntimeError on transitive import failure (e.g. peft requiring a
        # newer transformers than what's installed). The error message
        # bubbles up but the DiT trace itself doesn't need the VAE.
        raise RuntimeError(
            f"Couldn't import diffusers.AutoencoderKL ({type(e).__name__}: {e}). "
            "The DiT trace + visualization works without the VAE — image "
            "decoding (Phase 2) is what needs it. Try: "
            "pip install -U 'transformers>=4.43' 'accelerate>=1.0' 'peft>=0.11'"
        ) from e
    print(f"[dit_loader] fetching SD VAE from {SD_VAE_REPO}", file=sys.stderr)
    vae = AutoencoderKL.from_pretrained(SD_VAE_REPO)
    vae_dir.mkdir(parents=True, exist_ok=True)
    vae.save_pretrained(vae_dir)
    if on_progress:
        on_progress(1, 1)
    return vae_dir


def load_dit(info, ckpt_path: Path, device: str = "cpu"):
    """Instantiate DiT-XL/2 and load the checkpoint. `info` is a ModelInfo
    with kind='diffusion'. Returns a torch.nn.Module in eval mode."""
    if info.kind != "diffusion":
        raise ValueError(f"load_dit called for non-diffusion model {info.name}")
    # Lazy import — pulls in timm, which is optional if you only run LM models.
    from models import DiT_XL_2  # type: ignore[import-not-found]

    model = DiT_XL_2(
        input_size=info.input_size,
        num_classes=info.num_classes,
        learn_sigma=info.learn_sigma,
    )
    state = torch.load(ckpt_path, map_location=device)
    if isinstance(state, dict) and "ema" in state:
        # train.py-style checkpoint with both raw and ema weights; prefer ema.
        state = state["ema"]
    model.load_state_dict(state, strict=True)
    model.eval()
    model.to(device)
    return model


def load_vae(vae_dir: Path, device: str = "cpu"):
    """Load the Stable Diffusion VAE for decoding DiT latents to RGB."""
    try:
        from diffusers import AutoencoderKL
    except ImportError as e:
        raise RuntimeError("diffusers required to load the VAE") from e
    vae = AutoencoderKL.from_pretrained(str(vae_dir))
    vae.eval()
    vae.to(device)
    return vae
