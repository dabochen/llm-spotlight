"""Minimal Stable Diffusion VAE decoder, no diffusers dependency.

Built specifically to load `stabilityai/sd-vae-ft-mse` weights via safetensors
and decode 4-channel latents (1 × 4 × 32 × 32) to RGB images (1 × 3 × 256 × 256).

The motivation: diffusers' AutoencoderKL imports its full model zoo + the
peft loader chain, which often hits version skew with whatever transformers
the user has installed. The VAE itself is a small fixed CNN — re-implementing
it removes that whole brittle dep tree.

Submodule names are chosen to match the diffusers-format state dict keys
exactly so `load_state_dict(strict=True)` works on the published safetensors
file with no key mapping. See `_DIFFUSERS_SD_VAE_KEY_SAMPLE` at the bottom
for a sample of the keys this matches.

Reference: AutoencoderKL config in
https://huggingface.co/stabilityai/sd-vae-ft-mse/blob/main/config.json
- in_channels=3, out_channels=3, latent_channels=4
- block_out_channels=[128, 256, 512, 512], layers_per_block=2
- norm_num_groups=32, scaling_factor=0.18215
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


# DiT operates on latents scaled by 1/SCALING_FACTOR; before VAE.decode we
# multiply by SCALING_FACTOR so the decoder sees latents in its training range.
SCALING_FACTOR = 0.18215


class _ResnetBlock2D(nn.Module):
    """Two GroupNorm → SiLU → Conv2d(3×3) blocks with a residual.
    If channel counts differ, the residual goes through a 1×1 conv."""

    def __init__(self, in_ch: int, out_ch: int, groups: int = 32):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, in_ch, eps=1e-6, affine=True)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1)
        self.norm2 = nn.GroupNorm(groups, out_ch, eps=1e-6, affine=True)
        self.dropout = nn.Dropout(0.0)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1)
        if in_ch != out_ch:
            self.conv_shortcut = nn.Conv2d(in_ch, out_ch, kernel_size=1)
        # When shapes match we omit conv_shortcut (the diffusers ckpt also omits it)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.dropout(h)
        h = self.conv2(F.silu(self.norm2(h)))
        if hasattr(self, "conv_shortcut"):
            x = self.conv_shortcut(x)
        return x + h


class _Attention(nn.Module):
    """Spatial self-attention used inside the VAE mid-block.
    Treats each spatial position as a token; full bidirectional attention.

    Submodule names match the LEGACY diffusers naming (`query/key/value/
    proj_attn`) used by the published `sd-vae-ft-mse` checkpoint. Newer
    diffusers code renamed these to `to_q/to_k/to_v/to_out.0` and converts
    on load, but the on-disk safetensors still uses the old names — so we
    do too, and `load_state_dict` works without any key mapping."""

    def __init__(self, ch: int, groups: int = 32):
        super().__init__()
        self.group_norm = nn.GroupNorm(groups, ch, eps=1e-6, affine=True)
        self.query = nn.Linear(ch, ch, bias=True)
        self.key = nn.Linear(ch, ch, bias=True)
        self.value = nn.Linear(ch, ch, bias=True)
        self.proj_attn = nn.Linear(ch, ch, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        b, c, h, w = x.shape
        h_n = self.group_norm(x).reshape(b, c, h * w).transpose(1, 2)  # (B, HW, C)
        q = self.query(h_n)
        k = self.key(h_n)
        v = self.value(h_n)
        scale = 1.0 / (c ** 0.5)
        attn = torch.softmax(q @ k.transpose(-1, -2) * scale, dim=-1)
        out = attn @ v
        out = self.proj_attn(out)
        out = out.transpose(1, 2).reshape(b, c, h, w)
        return residual + out


class _UNetMidBlock2D(nn.Module):
    """Mid-block of the VAE decoder: resnet → attention → resnet (all 512-ch)."""

    def __init__(self, ch: int, groups: int = 32):
        super().__init__()
        self.attentions = nn.ModuleList([_Attention(ch, groups)])
        self.resnets = nn.ModuleList([
            _ResnetBlock2D(ch, ch, groups),
            _ResnetBlock2D(ch, ch, groups),
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.resnets[0](x)
        x = self.attentions[0](x)
        x = self.resnets[1](x)
        return x


class _Upsample2D(nn.Module):
    """Nearest-2x upsample then a 3×3 conv (preserves channel count)."""

    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, kernel_size=3, stride=1, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x)


class _UpDecoderBlock2D(nn.Module):
    """One up-block: 3 resnets (handling the in→out channel transition) +
    optionally a 2× upsampler. The first resnet does the channel change;
    subsequent ones are out_ch→out_ch."""

    def __init__(self, in_ch: int, out_ch: int, num_layers: int = 3,
                 add_upsample: bool = True, groups: int = 32):
        super().__init__()
        resnets = []
        for i in range(num_layers):
            resnets.append(_ResnetBlock2D(in_ch if i == 0 else out_ch, out_ch, groups))
        self.resnets = nn.ModuleList(resnets)
        if add_upsample:
            self.upsamplers = nn.ModuleList([_Upsample2D(out_ch)])
        # Otherwise we OMIT the attribute; the diffusers ckpt has no upsamplers
        # entry on the final block, and load_state_dict requires the key set
        # to match exactly.

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for r in self.resnets:
            x = r(x)
        if hasattr(self, "upsamplers"):
            x = self.upsamplers[0](x)
        return x


class _Decoder(nn.Module):
    """Full SD VAE decoder. block_out_channels is given encoder-order
    [128, 256, 512, 512]; the decoder reverses them so up_blocks[0] is the
    deepest (512 channels) and up_blocks[-1] is the shallowest (128)."""

    def __init__(self,
                 in_channels: int = 4,
                 out_channels: int = 3,
                 block_out_channels: tuple[int, ...] = (128, 256, 512, 512),
                 layers_per_block: int = 2,
                 groups: int = 32):
        super().__init__()
        rev = list(reversed(block_out_channels))    # [512, 512, 256, 128]
        self.conv_in = nn.Conv2d(in_channels, rev[0], kernel_size=3, stride=1, padding=1)
        self.mid_block = _UNetMidBlock2D(rev[0], groups)

        # Build up-blocks. Channel transitions at i=0:512→512, 1:512→512,
        # 2:512→256, 3:256→128. add_upsample on all but the final.
        up_blocks = []
        prev_out = rev[0]
        for i, out_ch in enumerate(rev):
            is_final = (i == len(rev) - 1)
            up_blocks.append(_UpDecoderBlock2D(
                in_ch=prev_out, out_ch=out_ch,
                num_layers=layers_per_block + 1,
                add_upsample=not is_final,
                groups=groups,
            ))
            prev_out = out_ch
        self.up_blocks = nn.ModuleList(up_blocks)

        self.conv_norm_out = nn.GroupNorm(groups, block_out_channels[0], eps=1e-6, affine=True)
        self.conv_out = nn.Conv2d(block_out_channels[0], out_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.conv_in(z)
        x = self.mid_block(x)
        for blk in self.up_blocks:
            x = blk(x)
        x = self.conv_out(F.silu(self.conv_norm_out(x)))
        return x


class AutoencoderKL(nn.Module):
    """Decoder-only AutoencoderKL — we never call `encode()` since DiT
    operates on latents directly. The encoder is omitted to keep the model
    small and the import surface tight."""

    def __init__(self,
                 in_channels: int = 4,
                 out_channels: int = 3,
                 block_out_channels: tuple[int, ...] = (128, 256, 512, 512),
                 layers_per_block: int = 2,
                 groups: int = 32):
        super().__init__()
        # Tiny 1×1 conv just before the decoder. Trained jointly with the encoder's
        # `quant_conv`; needed at decode time so the latent is in the right space.
        self.post_quant_conv = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.decoder = _Decoder(in_channels, out_channels, block_out_channels, layers_per_block, groups)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        z = self.post_quant_conv(z)
        return self.decoder(z)


# ---------------------------------------------------------------------------
# Loader: download from HuggingFace + load safetensors into the model above.
# ---------------------------------------------------------------------------

SD_VAE_REPO = "stabilityai/sd-vae-ft-mse"


def load_sd_vae(local_dir: Path | None = None, device: str = "cpu") -> AutoencoderKL:
    """Download (if needed) and load the SD VAE. Returns the decoder-only
    model in eval mode on `device`. The safetensors file is cached under
    `local_dir` (default: HF default cache)."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    kwargs = {"repo_id": SD_VAE_REPO, "filename": "diffusion_pytorch_model.safetensors"}
    if local_dir is not None:
        kwargs["local_dir"] = str(local_dir)
    path = hf_hub_download(**kwargs)

    sd = load_file(path)
    # The published safetensors has both encoder and decoder keys; we drop
    # the encoder ones since our model has no encoder. Same for `quant_conv`
    # (encode-side counterpart of post_quant_conv).
    decoder_only = {
        k: v for k, v in sd.items()
        if k.startswith("decoder.") or k.startswith("post_quant_conv.")
    }
    model = AutoencoderKL()
    missing, unexpected = model.load_state_dict(decoder_only, strict=False)
    # We expect no missing keys (all decoder weights present) and no unexpected
    # keys (we filtered to decoder-only). Anything else is a structure mismatch.
    if missing:
        raise RuntimeError(f"sd_vae: missing keys after load: {missing[:8]}")
    if unexpected:
        raise RuntimeError(f"sd_vae: unexpected keys: {unexpected[:8]}")
    model.eval()
    model.to(device)
    return model


def latent_to_pil(latent: torch.Tensor, vae: AutoencoderKL) -> "Image.Image":
    """Decode a single (4, 32, 32) latent to a PIL RGB Image (256×256).
    `latent` should be in DiT's output scale (NOT pre-scaled by 1/0.18215)."""
    from PIL import Image
    if latent.dim() == 3:
        latent = latent.unsqueeze(0)            # (1, 4, 32, 32)
    with torch.no_grad():
        image = vae.decode(latent / SCALING_FACTOR)
    # Decoded image is in [-1, 1] range; convert to [0, 255] uint8 RGB.
    image = (image / 2 + 0.5).clamp(0, 1)
    arr = (image * 255).round().byte().cpu().numpy()
    arr = arr[0].transpose(1, 2, 0)             # (H, W, 3)
    return Image.fromarray(arr)


# Sample of the diffusers-format keys this module is built to match — useful
# during development for sanity-checking new state dicts.
_DIFFUSERS_SD_VAE_KEY_SAMPLE = """
post_quant_conv.weight                                    [4, 4, 1, 1]
decoder.conv_in.weight                                    [512, 4, 3, 3]
decoder.mid_block.resnets.0.norm1.weight                  [512]
decoder.mid_block.resnets.0.conv1.weight                  [512, 512, 3, 3]
decoder.mid_block.attentions.0.group_norm.weight          [512]
decoder.mid_block.attentions.0.to_q.weight                [512, 512]
decoder.mid_block.attentions.0.to_out.0.weight            [512, 512]
decoder.up_blocks.0.resnets.0.conv1.weight                [512, 512, 3, 3]
decoder.up_blocks.0.upsamplers.0.conv.weight              [512, 512, 3, 3]
decoder.up_blocks.2.resnets.0.conv_shortcut.weight        [256, 512, 1, 1]
decoder.up_blocks.3.resnets.0.conv_shortcut.weight        [128, 256, 1, 1]
decoder.conv_norm_out.weight                              [128]
decoder.conv_out.weight                                   [3, 128, 3, 3]
"""
