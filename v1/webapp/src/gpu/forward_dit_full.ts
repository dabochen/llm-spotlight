/** End-to-end DiT-XL/2 forward pass on GPU.
 *
 * Composes:
 *   forwardDitEntry  →  28 × forwardDitBlock  →  forwardDitFinal  →  unpatchify (CPU)
 *
 * Output: predicted noise `eps_pred` of shape (in_channels=4, H=32, W=32),
 * which the JS-side DDPM scheduler turns into the next x_{t-1}.
 *
 * Invariants kept here:
 *   - The conditioning vector `c` is computed once per pass (entry) and
 *     reused by every block + the final layer.
 *   - Block scratch buffers are allocated once and reused across all 28
 *     blocks via ping-pong on `x_a` / `x_b`.
 *   - The unpatchify happens on CPU because the output tensor is small
 *     (8 × 32 × 32 = 8K floats) and the layout is awkward to express in
 *     a single dispatch (it's a 6D einsum). */

import { makeBuffer } from "./pipelines";
import type { Pipelines } from "./pipelines";
import { forwardDitEntry, readbackBuffer, type DitArchitecture } from "./forward_dit_entry";
import {
  allocBlockScratch, disposeBlockScratch, disposeDitFinal,
  forwardDitBlock, forwardDitFinal,
} from "./forward_dit_block";
import type { DitWeightSet } from "./weights_dit";

/** Result of one full forward pass. eps is the model's noise prediction
 * (4 × 32 × 32 for DiT-XL/2). When `learn_sigma=true` (DiT default), the
 * model also outputs a learned log-variance that we expose via `var_pred`
 * for completeness, even though the canonical DDPM sampler ignores it
 * in favour of fixed_small variance. */
export interface DitForwardResult {
  /** (in_channels, H, W) — predicted noise. Shape (4, 32, 32) for DiT-XL/2. */
  eps: Float32Array;
  /** (in_channels, H, W) — predicted log-variance (learn_sigma path). */
  var_pred: Float32Array;
}

/** Run the full forward and return CPU arrays for eps + variance.
 *
 * Buffers allocated inside this call are all disposed before returning
 * (except the eps/var output which is CPU-side). The caller can call
 * this in a loop for the DDPM denoising trajectory. */
export async function forwardDitFull(
  device: GPUDevice,
  pipelines: Pipelines,
  weights: DitWeightSet,
  arch: DitArchitecture,
  x_t: Float32Array,
  classLabel: number,
  timestepValue: number,
): Promise<DitForwardResult> {
  const T = (arch.inputSize / arch.patchSize) ** 2;
  const out_ch = arch.inChannels * 2;             // learn_sigma=true
  const patch_out_dim = arch.patchSize * arch.patchSize * out_ch;

  // 1. Entry: patch_embed + pos + label + timestep MLP + c.
  const entry = await forwardDitEntry(
    device, pipelines, weights, arch, x_t, classLabel, timestepValue,
  );

  // 2. 28 blocks via ping-pong buffers.
  const scratch = allocBlockScratch(device, arch, T);
  const zeroBias = makeBuffer(device, arch.hidden * 6, "fwd:zero-bias");
  const xA = makeBuffer(device, T * arch.hidden, "fwd:xA");
  const xB = makeBuffer(device, T * arch.hidden, "fwd:xB");
  for (let i = 0; i < arch.depth; i++) {
    const enc = device.createCommandEncoder({ label: `fwd-blk-${i}` });
    const cur = i === 0 ? entry.x_pos : (i % 2 === 1 ? xA : xB);
    const nxt = i % 2 === 0 ? xA : xB;
    forwardDitBlock(
      device, enc, pipelines, weights, arch, T,
      i, cur, entry.c, scratch, zeroBias, nxt,
    );
    device.queue.submit([enc.finish()]);
  }
  // Last block (depth - 1 = 27): writes to xA when 27 % 2 === 1 → xA.
  // General: i=arch.depth-1, nxt = (i % 2 === 0) ? xA : xB.
  const x_after_blocks = ((arch.depth - 1) % 2 === 0) ? xA : xB;

  // 3. Final layer.
  const finalEnc = device.createCommandEncoder({ label: "fwd-final" });
  const finalBufs = forwardDitFinal(
    device, finalEnc, weights, arch, T, x_after_blocks, entry.c, scratch, zeroBias,
  );
  device.queue.submit([finalEnc.finish()]);

  // 4. Read back the linear output and unpatchify on CPU.
  const linearFlat = await readbackBuffer(device, finalBufs.linear_out, T * patch_out_dim);
  const unpatched = unpatchifyCPU(linearFlat, arch);

  // 5. Split learn_sigma channels: first in_channels are eps, last are var.
  const channelStride = arch.inputSize * arch.inputSize;
  const eps = new Float32Array(arch.inChannels * channelStride);
  const var_pred = new Float32Array(arch.inChannels * channelStride);
  for (let c = 0; c < arch.inChannels; c++) {
    eps.set(unpatched.subarray(c * channelStride, (c + 1) * channelStride), c * channelStride);
  }
  for (let c = 0; c < arch.inChannels; c++) {
    const src = (arch.inChannels + c) * channelStride;
    var_pred.set(unpatched.subarray(src, src + channelStride), c * channelStride);
  }

  // 6. Cleanup.
  disposeDitFinal(finalBufs);
  disposeBlockScratch(scratch);
  zeroBias.destroy(); xA.destroy(); xB.destroy();
  entry.x_patched.destroy(); entry.x_pos.destroy(); entry.y_emb.destroy();
  entry.t_freq.destroy(); entry.t_h.destroy(); entry.t_emb.destroy(); entry.c.destroy();

  return { eps, var_pred };
}

/** Inverse of forwardDitEntry's patchifyCPU.
 *
 * Input `linear_out` is (T = h·w, p²·out_ch). Reshapes to (h, w, p, q, c)
 * then permutes to (c, h, p, w, q) and finally collapses the spatial axes
 * to (c, h·p, w·p). Same algebra as DiT's PyTorch:
 *   x = x.reshape(B, h, w, p, p, c)
 *   x = einsum('nhwpqc->nchpwq', x)
 *   imgs = x.reshape(B, c, h·p, h·p)
 *
 * The (p, q, c) inner ordering of the FinalLayer's Linear output is the
 * mirror of (c, p, q) in patch_embed's input — c is innermost on the way
 * out, outermost on the way in. This is set by how the model was trained;
 * the unpatchify here matches DiT's own definition exactly. */
export function unpatchifyCPU(
  linearOut: Float32Array,
  arch: DitArchitecture,
): Float32Array {
  const out_ch = arch.inChannels * 2;
  const p = arch.patchSize;
  const h_patches = arch.inputSize / p;
  const w_patches = arch.inputSize / p;
  const H_full = arch.inputSize;
  const W_full = arch.inputSize;
  const out = new Float32Array(out_ch * H_full * W_full);

  for (let h_idx = 0; h_idx < h_patches; h_idx++) {
    for (let w_idx = 0; w_idx < w_patches; w_idx++) {
      const t = h_idx * w_patches + w_idx;
      for (let p_idx = 0; p_idx < p; p_idx++) {
        for (let q_idx = 0; q_idx < p; q_idx++) {
          for (let c = 0; c < out_ch; c++) {
            // Inner ordering on the way OUT: (p_idx, q_idx, c) row-major.
            const in_idx = t * (p * p * out_ch) + p_idx * (p * out_ch) + q_idx * out_ch + c;
            const y = h_idx * p + p_idx;
            const x = w_idx * p + q_idx;
            const out_idx = c * H_full * W_full + y * W_full + x;
            out[out_idx] = linearOut[in_idx];
          }
        }
      }
    }
  }
  return out;
}
