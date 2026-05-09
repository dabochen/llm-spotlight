/** DiT forward-pass ENTRY POINT — everything before block 0.
 *
 * This module computes the intermediates the per-block stack consumes:
 *
 *   x_t (4, 32, 32)  ──[patchify + linear + bias]──>   x_patched (256, 1152)
 *                                  ┌──[+ pos_embed]──> x_pos (256, 1152)
 *
 *   class_label  ──[lookup in y_embedder.table]──>     y_emb (1, 1152)
 *
 *   t (scalar)   ──[sin/cos freq embed (CPU)]──>       t_freq (1, 256)
 *                  ──[fc1 + bias]──> [SiLU] ──>        t_h    (1, 1152)
 *                  ──[fc2 + bias]──>                   t_emb  (1, 1152)
 *
 *                  c = t_emb + y_emb     (1, 1152)
 *
 * It deliberately stops here — block 0..27 are the next chunk. Self-verifies
 * by comparing a sample of the resulting `c` against the value in the
 * static Python trace's step_0/tensors/c.json. */

import type { Pipelines } from "./pipelines";
import {
  makeBuffer,
  runAdd, runEmbedLookup,
} from "./pipelines";
import { runMatmulNKReduce, runSilu } from "./dit_kernels";
import { sinusoidalTimestepEmbedding } from "./diffusion_scheduler";
import type { DitWeightSet } from "./weights_dit";

/** Architecture summary needed by the launcher. Passed in rather than read
 * off the weight set so the forward function works for any DiT-shaped model
 * (in case we add DiT-S/B/L variants later). */
export interface DitArchitecture {
  hidden: number;       // 1152 for XL/2
  numHeads: number;     // 16 for XL/2 → head_dim = hidden / numHeads = 72
  depth: number;        // 28 for XL/2 (number of transformer blocks)
  inChannels: number;   // 4 (SD VAE latent channels)
  inputSize: number;    // 32 (latent spatial dim — image is 256, latent is 256/8)
  patchSize: number;    // 2
  numClasses: number;   // 1000 (ImageNet); embedding table has +1 row for null
  freqDim: number;      // 256 (sinusoidal embedding dimension before MLP)
}

/** Buffers produced by the entry-point forward.
 *
 * - x_pos and c are the inputs the per-block stack reads.
 * - The intermediates (x_patched, t_freq, t_h, t_emb, y_emb) are kept so
 *   the LiveDiTView can render them as the live equivalent of the static
 *   IR's same-named nodes. */
export interface DitEntryBuffers {
  x_patched: GPUBuffer;        // (256, 1152)
  x_pos:     GPUBuffer;        // (256, 1152)
  y_emb:     GPUBuffer;        // (1, 1152)
  t_freq:    GPUBuffer;        // (1, 256) — sinusoidal embedding (uploaded from CPU)
  t_h:       GPUBuffer;        // (1, 1152) — after fc1 + SiLU
  t_emb:     GPUBuffer;        // (1, 1152) — after fc2
  c:         GPUBuffer;        // (1, 1152) — t_emb + y_emb
}

const F32 = 4;

/** Patchify x_t on CPU. The patch_embed module is mathematically equivalent
 * to a Linear layer with weight (hidden, in_channels·p·p) when the input
 * is reshaped from (in_channels, H, W) to (num_patches, in_channels·p·p)
 * in the right order.
 *
 * Patch ordering matches PyTorch's nn.Conv2d with stride=patch:
 *   patch (i, j) covers pixels [i*p:(i+1)*p, j*p:(j+1)*p] across all channels.
 *   The patches are flattened in row-major (i, j) order.
 *   Inside each patch, elements come in (channel, dy, dx) order. */
function patchifyCPU(
  x: Float32Array,    // (in_channels, H, W) flat
  arch: DitArchitecture,
): Float32Array {
  const { inChannels: C, inputSize: S, patchSize: P } = arch;
  const Pp = P * P;
  const flatPatch = C * Pp;
  const numPatches = (S / P) * (S / P);
  const out = new Float32Array(numPatches * flatPatch);
  let pIdx = 0;
  for (let i = 0; i < S; i += P) {
    for (let j = 0; j < S; j += P) {
      let off = pIdx * flatPatch;
      for (let c = 0; c < C; c++) {
        for (let dy = 0; dy < P; dy++) {
          for (let dx = 0; dx < P; dx++) {
            out[off++] = x[c * S * S + (i + dy) * S + (j + dx)];
          }
        }
      }
      pIdx++;
    }
  }
  return out;
}

/** Run the entry-point forward. Caller owns disposing the returned buffers
 * once the rest of the pass (blocks → final layer) has consumed them. */
export async function forwardDitEntry(
  device: GPUDevice,
  pipelines: Pipelines,
  weights: DitWeightSet,
  arch: DitArchitecture,
  x_t: Float32Array,        // (in_channels, H, W) latent
  classLabel: number,
  timestepValue: number,    // diffusion timestep, e.g. 999, 980, ..., 0
): Promise<DitEntryBuffers> {
  const { hidden, inChannels: C, inputSize: S, patchSize: P, freqDim } = arch;
  const numPatches = (S / P) * (S / P);
  const flatPatch = C * P * P;

  // --- Required weight tensors ---
  const W_patch = mustGet(weights, "x_embedder.proj.weight");   // (hidden, in_ch, p, p) flattened
  const b_patch = mustGet(weights, "x_embedder.proj.bias");     // (hidden,)
  const pos     = mustGet(weights, "pos_embed");                // (1, num_patches, hidden)
  const W_t1    = mustGet(weights, "t_embedder.fc1.weight");    // (hidden, freq_dim)
  const b_t1    = mustGet(weights, "t_embedder.fc1.bias");      // (hidden,)
  const W_t2    = mustGet(weights, "t_embedder.fc2.weight");    // (hidden, hidden)
  const b_t2    = mustGet(weights, "t_embedder.fc2.bias");      // (hidden,)
  const yTable  = mustGet(weights, "y_embedder.table");         // (num_classes+1, hidden)

  // --- Patches buffer (input to patch_embed matmul) ---
  // Patchified on CPU then uploaded. Inexpensive: 4096 floats per step.
  const patchesCpu = patchifyCPU(x_t, arch);
  const patchesBuf = device.createBuffer({
    label: "dit-entry:patches",
    size: numPatches * flatPatch * F32,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(patchesBuf, 0, patchesCpu.buffer, patchesCpu.byteOffset, patchesCpu.byteLength);

  // --- Class-label ids buffer (length 1) for runEmbedLookup ---
  const idsBuf = device.createBuffer({
    label: "dit-entry:y-id",
    size: 16,   // pad to 16 — UNIFORM-aligned uses 16-byte minimums in some implementations
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(idsBuf, 0, new Uint32Array([classLabel, 0, 0, 0]));

  // --- Sinusoidal timestep embedding (CPU, then upload) ---
  const tFreqCpu = sinusoidalTimestepEmbedding(timestepValue, freqDim);
  const tFreqBuf = makeBuffer(device, freqDim, "dit-entry:t_freq");
  device.queue.writeBuffer(tFreqBuf, 0, tFreqCpu.buffer, tFreqCpu.byteOffset, tFreqCpu.byteLength);

  // --- Output buffers ---
  const x_patched = makeBuffer(device, numPatches * hidden, "dit-entry:x_patched");
  const x_pos     = makeBuffer(device, numPatches * hidden, "dit-entry:x_pos");
  const y_emb     = makeBuffer(device, hidden,              "dit-entry:y_emb");
  const t_h       = makeBuffer(device, hidden,              "dit-entry:t_h");
  const t_emb     = makeBuffer(device, hidden,              "dit-entry:t_emb");
  const c         = makeBuffer(device, hidden,              "dit-entry:c");

  // A small all-zero buffer for the "no bias" code path (none of the
  // entry-point matmuls actually skip bias, but runMatmulNK requires
  // *some* buffer when bias is null).
  const zeroBias = makeBuffer(device, hidden * 6, "dit-entry:zero-bias");

  // --- Compute commands ---
  // We mix two kernel families:
  //   - dit_kernels (runMatmulNK, runSilu) — create their own pass internally.
  //   - pipelines (runAdd, runEmbedLookup) — write into a pass we open here.
  // Both are fine within a single encoder; the GPU honors submission order.
  const enc = device.createCommandEncoder({ label: "dit-entry-fwd" });

  // 1. patch_embed: x_patched = patches @ W_patchᵀ + b_patch
  //    Native PyTorch layout (N=hidden, K=flatPatch=16) — runMatmulNK reads (N, K).
  runMatmulNKReduce(
    device, enc,
    patchesBuf, W_patch.buffer, b_patch.buffer, x_patched,
    numPatches, hidden, flatPatch, zeroBias,
  );

  // 2. x_pos = x_patched + pos_embed.
  // 3. y_emb = y_table[classLabel] — both into one pass since they don't depend on each other.
  {
    const pass = enc.beginComputePass({ label: "dit-entry:add+ylookup" });
    runAdd(device, pass, pipelines, x_patched, pos.buffer, x_pos, numPatches * hidden);
    runEmbedLookup(
      device, pass, pipelines,
      yTable.buffer, idsBuf, y_emb,
      1, hidden, arch.numClasses + 1,
    );
    pass.end();
  }

  // 4a. t_h = t_freq @ W_t1ᵀ + b_t1
  runMatmulNKReduce(
    device, enc,
    tFreqBuf, W_t1.buffer, b_t1.buffer, t_h,
    1, hidden, freqDim, zeroBias,
  );
  // 4b. t_h = SiLU(t_h) in place
  runSilu(device, enc, t_h, hidden);
  // 4c. t_emb = t_h @ W_t2ᵀ + b_t2
  runMatmulNKReduce(
    device, enc,
    t_h, W_t2.buffer, b_t2.buffer, t_emb,
    1, hidden, hidden, zeroBias,
  );

  // 5. c = t_emb + y_emb
  {
    const pass = enc.beginComputePass({ label: "dit-entry:c" });
    runAdd(device, pass, pipelines, t_emb, y_emb, c, hidden);
    pass.end();
  }

  device.queue.submit([enc.finish()]);
  zeroBias.destroy();

  // Free transient buffers (the inputs we'll never read again). Outputs
  // are returned to the caller.
  patchesBuf.destroy();
  idsBuf.destroy();

  return { x_patched, x_pos, y_emb, t_freq: tFreqBuf, t_h, t_emb, c };
}

function mustGet(ws: DitWeightSet, id: string) {
  const w = ws.byId.get(id);
  if (!w) throw new Error(`dit weight missing: ${id}`);
  return w;
}

/** Read a buffer back to a CPU Float32Array. Used for verification. */
export async function readbackBuffer(
  device: GPUDevice, buf: GPUBuffer, n: number,
): Promise<Float32Array> {
  const stage = device.createBuffer({
    size: n * F32,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(buf, 0, stage, 0, n * F32);
  device.queue.submit([enc.finish()]);
  await stage.mapAsync(GPUMapMode.READ);
  const out = new Float32Array(stage.getMappedRange().slice(0));
  stage.unmap();
  stage.destroy();
  return out;
}
