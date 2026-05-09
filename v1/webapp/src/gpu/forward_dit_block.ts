/** One DiT transformer block (the main per-layer compute):
 *
 *   c             ──[SiLU + Linear]──>  ada (1, 6·H)  ──chunk──>  shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp
 *   x_in          ──[LN_no_affine]──>   norm1
 *   norm1         ──[modulate]──>       m1
 *   m1            ──[QKV proj]──>       qkv (T, 3·H)
 *   qkv           ──[split + reshape]── q, k, v (each H, T, D)
 *   q, k          ──[Q·Kᵀ/√d]──>       scores (H, T, T)
 *   scores        ──[softmax(row)]──>  probs
 *   probs, v      ──[probs · v]──>     attn (H, T, D)
 *   attn          ──[merge heads]──>   merged (T, H·D)
 *   merged        ──[out proj]──>      attn_out
 *   x_in, attn_out, gate_msa ──[gated residual]──> x_post_attn
 *   x_post_attn   ──[LN_no_affine]──>   norm2
 *   norm2         ──[modulate]──>       m2
 *   m2            ──[fc1 + bias]──>   fc1_out (T, 4·H)
 *   fc1_out       ──[GELU]──>          fc1_act
 *   fc1_act       ──[fc2 + bias]──>   mlp_out
 *   x_post_attn, mlp_out, gate_mlp ──[gated residual]──> x_out
 *
 * The 6 chunks of `ada` are accessed by binding the SAME buffer with
 * different byte offsets in the modulate / gate kernels — saves a
 * dedicated "chunk" kernel and the extra memory copy. Per-head Q, K, V,
 * scores, probs, attn live in scratch buffers we allocate fresh per
 * block call (they're transient — only x_out persists across blocks).
 */

import {
  makeBuffer,
  runSoftmaxRow,
} from "./pipelines";
import type { Pipelines } from "./pipelines";
import {
  runAttnAtV, runGateResidual, runGeluTanh, runLayerNormNoAffine,
  runMatmulNKReduce, runMergeHeads, runModulate, runQKtNoMask,
  runSilu, runSplitQKV,
} from "./dit_kernels";
import type { DitArchitecture } from "./forward_dit_entry";
import type { DitWeightSet } from "./weights_dit";

/** Per-call scratch buffers for one block. Keep them around in the caller
 * so allocations are amortized across the 28 blocks of a forward pass. */
export interface BlockScratch {
  ada: GPUBuffer;          // (1, 6·H)
  norm1: GPUBuffer;        // (T, H)
  m1: GPUBuffer;           // (T, H)
  qkv: GPUBuffer;          // (T, 3·H)
  q: GPUBuffer;            // (H, T, D)
  k: GPUBuffer;            // (H, T, D)
  v: GPUBuffer;            // (H, T, D)
  scores: GPUBuffer;       // (H, T, T)
  probs: GPUBuffer;        // (H, T, T)
  attn_per_head: GPUBuffer; // (H, T, D)
  attn_merged: GPUBuffer;  // (T, H·D)
  attn_out: GPUBuffer;     // (T, H)
  x_post_attn: GPUBuffer;  // (T, H)
  norm2: GPUBuffer;        // (T, H)
  m2: GPUBuffer;           // (T, H)
  fc1_out: GPUBuffer;      // (T, 4·H)
  fc1_act: GPUBuffer;      // (T, 4·H)
  mlp_out: GPUBuffer;      // (T, H)
  // Slots for the 6 modulation chunks. These are pre-allocated once per
  // scratch and re-filled per block call via copyBufferToBuffer from the
  // shared `ada` buffer. Reusing them across blocks avoids the per-call
  // alloc/destroy churn the previous version had.
  shift_msa: GPUBuffer;    // (H,)
  scale_msa: GPUBuffer;
  gate_msa:  GPUBuffer;
  shift_mlp: GPUBuffer;
  scale_mlp: GPUBuffer;
  gate_mlp:  GPUBuffer;
}

export function allocBlockScratch(
  device: GPUDevice, arch: DitArchitecture, T: number,
): BlockScratch {
  const H = arch.hidden;
  const D = H / arch.numHeads;
  const NH = arch.numHeads;
  return {
    ada: makeBuffer(device, 6 * H, "blk:ada"),
    norm1: makeBuffer(device, T * H, "blk:norm1"),
    m1: makeBuffer(device, T * H, "blk:m1"),
    qkv: makeBuffer(device, T * 3 * H, "blk:qkv"),
    q: makeBuffer(device, NH * T * D, "blk:q"),
    k: makeBuffer(device, NH * T * D, "blk:k"),
    v: makeBuffer(device, NH * T * D, "blk:v"),
    scores: makeBuffer(device, NH * T * T, "blk:scores"),
    probs: makeBuffer(device, NH * T * T, "blk:probs"),
    attn_per_head: makeBuffer(device, NH * T * D, "blk:attn_ph"),
    attn_merged: makeBuffer(device, T * H, "blk:attn_merged"),
    attn_out: makeBuffer(device, T * H, "blk:attn_out"),
    x_post_attn: makeBuffer(device, T * H, "blk:x_post_attn"),
    norm2: makeBuffer(device, T * H, "blk:norm2"),
    m2: makeBuffer(device, T * H, "blk:m2"),
    fc1_out: makeBuffer(device, T * 4 * H, "blk:fc1_out"),
    fc1_act: makeBuffer(device, T * 4 * H, "blk:fc1_act"),
    mlp_out: makeBuffer(device, T * H, "blk:mlp_out"),
    shift_msa: makeBuffer(device, H, "blk:shift_msa"),
    scale_msa: makeBuffer(device, H, "blk:scale_msa"),
    gate_msa:  makeBuffer(device, H, "blk:gate_msa"),
    shift_mlp: makeBuffer(device, H, "blk:shift_mlp"),
    scale_mlp: makeBuffer(device, H, "blk:scale_mlp"),
    gate_mlp:  makeBuffer(device, H, "blk:gate_mlp"),
  };
}

export function disposeBlockScratch(s: BlockScratch): void {
  // All scratch fields are GPUBuffers — see the BlockScratch interface.
  // `Object.values` over a non-strict type would also pick up dynamically-
  // attached fields, which previously caused a crash; the type makes the
  // shape explicit so this is now safe.
  for (const v of Object.values(s)) (v as GPUBuffer).destroy();
}

/** Run one DiT block. Inputs:
 *   x_in: (T, H) — the previous block's x_out (or x_pos for block 0)
 *   c:    (1, H) — the conditioning vector (shared across all blocks)
 *   block_idx: which block's weights to use (0..depth-1)
 *
 * Output is written into `scratch` (specifically `scratch.x_post_attn` and
 * the result lives in `scratch_out_buf` which the caller passes in). The
 * x_in buffer is NOT mutated. */
export function forwardDitBlock(
  device: GPUDevice,
  encoder: GPUCommandEncoder,
  pipelines: Pipelines,
  weights: DitWeightSet,
  arch: DitArchitecture,
  T: number,
  block_idx: number,
  x_in: GPUBuffer,
  c: GPUBuffer,
  scratch: BlockScratch,
  zeroBias: GPUBuffer,
  x_out: GPUBuffer,                     // caller-allocated (T, H)
): void {
  const H = arch.hidden;
  const NH = arch.numHeads;
  const D = H / NH;
  const F32 = 4;
  const p = `block_${block_idx}`;
  const W_ada     = mustGet(weights, `${p}.adaLN.weight`);    // (6H, H)
  const b_ada     = mustGet(weights, `${p}.adaLN.bias`);      // (6H,)
  const W_qkv     = mustGet(weights, `${p}.attn.qkv.weight`); // (3H, H)
  const b_qkv     = mustGet(weights, `${p}.attn.qkv.bias`);   // (3H,)
  const W_proj    = mustGet(weights, `${p}.attn.proj.weight`); // (H, H)
  const b_proj    = mustGet(weights, `${p}.attn.proj.bias`);   // (H,)
  const W_fc1     = mustGet(weights, `${p}.mlp.fc1.weight`);   // (4H, H)
  const b_fc1     = mustGet(weights, `${p}.mlp.fc1.bias`);     // (4H,)
  const W_fc2     = mustGet(weights, `${p}.mlp.fc2.weight`);   // (H, 4H)
  const b_fc2     = mustGet(weights, `${p}.mlp.fc2.bias`);     // (H,)

  // 1. ada = SiLU(c) · W_adaᵀ + b_ada    → (1, 6H)
  // SiLU is in-place; we don't want to mutate c since later blocks reuse
  // it, so we copy c into a scratch first. The conditioning is small
  // (1×H) so this is cheap. Use ada (just-allocated 6H buffer) only for
  // the matmul output — we need a separate buffer for SiLU(c).
  // Trick: stash SiLU(c) at the end of `ada`, then run matmul writing
  // ada[0..6H]. Wait — that aliases with itself in WGSL. Cleaner: a
  // scratch silu_c. To avoid yet another buffer, I'll reuse `norm1`
  // (T·H ≥ H) for one element. Hmm... simpler: just allocate a small
  // 1·H buffer once and put it in scratch.
  // For now, write a tiny silu_c at the start of `attn_out` (which is
  // (T, H) so has room for H floats). We overwrite attn_out anyway.
  const silu_c = scratch.attn_out;     // borrow first H floats
  encoder.copyBufferToBuffer(c, 0, silu_c, 0, H * F32);
  runSilu(device, encoder, silu_c, H);
  runMatmulNKReduce(
    device, encoder,
    silu_c, W_ada.buffer, b_ada.buffer, scratch.ada,
    1, 6 * H, H, zeroBias,
  );

  // 2. norm1 = LN_no_affine(x_in)
  runLayerNormNoAffine(device, encoder, x_in, scratch.norm1, T, H);

  // 3. m1 = modulate(norm1, shift_msa, scale_msa)
  // shift_msa = ada[0..H], scale_msa = ada[H..2H]. The runModulate
  // launcher takes whole buffers, so we copy each chunk from the fused
  // ada (1, 6H) buffer into the dedicated 1×H scratch slots. Cheap —
  // 6× H float copies per block × 28 blocks ≈ 200K floats of bandwidth
  // overhead, negligible relative to the matmuls.
  encoder.copyBufferToBuffer(scratch.ada, 0 * H * F32, scratch.shift_msa, 0, H * F32);
  encoder.copyBufferToBuffer(scratch.ada, 1 * H * F32, scratch.scale_msa, 0, H * F32);
  runModulate(device, encoder, scratch.norm1, scratch.shift_msa, scratch.scale_msa, scratch.m1, T, H);

  // 4. qkv = m1 · W_qkvᵀ + b_qkv          → (T, 3H)
  runMatmulNKReduce(
    device, encoder,
    scratch.m1, W_qkv.buffer, b_qkv.buffer, scratch.qkv,
    T, 3 * H, H, zeroBias,
  );

  // 5. split qkv → q, k, v   (each (H, T, D))
  runSplitQKV(device, encoder, scratch.qkv, scratch.q, scratch.k, scratch.v, T, NH, D);

  // 6. scores = Q · Kᵀ / √D   (H, T, T)
  runQKtNoMask(device, encoder, scratch.q, scratch.k, scratch.scores, T, NH, D);

  // 7. probs = softmax_rowwise(scores). The kernel treats it as (rows=NH·T, cols=T).
  {
    const pass = encoder.beginComputePass({ label: "blk:softmax" });
    runSoftmaxRow(device, pass, pipelines, scratch.scores, scratch.probs, NH * T, T);
    pass.end();
  }

  // 8. attn_per_head = probs · v   (H, T, D)
  runAttnAtV(device, encoder, scratch.probs, scratch.v, scratch.attn_per_head, T, NH, D);

  // 9. merged = (H, T, D) → (T, H·D)
  runMergeHeads(device, encoder, scratch.attn_per_head, scratch.attn_merged, T, NH, D);

  // 10. attn_out = merged · W_projᵀ + b_proj
  runMatmulNKReduce(
    device, encoder,
    scratch.attn_merged, W_proj.buffer, b_proj.buffer, scratch.attn_out,
    T, H, H, zeroBias,
  );

  // 11. x_post_attn = x_in + gate_msa · attn_out
  encoder.copyBufferToBuffer(scratch.ada, 2 * H * F32, scratch.gate_msa, 0, H * F32);
  runGateResidual(device, encoder, x_in, scratch.attn_out, scratch.gate_msa, scratch.x_post_attn, T, H);

  // 12. norm2 = LN_no_affine(x_post_attn)
  runLayerNormNoAffine(device, encoder, scratch.x_post_attn, scratch.norm2, T, H);

  // 13. m2 = modulate(norm2, shift_mlp, scale_mlp)
  encoder.copyBufferToBuffer(scratch.ada, 3 * H * F32, scratch.shift_mlp, 0, H * F32);
  encoder.copyBufferToBuffer(scratch.ada, 4 * H * F32, scratch.scale_mlp, 0, H * F32);
  runModulate(device, encoder, scratch.norm2, scratch.shift_mlp, scratch.scale_mlp, scratch.m2, T, H);

  // 14. fc1_out = m2 · W_fc1ᵀ + b_fc1     → (T, 4H)
  runMatmulNKReduce(
    device, encoder,
    scratch.m2, W_fc1.buffer, b_fc1.buffer, scratch.fc1_out,
    T, 4 * H, H, zeroBias,
  );

  // 15. fc1_act = approximate-tanh GELU(fc1_out). DiT/timm uses
  // nn.GELU(approximate="tanh") — the existing runGelu kernel from
  // gpu/pipelines is exact-erf (correct for nanoGPT, wrong for DiT).
  // The two functions can differ by ~1% in the active range, which
  // compounds through fc2 into a ~1e-2 error on x_out — see git history.
  runGeluTanh(device, encoder, scratch.fc1_out, scratch.fc1_act, T * 4 * H);

  // 16. mlp_out = fc1_act · W_fc2ᵀ + b_fc2  → (T, H)
  runMatmulNKReduce(
    device, encoder,
    scratch.fc1_act, W_fc2.buffer, b_fc2.buffer, scratch.mlp_out,
    T, H, 4 * H, zeroBias,
  );

  // 17. x_out = x_post_attn + gate_mlp · mlp_out
  encoder.copyBufferToBuffer(scratch.ada, 5 * H * F32, scratch.gate_mlp, 0, H * F32);
  runGateResidual(
    device, encoder,
    scratch.x_post_attn, scratch.mlp_out, scratch.gate_mlp, x_out, T, H,
  );
}

function mustGet(ws: DitWeightSet, id: string) {
  const w = ws.byId.get(id);
  if (!w) throw new Error(`dit weight missing: ${id}`);
  return w;
}

// ============================================================================
// Final layer: modulated LayerNorm + Linear → (T, patch² · out_channels)
// ============================================================================

/** Output buffers from the final layer. The caller is responsible for
 * disposing them once the linear output has been read back and unpatched. */
export interface DitFinalBuffers {
  ada_final: GPUBuffer;        // (1, 2·H)
  shift_final: GPUBuffer;      // (1, H)
  scale_final: GPUBuffer;      // (1, H)
  norm_final: GPUBuffer;       // (T, H)
  modulated_final: GPUBuffer;  // (T, H)
  linear_out: GPUBuffer;       // (T, patch² · out_ch)
}

/** Run DiT's FinalLayer:
 *   ada      = SiLU(c) · W_adaLN_finalᵀ + b_adaLN_final         → (1, 2H)
 *   shift, scale = ada.chunk(2)                                  → (1, H) each
 *   norm     = LayerNorm_no_affine(x_after_blocks)               → (T, H)
 *   m_final  = modulate(norm, shift, scale)                      → (T, H)
 *   linear   = m_final · W_linearᵀ + b_linear                    → (T, p²·out_ch)
 *
 * The caller unpatchifies `linear_out` on CPU into the full-resolution
 * `(out_ch, h·p, w·p)` tensor (the `eps_pred` + variance for DiT-XL/2). */
export function forwardDitFinal(
  device: GPUDevice,
  encoder: GPUCommandEncoder,
  weights: DitWeightSet,
  arch: DitArchitecture,
  T: number,
  x_after_blocks: GPUBuffer,
  c: GPUBuffer,
  scratch: BlockScratch,
  zeroBias: GPUBuffer,
): DitFinalBuffers {
  const H = arch.hidden;
  const F32 = 4;
  const out_ch = arch.inChannels * 2;                 // learn_sigma=true → 2× channels
  const patch_out_dim = arch.patchSize * arch.patchSize * out_ch;

  const W_adaLN_final = mustGet(weights, "final_layer.adaLN.weight");   // (2H, H)
  const b_adaLN_final = mustGet(weights, "final_layer.adaLN.bias");     // (2H,)
  const W_linear_final = mustGet(weights, "final_layer.linear.weight"); // (p²·out_ch, H)
  const b_linear_final = mustGet(weights, "final_layer.linear.bias");   // (p²·out_ch,)

  const ada_final = makeBuffer(device, 2 * H, "final:ada");
  const shift_final = makeBuffer(device, H, "final:shift");
  const scale_final = makeBuffer(device, H, "final:scale");
  const norm_final = makeBuffer(device, T * H, "final:norm");
  const modulated_final = makeBuffer(device, T * H, "final:modulated");
  const linear_out = makeBuffer(device, T * patch_out_dim, "final:linear_out");

  // SiLU(c) — borrow scratch.attn_out's first H floats (it's T·H sized,
  // overwritten next time we run a full block; here it's the very last
  // step so we don't care about clobbering it).
  const silu_c = scratch.attn_out;
  encoder.copyBufferToBuffer(c, 0, silu_c, 0, H * F32);
  runSilu(device, encoder, silu_c, H);
  runMatmulNKReduce(
    device, encoder,
    silu_c, W_adaLN_final.buffer, b_adaLN_final.buffer, ada_final,
    1, 2 * H, H, zeroBias,
  );

  // Chunk into shift, scale: ada is (1, 2H), shift = first H, scale = next H.
  encoder.copyBufferToBuffer(ada_final, 0 * H * F32, shift_final, 0, H * F32);
  encoder.copyBufferToBuffer(ada_final, 1 * H * F32, scale_final, 0, H * F32);

  // norm_final = LayerNorm_no_affine(x_after_blocks).
  runLayerNormNoAffine(device, encoder, x_after_blocks, norm_final, T, H);

  // modulate(norm, shift, scale).
  runModulate(device, encoder, norm_final, shift_final, scale_final, modulated_final, T, H);

  // Linear → (T, patch_out_dim).
  runMatmulNKReduce(
    device, encoder,
    modulated_final, W_linear_final.buffer, b_linear_final.buffer, linear_out,
    T, patch_out_dim, H, zeroBias,
  );

  return { ada_final, shift_final, scale_final, norm_final, modulated_final, linear_out };
}

export function disposeDitFinal(b: DitFinalBuffers): void {
  b.ada_final.destroy();
  b.shift_final.destroy();
  b.scale_final.destroy();
  b.norm_final.destroy();
  b.modulated_final.destroy();
  b.linear_out.destroy();
}
