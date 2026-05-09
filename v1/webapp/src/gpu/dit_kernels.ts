/** JS-side launchers for the DiT-specific WGSL kernels in forward_dit.ts.
 *
 * Each launcher creates a compute pipeline once (cached on the device),
 * builds the bind group for the call, and dispatches with the right
 * workgroup count. Uniforms are written to a small dedicated GPUBuffer
 * per call.
 *
 * Pattern matches gpu/forward.ts (the LM kernel set), so the patch_embed,
 * MLP, and attention kernels we'll add next can be composed alongside
 * these without architectural friction. */

import {
  WGSL_ATTN_AT_V,
  WGSL_GATE_RESIDUAL,
  WGSL_GELU_TANH,
  WGSL_LAYERNORM_NO_AFFINE,
  WGSL_MATMUL_NK_BIASED,
  WGSL_MATMUL_NK_REDUCE,
  WGSL_MERGE_HEADS,
  WGSL_MODULATE,
  WGSL_QKT_NO_MASK,
  WGSL_SILU,
  WGSL_SPLIT_QKV_HEAD_MAJOR,
} from "./forward_dit";

// ============================================================================
// Pipeline cache — one per (device, kernel) pair.
// ============================================================================

const _pipelineCache = new WeakMap<GPUDevice, Map<string, GPUComputePipeline>>();

function getOrCreatePipeline(
  device: GPUDevice,
  key: string,
  shader: string,
): GPUComputePipeline {
  let perDevice = _pipelineCache.get(device);
  if (!perDevice) {
    perDevice = new Map();
    _pipelineCache.set(device, perDevice);
  }
  const cached = perDevice.get(key);
  if (cached) return cached;
  const module = device.createShaderModule({ code: shader, label: key });
  const pipeline = device.createComputePipeline({
    label: key,
    layout: "auto",
    compute: { module, entryPoint: "main" },
  });
  perDevice.set(key, pipeline);
  return pipeline;
}

function ceilDiv(a: number, b: number): number {
  return Math.ceil(a / b);
}

/** Allocate a small uniform buffer for kernel parameters. Reused per call;
 * caller is responsible for writing fresh contents before each dispatch. */
function makeUniform(device: GPUDevice, label: string, byteSize: number): GPUBuffer {
  // Round up to 16 — most uniform-block-aligned types need this.
  const size = Math.max(16, Math.ceil(byteSize / 16) * 16);
  return device.createBuffer({
    label,
    size,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
}

// ============================================================================
// Kernel: silu (in-place)
// ============================================================================

/** Apply SiLU element-wise to `buf` (length `n` floats). The kernel mutates
 * in place; pass a writable storage buffer. Uses a 1-D dispatch with 64
 * threads per workgroup. */
export function runSilu(
  device: GPUDevice,
  encoder: GPUCommandEncoder,
  buf: GPUBuffer,
  n: number,
): void {
  const pipeline = getOrCreatePipeline(device, "dit:silu", WGSL_SILU);
  const ubuf = makeUniform(device, "silu-u", 4);
  device.queue.writeBuffer(ubuf, 0, new Uint32Array([n]));
  const bg = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: buf } },
      { binding: 1, resource: { buffer: ubuf } },
    ],
  });
  const pass = encoder.beginComputePass({ label: "dit:silu" });
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bg);
  pass.dispatchWorkgroups(ceilDiv(n, 64));
  pass.end();
}

// ============================================================================
// Kernel: modulate (out = x · (1 + scale) + shift)
// ============================================================================

/** Per-row scale + shift. `x` is (T, H), `shift` and `scale` are length H,
 * `out` receives (T, H). All three storage buffers must be allocated by
 * the caller; `out` may alias `x` only if you don't need x afterwards. */
export function runModulate(
  device: GPUDevice,
  encoder: GPUCommandEncoder,
  x: GPUBuffer,
  shift: GPUBuffer,
  scale: GPUBuffer,
  out: GPUBuffer,
  T: number, H: number,
): void {
  const pipeline = getOrCreatePipeline(device, "dit:modulate", WGSL_MODULATE);
  const ubuf = makeUniform(device, "modulate-u", 8);
  device.queue.writeBuffer(ubuf, 0, new Uint32Array([T, H]));
  const bg = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: x } },
      { binding: 1, resource: { buffer: shift } },
      { binding: 2, resource: { buffer: scale } },
      { binding: 3, resource: { buffer: out } },
      { binding: 4, resource: { buffer: ubuf } },
    ],
  });
  const pass = encoder.beginComputePass({ label: "dit:modulate" });
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bg);
  pass.dispatchWorkgroups(ceilDiv(T, 8), ceilDiv(H, 8));
  pass.end();
}

// ============================================================================
// Kernel: gated residual (out = a + gate · b)
// ============================================================================

export function runGateResidual(
  device: GPUDevice,
  encoder: GPUCommandEncoder,
  a: GPUBuffer, b: GPUBuffer, gate: GPUBuffer, out: GPUBuffer,
  T: number, H: number,
): void {
  const pipeline = getOrCreatePipeline(device, "dit:gate", WGSL_GATE_RESIDUAL);
  const ubuf = makeUniform(device, "gate-u", 8);
  device.queue.writeBuffer(ubuf, 0, new Uint32Array([T, H]));
  const bg = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: a } },
      { binding: 1, resource: { buffer: b } },
      { binding: 2, resource: { buffer: gate } },
      { binding: 3, resource: { buffer: out } },
      { binding: 4, resource: { buffer: ubuf } },
    ],
  });
  const pass = encoder.beginComputePass({ label: "dit:gate" });
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bg);
  pass.dispatchWorkgroups(ceilDiv(T, 8), ceilDiv(H, 8));
  pass.end();
}

// ============================================================================
// Kernel: LayerNorm without affine
// ============================================================================

/** Row-wise normalization for a (T, H) buffer. Each workgroup processes
 * one row; we fix the workgroup size at 256 (matching the WGSL TILE
 * constant) so the per-row reduction works. H may be larger than 256 —
 * the kernel loops within the workgroup. */
export function runLayerNormNoAffine(
  device: GPUDevice,
  encoder: GPUCommandEncoder,
  x: GPUBuffer, out: GPUBuffer,
  T: number, H: number, eps: number = 1e-6,
): void {
  const pipeline = getOrCreatePipeline(device, "dit:ln_no_affine", WGSL_LAYERNORM_NO_AFFINE);
  const ubuf = makeUniform(device, "ln-u", 8);
  // (u32 H, f32 eps) — std140-ish layout, both 4 bytes.
  const ub = new ArrayBuffer(8);
  new Uint32Array(ub, 0, 1)[0] = H;
  new Float32Array(ub, 4, 1)[0] = eps;
  device.queue.writeBuffer(ubuf, 0, ub);
  const bg = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: x } },
      { binding: 1, resource: { buffer: out } },
      { binding: 2, resource: { buffer: ubuf } },
    ],
  });
  const pass = encoder.beginComputePass({ label: "dit:ln_no_affine" });
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bg);
  pass.dispatchWorkgroups(T);   // one workgroup per row
  pass.end();
}

// ============================================================================
// Kernel: Q · Kᵀ / √d (multi-head, no causal mask)
// ============================================================================

/** Compute the attention score matrix `S = Q · Kᵀ · scale` over all
 * num_heads heads. Q and K are (num_heads, T, head_dim) in row-major
 * head-major layout — the caller is responsible for that reshape after
 * the qkv split. `scores` is (num_heads, T, T). */
export function runQKtNoMask(
  device: GPUDevice,
  encoder: GPUCommandEncoder,
  q: GPUBuffer, k: GPUBuffer, scores: GPUBuffer,
  T: number, numHeads: number, headDim: number,
): void {
  const pipeline = getOrCreatePipeline(device, "dit:qkt", WGSL_QKT_NO_MASK);
  const ubuf = makeUniform(device, "qkt-u", 16);
  const ub = new ArrayBuffer(16);
  const u = new DataView(ub);
  u.setUint32(0, T, true);
  u.setUint32(4, numHeads, true);
  u.setUint32(8, headDim, true);
  u.setFloat32(12, 1 / Math.sqrt(headDim), true);
  device.queue.writeBuffer(ubuf, 0, ub);
  const bg = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: q } },
      { binding: 1, resource: { buffer: k } },
      { binding: 2, resource: { buffer: scores } },
      { binding: 3, resource: { buffer: ubuf } },
    ],
  });
  const pass = encoder.beginComputePass({ label: "dit:qkt" });
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bg);
  pass.dispatchWorkgroups(ceilDiv(T, 8), ceilDiv(T, 8), numHeads);
  pass.end();
}

// ============================================================================
// Kernel: matmul with PyTorch-native (N, K) weight layout + bias
// ============================================================================

/** y = x · wᵀ + bias  (mathematically same as Linear, with weight stored
 * as (N, K) per PyTorch's nn.Linear convention). Pass `null` as bias to
 * skip the bias add — saves a kernel launch when there isn't one. */
export function runMatmulNK(
  device: GPUDevice,
  encoder: GPUCommandEncoder,
  x: GPUBuffer, w: GPUBuffer, bias: GPUBuffer | null, out: GPUBuffer,
  M: number, N: number, K: number,
  zeroBias: GPUBuffer,    // pass a small all-zero buffer when bias is null
): void {
  const pipeline = getOrCreatePipeline(device, "dit:matmul_nk", WGSL_MATMUL_NK_BIASED);
  const ubuf = makeUniform(device, "matmul_nk-u", 16);
  const ub = new ArrayBuffer(16);
  const v = new DataView(ub);
  v.setUint32(0, M, true);
  v.setUint32(4, N, true);
  v.setUint32(8, K, true);
  v.setUint32(12, bias ? 1 : 0, true);
  device.queue.writeBuffer(ubuf, 0, ub);
  const bg = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: x } },
      { binding: 1, resource: { buffer: w } },
      { binding: 2, resource: { buffer: bias ?? zeroBias } },
      { binding: 3, resource: { buffer: out } },
      { binding: 4, resource: { buffer: ubuf } },
    ],
  });
  const pass = encoder.beginComputePass({ label: "dit:matmul_nk" });
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bg);
  pass.dispatchWorkgroups(ceilDiv(M, 8), ceilDiv(N, 8));
  pass.end();
}

// ============================================================================
// Kernel: split fused QKV into per-head Q, K, V buffers
// ============================================================================

/** qkv (T, 3·H·D) → 3× (H, T, D). Each 1×1 thread handles one (t, d, h). */
export function runSplitQKV(
  device: GPUDevice,
  encoder: GPUCommandEncoder,
  qkv: GPUBuffer, q: GPUBuffer, k: GPUBuffer, v: GPUBuffer,
  T: number, numHeads: number, headDim: number,
): void {
  const pipeline = getOrCreatePipeline(device, "dit:split_qkv", WGSL_SPLIT_QKV_HEAD_MAJOR);
  const ubuf = makeUniform(device, "split_qkv-u", 12);
  device.queue.writeBuffer(ubuf, 0, new Uint32Array([T, numHeads, headDim]));
  const bg = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: qkv } },
      { binding: 1, resource: { buffer: q } },
      { binding: 2, resource: { buffer: k } },
      { binding: 3, resource: { buffer: v } },
      { binding: 4, resource: { buffer: ubuf } },
    ],
  });
  const pass = encoder.beginComputePass({ label: "dit:split_qkv" });
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bg);
  pass.dispatchWorkgroups(ceilDiv(T, 8), ceilDiv(headDim, 8), numHeads);
  pass.end();
}

// ============================================================================
// Kernel: per-head matmul for the post-softmax part of attention
// ============================================================================

export function runAttnAtV(
  device: GPUDevice,
  encoder: GPUCommandEncoder,
  probs: GPUBuffer, v: GPUBuffer, out: GPUBuffer,
  T: number, numHeads: number, headDim: number,
): void {
  const pipeline = getOrCreatePipeline(device, "dit:attn_at_v", WGSL_ATTN_AT_V);
  const ubuf = makeUniform(device, "attn_at_v-u", 12);
  device.queue.writeBuffer(ubuf, 0, new Uint32Array([T, numHeads, headDim]));
  const bg = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: probs } },
      { binding: 1, resource: { buffer: v } },
      { binding: 2, resource: { buffer: out } },
      { binding: 3, resource: { buffer: ubuf } },
    ],
  });
  const pass = encoder.beginComputePass({ label: "dit:attn_at_v" });
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bg);
  pass.dispatchWorkgroups(ceilDiv(T, 8), ceilDiv(headDim, 8), numHeads);
  pass.end();
}

// ============================================================================
// Kernel: merge per-head outputs back to (T, H·D)
// ============================================================================

export function runMergeHeads(
  device: GPUDevice,
  encoder: GPUCommandEncoder,
  perHead: GPUBuffer, merged: GPUBuffer,
  T: number, numHeads: number, headDim: number,
): void {
  const pipeline = getOrCreatePipeline(device, "dit:merge_heads", WGSL_MERGE_HEADS);
  const ubuf = makeUniform(device, "merge-u", 12);
  device.queue.writeBuffer(ubuf, 0, new Uint32Array([T, numHeads, headDim]));
  const bg = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: perHead } },
      { binding: 1, resource: { buffer: merged } },
      { binding: 2, resource: { buffer: ubuf } },
    ],
  });
  const pass = encoder.beginComputePass({ label: "dit:merge_heads" });
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bg);
  pass.dispatchWorkgroups(ceilDiv(T, 8), ceilDiv(headDim, 8), numHeads);
  pass.end();
}

// ============================================================================
// Kernel: hierarchical-reduction matmul (numerically stable)
// ============================================================================

/** Drop-in replacement for runMatmulNK with O(log K) round-off instead of
 * O(K). Use this for any matmul where K is large (>256) or where the
 * output feeds into a chain of further matmuls — i.e. all DiT block
 * matmuls. Keeps `runMatmulNK` (the naive version) around for cases where
 * K is tiny and the savings don't matter (e.g. 1×1 conv-as-linear). */
export function runMatmulNKReduce(
  device: GPUDevice,
  encoder: GPUCommandEncoder,
  x: GPUBuffer, w: GPUBuffer, bias: GPUBuffer | null, out: GPUBuffer,
  M: number, N: number, K: number,
  zeroBias: GPUBuffer,
): void {
  const pipeline = getOrCreatePipeline(device, "dit:matmul_nk_reduce", WGSL_MATMUL_NK_REDUCE);
  const ubuf = makeUniform(device, "matmul_nk_reduce-u", 16);
  const ub = new ArrayBuffer(16);
  const v = new DataView(ub);
  v.setUint32(0, M, true);
  v.setUint32(4, N, true);
  v.setUint32(8, K, true);
  v.setUint32(12, bias ? 1 : 0, true);
  device.queue.writeBuffer(ubuf, 0, ub);
  const bg = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: x } },
      { binding: 1, resource: { buffer: w } },
      { binding: 2, resource: { buffer: bias ?? zeroBias } },
      { binding: 3, resource: { buffer: out } },
      { binding: 4, resource: { buffer: ubuf } },
    ],
  });
  const pass = encoder.beginComputePass({ label: "dit:matmul_nk_reduce" });
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bg);
  // 8 cells × 32 threads = 256 threads per workgroup. Dispatch covers
  // ceilDiv(N, 8) groups in x and M groups in y (one row per WG-y).
  pass.dispatchWorkgroups(ceilDiv(N, 8), M, 1);
  pass.end();
}

// ============================================================================
// Kernel: tanh-approximate GELU
// ============================================================================

/** Out-of-place tanh-GELU. Same shape contract as gpu/pipelines runGelu but
 * uses the tanh approximation that DiT's Mlp expects. */
export function runGeluTanh(
  device: GPUDevice,
  encoder: GPUCommandEncoder,
  x: GPUBuffer, out: GPUBuffer, n: number,
): void {
  const pipeline = getOrCreatePipeline(device, "dit:gelu_tanh", WGSL_GELU_TANH);
  const ubuf = makeUniform(device, "gelu_tanh-u", 4);
  device.queue.writeBuffer(ubuf, 0, new Uint32Array([n]));
  const bg = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: x } },
      { binding: 1, resource: { buffer: out } },
      { binding: 2, resource: { buffer: ubuf } },
    ],
  });
  const pass = encoder.beginComputePass({ label: "dit:gelu_tanh" });
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bg);
  pass.dispatchWorkgroups(ceilDiv(n, 64));
  pass.end();
}

// ============================================================================
// Smoke test: SiLU
// ============================================================================

/** Run SiLU on random data and verify against the JS reference.
 * Returns `{maxAbsErr}`; threshold ~1e-5 indicates correctness. Used by
 * the LiveDiTView "test kernels" button until full-pass orchestration
 * lands — it's the cheapest way to confirm the WGSL pipeline + bind
 * group + dispatch chain works end-to-end. */
export async function smokeTestSilu(device: GPUDevice, n: number = 1024): Promise<number> {
  // Reference on CPU
  const input = new Float32Array(n);
  for (let i = 0; i < n; i++) input[i] = (Math.random() - 0.5) * 4;
  const expected = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const v = input[i];
    expected[i] = v / (1 + Math.exp(-v));
  }
  // GPU
  const buf = device.createBuffer({
    label: "silu-test",
    size: n * 4,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(buf, 0, input);
  const encoder = device.createCommandEncoder({ label: "silu-test" });
  runSilu(device, encoder, buf, n);
  const readback = device.createBuffer({
    size: n * 4,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  encoder.copyBufferToBuffer(buf, 0, readback, 0, n * 4);
  device.queue.submit([encoder.finish()]);
  await readback.mapAsync(GPUMapMode.READ);
  const got = new Float32Array(readback.getMappedRange().slice(0));
  readback.unmap();
  let maxAbsErr = 0;
  for (let i = 0; i < n; i++) {
    const e = Math.abs(got[i] - expected[i]);
    if (e > maxAbsErr) maxAbsErr = e;
  }
  buf.destroy();
  readback.destroy();
  return maxAbsErr;
}
