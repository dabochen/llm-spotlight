/** WGSL kernels + JS launcher stubs for DiT-XL/2 in-browser inference.
 *
 * Status: Phase 3 foundation. Kernels for the DiT-specific ops live here
 * (the LM-shared ones — matmul, gelu, softmax, layernorm — will be reused
 * from gpu/forward.ts once we wire the orchestrator). The orchestrator
 * itself is in LiveDiTView.tsx.
 *
 * Op coverage in this file:
 *   - silu_inplace        (NEW)        SiLU activation in-place
 *   - modulate            (NEW)        out = x * (1 + scale) + shift
 *   - gate                (NEW)        out = a + gate · b   (residual + gate)
 *   - layernorm_no_affine (NEW)        DiT uses GroupNorm-style LN with no
 *                                      learned γ/β — slimmer than the LM kernel
 *   - chunk6              (NEW)        Split adaLN_out (1, 6H) into 6×(1, H)
 *                                      via offsets — implemented as views, no kernel
 *   - mhsa_no_mask        (NEW)        Self-attention without causal mask
 *
 * Reused from gpu/forward.ts (when wired up):
 *   - matmul, matmulT, gelu, embedding_lookup
 *
 * The actual JS launchers (createPipeline, dispatch, etc.) come in a
 * follow-up turn; this file commits the WGSL strings + signatures so
 * we can review the math before integrating with bind groups. */

// ============================================================================
// Kernel WGSL sources
// ============================================================================

/** SiLU (Sigmoid Linear Unit, also called Swish) — used inside DiT's
 * adaLN_modulation: `SiLU(c) = c · σ(c)`. Operates element-wise on a
 * flat Float32 buffer. */
export const WGSL_SILU = /* wgsl */ `
@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<uniform> n: u32;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= n) { return; }
  let v = x[i];
  // σ(v) = 1 / (1 + exp(-v))
  let s = 1.0 / (1.0 + exp(-v));
  x[i] = v * s;
}
`;

/** modulate: out[i, j] = x[i, j] * (1 + scale[j]) + shift[j].
 * x is (T, H), scale + shift are (H,) — each broadcast across all T rows.
 * In DiT this is applied to LayerNorm output to inject the conditioning. */
export const WGSL_MODULATE = /* wgsl */ `
struct U {
  T: u32,    // sequence (patch) length
  H: u32,    // hidden size
};
@group(0) @binding(0) var<storage, read>       x:     array<f32>;
@group(0) @binding(1) var<storage, read>       shift: array<f32>;   // length H
@group(0) @binding(2) var<storage, read>       scale: array<f32>;   // length H
@group(0) @binding(3) var<storage, read_write> out:   array<f32>;
@group(0) @binding(4) var<uniform>             u:     U;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;     // row (patch)
  let j = gid.y;     // hidden dim
  if (i >= u.T || j >= u.H) { return; }
  let v = x[i * u.H + j];
  out[i * u.H + j] = v * (1.0 + scale[j]) + shift[j];
}
`;

/** gate: out[i, j] = a[i, j] + gate[j] · b[i, j].
 * Used for DiT's gated residuals: `x = x + gate_msa · attn(modulate(...))`
 * and `x = x + gate_mlp · mlp(modulate(...))`. gate is (H,) row vector
 * broadcast across all T rows. */
export const WGSL_GATE_RESIDUAL = /* wgsl */ `
struct U {
  T: u32,
  H: u32,
};
@group(0) @binding(0) var<storage, read>       a:    array<f32>;
@group(0) @binding(1) var<storage, read>       b:    array<f32>;
@group(0) @binding(2) var<storage, read>       gate: array<f32>;    // length H
@group(0) @binding(3) var<storage, read_write> out:  array<f32>;
@group(0) @binding(4) var<uniform>             u:    U;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let j = gid.y;
  if (i >= u.T || j >= u.H) { return; }
  let idx = i * u.H + j;
  out[idx] = a[idx] + gate[j] * b[idx];
}
`;

/** LayerNorm without affine — DiT uses `nn.LayerNorm(elementwise_affine=False)`.
 * Each row is normalized independently:
 *
 *   μ_i = (1/H) Σⱼ x[i, j]
 *   σ²_i = (1/H) Σⱼ (x[i, j] - μ_i)²
 *   out[i, j] = (x[i, j] - μ_i) / √(σ²_i + ε)
 *
 * One workgroup handles one row; threads cooperate on the variance reduction
 * via shared memory. H is templated — you specialize the workgroup size at
 * pipeline-creation time so the shared-mem tile fits. For DiT-XL/2 H = 1152;
 * a workgroup of 256 threads each processing ~5 elements works. */
export const WGSL_LAYERNORM_NO_AFFINE = /* wgsl */ `
struct U {
  H: u32,        // hidden / row width
  eps: f32,
};
@group(0) @binding(0) var<storage, read>       x:   array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform>             u:   U;

const TILE: u32 = 256u;
var<workgroup> reduce_tile: array<f32, TILE>;
var<workgroup> shared_mean: f32;

// Two-pass variance: compute the mean first, then accumulate Σ(x-mean)².
// The naive (E[x²] - E[x]²) form catastrophically cancels when |x| is
// large — both sums grow as N·|x|² and their difference holds only the
// last few mantissa bits. With magnitudes in the thousands (which deep
// DiT blocks reach by block 25 or so) cancellation produces a slightly
// negative pseudo-variance, max(0, var) clamps to 0, sqrt(eps) is finite,
// but only one specific row hits this edge — those 1152 cells go
// 1/sqrt(0+eps) → very large × (x-mean) → values close to fp32 max →
// downstream attention exp() overflows → NaN. Two-pass keeps each term
// bounded by max|x-mean|², which is the actual scale of the variance.
@compute @workgroup_size(TILE)
fn main(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let row = wgid.x;
  let tid = lid.x;
  let row_off = row * u.H;

  // ---- Pass 1: row mean ----
  var s: f32 = 0.0;
  var j: u32 = tid;
  loop {
    if (j >= u.H) { break; }
    s = s + x[row_off + j];
    j = j + TILE;
  }
  reduce_tile[tid] = s;
  workgroupBarrier();
  var stride: u32 = TILE / 2u;
  loop {
    if (stride == 0u) { break; }
    if (tid < stride) {
      reduce_tile[tid] = reduce_tile[tid] + reduce_tile[tid + stride];
    }
    workgroupBarrier();
    stride = stride / 2u;
  }
  if (tid == 0u) { shared_mean = reduce_tile[0] / f32(u.H); }
  workgroupBarrier();
  let mean = shared_mean;

  // ---- Pass 2: variance via Σ(x - mean)² ----
  var v_acc: f32 = 0.0;
  var jj: u32 = tid;
  loop {
    if (jj >= u.H) { break; }
    let d = x[row_off + jj] - mean;
    v_acc = v_acc + d * d;
    jj = jj + TILE;
  }
  reduce_tile[tid] = v_acc;
  workgroupBarrier();
  stride = TILE / 2u;
  loop {
    if (stride == 0u) { break; }
    if (tid < stride) {
      reduce_tile[tid] = reduce_tile[tid] + reduce_tile[tid + stride];
    }
    workgroupBarrier();
    stride = stride / 2u;
  }
  let var_ = reduce_tile[0] / f32(u.H);
  let inv_std = 1.0 / sqrt(var_ + u.eps);

  // ---- Normalize ----
  var k: u32 = tid;
  loop {
    if (k >= u.H) { break; }
    out[row_off + k] = (x[row_off + k] - mean) * inv_std;
    k = k + TILE;
  }
}
`;

/** Matmul Y[i,j] = Σₖ X[i,k] · W[j,k] + bias[j].
 *
 * Why a separate kernel from gpu/kernels.ts's WGSL_MATMUL: that one expects
 * weights laid out (K, N) — the LM exporter transposes Linear weights via
 * `.t()` before dumping. The DiT extractor (dit_extract_weights.py) keeps
 * PyTorch's native (N, K) Linear weight layout because we have ~300
 * weights to handle and the transpose semantics for the 4-D Conv2d
 * `x_embedder.proj.weight` are awkward to do at extract time. This kernel
 * reads weights in their native PyTorch layout and adds bias in the same
 * dispatch — saves 600+ kernel launches per forward pass. */
export const WGSL_MATMUL_NK_BIASED = /* wgsl */ `
struct U { M: u32, N: u32, K: u32, has_bias: u32 };
@group(0) @binding(0) var<storage, read>       x:    array<f32>;   // (M, K)
@group(0) @binding(1) var<storage, read>       w:    array<f32>;   // (N, K) — PyTorch Linear native
@group(0) @binding(2) var<storage, read>       bias: array<f32>;   // (N,)
@group(0) @binding(3) var<storage, read_write> y:    array<f32>;   // (M, N)
@group(0) @binding(4) var<uniform>             u:    U;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let j = gid.y;
  if (i >= u.M || j >= u.N) { return; }
  var acc: f32 = 0.0;
  for (var k: u32 = 0u; k < u.K; k = k + 1u) {
    acc = acc + x[i * u.K + k] * w[j * u.K + k];
  }
  if (u.has_bias != 0u) { acc = acc + bias[j]; }
  y[i * u.N + j] = acc;
}
`;

/** Hierarchical-reduction matmul. Same input/output contract as
 * `WGSL_MATMUL_NK_BIASED`, but the K-axis sum is computed by 32
 * cooperating threads doing partial sums, then tree-reducing in workgroup
 * shared memory. This drops the fp32 round-off error from O(K) to
 * O(log K) — critical when chaining matmuls through 28 transformer blocks
 * with residual amplification (the naive kernel's per-block bias compounds
 * to NaN by block 26 for DiT-XL/2).
 *
 * Workgroup layout: (8, 32) = 256 threads = max WebGPU portable workgroup size.
 *   - x-axis (lid.x = 0..7):   which of the 8 output cells in this WG
 *   - y-axis (lid.y = 0..31):  which of the 32 threads cooperating on that cell
 *
 * Dispatch: ceilDiv(N, 8) × M workgroups. Each WG produces 8 cells of
 * one output row.
 *
 * Shared mem: 8 cells × 32 partials × 4 bytes = 1 KB per workgroup. */
export const WGSL_MATMUL_NK_REDUCE = /* wgsl */ `
struct U { M: u32, N: u32, K: u32, has_bias: u32 };
@group(0) @binding(0) var<storage, read>       x:    array<f32>;   // (M, K)
@group(0) @binding(1) var<storage, read>       w:    array<f32>;   // (N, K) — PyTorch Linear native
@group(0) @binding(2) var<storage, read>       bias: array<f32>;   // (N,)
@group(0) @binding(3) var<storage, read_write> y:    array<f32>;   // (M, N)
@group(0) @binding(4) var<uniform>             u:    U;

const CELLS_PER_WG: u32 = 8u;
const THREADS_PER_CELL: u32 = 32u;
var<workgroup> partials: array<array<f32, 32>, 8>;

@compute @workgroup_size(8, 32, 1)
fn main(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let cell_idx = lid.x;        // 0..7   (output column within the 8-cell tile)
  let tid      = lid.y;        // 0..31  (cooperating thread)
  let i = wgid.y;              // output row
  let j = wgid.x * CELLS_PER_WG + cell_idx;   // output column

  // ----- Phase 1: each thread sums its chunk of the K axis -----
  // No early-return: every thread must hit the same barriers below.
  // Out-of-bounds threads contribute 0.
  var acc: f32 = 0.0;
  if (i < u.M && j < u.N) {
    let chunk = (u.K + THREADS_PER_CELL - 1u) / THREADS_PER_CELL;
    let start = tid * chunk;
    var k_end = start + chunk;
    if (k_end > u.K) { k_end = u.K; }
    var k: u32 = start;
    loop {
      if (k >= k_end) { break; }
      acc = acc + x[i * u.K + k] * w[j * u.K + k];
      k = k + 1u;
    }
  }
  partials[cell_idx][tid] = acc;
  workgroupBarrier();

  // ----- Phase 2: tree-reduce the 32 partials per cell -----
  // 32 → 16 → 8 → 4 → 2 → 1, with a barrier after each step.
  var stride: u32 = THREADS_PER_CELL / 2u;
  loop {
    if (stride == 0u) { break; }
    if (tid < stride) {
      partials[cell_idx][tid] = partials[cell_idx][tid] + partials[cell_idx][tid + stride];
    }
    workgroupBarrier();
    stride = stride / 2u;
  }

  // ----- Phase 3: thread 0 of each cell writes the result -----
  if (tid == 0u && i < u.M && j < u.N) {
    var result = partials[cell_idx][0];
    if (u.has_bias != 0u) { result = result + bias[j]; }
    y[i * u.N + j] = result;
  }
}
`;

/** Tanh-approximate GELU — matches PyTorch's `nn.GELU(approximate="tanh")`,
 * which timm's Mlp uses (and DiT's MLP via approx_gelu). The existing
 * exact-erf GELU in gpu/kernels.ts is for nanoGPT (uses default "none"
 * approximation) — feeding DiT's MLP through it produces a few-percent
 * divergence by the time fc2 is applied. */
export const WGSL_GELU_TANH = /* wgsl */ `
struct U { N: u32 };
@group(0) @binding(0) var<storage, read>       x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<uniform>             u: U;

// Numerically stable tanh that doesn't depend on the WGSL builtin. Some
// drivers implement tanh internally as (exp(2x)-1)/(exp(2x)+1), which
// overflows to Inf/Inf = NaN for |x| ≳ 44 in fp32. Our GELU's inner
// argument routinely hits ~65 for inputs near 11–12 (which deep DiT MLPs
// produce), so we'd lose ~14 cells per block to NaN — and once any cell
// is NaN, the next matmul fans it out across an entire row.
//
// The stable form below uses only exp(-2|x|), which lives in [0, 1], so
// no overflow is possible. For |x| > 20, tanh(20) ≈ 1 - 4e-18 — well
// below fp32 precision — so we just return sign(x) directly.
fn stable_tanh(x: f32) -> f32 {
  let abs_x = abs(x);
  if (abs_x > 20.0) { return sign(x); }
  let e = exp(-2.0 * abs_x);
  return sign(x) * (1.0 - e) / (1.0 + e);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u.N) { return; }
  let v = x[i];
  // 0.5 · x · (1 + tanh(√(2/π) · (x + 0.044715 · x³)))
  // √(2/π) ≈ 0.7978845608028654
  let inner = 0.7978845608028654 * (v + 0.044715 * v * v * v);
  y[i] = 0.5 * v * (1.0 + stable_tanh(inner));
}
`;

/** Split a fused QKV tensor into per-head Q, K, V buffers in head-major
 * layout. Input is (T, 3·H·D) where the inner axis is laid out as
 * (qkv_idx, head, dim) per timm's Attention module. We rearrange to
 * three separate (num_heads, T, head_dim) buffers — the layout the
 * QKt kernel and the attn-at-V kernel both expect. */
export const WGSL_SPLIT_QKV_HEAD_MAJOR = /* wgsl */ `
struct U {
  T:         u32,
  num_heads: u32,
  head_dim:  u32,
};
@group(0) @binding(0) var<storage, read>       qkv: array<f32>;       // (T, 3·H·D)
@group(0) @binding(1) var<storage, read_write> q:   array<f32>;       // (H, T, D)
@group(0) @binding(2) var<storage, read_write> k:   array<f32>;       // (H, T, D)
@group(0) @binding(3) var<storage, read_write> v:   array<f32>;       // (H, T, D)
@group(0) @binding(4) var<uniform>             u:   U;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let t = gid.x;
  let d = gid.y;
  let h = gid.z;
  if (t >= u.T || d >= u.head_dim || h >= u.num_heads) { return; }
  let H = u.num_heads;
  let D = u.head_dim;
  // qkv inner layout: (qkv_idx, head, dim) → flat offset (qkv_idx*H + h)*D + d
  let row_off = t * 3u * H * D;
  let q_in = row_off + 0u * H * D + h * D + d;
  let k_in = row_off + 1u * H * D + h * D + d;
  let v_in = row_off + 2u * H * D + h * D + d;
  // out layout (H, T, D) row-major: (h*T + t)*D + d
  let out_off = (h * u.T + t) * D + d;
  q[out_off] = qkv[q_in];
  k[out_off] = qkv[k_in];
  v[out_off] = qkv[v_in];
}
`;

/** Per-head batched matmul: out[h, i, d] = Σⱼ probs[h, i, j] · v[h, j, d].
 * Used for the second half of self-attention (after softmax). All three
 * tensors are in head-major (H, T, D) / (H, T, T) layout. */
export const WGSL_ATTN_AT_V = /* wgsl */ `
struct U {
  T:         u32,
  num_heads: u32,
  head_dim:  u32,
};
@group(0) @binding(0) var<storage, read>       probs: array<f32>;     // (H, T, T)
@group(0) @binding(1) var<storage, read>       v:     array<f32>;     // (H, T, D)
@group(0) @binding(2) var<storage, read_write> out:   array<f32>;     // (H, T, D)
@group(0) @binding(3) var<uniform>             u:     U;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let d = gid.y;
  let h = gid.z;
  if (i >= u.T || d >= u.head_dim || h >= u.num_heads) { return; }
  let p_row_off = (h * u.T + i) * u.T;
  let v_head_off = h * u.T * u.head_dim;
  var acc: f32 = 0.0;
  for (var j: u32 = 0u; j < u.T; j = j + 1u) {
    acc = acc + probs[p_row_off + j] * v[v_head_off + j * u.head_dim + d];
  }
  out[(h * u.T + i) * u.head_dim + d] = acc;
}
`;

/** Merge per-head outputs back into a flat (T, H·D) buffer. Inverse of
 * SPLIT_QKV_HEAD_MAJOR's per-tensor layout. The output column ordering
 * (h*D + d) is what the attention out-projection's weight expects. */
export const WGSL_MERGE_HEADS = /* wgsl */ `
struct U {
  T:         u32,
  num_heads: u32,
  head_dim:  u32,
};
@group(0) @binding(0) var<storage, read>       per_head: array<f32>;  // (H, T, D)
@group(0) @binding(1) var<storage, read_write> merged:   array<f32>;  // (T, H·D)
@group(0) @binding(2) var<uniform>             u:        U;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let t = gid.x;
  let d = gid.y;
  let h = gid.z;
  if (t >= u.T || d >= u.head_dim || h >= u.num_heads) { return; }
  let in_off = (h * u.T + t) * u.head_dim + d;
  // (T, H, D) layout: row t, then head h, then dim d.
  let out_off = t * u.num_heads * u.head_dim + h * u.head_dim + d;
  merged[out_off] = per_head[in_off];
}
`;

/** Multi-head self-attention WITHOUT causal mask — DiT uses bidirectional
 * attention on patches. Layout matches timm's Attention module:
 *
 *   QKV = Linear(x, W_qkv)     shape (T, 3H)        [reuse matmul]
 *   q, k, v = QKV.chunk(3)     shape (T, H) each
 *   reshape per-head: (T, num_heads, head_dim)
 *   scores = q @ k.T / √head_dim       shape (num_heads, T, T)
 *   probs  = softmax(scores)
 *   out    = probs @ v                 shape (num_heads, T, head_dim)
 *   reshape (T, H), then Linear out_proj.   [reuse matmul]
 *
 * The kernel here computes `scores = q @ k.T / √d` over all heads in one
 * dispatch. Q/K/V are passed as separate buffers in (H, T) head-major
 * layout (caller transposes after the QKV split). The softmax + attn@v
 * are subsequent kernels (softmax exists in forward.ts; attn@v is a
 * matmul, also reusable). */
export const WGSL_QKT_NO_MASK = /* wgsl */ `
struct U {
  T:        u32,    // sequence length
  num_heads:u32,
  head_dim: u32,
  scale:    f32,    // 1 / √head_dim
};
@group(0) @binding(0) var<storage, read>       q:      array<f32>;   // (num_heads, T, head_dim)
@group(0) @binding(1) var<storage, read>       k:      array<f32>;   // (num_heads, T, head_dim)
@group(0) @binding(2) var<storage, read_write> scores: array<f32>;   // (num_heads, T, T)
@group(0) @binding(3) var<uniform>             u:      U;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let h = gid.z;
  let i = gid.x;     // q row
  let j = gid.y;     // k row
  if (i >= u.T || j >= u.T || h >= u.num_heads) { return; }
  let head_off = h * u.T * u.head_dim;
  let q_off = head_off + i * u.head_dim;
  let k_off = head_off + j * u.head_dim;
  var dot: f32 = 0.0;
  for (var d: u32 = 0u; d < u.head_dim; d = d + 1u) {
    dot = dot + q[q_off + d] * k[k_off + d];
  }
  scores[h * u.T * u.T + i * u.T + j] = dot * u.scale;
}
`;

// ============================================================================
// JS-side stubs (filled in next turn)
// ============================================================================

/** A bag of GPUBuffers + per-step uniforms produced by one DiT forward
 * pass. Mirrors `PassBuffers` from gpu/forward.ts (the LM live mode). */
export interface DitPassBuffers {
  /** Total bytes allocated for this pass (for the live-mode "X MB on GPU"
   * status readout). */
  totalBytes: number;
  /** Per-tile GPU buffers keyed by IR node id (e.g. "block_0.attn_out"). */
  byId: Map<string, { buffer: GPUBuffer; shape: [number, number] }>;
}

/** Free every buffer owned by the pass. Called when LiveDiTView unmounts
 * or when the user kicks off a new denoise. */
export function disposeDitPass(pass: DitPassBuffers): void {
  for (const e of pass.byId.values()) e.buffer.destroy();
  pass.byId.clear();
}

/** Run one DiT forward pass on the GPU and return the intermediate buffers.
 *
 * STUB — actual kernel orchestration lands in the next turn. For now this
 * throws so callers can compile and we can wire up the surrounding plumbing
 * (LiveDiTView, control bar, viewport binding) before the kernels are real.
 */
export async function forwardDitOnce(
  _device: GPUDevice,
  _weights: unknown,    // will be DitWeights once forward.ts lands
  _x_t: GPUBuffer,
  _classLabel: number,
  _timestepValue: number,
): Promise<DitPassBuffers> {
  throw new Error(
    "forwardDitOnce: WGSL kernel orchestration not wired up yet. "
    + "See docs/dit-integration-plan.md Phase 3 for the in-progress work."
  );
}
