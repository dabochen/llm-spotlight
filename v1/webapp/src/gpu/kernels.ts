/** WGSL kernels for the transformer ops we need.
 *
 * All kernels operate on row-major float32 storage buffers. Shapes are passed
 * via uniform blocks (M, N, K, ...). Workgroup sizes are kept simple
 * (8x8 for matmul, 64x1 for row-wise ops) — correctness over perf for v1.
 *
 * Convention: matmul Y[M,N] = X[M,K] @ W[K,N]  (+ optional bias[N])
 *             — i.e. PyTorch's nn.Linear(K, N) follows  y = x @ w.t() + b
 *               where w is stored as (N, K). For the live mode we exported
 *               weights as (K, N) (already transposed) so this matches
 *               directly. See trace_utils.extract_weights() — it does .t().
 */

// Each shader is a string compiled into a GPUShaderModule once per device.

export const WGSL_MATMUL = /* wgsl */ `
struct Dims { M: u32, N: u32, K: u32, has_bias: u32 };
@group(0) @binding(0) var<storage, read>       x    : array<f32>;
@group(0) @binding(1) var<storage, read>       w    : array<f32>;
@group(0) @binding(2) var<storage, read>       bias : array<f32>;
@group(0) @binding(3) var<storage, read_write> y    : array<f32>;
@group(0) @binding(4) var<uniform>             d    : Dims;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;  // row of output (0..M)
  let j = gid.y;  // col of output (0..N)
  if (i >= d.M || j >= d.N) { return; }
  var acc: f32 = 0.0;
  for (var k: u32 = 0u; k < d.K; k = k + 1u) {
    acc = acc + x[i * d.K + k] * w[k * d.N + j];
  }
  if (d.has_bias != 0u) { acc = acc + bias[j]; }
  y[i * d.N + j] = acc;
}
`;

export const WGSL_ADD = /* wgsl */ `
struct Dims { N: u32 };
@group(0) @binding(0) var<storage, read>       a : array<f32>;
@group(0) @binding(1) var<storage, read>       b : array<f32>;
@group(0) @binding(2) var<storage, read_write> y : array<f32>;
@group(0) @binding(3) var<uniform>             d : Dims;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= d.N) { return; }
  y[i] = a[i] + b[i];
}
`;

// PyTorch-equivalent LayerNorm: y[i,j] = γ[j] * (x[i,j] - μ_i) / sqrt(σ²_i + ε) + β[j]
// Each workgroup processes one row of length C.
export const WGSL_LAYER_NORM = /* wgsl */ `
struct Dims { rows: u32, cols: u32, eps: f32 };
@group(0) @binding(0) var<storage, read>       x     : array<f32>;
@group(0) @binding(1) var<storage, read>       gamma : array<f32>;  // length cols
@group(0) @binding(2) var<storage, read>       beta  : array<f32>;  // length cols
@group(0) @binding(3) var<storage, read_write> y     : array<f32>;
@group(0) @binding(4) var<uniform>             d     : Dims;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let row = gid.x;
  if (row >= d.rows) { return; }
  let off = row * d.cols;

  var mean: f32 = 0.0;
  for (var j: u32 = 0u; j < d.cols; j = j + 1u) { mean = mean + x[off + j]; }
  mean = mean / f32(d.cols);

  var var_: f32 = 0.0;
  for (var j: u32 = 0u; j < d.cols; j = j + 1u) {
    let v = x[off + j] - mean;
    var_ = var_ + v * v;
  }
  var_ = var_ / f32(d.cols);
  let inv = 1.0 / sqrt(var_ + d.eps);

  for (var j: u32 = 0u; j < d.cols; j = j + 1u) {
    y[off + j] = gamma[j] * (x[off + j] - mean) * inv + beta[j];
  }
}
`;

// Row-wise softmax with max-subtraction for numerical stability. One workgroup
// per row. Causal-masked cells are encoded as -inf in the input; exp(-inf) = 0
// so they contribute nothing to the sum.
export const WGSL_SOFTMAX_ROWWISE = /* wgsl */ `
struct Dims { rows: u32, cols: u32 };
@group(0) @binding(0) var<storage, read>       x : array<f32>;
@group(0) @binding(1) var<storage, read_write> y : array<f32>;
@group(0) @binding(2) var<uniform>             d : Dims;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let row = gid.x;
  if (row >= d.rows) { return; }
  let off = row * d.cols;

  // Pass 1: row max (for numerical stability).
  var m: f32 = -3.4e38;
  for (var j: u32 = 0u; j < d.cols; j = j + 1u) {
    let v = x[off + j];
    if (v > m) { m = v; }
  }

  // Pass 2: exp(v - max) and accumulate sum.
  var s: f32 = 0.0;
  for (var j: u32 = 0u; j < d.cols; j = j + 1u) {
    let e = exp(x[off + j] - m);
    y[off + j] = e;  // temporary store
    s = s + e;
  }

  // Pass 3: divide by sum.
  if (s == 0.0) { return; }
  let inv = 1.0 / s;
  for (var j: u32 = 0u; j < d.cols; j = j + 1u) {
    y[off + j] = y[off + j] * inv;
  }
}
`;

// Exact GELU: 0.5 * x * (1 + erf(x / sqrt(2))).
// nanoGPT uses nn.GELU() with the default approximate='none' (erf-based), so
// we need exact erf rather than the tanh approximation.
// WGSL has no built-in erf — use Abramowitz & Stegun 7.1.26 (max abs err ~1.5e-7).
export const WGSL_GELU = /* wgsl */ `
struct Dims { N: u32 };
@group(0) @binding(0) var<storage, read>       x : array<f32>;
@group(0) @binding(1) var<storage, read_write> y : array<f32>;
@group(0) @binding(2) var<uniform>             d : Dims;

fn erf_approx(x: f32) -> f32 {
  // Abramowitz & Stegun 7.1.26 — max abs error ~1.5e-7 over real line.
  let s = sign(x);
  let absx = abs(x);
  let p = 0.3275911;
  let a1 =  0.254829592;
  let a2 = -0.284496736;
  let a3 =  1.421413741;
  let a4 = -1.453152027;
  let a5 =  1.061405429;
  let t = 1.0 / (1.0 + p * absx);
  let y = 1.0 - (((((a5 * t + a4) * t + a3) * t + a2) * t + a1) * t) * exp(-absx * absx);
  return s * y;
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= d.N) { return; }
  let v = x[i];
  // 1/sqrt(2) = 0.7071067811865475
  y[i] = 0.5 * v * (1.0 + erf_approx(v * 0.7071067811865475));
}
`;

// Causal mask: y[i,j] = x[i,j] if j <= i else "masked".
// We use -3.4e38 (≈ -FLT_MAX) as the sentinel because some WGSL toolchains
// don't reliably accept bitcast<f32>(0xff800000u) for true -inf (and a
// pipeline compile failure here cascades to silently break the entire
// command pass). exp(-3.4e38) underflows to 0, so softmax behaves
// identically to the -inf case downstream. The display layer in LiveView
// (packed()) re-maps "extremely negative" cells back to null/"masked" so
// the colormap doesn't normalize against this sentinel.
export const WGSL_CAUSAL_MASK = /* wgsl */ `
struct Dims { T: u32 };
@group(0) @binding(0) var<storage, read>       x : array<f32>;
@group(0) @binding(1) var<storage, read_write> y : array<f32>;
@group(0) @binding(2) var<uniform>             d : Dims;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let j = gid.y;
  if (i >= d.T || j >= d.T) { return; }
  let v = x[i * d.T + j];
  if (j > i) {
    y[i * d.T + j] = -3.4e38;
  } else {
    y[i * d.T + j] = v;
  }
}
`;

// Token embedding: y[t, j] = table[ids[t], j].  ids stored as u32.
export const WGSL_EMBED_LOOKUP = /* wgsl */ `
struct Dims { T: u32, C: u32, V: u32 };
@group(0) @binding(0) var<storage, read>       table : array<f32>;
@group(0) @binding(1) var<storage, read>       ids   : array<u32>;
@group(0) @binding(2) var<storage, read_write> y     : array<f32>;
@group(0) @binding(3) var<uniform>             d     : Dims;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let t = gid.x;
  let j = gid.y;
  if (t >= d.T || j >= d.C) { return; }
  let id = ids[t];
  if (id >= d.V) { y[t * d.C + j] = 0.0; return; }
  y[t * d.C + j] = table[id * d.C + j];
}
`;

// Position embedding: y[t, j] = table[t, j]. Same op as token embed but the
// "ids" are 0..T-1 implicit. Easier: a separate kernel.
export const WGSL_POS_LOOKUP = /* wgsl */ `
struct Dims { T: u32, C: u32 };
@group(0) @binding(0) var<storage, read>       table : array<f32>;
@group(0) @binding(1) var<storage, read_write> y     : array<f32>;
@group(0) @binding(2) var<uniform>             d     : Dims;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let t = gid.x;
  let j = gid.y;
  if (t >= d.T || j >= d.C) { return; }
  y[t * d.C + j] = table[t * d.C + j];
}
`;

// Slice columns of a wide tensor into a narrow output: y[t, j] = x[t, col_off + j].
// Used to extract per-head Q/K/V from the fused (T, 3*C) → (T, hs) views, and
// to extract single heads from concatenated outputs.
export const WGSL_COL_SLICE = /* wgsl */ `
struct Dims { rows: u32, cols_in: u32, cols_out: u32, col_off: u32 };
@group(0) @binding(0) var<storage, read>       x : array<f32>;
@group(0) @binding(1) var<storage, read_write> y : array<f32>;
@group(0) @binding(2) var<uniform>             d : Dims;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let j = gid.y;
  if (i >= d.rows || j >= d.cols_out) { return; }
  y[i * d.cols_out + j] = x[i * d.cols_in + d.col_off + j];
}
`;

// Inverse: write a narrow tensor into a column range of a wide tensor (concat).
export const WGSL_COL_PASTE = /* wgsl */ `
struct Dims { rows: u32, cols_in: u32, cols_out: u32, col_off: u32 };
@group(0) @binding(0) var<storage, read>       x : array<f32>;
@group(0) @binding(1) var<storage, read_write> y : array<f32>;
@group(0) @binding(2) var<uniform>             d : Dims;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let j = gid.y;
  if (i >= d.rows || j >= d.cols_in) { return; }
  y[i * d.cols_out + d.col_off + j] = x[i * d.cols_in + j];
}
`;

// Matmul of A[M,K] with B^T (B stored as [N,K]): Y[M,N] = sum_k A[i,k] * B[j,k]
// Used for attention scores Q @ K.T / sqrt(d_head).
export const WGSL_MATMUL_TRANSPOSED = /* wgsl */ `
struct Dims { M: u32, N: u32, K: u32, scale: f32 };
@group(0) @binding(0) var<storage, read>       a : array<f32>;
@group(0) @binding(1) var<storage, read>       b : array<f32>;  // stored as [N, K]
@group(0) @binding(2) var<storage, read_write> y : array<f32>;
@group(0) @binding(3) var<uniform>             d : Dims;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let j = gid.y;
  if (i >= d.M || j >= d.N) { return; }
  var acc: f32 = 0.0;
  for (var k: u32 = 0u; k < d.K; k = k + 1u) {
    acc = acc + a[i * d.K + k] * b[j * d.K + k];
  }
  y[i * d.N + j] = acc * d.scale;
}
`;
