/** Compiled compute pipelines + dispatch helpers. */

import {
  WGSL_ADD, WGSL_CAUSAL_MASK, WGSL_COL_PASTE, WGSL_COL_SLICE, WGSL_EMBED_LOOKUP,
  WGSL_GELU, WGSL_LAYER_NORM, WGSL_MATMUL, WGSL_MATMUL_TRANSPOSED,
  WGSL_POS_LOOKUP, WGSL_SOFTMAX_ROWWISE,
} from "./kernels";

export interface Pipelines {
  matmul: GPUComputePipeline;
  matmulT: GPUComputePipeline;          // y = a @ b^T (b stored as [N,K])
  add: GPUComputePipeline;
  layerNorm: GPUComputePipeline;
  softmaxRow: GPUComputePipeline;
  gelu: GPUComputePipeline;
  causalMask: GPUComputePipeline;
  embedLookup: GPUComputePipeline;
  posLookup: GPUComputePipeline;
  colSlice: GPUComputePipeline;
  colPaste: GPUComputePipeline;
}

const _cache = new WeakMap<GPUDevice, Pipelines>();

export function getPipelines(device: GPUDevice): Pipelines {
  const hit = _cache.get(device);
  if (hit) return hit;

  const make = (code: string, label: string): GPUComputePipeline =>
    device.createComputePipeline({
      label,
      layout: "auto",
      compute: { module: device.createShaderModule({ code, label: `${label}-mod` }), entryPoint: "main" },
    });

  const p: Pipelines = {
    matmul: make(WGSL_MATMUL, "matmul"),
    matmulT: make(WGSL_MATMUL_TRANSPOSED, "matmulT"),
    add: make(WGSL_ADD, "add"),
    layerNorm: make(WGSL_LAYER_NORM, "layerNorm"),
    softmaxRow: make(WGSL_SOFTMAX_ROWWISE, "softmaxRow"),
    gelu: make(WGSL_GELU, "gelu"),
    causalMask: make(WGSL_CAUSAL_MASK, "causalMask"),
    embedLookup: make(WGSL_EMBED_LOOKUP, "embedLookup"),
    posLookup: make(WGSL_POS_LOOKUP, "posLookup"),
    colSlice: make(WGSL_COL_SLICE, "colSlice"),
    colPaste: make(WGSL_COL_PASTE, "colPaste"),
  };
  _cache.set(device, p);
  return p;
}

// -- Dispatch helpers --------------------------------------------------------

const ceilDiv = (a: number, b: number) => Math.ceil(a / b);

/** Allocate a storage buffer for `floatCount` f32s. */
export function makeBuffer(device: GPUDevice, floatCount: number, label: string): GPUBuffer {
  // WebGPU buffers must be a multiple of 4 bytes; f32 already satisfies that.
  return device.createBuffer({
    label,
    size: Math.max(4, floatCount * 4),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
  });
}

function makeUniform(device: GPUDevice, data: ArrayBufferView, label: string): GPUBuffer {
  const sz = Math.max(16, Math.ceil(data.byteLength / 16) * 16); // round up to 16
  const buf = device.createBuffer({
    label,
    size: sz,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(buf, 0, data.buffer, data.byteOffset, data.byteLength);
  return buf;
}

function bind(
  device: GPUDevice,
  pipeline: GPUComputePipeline,
  resources: Array<GPUBuffer>,
): GPUBindGroup {
  return device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: resources.map((b, i) => ({ binding: i, resource: { buffer: b } })),
  });
}

function dispatch(
  pass: GPUComputePassEncoder,
  pipeline: GPUComputePipeline,
  bg: GPUBindGroup,
  x: number, y = 1, z = 1,
) {
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bg);
  pass.dispatchWorkgroups(x, y, z);
}

// Each "run" function below records compute commands into the supplied pass.

export function runMatmul(
  device: GPUDevice, pass: GPUComputePassEncoder, p: Pipelines,
  x: GPUBuffer, w: GPUBuffer, biasOrZero: GPUBuffer, hasBias: boolean,
  out: GPUBuffer, M: number, N: number, K: number,
) {
  const u = makeUniform(device, new Uint32Array([M, N, K, hasBias ? 1 : 0]), "matmul-dims");
  const bg = bind(device, p.matmul, [x, w, biasOrZero, out, u]);
  dispatch(pass, p.matmul, bg, ceilDiv(M, 8), ceilDiv(N, 8));
}

export function runMatmulT(
  device: GPUDevice, pass: GPUComputePassEncoder, p: Pipelines,
  a: GPUBuffer, b: GPUBuffer, out: GPUBuffer,
  M: number, N: number, K: number, scale: number,
) {
  const u = device.createBuffer({
    size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: "matmulT-dims",
  });
  // Pack u32, u32, u32, f32 into the same buffer via a DataView.
  const buf = new ArrayBuffer(16);
  const v = new DataView(buf);
  v.setUint32(0, M, true);
  v.setUint32(4, N, true);
  v.setUint32(8, K, true);
  v.setFloat32(12, scale, true);
  device.queue.writeBuffer(u, 0, buf);
  const bg = bind(device, p.matmulT, [a, b, out, u]);
  dispatch(pass, p.matmulT, bg, ceilDiv(M, 8), ceilDiv(N, 8));
}

export function runAdd(
  device: GPUDevice, pass: GPUComputePassEncoder, p: Pipelines,
  a: GPUBuffer, b: GPUBuffer, out: GPUBuffer, N: number,
) {
  const u = makeUniform(device, new Uint32Array([N]), "add-dims");
  const bg = bind(device, p.add, [a, b, out, u]);
  dispatch(pass, p.add, bg, ceilDiv(N, 64));
}

export function runLayerNorm(
  device: GPUDevice, pass: GPUComputePassEncoder, p: Pipelines,
  x: GPUBuffer, gamma: GPUBuffer, beta: GPUBuffer, out: GPUBuffer,
  rows: number, cols: number, eps = 1e-5,
) {
  const buf = new ArrayBuffer(16);
  const v = new DataView(buf);
  v.setUint32(0, rows, true);
  v.setUint32(4, cols, true);
  v.setFloat32(8, eps, true);
  const u = device.createBuffer({
    size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: "ln-dims",
  });
  device.queue.writeBuffer(u, 0, buf);
  const bg = bind(device, p.layerNorm, [x, gamma, beta, out, u]);
  dispatch(pass, p.layerNorm, bg, ceilDiv(rows, 64));
}

export function runSoftmaxRow(
  device: GPUDevice, pass: GPUComputePassEncoder, p: Pipelines,
  x: GPUBuffer, out: GPUBuffer, rows: number, cols: number,
) {
  const u = makeUniform(device, new Uint32Array([rows, cols]), "softmax-dims");
  const bg = bind(device, p.softmaxRow, [x, out, u]);
  dispatch(pass, p.softmaxRow, bg, ceilDiv(rows, 64));
}

export function runGelu(
  device: GPUDevice, pass: GPUComputePassEncoder, p: Pipelines,
  x: GPUBuffer, out: GPUBuffer, N: number,
) {
  const u = makeUniform(device, new Uint32Array([N]), "gelu-dims");
  const bg = bind(device, p.gelu, [x, out, u]);
  dispatch(pass, p.gelu, bg, ceilDiv(N, 64));
}

export function runCausalMask(
  device: GPUDevice, pass: GPUComputePassEncoder, p: Pipelines,
  x: GPUBuffer, out: GPUBuffer, T: number,
) {
  const u = makeUniform(device, new Uint32Array([T]), "mask-dims");
  const bg = bind(device, p.causalMask, [x, out, u]);
  dispatch(pass, p.causalMask, bg, ceilDiv(T, 8), ceilDiv(T, 8));
}

export function runEmbedLookup(
  device: GPUDevice, pass: GPUComputePassEncoder, p: Pipelines,
  table: GPUBuffer, ids: GPUBuffer, out: GPUBuffer, T: number, C: number, V: number,
) {
  const u = makeUniform(device, new Uint32Array([T, C, V]), "emb-dims");
  const bg = bind(device, p.embedLookup, [table, ids, out, u]);
  dispatch(pass, p.embedLookup, bg, ceilDiv(T, 8), ceilDiv(C, 8));
}

export function runPosLookup(
  device: GPUDevice, pass: GPUComputePassEncoder, p: Pipelines,
  table: GPUBuffer, out: GPUBuffer, T: number, C: number,
) {
  const u = makeUniform(device, new Uint32Array([T, C]), "pos-dims");
  const bg = bind(device, p.posLookup, [table, out, u]);
  dispatch(pass, p.posLookup, bg, ceilDiv(T, 8), ceilDiv(C, 8));
}

export function runColSlice(
  device: GPUDevice, pass: GPUComputePassEncoder, p: Pipelines,
  x: GPUBuffer, out: GPUBuffer,
  rows: number, colsIn: number, colsOut: number, colOff: number,
) {
  const u = makeUniform(device, new Uint32Array([rows, colsIn, colsOut, colOff]), "slice-dims");
  const bg = bind(device, p.colSlice, [x, out, u]);
  dispatch(pass, p.colSlice, bg, ceilDiv(rows, 8), ceilDiv(colsOut, 8));
}

export function runColPaste(
  device: GPUDevice, pass: GPUComputePassEncoder, p: Pipelines,
  x: GPUBuffer, out: GPUBuffer,
  rows: number, colsIn: number, colsOut: number, colOff: number,
) {
  const u = makeUniform(device, new Uint32Array([rows, colsIn, colsOut, colOff]), "paste-dims");
  const bg = bind(device, p.colPaste, [x, out, u]);
  dispatch(pass, p.colPaste, bg, ceilDiv(rows, 8), ceilDiv(colsIn, 8));
}
