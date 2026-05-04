/** Compare GPU-computed buffers against the existing PyTorch JSON trace.
 * Used as a one-shot dev sanity check from LiveView. */

import { getGPU } from "./device";
import { readBuffer, type PassBuffers } from "./forward";

export interface DiffReport {
  nodeId: string;
  shape: [number, number];
  maxAbsDiff: number;
  meanAbsDiff: number;
  pyMax: number;
  gpuMax: number;
}

interface TensorPayload { shape: number[]; dtype: string; data: (number | null)[] }

async function loadPyTensor(model: string, step: number, nodeId: string): Promise<Float32Array | null> {
  const res = await fetch(`demo_data/${model}/step_${step}/tensors/${nodeId}.json`);
  if (!res.ok) return null;
  const p: TensorPayload = await res.json();
  // Convert nulls (encoded -inf) to -Infinity so diffing handles both consistently.
  const out = new Float32Array(p.data.length);
  for (let i = 0; i < p.data.length; i++) out[i] = p.data[i] === null ? -Infinity : (p.data[i] as number);
  return out;
}

// Treat true -inf AND extremely-negative sentinels (the WGSL causal-mask
// uses -3.4e38 because true -inf via bitcast is unreliable across drivers)
// as equivalent "masked" cells.
const isMasked = (v: number) => !Number.isFinite(v) || v < -1e30;

function diff(py: Float32Array, gpu: Float32Array): { maxAbsDiff: number; meanAbsDiff: number; pyMax: number; gpuMax: number } {
  let maxAbs = 0, sumAbs = 0, n = 0, pyMax = 0, gpuMax = 0;
  const N = Math.min(py.length, gpu.length);
  for (let i = 0; i < N; i++) {
    const a = py[i], b = gpu[i];
    if (isMasked(a) && isMasked(b)) continue;            // both masked → skip
    if (isMasked(a) || isMasked(b)) { maxAbs = Infinity; continue; }
    const d = Math.abs(a - b);
    if (d > maxAbs) maxAbs = d;
    sumAbs += d;
    n++;
    const aa = Math.abs(a); if (aa > pyMax) pyMax = aa;
    const bb = Math.abs(b); if (bb > gpuMax) gpuMax = bb;
  }
  return { maxAbsDiff: maxAbs, meanAbsDiff: n > 0 ? sumAbs / n : 0, pyMax, gpuMax };
}

export async function verifyAgainstPyTorch(
  modelName: string, step: number, pass: PassBuffers,
): Promise<DiffReport[]> {
  const { device } = await getGPU();
  const reports: DiffReport[] = [];
  for (const [id, { buffer, shape }] of pass.byId) {
    const py = await loadPyTensor(modelName, step, id);
    if (!py) continue;
    const gpu = await readBuffer(device, buffer, shape[0] * shape[1]);
    const d = diff(py, gpu);
    reports.push({ nodeId: id, shape, ...d });
  }
  return reports;
}

export function summarizeDiffs(reports: DiffReport[]): string {
  if (reports.length === 0) return "no overlapping tensors to compare";
  const sorted = [...reports].sort((a, b) => b.maxAbsDiff - a.maxAbsDiff);
  const worst = sorted.slice(0, 5);
  const overall = sorted.reduce((m, r) => Math.max(m, r.maxAbsDiff), 0);
  const lines = [`${reports.length} tensors compared. Overall max abs diff = ${overall.toExponential(3)}`];
  lines.push("Worst 5:");
  for (const r of worst) {
    const rel = r.pyMax > 0 ? r.maxAbsDiff / r.pyMax : 0;
    lines.push(`  ${r.nodeId.padEnd(34)} max=${r.maxAbsDiff.toExponential(3)} (rel=${(rel * 100).toFixed(3)}%) mean=${r.meanAbsDiff.toExponential(3)} pyMax=${r.pyMax.toExponential(2)} gpuMax=${r.gpuMax.toExponential(2)}`);
  }
  return lines.join("\n");
}
