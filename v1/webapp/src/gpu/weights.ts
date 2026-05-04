/** Loads model weights into GPU storage buffers, keyed by tensor id. */

import { getGPU } from "./device";

interface ManifestEntry {
  id: string;
  shape: number[];
  dtype: "float32";
  byte_size: number;
  bin_ref: string;
}

interface Manifest {
  dtype: "float32";
  endianness: "little";
  weights: ManifestEntry[];
}

export interface WeightTensor {
  id: string;
  shape: number[];
  buffer: GPUBuffer;
  byteSize: number;
  /** Max |v| across the weight, computed once at upload (skipping NaN /
   * -inf / -1e30 sentinels). Used by the WebGPU viewport's signed colormap
   * normalisation; matches what gpu/tensorCache does for static tensors. */
  absMax: number;
}

export interface WeightSet {
  modelName: string;
  byId: Map<string, WeightTensor>;
  totalBytes: number;
}

const _cache = new Map<string, Promise<WeightSet>>();

export function getCachedWeights(modelName: string): WeightSet | undefined {
  // Returns the cached result synchronously if it's already resolved; we use
  // a Promise cache so we avoid duplicate fetches but we don't expose the
  // pending state to callers. They should await loadWeights().
  // (This sync helper isn't currently used; kept for future readiness checks.)
  return undefined;
}

export async function loadWeights(
  modelName: string,
  onProgress?: (done: number, total: number, bytes: number) => void,
): Promise<WeightSet> {
  const cached = _cache.get(modelName);
  if (cached) return cached;

  const promise = (async () => {
    const { device } = await getGPU();

    const base = `demo_data/${modelName}/weights`;
    const manifestRes = await fetch(`${base}/weights_manifest.json`);
    if (!manifestRes.ok) {
      throw new Error(`weights_manifest.json: HTTP ${manifestRes.status}`);
    }
    // Vite's dev server returns the SPA's index.html for any path it doesn't
    // recognize, so a missing manifest yields a 200 + HTML body. Detect that
    // explicitly so we surface a useful message instead of "Unexpected token <".
    const ct = manifestRes.headers.get("Content-Type") ?? "";
    if (!ct.includes("application/json") && !ct.includes("text/json")) {
      const peek = (await manifestRes.text()).slice(0, 80);
      throw new Error(
        `weights_manifest.json missing for "${modelName}". `
        + `Generate one with: python3 v1/exporter/generate.py --model ${modelName} --prompt "..." --n 1\n`
        + `(server returned content-type ${ct || "(none)"} starting with: ${peek})`
      );
    }
    const manifest: Manifest = await manifestRes.json();
    if (manifest.dtype !== "float32") {
      throw new Error(`unsupported weight dtype: ${manifest.dtype}`);
    }

    const byId = new Map<string, WeightTensor>();
    let totalBytes = 0;
    const totalCount = manifest.weights.length;
    let done = 0;

    const t0 = performance.now();
    console.log(`[weights] ${modelName}: fetching ${totalCount} files (${(manifest.weights.reduce((s, w) => s + w.byte_size, 0) / 1024 / 1024).toFixed(1)} MB)…`);

    // Limit concurrency. Vite's dev server (and the browser's per-host
    // connection limit, ~6 for HTTP/1.1, 100 for HTTP/2) struggles with
    // 988 simultaneous requests — symptoms include "page froze for tens of
    // seconds before the first forward pass" on gpt2-small.
    const queue = [...manifest.weights];
    const worker = async () => {
      while (queue.length) {
        const entry = queue.shift()!;
        const res = await fetch(`${base}/${entry.bin_ref}`);
        if (!res.ok) throw new Error(`weight ${entry.id}: HTTP ${res.status}`);
        const bytes = await res.arrayBuffer();
        if (bytes.byteLength !== entry.byte_size) {
          throw new Error(`weight ${entry.id}: expected ${entry.byte_size} bytes, got ${bytes.byteLength}`);
        }
        const buffer = device.createBuffer({
          label: `weight:${entry.id}`,
          size: entry.byte_size,
          // STORAGE   — kernels read via shaders
          // COPY_DST  — writeBuffer once on init
          // COPY_SRC  — readback for tile display via copyBufferToBuffer
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
        });
        device.queue.writeBuffer(buffer, 0, bytes);
        // Compute absMax once at upload — needed for the WebGPU viewport's
        // signed colormap normalisation. Cheap (~ms even for big weights;
        // the bytes are already in CPU memory at this point).
        const view = new Float32Array(bytes);
        let m = 0;
        for (let k = 0; k < view.length; k++) {
          const v = view[k];
          if (!Number.isFinite(v) || v <= -1e30) continue;
          const a = v < 0 ? -v : v;
          if (a > m) m = a;
        }
        byId.set(entry.id, {
          id: entry.id, shape: entry.shape, buffer, byteSize: entry.byte_size,
          absMax: m,
        });
        totalBytes += entry.byte_size;
        done++;
        if (done % 50 === 0 || done === totalCount) {
          console.log(`[weights] ${modelName}: ${done}/${totalCount} (${(performance.now() - t0).toFixed(0)} ms)`);
          onProgress?.(done, totalCount, totalBytes);
        }
      }
    };
    await Promise.all(Array.from({ length: 8 }, worker));

    console.log(`[weights] ${modelName}: done in ${(performance.now() - t0).toFixed(0)} ms`);
    return { modelName, byId, totalBytes };
  })();

  _cache.set(modelName, promise);
  promise.catch(() => _cache.delete(modelName));
  return promise;
}

/** Free all GPU buffers held for a given model. Call when the model changes. */
export function disposeWeights(modelName: string) {
  const cached = _cache.get(modelName);
  if (!cached) return;
  cached.then((ws) => {
    for (const w of ws.byId.values()) w.buffer.destroy();
  }).catch(() => {});
  _cache.delete(modelName);
}
