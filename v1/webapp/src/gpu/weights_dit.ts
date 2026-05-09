/** Loads DiT model weights into GPU storage buffers. Parallel to
 * gpu/weights.ts but for the diffusion-transformer namespace produced
 * by exporter/dit_extract_weights.py.
 *
 * Tensor IDs follow the IR-friendly scheme:
 *   x_embedder.proj.weight    (Conv2d weights — flattened to (hidden, in_ch · p · p) at upload time)
 *   x_embedder.proj.bias
 *   pos_embed                 (1, num_patches, hidden) → (num_patches, hidden) on GPU
 *   t_embedder.fc{1,2}.{weight,bias}
 *   y_embedder.table          (num_classes+1, hidden)
 *   block_<i>.attn.qkv.{weight,bias}     QKV projection: (3·hidden, hidden)
 *   block_<i>.attn.proj.{weight,bias}    out projection: (hidden, hidden)
 *   block_<i>.mlp.fc{1,2}.{weight,bias}  MLP linears
 *   block_<i>.adaLN.{weight,bias}        SiLU + Linear → 6·hidden
 *   final_layer.linear.{weight,bias}     unpatch projection
 *   final_layer.adaLN.{weight,bias}
 */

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

export interface DitWeightTensor {
  id: string;
  shape: number[];
  buffer: GPUBuffer;
  byteSize: number;
  /** Max |v| across the tensor for the WebGPU viewport's signed colormap.
   * Computed once at upload to mirror what gpu/weights.ts does for LM. */
  absMax: number;
}

export interface DitWeightSet {
  modelName: string;
  byId: Map<string, DitWeightTensor>;
  totalBytes: number;
}

const _cache = new Map<string, Promise<DitWeightSet>>();

/** Fetch + upload every DiT weight tensor for `modelName`. Returns a
 * map keyed by tensor id. Concurrent calls coalesce on the in-flight
 * promise. Re-entrant for the SAME model — different models live in
 * different cache entries. */
export async function loadDitWeights(
  modelName: string,
  onProgress?: (done: number, total: number, bytes: number) => void,
): Promise<DitWeightSet> {
  const cached = _cache.get(modelName);
  if (cached) return cached;

  const promise = (async () => {
    const { device } = await getGPU();
    const base = `demo_data/${modelName}/weights`;
    const manifestRes = await fetch(`${base}/weights_manifest.json`);
    if (!manifestRes.ok) {
      throw new Error(
        `${base}/weights_manifest.json: HTTP ${manifestRes.status}. `
        + `Run: python3 v1/exporter/dit_extract_weights.py --model ${modelName}`
      );
    }
    const ct = manifestRes.headers.get("Content-Type") ?? "";
    if (!ct.includes("application/json") && !ct.includes("text/json")) {
      const peek = (await manifestRes.text()).slice(0, 80);
      throw new Error(
        `weights_manifest.json missing for "${modelName}". `
        + `Vite served HTML instead: ${peek}`
      );
    }
    const manifest: Manifest = await manifestRes.json();
    if (manifest.dtype !== "float32") {
      throw new Error(`unsupported weight dtype: ${manifest.dtype}`);
    }

    const byId = new Map<string, DitWeightTensor>();
    let totalBytes = 0;
    let done = 0;
    const total = manifest.weights.length;
    const t0 = performance.now();
    const totalMb = manifest.weights.reduce((s, w) => s + w.byte_size, 0) / 1024 / 1024;
    console.log(`[dit_weights] ${modelName}: fetching ${total} tensors (${totalMb.toFixed(0)} MB)…`);

    // Cap concurrency so the dev server (and the browser's per-host
    // connection limit) doesn't choke on 280+ simultaneous fetches.
    const queue = [...manifest.weights];
    const worker = async () => {
      while (queue.length) {
        const entry = queue.shift()!;
        const res = await fetch(`${base}/${entry.bin_ref}`);
        if (!res.ok) throw new Error(`weight ${entry.id}: HTTP ${res.status}`);
        const bytes = await res.arrayBuffer();
        if (bytes.byteLength !== entry.byte_size) {
          throw new Error(
            `weight ${entry.id}: expected ${entry.byte_size} bytes, got ${bytes.byteLength}`
          );
        }
        const buffer = device.createBuffer({
          label: `dit-w:${entry.id}`,
          size: entry.byte_size,
          // STORAGE   — read by compute shaders (matmul, modulate, etc.)
          // COPY_DST  — writeBuffer once on init
          // COPY_SRC  — readback for tile display via copyBufferToBuffer
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
        });
        device.queue.writeBuffer(buffer, 0, bytes);

        // absMax for signed-colormap normalization. Cheap (~ms) at upload
        // time since the bytes are still in CPU memory.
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
        if (done % 20 === 0 || done === total) {
          console.log(
            `[dit_weights] ${modelName}: ${done}/${total} `
            + `(${(performance.now() - t0).toFixed(0)} ms)`
          );
          onProgress?.(done, total, totalBytes);
        }
      }
    };
    await Promise.all(Array.from({ length: 8 }, worker));

    console.log(
      `[dit_weights] ${modelName}: done in ${(performance.now() - t0).toFixed(0)} ms`
    );
    return { modelName, byId, totalBytes };
  })();

  _cache.set(modelName, promise);
  promise.catch(() => _cache.delete(modelName));
  return promise;
}

/** Free all GPU buffers for a given model. Called on model switch. */
export function disposeDitWeights(modelName: string): void {
  const cached = _cache.get(modelName);
  if (!cached) return;
  cached.then((ws) => {
    for (const w of ws.byId.values()) w.buffer.destroy();
  }).catch(() => {});
  _cache.delete(modelName);
}
