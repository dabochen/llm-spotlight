/** Unified GPU tensor cache.
 *
 * Every tensor that the WebGPU viewport renders ends up here as a GPUBuffer,
 * keyed the same way as the (CPU-side) zustand tensorCache:
 *   - weights:     `${model}|w|${nodeId}`
 *   - activations: `${model}|${step}|${nodeId}`
 *
 * Three sources feed it:
 *   - ensureBufferFromBin(url, …)     fetches a raw float32-LE binary
 *                                     (used for weights — we ship .bin
 *                                     alongside JSON for every model)
 *   - ensureBufferFromJson(url, …)    fetches the JSON we already serve
 *                                     (used for activations — they only
 *                                     have JSON form on disk today)
 *   - setBufferDirect(key, buf, …)    stash a buffer the live forward
 *                                     orchestrator already created
 *
 * LRU eviction kicks in when total bytes exceeds the cap (default 1 GB).
 * The cache destroys evicted buffers — callers must not hold references
 * across an ensure*() call once the entry has been used.
 */

import { getGPU } from "./device";

export interface CachedBuffer {
  key: string;
  buffer: GPUBuffer;
  shape: [number, number];
  byteSize: number;
  lastUsedMs: number;
  /** True if this buffer was created and is owned by the cache (we destroy
   * it on eviction). False for buffers handed in by setBufferDirect — we
   * leave their lifetime to the original owner. */
  ownedByCache: boolean;
  /** Max |v| across all finite cells, ignoring -inf / NaN sentinels.
   * Used by the WebGPU viewport to normalize signed colormaps so each
   * tile's brightness span matches its own data — same behaviour as
   * Canvas-2D MatrixHeatmap. 0 if every cell was masked. */
  absMax: number;
}

const _entries = new Map<string, CachedBuffer>();
let _totalBytes = 0;
let _maxBytes = 1024 * 1024 * 1024;   // 1 GB default

// In-flight fetches per key so concurrent ensure*() calls coalesce.
const _inflight = new Map<string, Promise<CachedBuffer>>();

export function setMaxBytes(n: number) {
  _maxBytes = n;
  evictIfOver();
}

export function getCacheStats() {
  return {
    entries: _entries.size,
    totalBytes: _totalBytes,
    maxBytes: _maxBytes,
  };
}

export function getBuffer(key: string): CachedBuffer | null {
  const e = _entries.get(key);
  if (!e) return null;
  e.lastUsedMs = performance.now();
  return e;
}

/** Insert / replace an entry. If the previous entry's buffer was cache-owned,
 * it gets destroyed. If a non-owned (live mode) buffer is replacing an entry,
 * the old buffer's lifetime stays with whoever created it. */
function insert(entry: CachedBuffer) {
  const prev = _entries.get(entry.key);
  if (prev) {
    if (prev.ownedByCache && prev.buffer !== entry.buffer) {
      prev.buffer.destroy();
    }
    _totalBytes -= prev.byteSize;
  }
  _entries.set(entry.key, entry);
  _totalBytes += entry.byteSize;
  evictIfOver();
}

function evictIfOver() {
  if (_totalBytes <= _maxBytes) return;
  // Evict least-recently-used until we're under cap. Skip non-owned buffers
  // (they're live forward state — evicting them just removes the cache
  // pointer; the buffer stays alive because someone else holds it).
  const sorted = [..._entries.values()].sort((a, b) => a.lastUsedMs - b.lastUsedMs);
  for (const e of sorted) {
    if (_totalBytes <= _maxBytes) break;
    _entries.delete(e.key);
    _totalBytes -= e.byteSize;
    if (e.ownedByCache) e.buffer.destroy();
  }
}

/** Compute max |v| across a Float32Array, skipping NaN / -inf / sentinel
 * values (anything below -1e30). Cheap (~100ms for 38M floats in V8). */
function computeAbsMax(arr: Float32Array): number {
  let m = 0;
  for (let i = 0; i < arr.length; i++) {
    const v = arr[i];
    if (!Number.isFinite(v) || v <= -1e30) continue;
    const a = v < 0 ? -v : v;
    if (a > m) m = a;
  }
  return m;
}

/** Stash a pre-existing buffer (e.g. from the live-mode forward orchestrator).
 * Cache does not own its lifetime. Live mode passes absMax in directly because
 * it would otherwise need a GPU readback to compute. */
export function setBufferDirect(
  key: string,
  buffer: GPUBuffer,
  shape: [number, number],
  byteSize: number,
  absMax: number,
): CachedBuffer {
  const entry: CachedBuffer = {
    key, buffer, shape, byteSize,
    lastUsedMs: performance.now(),
    ownedByCache: false,
    absMax,
  };
  insert(entry);
  return entry;
}

/** Fetch a raw float32-LE binary, upload to a STORAGE buffer, cache it. */
export async function ensureBufferFromBin(
  key: string,
  url: string,
  shape: [number, number],
): Promise<CachedBuffer> {
  const hit = getBuffer(key);
  if (hit) return hit;
  const inflight = _inflight.get(key);
  if (inflight) return inflight;

  const promise = (async () => {
    const { device } = await getGPU();
    const res = await fetch(url);
    if (!res.ok) throw new Error(`bin ${key}: HTTP ${res.status}`);
    const bytes = await res.arrayBuffer();
    const expected = shape[0] * shape[1] * 4;
    if (bytes.byteLength !== expected) {
      throw new Error(`bin ${key}: expected ${expected} bytes, got ${bytes.byteLength}`);
    }
    const buf = device.createBuffer({
      label: `cache:${key}`,
      size: Math.max(16, bytes.byteLength),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(buf, 0, bytes);
    // We have the bytes in JS at this point — compute absMax once for the
    // viewport's signed colormap normalisation (skip for the probability
    // colormap, which is pinned to 1.0 in the shader).
    const view = new Float32Array(bytes);
    const absMax = computeAbsMax(view);
    const entry: CachedBuffer = {
      key, buffer: buf, shape, byteSize: bytes.byteLength,
      lastUsedMs: performance.now(),
      ownedByCache: true,
      absMax,
    };
    insert(entry);
    _inflight.delete(key);
    return entry;
  })();
  _inflight.set(key, promise);
  promise.catch(() => _inflight.delete(key));
  return promise;
}

interface JsonPayload {
  shape: number[];
  dtype: string;
  data: (number | null)[];
}

/** Fetch a JSON tensor (the existing static-trace format), parse it,
 * upload to a STORAGE buffer. Slower than the bin path but works with the
 * format already shipped for activations. */
export async function ensureBufferFromJson(
  key: string,
  url: string,
): Promise<CachedBuffer> {
  const hit = getBuffer(key);
  if (hit) return hit;
  const inflight = _inflight.get(key);
  if (inflight) return inflight;

  const promise = (async () => {
    const { device } = await getGPU();
    const res = await fetch(url);
    if (!res.ok) throw new Error(`json ${key}: HTTP ${res.status}`);
    const payload: JsonPayload = await res.json();
    if (payload.shape.length !== 2) {
      throw new Error(`json ${key}: not 2D (shape=${payload.shape})`);
    }
    const shape: [number, number] = [payload.shape[0], payload.shape[1]];
    const N = shape[0] * shape[1];
    const arr = new Float32Array(N);
    // Re-encode null (PyTorch -inf in JSON) as -Infinity so the shader's
    // masked-cell branch fires.
    for (let i = 0; i < N; i++) {
      const v = payload.data[i];
      arr[i] = v === null ? -Infinity : (v as number);
    }
    const buf = device.createBuffer({
      label: `cache:${key}`,
      size: Math.max(16, arr.byteLength),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(buf, 0, arr);
    const absMax = computeAbsMax(arr);
    const entry: CachedBuffer = {
      key, buffer: buf, shape, byteSize: arr.byteLength,
      lastUsedMs: performance.now(),
      ownedByCache: true,
      absMax,
    };
    insert(entry);
    _inflight.delete(key);
    return entry;
  })();
  _inflight.set(key, promise);
  promise.catch(() => _inflight.delete(key));
  return promise;
}

/** Drop and (if owned) destroy entries matching a prefix. Used to evict
 * everything for a model when the user switches model. */
export function disposeByPrefix(prefix: string): number {
  let removed = 0;
  for (const [key, entry] of _entries) {
    if (key.startsWith(prefix)) {
      _entries.delete(key);
      _totalBytes -= entry.byteSize;
      if (entry.ownedByCache) entry.buffer.destroy();
      removed++;
    }
  }
  return removed;
}

/** Drop only entries matching `prefix` whose buffer is NOT owned by the
 * cache. Used by LiveView on unmount: live forward-pass buffers get
 * registered here via setBufferDirect (ownedByCache=false), and the
 * underlying GPUBuffer is destroyed by disposePass when the pass goes
 * away. Without this eviction, the cache would keep a dangling reference
 * and the next render of any mode would silently fail when it tried to
 * use the destroyed buffer. Cache-owned entries (static-mode uploads)
 * are left alone so they survive a flow→live→flow round-trip. */
export function disposeNonOwnedByPrefix(prefix: string): number {
  let removed = 0;
  for (const [key, entry] of _entries) {
    if (!entry.ownedByCache && key.startsWith(prefix)) {
      _entries.delete(key);
      _totalBytes -= entry.byteSize;
      removed++;
    }
  }
  return removed;
}

/** Drop everything. Useful for HMR / dev. */
export function disposeAll() {
  for (const e of _entries.values()) {
    if (e.ownedByCache) e.buffer.destroy();
  }
  _entries.clear();
  _totalBytes = 0;
}
