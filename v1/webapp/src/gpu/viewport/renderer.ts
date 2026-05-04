/** Pure WebGPU renderer for the tile viewport. No React, no DOM lookups —
 * the React component owns the canvas and lifecycle and calls into here. */

import type { ColorScheme } from "../../components/MatrixHeatmap";
import { WGSL_TILE } from "./shaders";
import type { TileDescriptor } from "./types";

const SCHEME_ID: Record<ColorScheme, number> = {
  activation: 0,
  weight: 1,
  probability: 2,
};

// Per-tile uniform layout: 144 bytes (see shaders.ts TileU struct).
const TILE_UNIFORM_BYTES = 144;

/** A rectangle of cells (half-open) for contribution overlays. */
export interface ContribRect { i0: number; i1: number; j0: number; j1: number }

/** Per-tile, per-frame highlight state passed in from JS. Use -1 sentinels
 * for "not active". Up to MAX_CONTRIB rects per tile — see shaders.ts. */
export const MAX_CONTRIB = 4;
export interface TileHighlights {
  hoverI: number; hoverJ: number;
  selectI: number; selectJ: number;
  /** Up to MAX_CONTRIB rects of cells that contributed to the cell being
   * hovered on the panel's output tile. Only meaningful for input tiles of
   * the panel whose output is currently hovered. */
  contribRects: ContribRect[];
}
export const NO_HIGHLIGHTS: TileHighlights = {
  hoverI: -1, hoverJ: -1,
  selectI: -1, selectJ: -1,
  contribRects: [],
};

export class TileRenderer {
  private pipeline: GPURenderPipeline;
  // We allocate uniform buffers lazily and reuse them across frames so we
  // don't churn allocations every render. Indexed by tile id; recreated
  // when the tile drops out of the layout for several frames.
  private uniformPool: GPUBuffer[] = [];
  // Bind groups bake in the specific GPUBuffer references they were created
  // with. We track the buffer alongside the bind group so we can detect when
  // a fresh upload has replaced the buffer behind the same bufferKey (single
  // mode switching nodes; live mode advancing a pass) and rebuild the bind
  // group instead of returning a stale one that references a destroyed
  // buffer.
  private bindGroupCache = new Map<string, { bg: GPUBindGroup; buf: GPUBuffer }>();

  constructor(
    private device: GPUDevice,
    private format: GPUTextureFormat,
  ) {
    const module = device.createShaderModule({ code: WGSL_TILE, label: "tile" });
    this.pipeline = device.createRenderPipeline({
      label: "tile-pipeline",
      layout: "auto",
      vertex: { module, entryPoint: "vs" },
      fragment: {
        module,
        entryPoint: "fs",
        targets: [{ format }],
      },
      primitive: { topology: "triangle-list" },
    });
  }

  /** Get a uniform buffer at index `i` from the pool, growing on demand. */
  private getUniformBuffer(i: number): GPUBuffer {
    while (this.uniformPool.length <= i) {
      this.uniformPool.push(this.device.createBuffer({
        label: `tile-u-${this.uniformPool.length}`,
        size: TILE_UNIFORM_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      }));
    }
    return this.uniformPool[i];
  }

  /** Render every tile in the layout. `getBuffer` resolves the tile's
   * `bufferKey` to a GPUBuffer. `getAbsMax` returns the per-tensor abs-max
   * (1.0 for probability scheme; computed from data otherwise).
   * `getHighlights` returns the per-tile hover/select/trace overlay state. */
  render(
    canvasView: GPUTextureView,
    canvasWcss: number,
    canvasHcss: number,
    tiles: TileDescriptor[],
    getBuffer: (key: string) => GPUBuffer | null,
    getAbsMax: (tile: TileDescriptor) => number,
    getHighlights: (tile: TileDescriptor) => TileHighlights,
  ): void {
    const enc = this.device.createCommandEncoder({ label: "viewport-frame" });
    const pass = enc.beginRenderPass({
      label: "viewport-pass",
      colorAttachments: [{
        view: canvasView,
        clearValue: { r: 0.04, g: 0.04, b: 0.05, a: 1.0 },  // zinc-950 ish
        loadOp: "clear",
        storeOp: "store",
      }],
    });
    pass.setPipeline(this.pipeline);

    const u = new ArrayBuffer(TILE_UNIFORM_BYTES);
    const f32 = new Float32Array(u);
    const u32 = new Uint32Array(u);
    const i32 = new Int32Array(u);

    let drawn = 0;
    let skipped = 0;
    for (let i = 0; i < tiles.length; i++) {
      const tile = tiles[i];
      const buf = getBuffer(tile.bufferKey);
      if (!buf) { skipped++; continue; }     // tensor not yet uploaded
      drawn++;

      const absMax = getAbsMax(tile);
      const schemeId = SCHEME_ID[tile.scheme];
      const hl = getHighlights(tile);

      // Pack uniform: layout matches the WGSL TileU struct.
      // Indices in u32 view = byteOffset / 4.
      f32[0] = tile.rect.x;       // 0
      f32[1] = tile.rect.y;       // 4
      f32[2] = tile.rect.w;       // 8
      f32[3] = tile.rect.h;       // 12
      f32[4] = canvasWcss;        // 16
      f32[5] = canvasHcss;        // 20
      u32[6] = tile.shape[0];     // 24
      u32[7] = tile.shape[1];     // 28
      u32[8] = schemeId;          // 32
      f32[9] = absMax;            // 36
      i32[10] = hl.hoverI;        // 40
      i32[11] = hl.hoverJ;        // 44
      i32[12] = hl.selectI;       // 48
      i32[13] = hl.selectJ;       // 52
      // bytes 56-68 are now unused (formerly trace_ij + trace_row); keep
      // them zeroed so the uniform layout stays binary-compatible with the
      // 144-byte WGSL struct without touching the shader's offsets.
      i32[14] = 0;                // 56
      i32[15] = 0;                // 60
      i32[16] = 0;                // 64
      const nContrib = Math.min(hl.contribRects.length, MAX_CONTRIB);
      u32[17] = nContrib;         // 68 (contrib_count)
      // u32[18..19] padding bytes 72-80
      // contrib_rects start at byte 80 → i32 index 20
      for (let k = 0; k < MAX_CONTRIB; k++) {
        const base = 20 + k * 4;
        if (k < nContrib) {
          const r = hl.contribRects[k];
          i32[base + 0] = r.i0;
          i32[base + 1] = r.i1;
          i32[base + 2] = r.j0;
          i32[base + 3] = r.j1;
        } else {
          i32[base + 0] = 0; i32[base + 1] = 0;
          i32[base + 2] = 0; i32[base + 3] = 0;
        }
      }

      const ubuf = this.getUniformBuffer(i);
      this.device.queue.writeBuffer(ubuf, 0, u);

      // Bind group caching: key includes tile id + bufferKey + uniform slot,
      // BUT we also store the GPUBuffer reference and validate it on hit.
      // bufferKey is a stable string, so an upload that replaces the buffer
      // (single mode node-switch, live mode next-pass) keeps the same key
      // but produces a new GPUBuffer. Without the identity check, the old
      // bind group — pointing at the now-destroyed buffer — would be
      // returned and the draw would silently render nothing.
      const cacheKey = `${tile.id}|${tile.bufferKey}|u${i}`;
      const cached = this.bindGroupCache.get(cacheKey);
      let bg: GPUBindGroup;
      if (cached && cached.buf === buf) {
        bg = cached.bg;
      } else {
        bg = this.device.createBindGroup({
          layout: this.pipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: ubuf } },
            { binding: 1, resource: { buffer: buf } },
          ],
        });
        this.bindGroupCache.set(cacheKey, { bg, buf });
      }
      pass.setBindGroup(0, bg);
      pass.draw(6, 1, 0, 0);
    }

    pass.end();
    this.device.queue.submit([enc.finish()]);
    if (tiles.length > 0) {
      console.log(`[renderer] drew ${drawn}/${tiles.length} tiles (skipped ${skipped} for missing buffer)`);
    }
  }

  /** Drop all cached bind groups. Call when tile set changes drastically
   * (e.g. switching model or pass) to avoid the cache growing unboundedly. */
  resetCaches() {
    this.bindGroupCache.clear();
  }

  destroy() {
    for (const b of this.uniformPool) b.destroy();
    this.uniformPool = [];
    this.bindGroupCache.clear();
  }
}
