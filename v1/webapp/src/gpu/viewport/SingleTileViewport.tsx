/** Single-mode host: feeds one IRNode + its tensor data through the
 * unified layout engine + WebGPU viewport. Same structure that flow + live
 * will eventually use. */

import { useEffect, useMemo, useRef, useState } from "react";
import type { IRNode } from "../../ir/types";
import type { Tensor2D } from "../../ir/types";
import { getGPU } from "../device";
import { useStore } from "../../state/store";
import {
  ensureBufferFromBin,
  getBuffer as cacheGetBuffer,
} from "../tensorCache";
import { WebGPUViewport } from "./WebGPUViewport";
import { singleLayout } from "./layouts";
import { NO_HIGHLIGHTS, type TileHighlights } from "./renderer";
import type { Layout, TileDescriptor } from "./types";

/** Single-tile host. Two routing paths:
 *
 *   - tensor != null → upload the JSON-loaded Float32Array into a local
 *     GPUBuffer (works for any node whose data_ref is present).
 *   - tensor == null && node is a weight → fetch the weight's .bin directly
 *     via the unified tensor cache (ensureBufferFromBin). This is how we
 *     show GPT-2's wte / Wfc / Wproj in single mode despite the trace
 *     policy skipping their JSON dumps — the fragment shader only touches
 *     visible pixels so a 50K×768 weight is fine on GPU. */
export function SingleTileViewport({
  node,
  tensor,
}: {
  node: IRNode;
  tensor: Tensor2D | null;
}) {
  const currentModel = useStore((s) => s.currentModel);
  const currentStep = useStore((s) => s.currentStep);
  const hoveredCell = useStore((s) => s.hoveredCell);
  const selectedNodeId = useStore((s) => s.selectedNodeId);
  const selectedCell = useStore((s) => s.selectedCell);
  const wrapRef = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState<{ w: number; h: number }>({ w: 0, h: 0 });
  const [bufVer, setBufVer] = useState(0);
  const bufRef = useRef<GPUBuffer | null>(null);

  // Listen for container size so we can place the tile to fit.
  useEffect(() => {
    if (!wrapRef.current) return;
    const ro = new ResizeObserver((entries) => {
      const r = entries[0].contentRect;
      setSize({ w: Math.max(1, Math.floor(r.width)), h: Math.max(1, Math.floor(r.height)) });
    });
    ro.observe(wrapRef.current);
    return () => ro.disconnect();
  }, []);

  // Two upload paths depending on whether we got a JSON tensor:
  //   - tensor present: build a local Float32Array, write to a private
  //     GPUBuffer kept in bufRef. (Activations, plus weights that DO have
  //     JSON data.)
  //   - tensor null + weight: pull the weight's .bin into the unified
  //     tensor cache and read its buffer + absMax from there. This is the
  //     skipped-weight path enabled in Phase 9.
  // Both paths bump bufVer so the layout/render effect re-fires when ready.
  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        if (!currentModel) return;
        if (tensor) {
          const { device } = await getGPU();
          if (cancelled) return;
          const N = tensor.data.length;
          const arr = new Float32Array(N);
          for (let i = 0; i < N; i++) {
            const v = tensor.data[i];
            arr[i] = v === null ? -Infinity : (v as number);
          }
          if (bufRef.current) bufRef.current.destroy();
          const buf = device.createBuffer({
            label: `single:${node.id}`,
            size: Math.max(16, arr.byteLength),
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
          });
          device.queue.writeBuffer(buf, 0, arr);
          bufRef.current = buf;
          setBufVer((v) => v + 1);
        } else if (node.data_kind === "weight") {
          // Cache-routed path: fetch .bin straight to GPU. The cache owns
          // the buffer's lifetime (we don't put it in bufRef).
          const key = `${currentModel}|w|${node.id}`;
          const url = `demo_data/${currentModel}/weights/${node.id}.bin`;
          await ensureBufferFromBin(key, url, node.shape as [number, number]);
          if (cancelled) return;
          // Drop the local buffer — getBuffer will route through cache.
          if (bufRef.current) { bufRef.current.destroy(); bufRef.current = null; }
          setBufVer((v) => v + 1);
        }
      } catch (e) {
        console.error("[viewport] upload failed for", node.id, e);
      }
    })();
    return () => { cancelled = true; };
  }, [node, tensor, currentModel]);

  // Compute absMax once per tensor (signed/weight schemes need it; probability
  // ignores it). For the cache-routed path the cache entry already has it.
  const absMax = useMemo(() => {
    if (!tensor) return 0;
    let m = 0;
    for (const v of tensor.data) {
      if (v === null || !Number.isFinite(v as number)) continue;
      const a = Math.abs(v as number);
      if (a > m) m = a;
    }
    return m;
  }, [tensor]);

  // Use the shared singleLayout — same engine the migrated single mode will
  // use, just hosted inside this Phase-1 toggle component for now.
  const layout: Layout = useMemo(() => {
    if (!currentModel || !bufVer) {
      return { contentWidth: size.w, contentHeight: size.h, tiles: [], overlays: [] };
    }
    return singleLayout({
      model: currentModel,
      step: currentStep,
      node,
      viewportW: size.w,
      viewportH: size.h,
      headerH: 0,    // single mode renders its own HTML header outside the canvas
    });
  }, [currentModel, currentStep, node, size, bufVer]);

  // Lookup keyed by the same scheme the layout uses. Tensor-path nodes
  // resolve via the local bufRef; weight nodes loaded from .bin resolve
  // via the unified tensor cache.
  const expectedKey = currentModel
    ? (node.data_kind === "weight" ? `${currentModel}|w|${node.id}` : `${currentModel}|${currentStep}|${node.id}`)
    : null;
  const getBuffer = (key: string): GPUBuffer | null => {
    if (key !== expectedKey) return null;
    if (bufRef.current) return bufRef.current;
    return cacheGetBuffer(key)?.buffer ?? null;
  };
  const getAbsMax = (tile: TileDescriptor): number => {
    if (tile.scheme === "probability") return 1;
    if (absMax > 0) return absMax;
    // Cache-routed path: use the precomputed absMax from the cache entry
    // (set during ensureBufferFromBin's upload-time scan).
    const cached = cacheGetBuffer(tile.bufferKey);
    return cached && cached.absMax > 0 ? cached.absMax : 1;
  };

  // Per-tile highlight resolver: converts global store state into tile-local
  // (i, j) indices. The render shader picks them up as -1 sentinels when
  // they don't apply to this tile. Memoised on the relevant store fields so
  // the WebGPUViewport's render effect re-fires when any of them changes.
  const getHighlights = useMemo(() => {
    return (tile: TileDescriptor): TileHighlights => {
      const h: TileHighlights = { ...NO_HIGHLIGHTS, contribRects: [] };
      if (hoveredCell && hoveredCell.nodeId === tile.node.id) {
        h.hoverI = hoveredCell.i; h.hoverJ = hoveredCell.j;
      }
      if (selectedCell && selectedNodeId === tile.node.id) {
        h.selectI = selectedCell.i; h.selectJ = selectedCell.j;
      }
      return h;
    };
  }, [hoveredCell, selectedNodeId, selectedCell]);

  return (
    <div ref={wrapRef} className="h-full w-full">
      <WebGPUViewport
        layout={layout}
        getBuffer={getBuffer}
        getAbsMax={getAbsMax}
        getHighlights={getHighlights}
      />
    </div>
  );
}
