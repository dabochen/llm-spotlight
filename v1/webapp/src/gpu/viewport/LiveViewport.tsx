/** Live-mode rendering surface.
 *
 * Same WebGPUViewport pipeline that flow mode uses, but tile buffers come
 * from the live forward orchestrator's PassBuffers — NO upload step, NO
 * per-frame readback. The forward pass writes intermediates into GPU
 * storage buffers; the render pass samples them directly. That's the
 * "rendering IS computation" path end-to-end.
 *
 * absMax for signed colormaps is filled in lazily after the pass runs:
 * we readback each tile's buffer ONCE (during pass setup, not per frame)
 * to find max |v|, store on the cache entry. Render uses the cached value.
 * This keeps the per-frame render path zero-readback while still giving
 * each tile its own auto-range like Canvas-2D does.
 */

import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { useStore } from "../../state/store";
import { computeContributions } from "../../util/contributions";
import { KindChip, AxesChip } from "../../components/NodeChips";
import { getGPU } from "../device";
import { type WeightSet } from "../weights";
import { readBuffer } from "../forward";
import {
  getBuffer as cacheGetBuffer,
  setBufferDirect,
} from "../tensorCache";
import { WebGPUViewport } from "./WebGPUViewport";
import { liveLayout } from "./layouts";
import { NO_HIGHLIGHTS, type TileHighlights } from "./renderer";
import type { Layout, OverlayElement, TileDescriptor } from "./types";
import type { IRNode } from "../../ir/types";
import type { PassBuffers } from "../forward";

interface Props {
  weights: WeightSet;
  pass: PassBuffers;
  passIndex: number;
}

export function LiveViewport({ weights, pass, passIndex }: Props) {
  const ir = useStore((s) => s.ir);
  const session = useStore((s) => s.session);
  const currentModel = useStore((s) => s.currentModel);
  const currentStep = useStore((s) => s.currentStep);
  const cellPx = useStore((s) => s.flowCellPx);
  const hoveredCell = useStore((s) => s.hoveredCell);
  const selectedNodeId = useStore((s) => s.selectedNodeId);
  const selectedCell = useStore((s) => s.selectedCell);

  const [viewportW, setViewportW] = useState(0);
  const [registerVer, setRegisterVer] = useState(0);

  // Layout (same flow structure; bufferKey uses passIndex as the "step").
  // Critical for live mode: the IR is frozen at step 0 so its node.shape
  // reflects the prompt-only T. Each "next token" pass produces buffers
  // with T+1, T+2, ... — we must override the IR shape with the live pass
  // buffer's actual shape, otherwise tiles render at the old size and the
  // token_embedding (and every downstream activation) appears not to grow.
  const layout: Layout = useMemo(() => {
    if (!ir || !currentModel || viewportW === 0) {
      return { contentWidth: viewportW, contentHeight: 0, tiles: [], overlays: [] };
    }
    const shapeOverrides = new Map<string, [number, number]>();
    for (const [id, e] of pass.byId) shapeOverrides.set(id, e.shape);
    return liveLayout({
      model: currentModel,
      step: currentStep,
      ir,
      viewportW,
      cellPx,
      passIndex,
      shapeOverrides,
    });
  }, [ir, currentModel, currentStep, cellPx, viewportW, passIndex, pass]);

  // Register buffers in the unified cache so the viewport's getBuffer call
  // resolves them. Weights have absMax already (computed in weights.ts);
  // activations get a one-shot readback here for absMax, then the render
  // path is zero-readback per frame.
  useEffect(() => {
    if (!currentModel) return;
    let cancelled = false;

    // Register weights first (cheap — they have absMax precomputed at upload).
    for (const [id, w] of weights.byId) {
      const key = `${currentModel}|w|${id}`;
      if (!cacheGetBuffer(key)) {
        setBufferDirect(key, w.buffer, w.shape as [number, number], w.byteSize, w.absMax);
      }
    }
    // Register pass buffers with absMax = 0 sentinel; we update it after
    // readback below. The render shader treats absMax=0 as "fall back to
    // 1.0" so the first frame still draws (just slightly desaturated for
    // tiles whose true absMax > 1).
    for (const [id, e] of pass.byId) {
      const key = `${currentModel}|${passIndex}|${id}`;
      if (!cacheGetBuffer(key)) {
        setBufferDirect(key, e.buffer, e.shape, e.shape[0] * e.shape[1] * 4, 0);
      }
    }
    setRegisterVer((v) => v + 1);

    // One-shot readback per pass tensor JUST to compute absMax. This is
    // separate from the render path (which never reads back). Total cost
    // for ~40 small tiles per pass: a few ms.
    (async () => {
      try {
        const { device } = await getGPU();
        for (const [id, e] of pass.byId) {
          if (cancelled) return;
          const key = `${currentModel}|${passIndex}|${id}`;
          const cached = cacheGetBuffer(key);
          if (!cached || cached.absMax > 0) continue;
          const arr = await readBuffer(device, e.buffer, e.shape[0] * e.shape[1]);
          let m = 0;
          for (let k = 0; k < arr.length; k++) {
            const v = arr[k];
            if (!Number.isFinite(v) || v <= -1e30) continue;
            const a = v < 0 ? -v : v;
            if (a > m) m = a;
          }
          // Replace the cache entry with one that has absMax filled in.
          setBufferDirect(key, e.buffer, e.shape, e.shape[0] * e.shape[1] * 4, m);
        }
        if (!cancelled) setRegisterVer((v) => v + 1);
      } catch (err) {
        console.error("[live-viewport] absMax readback failed:", err);
      }
    })();

    return () => { cancelled = true; };
  }, [pass, weights, currentModel, passIndex]);

  const getBuffer = (key: string): GPUBuffer | null => {
    return cacheGetBuffer(key)?.buffer ?? null;
  };
  const getAbsMax = (tile: TileDescriptor): number => {
    if (tile.scheme === "probability") return 1;
    const e = cacheGetBuffer(tile.bufferKey);
    return e && e.absMax > 0 ? e.absMax : 1;
  };

  // Same hover/select/trace + contribution logic as FlowViewport.
  const getHighlights = useMemo(() => {
    const byId = new Map<string, IRNode>();
    if (ir) for (const n of ir.nodes) byId.set(n.id, n);
    const inputTokenIds = session?.steps[currentStep]?.input_token_ids;

    return (tile: TileDescriptor): TileHighlights => {
      const h: TileHighlights = { ...NO_HIGHLIGHTS, contribRects: [] };
      if (hoveredCell && hoveredCell.nodeId === tile.node.id) {
        h.hoverI = hoveredCell.i; h.hoverJ = hoveredCell.j;
      }
      if (selectedCell && selectedNodeId === tile.node.id) {
        h.selectI = selectedCell.i; h.selectJ = selectedCell.j;
      }
      if (hoveredCell && tile.id.startsWith("panel:") && tile.id.includes("/in:")) {
        const m = /^panel:([^/]+)\/in:(.+)$/.exec(tile.id);
        if (m && m[1] === hoveredCell.nodeId) {
          const outNode = byId.get(m[1]);
          if (outNode) {
            const inputs = outNode.inputs
              .map((id) => byId.get(id))
              .filter((n): n is IRNode => !!n);
            const map = computeContributions(
              outNode.type, outNode,
              { i: hoveredCell.i, j: hoveredCell.j },
              inputs, inputTokenIds,
            );
            const rects = map.get(tile.node.id);
            if (rects) h.contribRects = rects.slice(0, 4);
          }
        }
      }
      return h;
    };
  }, [hoveredCell, selectedNodeId, selectedCell, ir, session, currentStep]);

  const renderOverlay = (el: OverlayElement): React.ReactNode => {
    switch (el.kind) {
      case "panel-header": {
        const node = el.node;
        return (
          <div className="flex h-full flex-wrap items-center gap-x-2 text-xs">
            {el.indexLabel && <span className="font-mono text-[10px] text-zinc-500">{el.indexLabel}</span>}
            <KindChip node={node} />
            <span className="font-mono text-zinc-100">{node.label}</span>
            <AxesChip node={node} />
            <span className="font-mono text-[10px] text-zinc-500">{node.id}</span>
            <span className="rounded bg-zinc-800/80 px-2 py-0.5 font-mono text-[10px] text-zinc-300"
                  title={node.formula_template}>
              {node.formula_template}
            </span>
            <span className="ml-auto font-mono text-[10px] text-emerald-300">live</span>
          </div>
        );
      }
      case "tile-label":
        return (
          <div className="text-center font-mono text-[9px] leading-tight">
            <span className={el.isWeight ? "text-emerald-300" : "text-zinc-300"}>{el.label}</span>
            <span className="ml-1 text-zinc-600">{el.shapeText}</span>
          </div>
        );
      case "operator":
        return <div className="select-none text-center font-mono text-base text-zinc-500">{el.symbol}</div>;
      case "hint":
        return <div className="font-mono text-[10px] text-amber-300">{el.text}</div>;
      default:
        return null;
    }
  };

  // Wrap div for size tracking.
  const wrapRef = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    if (!wrapRef.current) return;
    const ro = new ResizeObserver((entries) => {
      const w = Math.max(0, Math.floor(entries[0].contentRect.width));
      setViewportW((cur) => (cur === w ? cur : w));
    });
    ro.observe(wrapRef.current);
    return () => ro.disconnect();
  }, []);

  // Use registerVer to ensure layout/render re-runs when buffers (re)register.
  void registerVer;

  return (
    <div ref={wrapRef} className="h-full w-full">
      {ir && session && (
        <WebGPUViewport
          layout={layout}
          getBuffer={getBuffer}
          getAbsMax={getAbsMax}
          getHighlights={getHighlights}
          renderOverlay={renderOverlay}
        />
      )}
    </div>
  );
}
