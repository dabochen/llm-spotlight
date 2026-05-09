/** Flow-mode host: feeds an IR into flowLayout, ensures every tile's
 * source tensor is uploaded to the unified GPU tensor cache, and renders
 * via WebGPUViewport. HTML overlay layer renders panel chrome and
 * tile labels in React. */

import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { useStore } from "../../state/store";
import { ensureBufferFromBin, ensureBufferFromJson, getBuffer as cacheGetBuffer } from "../tensorCache";
import { computeContributions } from "../../util/contributions";
import { KindChip, AxesChip } from "../../components/NodeChips";
import type { IRNode } from "../../ir/types";
import { WebGPUViewport } from "./WebGPUViewport";
import { flowLayout } from "./layouts";
import { NO_HIGHLIGHTS, type TileHighlights } from "./renderer";
import type { Layout, OverlayElement, TileDescriptor } from "./types";

export function FlowViewport() {
  const ir = useStore((s) => s.ir);
  const session = useStore((s) => s.session);
  const currentModel = useStore((s) => s.currentModel);
  const currentStep = useStore((s) => s.currentStep);
  const cellPx = useStore((s) => s.flowCellPx);
  const hoveredCell = useStore((s) => s.hoveredCell);
  const selectedNodeId = useStore((s) => s.selectedNodeId);
  const selectedCell = useStore((s) => s.selectedCell);

  // We need to know the viewport width to compute the layout. ResizeObserver
  // pushes it down; until first measurement, we render with width 0 and the
  // layout returns 0 tiles.
  const [viewportW, setViewportW] = useState(0);
  const [, setVer] = useState(0);

  // session.elapsed_seconds is a stable per-generate value we use as the
  // image cache-buster. Reading it via the store keeps the layout deps
  // tight so we only re-layout when something actually changed.
  const imageVersion = useStore((s) => s.session?.elapsed_seconds ?? 0);

  // Build the layout once we have model + ir + size.
  const layout: Layout = useMemo(() => {
    if (!ir || !currentModel || viewportW === 0) {
      return { contentWidth: viewportW, contentHeight: 0, tiles: [], overlays: [] };
    }
    return flowLayout({
      model: currentModel,
      step: currentStep,
      ir,
      viewportW,
      cellPx,
      imageVersion,
    });
  }, [ir, currentModel, currentStep, cellPx, viewportW, imageVersion]);

  // Lazy-upload every tile's tensor into the GPU cache. We bump a version
  // counter when an upload completes so the viewport re-renders and picks
  // up the now-resident buffer.
  useEffect(() => {
    if (!currentModel) return;
    let cancelled = false;
    (async () => {
      const seen = new Set<string>();
      for (const t of layout.tiles) {
        if (seen.has(t.bufferKey)) continue;
        seen.add(t.bufferKey);
        if (cacheGetBuffer(t.bufferKey)) continue;   // already there
        try {
          if (t.node.data_kind === "weight") {
            // Weights have a .bin file alongside the JSON.
            const url = `demo_data/${currentModel}/weights/${t.node.id}.bin`;
            await ensureBufferFromBin(t.bufferKey, url, t.shape);
          } else {
            // Activations: only JSON exists today.
            const url = `demo_data/${currentModel}/step_${currentStep}/${t.node.data_ref}`;
            await ensureBufferFromJson(t.bufferKey, url);
          }
          if (!cancelled) setVer((v) => v + 1);
        } catch (e) {
          // Skipped tensors (data_ref null) or fetch errors — not fatal,
          // tile just stays unrendered.
        }
      }
    })();
    return () => { cancelled = true; };
  }, [layout, currentModel, currentStep]);

  const getBuffer = (key: string): GPUBuffer | null => {
    return cacheGetBuffer(key)?.buffer ?? null;
  };
  const getAbsMax = (tile: TileDescriptor): number => {
    if (tile.scheme === "probability") return 1;
    // Read from the cache entry — populated during ensureBufferFrom* with
    // the actual max |v| of the tensor (skipping NaN / -inf / sentinels).
    // Matches Canvas-2D MatrixHeatmap's per-tile auto-range.
    const entry = cacheGetBuffer(tile.bufferKey);
    return entry && entry.absMax > 0 ? entry.absMax : 1;
  };

  // Token-trace + hover + select per tile (same logic as Phase 5 single mode).
  // Plus contribution highlights: when this tile is an INPUT tile of a panel
  // whose OUTPUT is currently hovered, paint amber rects per op semantics.
  const getHighlights = useMemo(() => {
    // Index IR nodes once for cheap input lookup.
    const byId = new Map<string, IRNode>();
    if (ir) for (const n of ir.nodes) byId.set(n.id, n);
    const inputTokenIds = session?.steps[currentStep]?.input_token_ids;

    return (tile: TileDescriptor): TileHighlights => {
      const h: TileHighlights = {
        ...NO_HIGHLIGHTS,
        contribRects: [],
      };
      if (hoveredCell && hoveredCell.nodeId === tile.node.id) {
        h.hoverI = hoveredCell.i; h.hoverJ = hoveredCell.j;
      }
      if (selectedCell && selectedNodeId === tile.node.id) {
        h.selectI = selectedCell.i; h.selectJ = selectedCell.j;
      }
      // Contribution overlay: parse the tile's id ("panel:<outId>/in:<inId>")
      // — if the panel's output node is the one being hovered, this tile is
      // an input that contributed; compute rects for it.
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
            <span
              className="rounded bg-zinc-800/80 px-2 py-0.5 font-mono text-[10px] text-zinc-300"
              title={node.formula_template}
            >
              {node.formula_template}
            </span>
            <span className="ml-auto font-mono text-[10px] text-zinc-500">{node.type}</span>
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
        return (
          <div className="select-none text-center font-mono text-base text-zinc-500">
            {el.symbol}
          </div>
        );
      case "hint":
        // Hint text is driven by the live hover state — picked up by the
        // panel that owns the hovered output. We render the empty slot here
        // so layout doesn't shift.
        return <div className="font-mono text-[10px] text-amber-300">{el.text}</div>;
      case "image":
        // VAE-decoded RGB image (diffusion only). Renders as the terminal
        // node of the flow chain instead of a heatmap tile.
        return (
          <div className="flex h-full w-full flex-col items-center gap-1">
            <img
              src={el.url}
              alt={el.label}
              className="h-full w-full rounded border border-emerald-500/40 object-cover"
              style={{ imageRendering: "pixelated" }}
              title={`${el.label} ${el.shapeText}`}
            />
          </div>
        );
      default:
        return null;
    }
  };

  // Track viewport width with ResizeObserver. flowLayout needs viewportW to
  // lay tiles out before the WebGPUViewport mounts.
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
