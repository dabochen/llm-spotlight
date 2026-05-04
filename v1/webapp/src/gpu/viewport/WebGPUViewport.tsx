import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { useStore } from "../../state/store";
import { getGPU } from "../device";
import { hitTest } from "./hitTest";
import { type TileHighlights, TileRenderer, NO_HIGHLIGHTS } from "./renderer";
import type { Layout, OverlayElement, TileDescriptor } from "./types";

/** A WebGPU-rendered viewport.
 *
 *   ┌──────────────────────────────────────────────────────────┐
 *   │ ScrollWrap (h-full w-full, overflow-auto)                 │
 *   │ ┌──────────────────────────────────────────────────────┐  │
 *   │ │ Canvas (sticky top:0 left:0 viewport-sized) ─ tiles  │  │
 *   │ ├──────────────────────────────────────────────────────┤  │
 *   │ │ SpaceDiv (-mt = -viewportH, sized to contentW × H)   │  │
 *   │ │   ↳ HTML overlays positioned at content coords       │  │
 *   │ └──────────────────────────────────────────────────────┘  │
 *   └──────────────────────────────────────────────────────────┘
 *
 * The canvas stays pinned via `position: sticky; top: 0`, redrawing on every
 * scroll event so visible tiles render in their correct on-screen positions
 * (we subtract scrollX/Y from each tile's content-space rect before mapping
 * to NDC). Overlays scroll naturally as part of SpaceDiv.
 *
 * For layouts smaller than the viewport (single mode), scrolling is a no-op
 * and the canvas just covers the same area.
 */

export function WebGPUViewport({
  layout,
  getBuffer,
  getAbsMax,
  getHighlights,
  renderOverlay,
}: {
  layout: Layout;
  getBuffer: (key: string) => GPUBuffer | null;
  getAbsMax: (tile: TileDescriptor) => number;
  getHighlights?: (tile: TileDescriptor) => TileHighlights;
  /** Optional renderer for HTML overlay elements. Returns JSX for one element
   * positioned at its rect. The viewport already wraps it in a positioned
   * container — just render the inner content. */
  renderOverlay?: (el: OverlayElement) => React.ReactNode;
}) {
  const scrollWrapRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const rendererRef = useRef<TileRenderer | null>(null);
  const ctxRef = useRef<GPUCanvasContext | null>(null);
  const deviceRef = useRef<GPUDevice | null>(null);
  const formatRef = useRef<GPUTextureFormat | null>(null);
  const [size, setSize] = useState<{ w: number; h: number }>({ w: 0, h: 0 });
  const [scroll, setScroll] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const [error, setError] = useState<string | null>(null);
  const setHoveredCell = useStore((s) => s.setHoveredCell);
  const selectNode = useStore((s) => s.selectNode);
  const selectCell = useStore((s) => s.selectCell);
  const lastHitRef = useRef<string | null>(null);

  // Resize observer on the scroll wrap → viewport-pixel size.
  useLayoutEffect(() => {
    if (!scrollWrapRef.current) return;
    const ro = new ResizeObserver((entries) => {
      const r = entries[0].contentRect;
      setSize({ w: Math.max(1, Math.floor(r.width)), h: Math.max(1, Math.floor(r.height)) });
    });
    ro.observe(scrollWrapRef.current);
    return () => ro.disconnect();
  }, []);

  // Init device + context + pipeline once.
  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const { device } = await getGPU();
        if (cancelled || !canvasRef.current) return;
        const ctx = canvasRef.current.getContext("webgpu") as GPUCanvasContext | null;
        if (!ctx) throw new Error("Failed to get webgpu canvas context");
        const format = navigator.gpu.getPreferredCanvasFormat();
        ctx.configure({ device, format, alphaMode: "opaque" });
        ctxRef.current = ctx;
        deviceRef.current = device;
        formatRef.current = format;
        rendererRef.current = new TileRenderer(device, format);
        setSize((s) => ({ ...s }));   // force initial render
      } catch (e: unknown) {
        setError(e instanceof Error ? e.message : String(e));
      }
    })();
    return () => {
      cancelled = true;
      rendererRef.current?.destroy();
      rendererRef.current = null;
      ctxRef.current = null;
    };
  }, []);

  // Scroll listener.
  const onScroll = useCallback(() => {
    const el = scrollWrapRef.current;
    if (!el) return;
    setScroll({ x: el.scrollLeft, y: el.scrollTop });
  }, []);

  // Translate content-space tile rects into viewport-space ones for both
  // rendering and hit-testing. We do this by passing canvas size as the
  // viewport, and adjusting tile rect by -scroll before draw.
  const visibleTiles = layout.tiles.map((t) => ({
    ...t,
    rect: {
      x: t.rect.x - scroll.x,
      y: t.rect.y - scroll.y,
      w: t.rect.w,
      h: t.rect.h,
    },
  }));

  // Draw whenever layout / size / scroll / highlights change.
  useEffect(() => {
    const ctx = ctxRef.current;
    const renderer = rendererRef.current;
    const canvas = canvasRef.current;
    if (!ctx || !renderer || !canvas) return;
    if (size.w === 0 || size.h === 0) return;
    const dpr = window.devicePixelRatio || 1;
    // Defensive cap: device.limits.maxTextureDimension2D (8192 on most desktop
    // GPUs) is the hard ceiling for the swap-chain texture. If the parent
    // accidentally lets this wrap grow past it (e.g. flex-1 without min-h-0
    // around content taller than the viewport), configure() throws and nothing
    // renders. Cap drawing-buffer size and warn so the layout bug is visible.
    const maxDim = deviceRef.current?.limits.maxTextureDimension2D ?? 8192;
    let dW = Math.max(1, Math.floor(size.w * dpr));
    let dH = Math.max(1, Math.floor(size.h * dpr));
    if (dW > maxDim || dH > maxDim) {
      console.warn(
        `[viewport] canvas size ${dW}x${dH} exceeds device max ${maxDim} — `
        + `clamping. Parent likely missing height constraint (min-h-0).`,
      );
      dW = Math.min(dW, maxDim);
      dH = Math.min(dH, maxDim);
    }
    canvas.style.width = `${size.w}px`;
    canvas.style.height = `${size.h}px`;
    if (canvas.width !== dW) canvas.width = dW;
    if (canvas.height !== dH) canvas.height = dH;
    if (deviceRef.current && formatRef.current) {
      ctx.configure({ device: deviceRef.current, format: formatRef.current, alphaMode: "opaque" });
    }
    try {
      const view = ctx.getCurrentTexture().createView();
      const hl = getHighlights ?? (() => NO_HIGHLIGHTS);
      renderer.render(view, size.w, size.h, visibleTiles, getBuffer, getAbsMax, hl);
    } catch (e) {
      console.error("[viewport] render error:", e);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [layout, size, scroll, getBuffer, getAbsMax, getHighlights]);

  // ---- Mouse → hit test (in viewport-space) → store ------------------------

  const localCoords = (e: React.MouseEvent): { x: number; y: number } | null => {
    const c = canvasRef.current;
    if (!c) return null;
    const rect = c.getBoundingClientRect();
    return { x: e.clientX - rect.left, y: e.clientY - rect.top };
  };

  const onMouseMove = useCallback((e: React.MouseEvent) => {
    const p = localCoords(e);
    if (!p) return;
    const hit = hitTest(p.x, p.y, visibleTiles);
    if (!hit) {
      if (lastHitRef.current !== null) {
        lastHitRef.current = null;
        setHoveredCell(null);
      }
      return;
    }
    const sig = `${hit.tile.node.id}|${hit.cell.i}|${hit.cell.j}`;
    if (sig === lastHitRef.current) return;
    lastHitRef.current = sig;
    setHoveredCell({ nodeId: hit.tile.node.id, i: hit.cell.i, j: hit.cell.j });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [visibleTiles, setHoveredCell]);

  const onMouseLeave = useCallback(() => {
    if (lastHitRef.current !== null) {
      lastHitRef.current = null;
      setHoveredCell(null);
    }
  }, [setHoveredCell]);

  const onClick = useCallback((e: React.MouseEvent) => {
    const p = localCoords(e);
    if (!p) return;
    const hit = hitTest(p.x, p.y, visibleTiles);
    if (!hit) return;
    selectNode(hit.tile.node.id);
    selectCell({ i: hit.cell.i, j: hit.cell.j });
  }, [visibleTiles, selectNode, selectCell]);

  if (error) {
    return (
      <div className="grid h-full place-items-center p-6 text-center">
        <div>
          <div className="mb-2 font-semibold text-red-400">WebGPU viewport unavailable</div>
          <div className="font-mono text-xs text-zinc-400">{error}</div>
        </div>
      </div>
    );
  }

  // Layout is at least viewport-sized so the wrap doesn't collapse when content
  // is smaller than the viewport.
  const contentW = Math.max(layout.contentWidth, size.w);
  const contentH = Math.max(layout.contentHeight, size.h);

  return (
    <div
      ref={scrollWrapRef}
      onScroll={onScroll}
      className="relative h-full w-full overflow-auto bg-zinc-950"
    >
      {/* Canvas pinned to top-left of the visible viewport via sticky. */}
      <canvas
        ref={canvasRef}
        className="sticky left-0 top-0 z-10 block cursor-crosshair"
        onMouseMove={onMouseMove}
        onMouseLeave={onMouseLeave}
        onClick={onClick}
        style={{ width: size.w, height: size.h }}
      />
      {/* Spacer under the canvas: gives the wrap its scroll extent.
          -mt pulls it back so it overlaps the viewport-sized canvas. The
          canvas sits at z-10, overlays at z-20 so chrome stays clickable. */}
      <div
        className="relative z-20"
        style={{
          width: contentW,
          height: contentH,
          marginTop: -size.h,
          pointerEvents: "none",
        }}
      >
        {renderOverlay && layout.overlays.map((el) => (
          <div
            key={el.id}
            className="absolute"
            style={{
              left: el.rect.x,
              top: el.rect.y,
              width: el.rect.w,
              height: el.rect.h,
              pointerEvents: "auto",
            }}
          >
            {renderOverlay(el)}
          </div>
        ))}
      </div>
    </div>
  );
}
