import { useEffect, useMemo, useRef, useState } from "react";
import type { Axis, Tensor2D } from "../ir/types";

export type ColorScheme = "activation" | "weight" | "probability";

/** A rectangular region of cells: rows [i0, i1) × cols [j0, j1). */
export interface HighlightRect { i0: number; i1: number; j0: number; j1: number }

interface Props {
  tensor: Tensor2D;
  rowAxis: Axis;
  colAxis: Axis;
  selectedCell: { i: number; j: number } | null;
  onSelectCell: (cell: { i: number; j: number } | null) => void;
  /** When set, use this exact cell size (px) instead of auto-fitting the container. */
  fixedCell?: number;
  /** Show the tooltip overlay on hover. Default true. Disable for atlas tiles. */
  showHoverOverlay?: boolean;
  /** Show the absmax/shape footer. Default true. Disable for atlas tiles. */
  showFooter?: boolean;
  /** Hide axis labels and remove the surrounding padding/gridlines. */
  compact?: boolean;
  /** Diverging palette to use. Default = "activation" (red/blue). */
  scheme?: ColorScheme;
  /** Translucent overlay regions (e.g. cells that contributed to an upstream cell). */
  highlights?: HighlightRect[] | null;
  /** Fired when the hovered cell changes (or null when leaving). */
  onHoverCell?: (cell: { i: number; j: number } | null) => void;
}

const FULL_PAD_LEFT = 64;
const FULL_PAD_TOP = 28;
const FULL_PAD_RIGHT = 16;
const FULL_PAD_BOTTOM = 16;
const MIN_CELL = 6;
const MAX_CELL = 48;

function axisLabel(a: Axis, i: number): string {
  if ("labels" in a) {
    const s = a.labels[i] ?? String(i);
    return s === "\n" ? "\\n" : s === " " ? "·" : s;
  }
  return String(i);
}

// Diverging palettes anchored on the same dark neutral so cells of similar
// magnitude look similarly bright across schemes. The "probability" scheme
// is single-hue (only the positive branch is used; negatives never occur in
// softmax outputs anyway).
const PALETTES = {
  activation: {
    neutral: [39, 39, 42],     // zinc-800
    pos: [239, 68, 68],        // red-500   ← warm = positive activations
    neg: [59, 130, 246],       // blue-500  ← cool = negative activations
  },
  weight: {
    neutral: [39, 39, 42],
    pos: [16, 185, 129],       // emerald-500 ← green = positive weights
    neg: [217, 70, 239],       // fuchsia-500 ← magenta = negative weights
  },
  probability: {
    neutral: [39, 39, 42],
    pos: [251, 146, 60],       // orange-400 ← bright = high attention
    neg: [39, 39, 42],          // same as neutral; values shouldn't be negative
  },
} as const;

function colorFor(v: number | null, absMax: number, scheme: ColorScheme): string {
  if (v === null || !Number.isFinite(v)) return "#1a1a1f";
  if (absMax === 0) return "#27272a";
  const t = Math.max(-1, Math.min(1, v / absMax));
  const p = PALETTES[scheme];
  const target = t >= 0 ? p.pos : p.neg;
  const a = Math.abs(t);
  const r = Math.round(p.neutral[0] + (target[0] - p.neutral[0]) * a);
  const g = Math.round(p.neutral[1] + (target[1] - p.neutral[1]) * a);
  const b = Math.round(p.neutral[2] + (target[2] - p.neutral[2]) * a);
  return `rgb(${r},${g},${b})`;
}

export function MatrixHeatmap({
  tensor,
  rowAxis,
  colAxis,
  selectedCell,
  onSelectCell,
  fixedCell,
  showHoverOverlay = true,
  showFooter = true,
  compact = false,
  scheme = "activation",
  highlights = null,
  onHoverCell,
}: Props) {
  const PAD_LEFT = compact ? 0 : FULL_PAD_LEFT;
  const PAD_TOP = compact ? 0 : FULL_PAD_TOP;
  const PAD_RIGHT = compact ? 0 : FULL_PAD_RIGHT;
  const PAD_BOTTOM = compact ? 0 : FULL_PAD_BOTTOM;
  const wrapRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [size, setSize] = useState<{ w: number; h: number }>({ w: 0, h: 0 });
  const [hover, setHover] = useState<{ i: number; j: number } | null>(null);

  const [rows, cols] = tensor.shape;

  const absMax = useMemo(() => {
    // Probabilities are always in [0, 1]. Pinning the scale to 1.0 makes
    // brightness directly comparable across attention matrices (a diffuse
    // row stays dim, a focused row has one bright cell), instead of each
    // matrix being auto-stretched to its own max.
    if (scheme === "probability") return 1;
    let m = 0;
    for (const v of tensor.data) {
      if (v === null || !Number.isFinite(v)) continue;
      const a = Math.abs(v);
      if (a > m) m = a;
    }
    return m;
  }, [tensor, scheme]);

  // Resize observer (only used in auto-fit mode)
  useEffect(() => {
    if (fixedCell || !wrapRef.current) return;
    const ro = new ResizeObserver((entries) => {
      const r = entries[0].contentRect;
      setSize({ w: r.width, h: r.height });
    });
    ro.observe(wrapRef.current);
    return () => ro.disconnect();
  }, [fixedCell]);

  const layout = useMemo(() => {
    if (fixedCell) {
      const cell = fixedCell;
      const gridW = cell * cols;
      const gridH = cell * rows;
      return {
        cell,
        gridW,
        gridH,
        canvasW: PAD_LEFT + gridW + PAD_RIGHT,
        canvasH: PAD_TOP + gridH + PAD_BOTTOM,
      };
    }
    const availW = Math.max(0, size.w - PAD_LEFT - PAD_RIGHT);
    const availH = Math.max(0, size.h - PAD_TOP - PAD_BOTTOM);
    const cellW = Math.max(MIN_CELL, Math.min(MAX_CELL, Math.floor(availW / cols)));
    const cellH = Math.max(MIN_CELL, Math.min(MAX_CELL, Math.floor(availH / rows)));
    const cell = Math.min(cellW, cellH);
    return {
      cell,
      gridW: cell * cols,
      gridH: cell * rows,
      canvasW: size.w,
      canvasH: size.h,
    };
  }, [size, rows, cols, fixedCell, PAD_LEFT, PAD_TOP, PAD_RIGHT, PAD_BOTTOM]);

  // Draw
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const cw = layout.canvasW;
    const ch = layout.canvasH;
    if (cw === 0 || ch === 0) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = cw * dpr;
    canvas.height = ch * dpr;
    canvas.style.width = `${cw}px`;
    canvas.style.height = `${ch}px`;
    const ctx = canvas.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cw, ch);

    const { cell, gridW, gridH } = layout;
    if (cell <= 0) return;

    // Cells
    for (let i = 0; i < rows; i++) {
      for (let j = 0; j < cols; j++) {
        const v = tensor.data[i * cols + j];
        ctx.fillStyle = colorFor(v, absMax, scheme);
        ctx.fillRect(PAD_LEFT + j * cell, PAD_TOP + i * cell, cell, cell);
      }
    }

    // Grid lines (only if cells big enough)
    if (cell >= 10) {
      ctx.strokeStyle = "rgba(255,255,255,0.05)";
      ctx.lineWidth = 1;
      for (let i = 0; i <= rows; i++) {
        const y = PAD_TOP + i * cell + 0.5;
        ctx.beginPath();
        ctx.moveTo(PAD_LEFT, y);
        ctx.lineTo(PAD_LEFT + gridW, y);
        ctx.stroke();
      }
      for (let j = 0; j <= cols; j++) {
        const x = PAD_LEFT + j * cell + 0.5;
        ctx.beginPath();
        ctx.moveTo(x, PAD_TOP);
        ctx.lineTo(x, PAD_TOP + gridH);
        ctx.stroke();
      }
    }

    // Axis labels — skipped in compact mode to keep tiles flush.
    if (!compact) {
      ctx.fillStyle = "#a1a1aa";

      // Helper: an axis with explicit token strings (the seq axis) gets
      // EVERY label drawn, no matter how small the cells are. Numeric axes
      // (channels) keep the sparse "every Nth" behaviour to avoid noise.
      const hasLabels = (a: Axis) => "labels" in a;
      const drawAllRowLabels = hasLabels(rowAxis);
      const drawAllColLabels = hasLabels(colAxis);

      // Pick a font size that fits the cell height (for rows) or width-ish (cols).
      const rowFontPx = Math.max(7, Math.min(11, cell - 1));
      const colFontPx = Math.max(7, Math.min(11, cell - 1));

      // ---- Row labels ----
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.font = `${rowFontPx}px ui-monospace, Menlo, monospace`;
      const rowStep = drawAllRowLabels ? 1 : Math.max(1, Math.ceil(16 / cell));
      for (let i = 0; i < rows; i += rowStep) {
        ctx.fillText(axisLabel(rowAxis, i), PAD_LEFT - 6, PAD_TOP + i * cell + cell / 2);
      }

      // ---- Col labels ----
      ctx.textAlign = "center";
      ctx.textBaseline = "alphabetic";
      ctx.font = `${colFontPx}px ui-monospace, Menlo, monospace`;
      const colStep = drawAllColLabels ? 1 : Math.max(1, Math.ceil(16 / cell));
      for (let j = 0; j < cols; j += colStep) {
        ctx.fillText(axisLabel(colAxis, j), PAD_LEFT + j * cell + cell / 2, PAD_TOP - 6);
      }
    }

    // Highlight selected
    const drawHighlight = (i: number, j: number, color: string, lw: number) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = lw;
      ctx.strokeRect(
        PAD_LEFT + j * cell + lw / 2,
        PAD_TOP + i * cell + lw / 2,
        cell - lw,
        cell - lw,
      );
    };
    // Contribution / "where did this come from" highlights (amber).
    if (highlights && highlights.length > 0) {
      ctx.fillStyle = "rgba(251, 191, 36, 0.18)";    // amber translucent fill
      ctx.strokeStyle = "rgba(251, 191, 36, 0.65)";  // amber stroke
      ctx.lineWidth = 1;
      for (const r of highlights) {
        const x = PAD_LEFT + r.j0 * cell;
        const y = PAD_TOP + r.i0 * cell;
        const w = (r.j1 - r.j0) * cell;
        const h = (r.i1 - r.i0) * cell;
        ctx.fillRect(x, y, w, h);
        ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);
      }
    }

    if (hover) drawHighlight(hover.i, hover.j, "rgba(255,255,255,0.35)", 1);
    if (selectedCell) drawHighlight(selectedCell.i, selectedCell.j, "#fbbf24", 2);
  }, [size, layout, tensor, rows, cols, absMax, hover, selectedCell, rowAxis, colAxis, compact, scheme, highlights, PAD_LEFT, PAD_TOP]);

  // Notify parent of hover changes (used by FlowView to compute contributions).
  useEffect(() => { onHoverCell?.(hover); }, [hover, onHoverCell]);

  function locate(ev: React.MouseEvent): { i: number; j: number } | null {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    const x = ev.clientX - rect.left - PAD_LEFT;
    const y = ev.clientY - rect.top - PAD_TOP;
    const { cell, gridW, gridH } = layout;
    if (x < 0 || y < 0 || x >= gridW || y >= gridH) return null;
    return { i: Math.floor(y / cell), j: Math.floor(x / cell) };
  }

  const wrapClass = fixedCell ? "relative inline-block" : "relative h-full w-full";

  return (
    <div ref={wrapRef} className={wrapClass}>
      <canvas
        ref={canvasRef}
        onMouseMove={(e) => setHover(locate(e))}
        onMouseLeave={() => setHover(null)}
        onClick={(e) => {
          const c = locate(e);
          if (c) onSelectCell(c);
        }}
        className="block cursor-crosshair"
      />
      {showHoverOverlay && hover && (
        <div className="pointer-events-none absolute right-3 top-2 rounded bg-zinc-900/90 px-2 py-1 font-mono text-xs text-zinc-200 shadow">
          [{hover.i}, {hover.j}] = {fmt(tensor.data[hover.i * cols + hover.j])}
        </div>
      )}
      {showFooter && (
        <div className="pointer-events-none absolute bottom-1 right-3 font-mono text-[10px] text-zinc-500">
          absmax={absMax.toExponential(2)} · shape=[{rows},{cols}]
        </div>
      )}
    </div>
  );
}

function fmt(v: number | null | undefined): string {
  if (v === null || v === undefined) return "−∞ (masked)";
  if (!Number.isFinite(v)) return String(v);
  return v.toFixed(4);
}
