/** Type scaffolding for the WebGPU-rendered main pane.
 *
 * The whole main pane (single / flow / live modes) becomes one big WebGPU
 * canvas plus an HTML overlay for chrome (panel headers, formula chips,
 * axes labels, hint slots). All three modes describe what to draw via the
 * same `Layout` shape; the viewport doesn't care which mode it's in.
 */

import type { ColorScheme } from "../../components/MatrixHeatmap";
import type { IRNode } from "../../ir/types";

/** A rectangle in CSS pixel coordinates within the canvas's content rect.
 * Origin is top-left of the canvas. We work in CSS pixels everywhere; the
 * viewport multiplies by devicePixelRatio internally for the GPU framebuffer. */
export interface Rect {
  x: number;
  y: number;
  w: number;
  h: number;
}

/** One drawable matrix tile. The viewport renders all visible tiles in a
 * single render pass (instanced quads). Source data lives on GPU as a
 * storage buffer keyed by `bufferKey` (looked up from the gpu tensor cache).
 *
 * Hover/select/contribution highlights are NOT in the descriptor — they are
 * global hover state passed in via separate uniforms shared across all tiles.
 */
export interface TileDescriptor {
  /** Stable tile id (= node.id for activations + weights, possibly suffixed
   *  for non-IR tiles like axis labels in the future). */
  id: string;
  node: IRNode;
  /** Where to draw this tile on the canvas. */
  rect: Rect;
  /** Tensor shape — same as node.shape but typed as tuple. */
  shape: [number, number];
  /** Lookup key into the gpu tensor cache. */
  bufferKey: string;
  scheme: ColorScheme;
}

/** Chrome elements rendered as HTML over the canvas. Positions are in CSS
 * pixels relative to the canvas's top-left, same coordinate space as Rect. */
export type OverlayElement =
  | {
      kind: "panel-header";
      id: string;
      rect: Rect;
      node: IRNode;
      indexLabel?: string;       // e.g. "01"
      panelKey?: string;
    }
  | {
      kind: "tile-label";
      id: string;
      rect: Rect;
      label: string;
      isWeight: boolean;
      shapeText: string;
    }
  | {
      kind: "operator";
      id: string;
      rect: Rect;
      symbol: string;
    }
  | {
      kind: "hint";
      id: string;
      rect: Rect;
      text: string;
      visible: boolean;
    }
  | {
      kind: "row-divider";
      id: string;
      rect: Rect;             // very thin Rect for a separator line
    }
  | {
      /** Image overlay — rendered as an <img> rather than a tile. Used for
       * the diffusion `decoded_image` node in flow mode (the VAE-decoded
       * RGB result). The viewport renders the PNG inline at the rect, so
       * the flow chain visually ends with an actual picture. */
      kind: "image";
      id: string;
      rect: Rect;
      url: string;
      label: string;
      shapeText: string;
    };

/** What the layout engine produces for the viewport on every render. */
export interface Layout {
  /** Total content size — drives the virtual scroll wrapper height/width. */
  contentWidth: number;
  contentHeight: number;
  tiles: TileDescriptor[];
  overlays: OverlayElement[];
}

/** Global per-frame uniforms shared across all tile draws. The viewport
 *  uploads this struct into a small uniform buffer once per frame. */
export interface RenderUniforms {
  /** CSS-pixel size of the canvas (its container). The vertex shader
   *  converts (rect in CSS px) into NDC using this. */
  canvasW: number;
  canvasH: number;
  /** Scroll offset (CSS pixels). Subtracted from each tile's rect before
   *  conversion to NDC, so content > viewport works via virtual scroll. */
  scrollX: number;
  scrollY: number;
  /** devicePixelRatio at the time of this frame (the viewport multiplies
   *  CSS px → device px when configuring the swap chain). */
  dpr: number;
  /** Active hover/selection state, broadcast to all tiles. The
   *  fragment shader checks each cell against these and overlays accordingly. */
  hoveredTileId: string | null;     // string id; mapped to a per-tile index
  hoveredCell: { i: number; j: number } | null;
  selectedNodeId: string | null;
}

/** Viewport hit test result: which tile + which cell under the cursor. */
export interface HitResult {
  tile: TileDescriptor;
  cell: { i: number; j: number };
}
