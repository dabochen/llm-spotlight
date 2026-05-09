/** Pure layout engines for the three view modes.
 *
 * Each takes the necessary IR / pass / size context and returns a Layout
 * (TileDescriptor[] + OverlayElement[]). The viewport doesn't know which
 * mode produced it.
 *
 * Coordinates are CSS pixels relative to the canvas's top-left. The
 * viewport's virtual scroll subtracts its scroll offset before mapping to
 * NDC, so layouts can use absolute "content space" positions and not worry
 * about scrolling.
 */

import type { IR, IRNode, NodeType } from "../../ir/types";
import { inferScheme } from "../../util/attention";
import { parseAttnNodeId } from "../../util/attention";
import type { Layout, OverlayElement, TileDescriptor } from "./types";

const OP_SYMBOL: Record<string, string> = {
  embedding_lookup: "lookup",
  add: "+",
  layernorm: "LN",
  matmul: "×",
  attention_score: "QKᵀ/√d",
  causal_mask: "mask",
  softmax: "σ",
  concat: "cat",
  gelu: "GELU",
  weight: "",
  activation: "",
  // Diffusion-mode ops introduced by the DiT exporter:
  vae_decode: "VAE.decode",
  dit_adaln: "Linear∘SiLU",
  dit_attention: "MHSA",
  dit_mlp: "MLP",
  dit_modulate_msa: "modulate",
  dit_modulate_mlp: "modulate",
  dit_residual_msa: "+gate",
  dit_residual_mlp: "+gate",
  dit_patch_embed: "patch",
  dit_final: "final",
  dit_ddpm_step: "DDPM",
};

/** Operator slot width in CSS px. The HTML overlay renders the symbol in
 * font-mono text-base (~16px). The width must accommodate the widest symbol
 * variant or it overflows into the next tile/operator (e.g. "lookup" colliding
 * with the "=" sign in the embedding panel). Numbers are conservative
 * upper-bounds at the chosen font size, not pixel-tight. */
function operatorWidth(symbol: string): number {
  if (!symbol || symbol === "+" || symbol === "×" || symbol === "=" || symbol === "σ") return 20;
  if (symbol === "LN" || symbol === "cat") return 30;
  if (symbol === "GELU" || symbol === "mask" || symbol === "MHSA" || symbol === "MLP") return 50;
  if (symbol === "lookup" || symbol === "patch" || symbol === "final") return 60;
  if (symbol === "modulate" || symbol === "+gate" || symbol === "DDPM") return 70;
  if (symbol === "QKᵀ/√d") return 70;
  if (symbol === "VAE.decode" || symbol === "Linear∘SiLU") return 90;
  // Fallback for ","/unknown: rough mono-char width estimate.
  return Math.max(20, symbol.length * 10);
}

// --------------------------------------------------------------------------
// SINGLE MODE
// One big tile, centered in the viewport, fitting while preserving aspect.
// --------------------------------------------------------------------------

export interface SingleLayoutInput {
  model: string;
  step: number;
  node: IRNode;
  viewportW: number;
  viewportH: number;
  /** Header strip height (CSS px) — reserved at the top of the canvas for
   * the kind/role chip overlay. The tile sits BELOW this strip. */
  headerH?: number;
  margin?: number;
}

export function singleLayout(inp: SingleLayoutInput): Layout {
  const { model, step, node, viewportW, viewportH } = inp;
  const headerH = inp.headerH ?? 32;
  const margin = inp.margin ?? 16;

  const isWeight = node.data_kind === "weight";
  const bufferKey = isWeight ? `${model}|w|${node.id}` : `${model}|${step}|${node.id}`;

  const overlays: OverlayElement[] = [];
  // Single-mode header overlay: kind chip + label + axes + node id, in the
  // top header strip. The HTML overlay component renders it given metadata.
  overlays.push({
    kind: "panel-header",
    id: `header:${node.id}`,
    rect: { x: 0, y: 0, w: viewportW, h: headerH },
    node,
    panelKey: "single",
  });

  const tiles: TileDescriptor[] = [];
  const [rows, cols] = node.shape as [number, number];
  if (viewportW > 0 && viewportH > 0 && rows > 0 && cols > 0) {
    const availW = Math.max(1, viewportW - margin * 2);
    const availH = Math.max(1, viewportH - headerH - margin * 2);
    const cell = Math.min(availW / cols, availH / rows);
    const w = cell * cols;
    const h = cell * rows;
    const x = (viewportW - w) / 2;
    const y = headerH + margin + (availH - h) / 2;
    tiles.push({
      id: node.id,
      node,
      rect: { x, y, w, h },
      shape: [rows, cols],
      bufferKey,
      scheme: inferScheme(node),
    });
  }

  return {
    contentWidth: viewportW,
    contentHeight: viewportH,
    tiles,
    overlays,
  };
}

// --------------------------------------------------------------------------
// FLOW MODE
// One panel per non-weight node, in IR order. Each panel:
//   header strip (HTML overlay) → bottom-aligned row of:
//      [input₁ tile]  ⊙  [input₂ tile]  ⊙  …   =   [output tile]
// Cell pixel size is uniform across the page (controlled by cellPx).
// --------------------------------------------------------------------------

export interface FlowLayoutInput {
  model: string;
  step: number;
  ir: IR;
  viewportW: number;
  cellPx: number;
  /** Vertical gap between panels (CSS px). */
  panelGap?: number;
  /** Horizontal gap between tiles inside a row (CSS px). */
  tileGap?: number;
  /** Width of the operator-symbol slot in HTML overlay. Default = derived
   * per-symbol via operatorWidth(); pass a value here to force a uniform
   * width across all operators. */
  operatorW?: number;
  /** Header strip height per panel (CSS px). */
  headerH?: number;
  /** Hint slot height (reserved). */
  hintH?: number;
  /** Inset from canvas left edge. */
  paddingX?: number;
  paddingY?: number;
  /** Per-node shape override. When the IR's frozen shape doesn't match the
   * live tensor (e.g. live mode after a "next token" pass grows T), the
   * caller passes the live shapes here. Layout uses these for tile pixel
   * sizing AND for the displayed shape label. Falls back to node.shape. */
  shapeOverrides?: Map<string, [number, number]>;
  /** Cache-buster appended as `?v=<imageVersion>` to image overlay URLs.
   * The PNG path (e.g. `final.png`) is stable across regenerates, so
   * without this the browser serves the previous run's image from cache.
   * Pass something that changes per generate (e.g. session.elapsed_seconds). */
  imageVersion?: string | number;
}

export function flowLayout(inp: FlowLayoutInput): Layout {
  const {
    model, step, ir, viewportW, cellPx,
    panelGap = 12, tileGap = 12, operatorW,
    headerH = 28, hintH = 14,
    paddingX = 12, paddingY = 12,
    shapeOverrides,
  } = inp;
  // Per-symbol slot width unless caller forces a uniform value.
  const opW = (sym: string) => operatorW ?? operatorWidth(sym);
  // Live-mode-friendly shape resolver: prefer override, fall back to IR.
  const shapeOf = (n: IRNode): [number, number] => {
    const o = shapeOverrides?.get(n.id);
    return o ?? (n.shape as [number, number]);
  };

  const tiles: TileDescriptor[] = [];
  const overlays: OverlayElement[] = [];
  const byId = new Map<string, IRNode>();
  for (const n of ir.nodes) byId.set(n.id, n);

  // Iterate ACTIVATION nodes — those are the panels.
  const panels = ir.nodes.filter((n) => n.data_kind !== "weight");
  let cursorY = paddingY;
  let maxContentW = viewportW;

  for (let pi = 0; pi < panels.length; pi++) {
    const panelNode = panels[pi];
    const inputs = panelNode.inputs
      .map((id) => byId.get(id))
      .filter((n): n is IRNode => !!n);
    const symbol = OP_SYMBOL[panelNode.type] ?? panelNode.type;

    // Panel header overlay (kind chip, label, formula chip, etc.)
    overlays.push({
      kind: "panel-header",
      id: `header:${panelNode.id}`,
      rect: { x: paddingX, y: cursorY, w: viewportW - paddingX * 2, h: headerH },
      node: panelNode,
      indexLabel: String(pi + 1).padStart(2, "0"),
      panelKey: panelNode.id,
    });

    const tileRowY = cursorY + headerH + 4;

    // First pass: compute tile sizes and the row's max height (so we can
    // bottom-align tiles within the row, matching the flex items-end UX).
    const tileWidths: number[] = [];
    const tileHeights: number[] = [];
    const tileShapes: [number, number][] = [];
    const allNodes: IRNode[] = [...inputs, panelNode];
    for (const n of allNodes) {
      const sh = shapeOf(n);
      tileShapes.push(sh);
      tileWidths.push(sh[1] * cellPx);
      tileHeights.push(sh[0] * cellPx);
    }
    const rowMaxH = Math.max(0, ...tileHeights);

    // Second pass: place tiles + operator overlays + the output tile.
    let cursorX = paddingX;
    for (let k = 0; k < inputs.length; k++) {
      const inp = inputs[k];
      const w = tileWidths[k];
      const h = tileHeights[k];
      const sh = tileShapes[k];
      const isWeight = inp.data_kind === "weight";
      const bufferKey = isWeight ? `${model}|w|${inp.id}` : `${model}|${step}|${inp.id}`;
      tiles.push({
        id: `panel:${panelNode.id}/in:${inp.id}`,
        node: inp,
        rect: { x: cursorX, y: tileRowY + (rowMaxH - h), w, h },
        shape: sh,
        bufferKey,
        scheme: inferScheme(inp),
      });
      // Tiny tile label below
      overlays.push({
        kind: "tile-label",
        id: `tilelabel:${panelNode.id}/in:${inp.id}`,
        rect: { x: cursorX, y: tileRowY + rowMaxH + 2, w, h: 14 },
        label: inp.id.split(".").slice(-1)[0],
        isWeight,
        shapeText: `[${sh[0]}×${sh[1]}]`,
      });
      cursorX += w;

      // Operator overlay between this input and the next thing
      const opSym = k < inputs.length - 1 ? "," : symbol;
      const ow = opW(opSym);
      overlays.push({
        kind: "operator",
        id: `op:${panelNode.id}/${k}`,
        rect: { x: cursorX, y: tileRowY + rowMaxH - 16, w: ow, h: 20 },
        symbol: opSym,
      });
      cursorX += ow + tileGap;
    }
    if (inputs.length > 0) {
      // "=" sign before the output
      const ow = opW("=");
      overlays.push({
        kind: "operator",
        id: `op:${panelNode.id}/=`,
        rect: { x: cursorX, y: tileRowY + rowMaxH - 16, w: ow, h: 20 },
        symbol: "=",
      });
      cursorX += ow + tileGap;
    }
    // Output: either a tensor tile (rendered via WGSL) or an image overlay
    // (rendered as <img>). The image branch is for the diffusion
    // `decoded_image` node — it's a PNG, not a 2D tensor heatmap.
    if (panelNode.data_kind === "image" && panelNode.data_ref) {
      // Cap displayed image at a reasonable size so a 256×256 PNG doesn't
      // dominate the panel row.
      const maxImgPx = Math.max(cellPx * 32, 96);
      const w = maxImgPx;
      const h = maxImgPx;
      const v = inp.imageVersion;
      const baseUrl = `demo_data/${model}/step_${step}/${panelNode.data_ref}`;
      const url = v !== undefined ? `${baseUrl}?v=${v}` : baseUrl;
      overlays.push({
        kind: "image",
        id: `panel:${panelNode.id}/img`,
        rect: { x: cursorX, y: tileRowY + (rowMaxH - h), w, h },
        url,
        label: panelNode.label,
        shapeText: `[${panelNode.shape.join("×")}]`,
      });
      cursorX += w;
    } else {
      const sh = tileShapes[tileShapes.length - 1];
      const w = sh[1] * cellPx;
      const h = sh[0] * cellPx;
      const bufferKey = `${model}|${step}|${panelNode.id}`;
      tiles.push({
        id: `panel:${panelNode.id}/out:${panelNode.id}`,
        node: panelNode,
        rect: { x: cursorX, y: tileRowY + (rowMaxH - h), w, h },
        shape: sh,
        bufferKey,
        scheme: inferScheme(panelNode),
      });
      overlays.push({
        kind: "tile-label",
        id: `tilelabel:${panelNode.id}/out:${panelNode.id}`,
        rect: { x: cursorX, y: tileRowY + rowMaxH + 2, w, h: 14 },
        label: panelNode.id.split(".").slice(-1)[0],
        isWeight: false,
        shapeText: `[${sh[0]}×${sh[1]}]`,
      });
      cursorX += w;
    }
    if (cursorX + paddingX > maxContentW) maxContentW = cursorX + paddingX;

    // Hint slot at the bottom of the panel — reserved by the layout, the
    // overlay component fades content in/out without shifting layout.
    overlays.push({
      kind: "hint",
      id: `hint:${panelNode.id}`,
      rect: { x: paddingX, y: tileRowY + rowMaxH + 16, w: viewportW - paddingX * 2, h: hintH },
      text: "",         // populated by the React overlay layer per current hover state
      visible: false,
    });

    cursorY = tileRowY + rowMaxH + 16 + hintH + panelGap;
  }

  return {
    contentWidth: maxContentW,
    contentHeight: cursorY + paddingY,
    tiles,
    overlays,
  };
}

// --------------------------------------------------------------------------
// LIVE MODE
// Same structure as flow but tile bufferKeys point at the live pass's
// GPU buffers (live forward orchestrator's pushToGlobalCache stashes them
// under the same `${model}|${passIndex}|${id}` key).
// --------------------------------------------------------------------------

export interface LiveLayoutInput extends FlowLayoutInput {
  /** The active live pass index (used as the "step" portion of bufferKey). */
  passIndex: number;
}

export function liveLayout(inp: LiveLayoutInput): Layout {
  // Currently live keys match static activation keys — passIndex IS step
  // for the unified gpu tensor cache. So we just delegate.
  return flowLayout({ ...inp, step: inp.passIndex });
}

// --------------------------------------------------------------------------
// Helpers re-exported so other parts of the app can derive consistent labels.
// --------------------------------------------------------------------------

export { OP_SYMBOL, parseAttnNodeId };
