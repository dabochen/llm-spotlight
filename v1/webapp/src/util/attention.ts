/** Helpers for treating attention nodes specially in the UI. */

import type { ColorScheme } from "../components/MatrixHeatmap";
import type { IRNode } from "../ir/types";

export interface AttnNodeInfo {
  layer: number;
  head: number;
  /** "scores" = raw QKᵀ/√d; "masked" = causal-masked scores; "probs" = softmax. */
  kind: "scores" | "masked" | "probs";
}

const ATTN_RE = /^block_(\d+)\.attn\.h(\d+)\.(scores|scores_masked|probs)$/;

export function parseAttnNodeId(id: string): AttnNodeInfo | null {
  const m = id.match(ATTN_RE);
  if (!m) return null;
  return {
    layer: Number(m[1]),
    head: Number(m[2]),
    kind: m[3] === "scores_masked" ? "masked" : (m[3] as "scores" | "probs"),
  };
}

/** Pick a colormap based on what kind of tensor a node represents. Centralizes
 * the "weight = green/pink, attn-probs = orange, everything else = red/blue"
 * decision so it's not duplicated across the three view modes. */
export function inferScheme(node: IRNode): ColorScheme {
  if (node.data_kind === "weight") return "weight";
  const attn = parseAttnNodeId(node.id);
  if (attn && attn.kind === "probs") return "probability";
  return "activation";
}
