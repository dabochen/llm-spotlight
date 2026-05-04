/** Derives semantic metadata for a node from its id + type. Centralizes the
 * "what is this tensor and how should I explain it to the user" decision so
 * panel headers, the inspector, and any future export get the same answer.
 *
 * Pure client-side (no backend change). Compute / live mode don't depend on
 * any of this — it's purely for UI labels and legends. */

import type { Axis, IRNode } from "../ir/types";
import { parseAttnNodeId } from "./attention";

export type NodeKind = "weight" | "activation" | "attention" | "mask" | "logit";
export type ValueDomain = "signed" | "probability" | "mask" | "logit";

export interface NodeMetadata {
  kind: NodeKind;
  /** Short human-readable role, e.g. "attention key projection". */
  role: string;
  /** Per-axis human meanings, length = node.axes.length. */
  axisMeanings: string[];
  valueDomain: ValueDomain;
  paletteName: string;
  /** One-line explanation suitable for a small caption. */
  explanation: string;
}

// -- Axis names → human meaning ---------------------------------------------

function axisMeaning(axis: Axis): string {
  // The IR uses short axis names. Map them to phrases users actually understand.
  const name = (axis as { name: string }).name;
  switch (name) {
    case "pos":      return "tokens";
    case "channel":  return "channels";
    case "vocab":    return "vocab";
    case "vocab_idx": return "vocab id";
    case "pos_idx":  return "position id";
    case "_":        return "broadcast";
    default:         return name;
  }
}

// -- Role label per node id pattern -----------------------------------------

function roleLabel(node: IRNode): string {
  const id = node.id;
  // Embeddings
  if (id === "wte") return "token embedding table";
  if (id === "wpe") return "position embedding table";
  if (id === "token_embedding") return "token embeddings";
  if (id === "position_embedding") return "position embeddings";
  if (id === "x_embedded") return "summed embeddings";

  // Per-head attention
  const attn = parseAttnNodeId(id);
  if (attn) {
    const which = attn.kind === "scores" ? "raw attention scores"
      : attn.kind === "masked" ? "causally-masked scores"
      : "attention probabilities";
    return `block ${attn.layer} · head ${attn.head} · ${which}`;
  }
  // Per-head Q/K/V (weights and activations)
  const headProj = id.match(/^block_(\d+)\.attn\.h(\d+)\.([qkvWQKV]+)$/);
  if (headProj) {
    const role = headProj[3].toLowerCase();
    const long = role === "wq" ? "query projection weight"
      : role === "wk" ? "key projection weight"
      : role === "wv" ? "value projection weight"
      : role === "q" ? "query projection"
      : role === "k" ? "key projection"
      : role === "v" ? "value projection"
      : role;
    return `block ${headProj[1]} · head ${headProj[2]} · ${long}`;
  }
  // Per-head bias
  const headBias = id.match(/^block_(\d+)\.attn\.h(\d+)\.b([qkv])$/);
  if (headBias) {
    return `block ${headBias[1]} · head ${headBias[2]} · ${headBias[3].toLowerCase()} bias`;
  }
  // Per-head intermediate
  const headOut = id.match(/^block_(\d+)\.attn\.h(\d+)\.output$/);
  if (headOut) return `block ${headOut[1]} · head ${headOut[2]} · attention output`;

  // Block-level attention (concat / proj / Wo)
  const attnTail = id.match(/^block_(\d+)\.attn\.(concat|proj|Wo|bo)$/);
  if (attnTail) {
    const what = attnTail[2] === "concat" ? "head-concatenated output"
      : attnTail[2] === "proj" ? "attention output projection"
      : attnTail[2] === "Wo" ? "attention output projection weight"
      : "attention output projection bias";
    return `block ${attnTail[1]} · ${what}`;
  }
  // LN / residuals
  const ln = id.match(/^block_(\d+)\.(ln1|ln2)(?:\.(gamma|beta))?$/);
  if (ln) {
    const which = ln[2] === "ln1" ? "layer norm 1" : "layer norm 2";
    if (ln[3]) return `block ${ln[1]} · ${which} ${ln[3] === "gamma" ? "γ (scale)" : "β (shift)"}`;
    return `block ${ln[1]} · ${which} output`;
  }
  const resid = id.match(/^block_(\d+)\.(resid1|resid2)$/);
  if (resid) {
    return `block ${resid[1]} · residual stream after ${resid[2] === "resid1" ? "attention" : "MLP"}`;
  }
  // MLP
  const mlp = id.match(/^block_(\d+)\.mlp\.(fc|gelu|proj|Wfc|Wproj|bfc|bproj)$/);
  if (mlp) {
    const long = mlp[2] === "fc" ? "MLP up-projection"
      : mlp[2] === "gelu" ? "MLP after GELU"
      : mlp[2] === "proj" ? "MLP down-projection"
      : mlp[2] === "Wfc" ? "MLP up-projection weight"
      : mlp[2] === "Wproj" ? "MLP down-projection weight"
      : mlp[2] === "bfc" ? "MLP up-projection bias"
      : "MLP down-projection bias";
    return `block ${mlp[1]} · ${long}`;
  }
  // Final
  if (id === "ln_f") return "final layer norm";
  if (id === "ln_f.gamma") return "final layer norm γ (scale)";
  if (id === "ln_f.beta") return "final layer norm β (shift)";
  if (id === "logits") return "next-token logits";

  return node.label;
}

// -- Kind classifier --------------------------------------------------------

function kindOf(node: IRNode): NodeKind {
  if (node.data_kind === "weight") return "weight";
  if (node.id === "logits") return "logit";
  const attn = parseAttnNodeId(node.id);
  if (attn) return attn.kind === "masked" ? "mask" : "attention";
  return "activation";
}

function valueDomainOf(node: IRNode, kind: NodeKind): ValueDomain {
  if (kind === "logit") return "logit";
  if (kind === "mask") return "mask";
  const attn = parseAttnNodeId(node.id);
  if (attn?.kind === "probs") return "probability";
  return "signed";
}

// -- Palette name (for legend display) --------------------------------------

const PALETTE_NAME: Record<ValueDomain, string> = {
  signed:      "diverging red ↔ blue",
  probability: "single-hue dark → orange",
  mask:        "diverging red ↔ blue, masked cells dark",
  logit:       "diverging red ↔ blue",
};

// -- One-line explanations per (kind, valueDomain) -------------------------

function explainNode(node: IRNode, kind: NodeKind, vd: ValueDomain): string {
  if (kind === "weight") {
    return "Learned parameter, shared across every input. Doesn't change between tokens.";
  }
  if (kind === "logit") {
    return "Pre-softmax score per vocabulary entry. Argmax / sampling over the last row produces the next token.";
  }
  if (kind === "attention") {
    if (vd === "probability") {
      return "Each row is one query token's attention distribution over earlier (and itself) key tokens. Rows sum to 1.";
    }
    return "Query · key dot product, scaled by √d_head. Higher = stronger attention before softmax.";
  }
  if (kind === "mask") {
    return "Same as raw scores, but future-token positions are set to −∞ so softmax assigns them zero attention.";
  }
  // generic activation
  if (node.id.startsWith("token_embedding")) {
    return "Each row: the embedding vector retrieved from wte for that input token.";
  }
  if (node.id.startsWith("position_embedding")) {
    return "Each row: the embedding vector for that position id, regardless of token.";
  }
  if (node.id === "x_embedded") {
    return "token_embedding + position_embedding — the input the first transformer block sees.";
  }
  if (node.id.endsWith(".ln1") || node.id.endsWith(".ln2") || node.id === "ln_f") {
    return "Per-row normalization (zero mean, unit variance) then per-channel scale γ + shift β.";
  }
  if (node.id.includes(".attn.h") && /\.[qkv]$/.test(node.id)) {
    return "Linear projection of the layer-norm output into a per-head subspace (head_dim wide).";
  }
  if (node.id.endsWith(".attn.concat")) {
    return "All head outputs concatenated along the channel axis to reform an n_embd-wide tensor.";
  }
  if (node.id.endsWith(".attn.proj")) {
    return "Final mixing projection that combines the heads back into the residual stream's channel space.";
  }
  if (node.id.endsWith(".resid1") || node.id.endsWith(".resid2")) {
    return "The residual stream — running sum to which every block adds its attention/MLP contributions.";
  }
  if (node.id.endsWith(".mlp.fc")) {
    return "MLP up-projection to 4× width, before nonlinearity.";
  }
  if (node.id.endsWith(".mlp.gelu")) {
    return "GELU nonlinearity applied element-wise.";
  }
  if (node.id.endsWith(".mlp.proj")) {
    return "MLP down-projection back to n_embd channels.";
  }
  return "Per-step activation produced by this op.";
}

// -- The single entry point -------------------------------------------------

export function getNodeMetadata(node: IRNode): NodeMetadata {
  const kind = kindOf(node);
  const valueDomain = valueDomainOf(node, kind);
  return {
    kind,
    role: roleLabel(node),
    axisMeanings: node.axes.map(axisMeaning),
    valueDomain,
    paletteName: PALETTE_NAME[valueDomain],
    explanation: explainNode(node, kind, valueDomain),
  };
}

// -- Convenience: concise title used in panel headers + main pane -----------

export function shortTitle(meta: NodeMetadata, shape: number[]): string {
  const axes = meta.axisMeanings.map((m, i) => `${m}=${shape[i]}`).join(" × ");
  return `${meta.kind.toUpperCase()} · ${meta.role} · [${axes}]`;
}

// -- Color hint per kind, for the kind chip pill ----------------------------

export const KIND_TEXT_COLOR: Record<NodeKind, string> = {
  weight: "text-emerald-300",
  activation: "text-red-300",
  attention: "text-orange-300",
  mask: "text-zinc-400",
  logit: "text-amber-300",
};
export const KIND_BG_COLOR: Record<NodeKind, string> = {
  weight: "bg-emerald-500/10 border-emerald-500/30",
  activation: "bg-red-500/10 border-red-500/30",
  attention: "bg-orange-500/10 border-orange-500/30",
  mask: "bg-zinc-700/30 border-zinc-600/40",
  logit: "bg-amber-500/10 border-amber-500/30",
};
