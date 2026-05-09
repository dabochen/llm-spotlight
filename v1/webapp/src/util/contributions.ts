/** Per-op-type "where did this output cell come from" highlight rules.
 *
 * Shared by FlowView (PyTorch-traced compute) and LiveView (WebGPU compute) —
 * the math is the same in both.
 */

import type { HighlightRect } from "../components/MatrixHeatmap";
import type { IRNode, NodeType } from "../ir/types";

export function computeContributions(
  opType: NodeType,
  outNode: IRNode,
  out: { i: number; j: number },
  inputs: IRNode[],
  inputTokenIds?: number[],
): Map<string, HighlightRect[]> {
  const m = new Map<string, HighlightRect[]>();
  const cell = (i: number, j: number): HighlightRect => ({ i0: i, i1: i + 1, j0: j, j1: j + 1 });
  const row = (i: number, ncols: number): HighlightRect => ({ i0: i, i1: i + 1, j0: 0, j1: ncols });
  const col = (j: number, nrows: number): HighlightRect => ({ i0: 0, i1: nrows, j0: j, j1: j + 1 });
  const everything = (nrows: number, ncols: number): HighlightRect =>
    ({ i0: 0, i1: nrows, j0: 0, j1: ncols });

  switch (opType) {
    case "matmul": {
      // Y[i,j] = Σₖ A[i,k] · B[k,j]
      const [A, B] = inputs;
      if (A) m.set(A.id, [row(out.i, A.shape[1])]);
      if (B) m.set(B.id, [col(out.j, B.shape[0])]);
      break;
    }
    case "attention_score": {
      // S[i,j] = Q[i] · K[j] / √d  →  row i of Q, row j of K
      const [Q, K] = inputs;
      if (Q) m.set(Q.id, [row(out.i, Q.shape[1])]);
      if (K) m.set(K.id, [row(out.j, K.shape[1])]);
      break;
    }
    case "add":
    case "causal_mask":
    case "gelu": {
      for (const inp of inputs) m.set(inp.id, [cell(out.i, out.j)]);
      break;
    }
    case "softmax": {
      const [X] = inputs;
      if (X) m.set(X.id, [row(out.i, X.shape[1])]);
      break;
    }
    case "layernorm": {
      const [X, gamma, beta] = inputs;
      if (X) m.set(X.id, [row(out.i, X.shape[1])]);
      if (gamma) m.set(gamma.id, [cell(0, out.j)]);
      if (beta) m.set(beta.id, [cell(0, out.j)]);
      break;
    }
    case "concat": {
      let acc = 0;
      for (const inp of inputs) {
        const cols = inp.shape[1];
        if (out.j >= acc && out.j < acc + cols) {
          m.set(inp.id, [cell(out.i, out.j - acc)]);
          break;
        }
        acc += cols;
      }
      break;
    }
    case "embedding_lookup": {
      const [table] = inputs;
      if (!table) break;
      if (outNode.id === "token_embedding" && inputTokenIds) {
        const tokId = inputTokenIds[out.i];
        if (tokId !== undefined) m.set(table.id, [cell(tokId, out.j)]);
      } else {
        m.set(table.id, [cell(out.i, out.j)]);
      }
      break;
    }
    case "weight": break;

    // ===== DiT-specific op types ====================================
    // Contribution semantics for the diffusion-transformer block.

    case "dit_attention": {
      // Self-attention with no causal mask: output[i, j] depends on every
      // input cell. Highlight the whole input tile.
      const [X] = inputs;
      if (X) m.set(X.id, [everything(X.shape[0], X.shape[1])]);
      break;
    }

    case "dit_mlp": {
      // MLP: each output row is computed from the corresponding input row
      // (no cross-position mixing). Same as `softmax`'s row-shape rule.
      const [X] = inputs;
      if (X) m.set(X.id, [row(out.i, X.shape[1])]);
      break;
    }

    case "dit_modulate_msa":
    case "dit_modulate_mlp": {
      // out[i, j] = norm[i, j] * (1 + scale[0, j]) + shift[0, j]
      // Inputs: [norm, adaLN_out]. adaLN_out has shape (1, 6*H) chunked
      // into [shift_msa | scale_msa | gate_msa | shift_mlp | scale_mlp | gate_mlp].
      // For modulate_msa: shift = chunk 0 [0..H), scale = chunk 1 [H..2H).
      // For modulate_mlp: shift = chunk 3 [3H..4H), scale = chunk 4 [4H..5H).
      const [norm, adaLN] = inputs;
      if (norm) m.set(norm.id, [cell(out.i, out.j)]);
      if (adaLN) {
        const H = norm?.shape[1] ?? 0;
        const shiftIdx = opType === "dit_modulate_msa" ? 0 : 3;
        const scaleIdx = opType === "dit_modulate_msa" ? 1 : 4;
        m.set(adaLN.id, [
          cell(0, shiftIdx * H + out.j),
          cell(0, scaleIdx * H + out.j),
        ]);
      }
      break;
    }

    case "dit_residual_msa":
    case "dit_residual_mlp": {
      // out[i, j] = a[i, j] + gate[0, j] * b[i, j]
      // Inputs: [a (= x_in or x_post_attn), b (= attn_out or mlp_out), adaLN_out].
      // gate_msa lives at chunk 2 [2H..3H); gate_mlp at chunk 5 [5H..6H).
      const [a, b, adaLN] = inputs;
      if (a) m.set(a.id, [cell(out.i, out.j)]);
      if (b) m.set(b.id, [cell(out.i, out.j)]);
      if (adaLN) {
        const H = a?.shape[1] ?? b?.shape[1] ?? 0;
        const gateIdx = opType === "dit_residual_msa" ? 2 : 5;
        m.set(adaLN.id, [cell(0, gateIdx * H + out.j)]);
      }
      break;
    }

    case "dit_adaln": {
      // adaLN_out[0, j] = Linear(SiLU(c))[0, j] — depends on ALL of c.
      const [c] = inputs;
      if (c) m.set(c.id, [row(0, c.shape[1])]);
      break;
    }

    case "dit_patch_embed": {
      // 2D conv with patch_size stride + flatten + reshape. Each output
      // patch corresponds to one (patch_h × patch_w × in_channels) chunk
      // of x_t. Without the patch geometry encoded here we just highlight
      // the whole input as a coarse fallback.
      const [X] = inputs;
      if (X) m.set(X.id, [everything(X.shape[0], X.shape[1])]);
      break;
    }

    case "dit_final":
    case "dit_ddpm_step": {
      // Compound ops. For dit_final the output is unpatched per-patch into
      // image space; for dit_ddpm_step it's a posterior-mean blend of x_t
      // and eps_pred. Cell-wise highlight on each input is the simplest
      // approximation that's still informative.
      for (const inp of inputs) {
        if (out.i < inp.shape[0] && out.j < inp.shape[1]) {
          m.set(inp.id, [cell(out.i, out.j)]);
        }
      }
      break;
    }
  }
  return m;
}
