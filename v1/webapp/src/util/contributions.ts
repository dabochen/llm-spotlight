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
  }
  return m;
}
