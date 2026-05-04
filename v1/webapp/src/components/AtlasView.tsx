import { useEffect, useMemo } from "react";
import { useStore } from "../state/store";
import { MatrixHeatmap } from "./MatrixHeatmap";
import type { IRNode } from "../ir/types";

/** Decide which row-bucket a node belongs to. Consecutive nodes with the
 * same bucket key are placed side-by-side in one row. */
function groupKey(id: string): string {
  // Embeddings cluster: wte/wpe (weights) + tok_emb/pos_emb/x_embedded (activations)
  if (id === "wte" || id === "wpe"
      || id === "token_embedding" || id === "position_embedding" || id === "x_embedded") {
    return "embeddings";
  }
  // Per-head: Wq/Wk/Wv (weights) + q/k/v/scores/probs/output (activations)
  const head = id.match(/^(block_\d+\.attn\.h\d+)\./);
  if (head) return head[1];
  // MLP cluster: Wfc/Wproj (weights) + fc/gelu/proj (activations)
  const mlp = id.match(/^(block_\d+\.mlp)\./);
  if (mlp) return mlp[1];
  // Attn tail: concat / Wo / proj
  const attnTail = id.match(/^(block_\d+\.attn)\.(concat|proj|Wo)$/);
  if (attnTail) return attnTail[1] + ".tail";
  // Per-block LN1: ln1.gamma + ln1.beta (weights) + ln1 (activation)
  const ln1 = id.match(/^(block_\d+\.ln1)(?:\.|$)/);
  if (ln1) return ln1[1];
  // Per-block LN2
  const ln2 = id.match(/^(block_\d+\.ln2)(?:\.|$)/);
  if (ln2) return ln2[1];
  // Final LN cluster: ln_f.gamma + ln_f.beta + ln_f
  if (id === "ln_f" || id === "ln_f.gamma" || id === "ln_f.beta") return "ln_f";
  if (id === "logits") return "output";
  return id; // singleton row
}

interface Row { key: string; nodes: IRNode[] }

function buildRows(nodes: IRNode[]): Row[] {
  const rows: Row[] = [];
  for (const n of nodes) {
    const k = groupKey(n.id);
    const last = rows[rows.length - 1];
    if (last && last.key === k) last.nodes.push(n);
    else rows.push({ key: k, nodes: [n] });
  }
  return rows;
}

export function AtlasView() {
  const ir = useStore((s) => s.ir);
  const tensorCache = useStore((s) => s.tensorCache);
  const currentStep = useStore((s) => s.currentStep);
  const currentModel = useStore((s) => s.currentModel);
  const atlasCellPx = useStore((s) => s.atlasCellPx);
  const selectedNodeId = useStore((s) => s.selectedNodeId);
  const selectNode = useStore((s) => s.selectNode);
  const preloadAllTensors = useStore((s) => s.preloadAllTensors);

  useEffect(() => { preloadAllTensors(); }, [preloadAllTensors, currentStep, ir, currentModel]);

  const rows = useMemo(() => (ir ? buildRows(ir.nodes) : []), [ir]);

  if (!ir || !currentModel) return null;

  const gap = atlasCellPx;

  return (
    <div className="relative h-full overflow-auto">
      <div style={{ padding: gap, display: "flex", flexDirection: "column", gap: gap * 2 }}>
        {rows.map((row) => (
          <AtlasRow
            key={row.key}
            row={row}
            cellPx={atlasCellPx}
            gap={gap}
            tensorCache={tensorCache}
            currentStep={currentStep}
            currentModel={currentModel}
            selectedNodeId={selectedNodeId}
            onSelectNode={selectNode}
          />
        ))}
      </div>
    </div>
  );
}

// Skipped tiles can correspond to massive tensors (e.g. gpt2 wte is 50K x 768).
// Drawing them at true scale would create absurdly long rows. Cap each dim
// when rendering placeholders.
const SKIP_MAX_PX = 80;

function AtlasRow({
  row,
  cellPx,
  gap,
  tensorCache,
  currentStep,
  currentModel,
  selectedNodeId,
  onSelectNode,
}: {
  row: Row;
  cellPx: number;
  gap: number;
  tensorCache: Record<string, { shape: [number, number]; data: (number | null)[] }>;
  currentStep: number;
  currentModel: string;
  selectedNodeId: string | null;
  onSelectNode: (id: string) => void;
}) {
  return (
    <div className="flex items-end" style={{ gap }}>
      {row.nodes.map((n) => {
        const cacheKey = n.data_kind === "weight"
          ? `${currentModel}|w|${n.id}`
          : `${currentModel}|${currentStep}|${n.id}`;
        const tensor = tensorCache[cacheKey];
        const [rows, cols] = n.shape as [number, number];
        const isSelected = selectedNodeId === n.id;
        const isSkipped = !!n.skipped;
        return (
          <div
            key={n.id}
            className={`shrink-0 ${isSelected ? "ring-1 ring-amber-400" : ""}`}
            title={`${n.id}  [${rows}×${cols}]${n.skipped ? `\nskipped: ${n.skipped}` : ""}`}
            onClick={() => onSelectNode(n.id)}
          >
            {tensor ? (
              <MatrixHeatmap
                tensor={tensor}
                rowAxis={n.axes[0]}
                colAxis={n.axes[1]}
                selectedCell={null}
                onSelectCell={() => onSelectNode(n.id)}
                fixedCell={cellPx}
                showHoverOverlay={false}
                showFooter={false}
                compact
                scheme={n.data_kind === "weight" ? "weight" : "activation"}
              />
            ) : isSkipped ? (
              <div
                className="border border-dashed border-zinc-600 bg-zinc-900/30"
                style={{
                  width: Math.min(cols * cellPx, SKIP_MAX_PX),
                  height: Math.min(rows * cellPx, SKIP_MAX_PX),
                }}
              />
            ) : (
              <div
                className="bg-zinc-900/40"
                style={{ width: cols * cellPx, height: rows * cellPx }}
              />
            )}
          </div>
        );
      })}
    </div>
  );
}
