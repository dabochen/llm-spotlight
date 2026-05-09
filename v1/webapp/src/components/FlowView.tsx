import { useCallback, useEffect, useMemo } from "react";
import { useStore } from "../state/store";
import { MatrixHeatmap, type HighlightRect } from "./MatrixHeatmap";
import type { IRNode, NodeType } from "../ir/types";
import { computeContributions } from "../util/contributions";
import { inferScheme } from "../util/attention";
import { AxesChip, KindChip } from "./NodeChips";

// Module-level stable reference. Returning this instead of `[]` keeps prop
// references identical across renders when "no highlights" is the answer.
const EMPTY_HL: HighlightRect[] = [];

/** Per-operation flow view.
 *
 * For the currently selected token (chip strip), iterate the activation nodes
 * of that pass in execution order. Render each as one panel:
 *
 *   [input₁]  ⊙  [input₂]  ⊙  …   =   [output]
 *
 * Hovering a cell in the OUTPUT tile lights up the cells in each input that
 * contributed to it (per op semantics). E.g. for matmul Y[i,j] = ΣA[i,k]·B[k,j],
 * row i of A and column j of B both highlight.
 */

const OP_SYMBOL: Partial<Record<NodeType, string>> = {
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
};

export function FlowView() {
  const ir = useStore((s) => s.ir);
  const session = useStore((s) => s.session);
  const tensorCache = useStore((s) => s.tensorCache);
  const currentModel = useStore((s) => s.currentModel);
  const currentStep = useStore((s) => s.currentStep);
  const cellPx = useStore((s) => s.flowCellPx);
  const selectedNodeId = useStore((s) => s.selectedNodeId);
  const selectNode = useStore((s) => s.selectNode);
  const preloadAllTensors = useStore((s) => s.preloadAllTensors);

  useEffect(() => { preloadAllTensors(); }, [preloadAllTensors, currentStep, ir]);

  const byId = useMemo(() => {
    const m = new Map<string, IRNode>();
    if (ir) for (const n of ir.nodes) m.set(n.id, n);
    return m;
  }, [ir]);

  if (!ir || !currentModel) return null;

  const inputTokenIds = session?.steps[currentStep]?.input_token_ids;
  const panels = ir.nodes.filter((n) => n.data_kind !== "weight");

  return (
    <div className="h-full overflow-auto p-3">
      <div className="flex flex-col gap-3">
        {panels.map((node, i) => (
          <Panel
            key={node.id}
            index={i}
            node={node}
            byId={byId}
            cellPx={cellPx}
            tensorCache={tensorCache}
            currentModel={currentModel}
            currentStep={currentStep}
            inputTokenIds={inputTokenIds}
            isSelected={selectedNodeId === node.id}
            onSelect={selectNode}
          />
        ))}
      </div>
    </div>
  );
}

function Panel({
  index, node, byId, cellPx, tensorCache, currentModel, currentStep,
  inputTokenIds, isSelected, onSelect,
}: {
  index: number;
  node: IRNode;
  byId: Map<string, IRNode>;
  cellPx: number;
  tensorCache: Record<string, { shape: [number, number]; data: (number | null)[] }>;
  currentModel: string;
  currentStep: number;
  inputTokenIds?: number[];
  isSelected: boolean;
  onSelect: (id: string) => void;
}) {
  const inputs = node.inputs
    .map((id) => byId.get(id))
    .filter((n): n is IRNode => !!n);

  const symbol = OP_SYMBOL[node.type] ?? node.type;

  // Narrowed selector: returns "i,j" only when this panel's OUTPUT is the
  // tile currently hovered anywhere on the page; null otherwise. String
  // encoding gives free === stability — only the actively-hovered panel and
  // the previously-hovered panel re-render on a hover transition.
  const hoverOutCoord = useStore((s) =>
    s.hoveredCell?.nodeId === node.id ? `${s.hoveredCell.i},${s.hoveredCell.j}` : null
  );
  const isOutputHovered = hoverOutCoord !== null;

  const inputHighlights = useMemo(() => {
    if (!hoverOutCoord) return new Map<string, HighlightRect[]>();
    const [i, j] = hoverOutCoord.split(",").map(Number);
    return computeContributions(node.type, node, { i, j }, inputs, inputTokenIds);
  }, [hoverOutCoord, node, inputs, inputTokenIds]);

  return (
    <section
      className={`rounded-md border p-3 transition-colors ${
        isSelected ? "border-amber-500/60 bg-amber-500/[0.04]" : "border-zinc-800 bg-zinc-900/30"
      }`}
      onClick={() => onSelect(node.id)}
    >
      <header className="mb-2 flex flex-wrap items-center gap-x-2 gap-y-1">
        <span className="font-mono text-[10px] text-zinc-500">{String(index + 1).padStart(2, "0")}</span>
        <KindChip node={node} />
        <span className="font-mono text-xs text-zinc-100">{node.label}</span>
        <AxesChip node={node} />
        <span className="font-mono text-[10px] text-zinc-500">{node.id}</span>
        <span className="rounded bg-zinc-800/80 px-2 py-0.5 font-mono text-[10px] text-zinc-300"
              title={node.formula_template}>
          {node.formula_template}
        </span>
        <span className="ml-auto font-mono text-[10px] text-zinc-500">{node.type}</span>
      </header>

      <div className="flex flex-wrap items-end gap-3">
        {inputs.length === 0 && (
          <div className="font-mono text-[10px] text-zinc-600">(initial input — no upstream tensors)</div>
        )}
        {inputs.map((inp, k) => (
          <div key={inp.id} className="flex items-end gap-2">
            <Tile
              node={inp}
              cellPx={cellPx}
              tensorCache={tensorCache}
              currentModel={currentModel}
              currentStep={currentStep}
              onSelect={onSelect}
              highlights={inputHighlights.get(inp.id) ?? null}
            />
            <Operator symbol={k < inputs.length - 1 ? "," : symbol} />
          </div>
        ))}
        {inputs.length > 0 && <Operator symbol="=" />}
        <Tile
          node={node}
          cellPx={cellPx}
          tensorCache={tensorCache}
          currentModel={currentModel}
          currentStep={currentStep}
          onSelect={onSelect}
          highlightOutput
        />
      </div>

      {/* Reserved-height hint slot: fades in/out without affecting layout. */}
      <div className="mt-2 h-[14px] font-mono text-[10px] text-amber-300">
        <span className={isOutputHovered ? "opacity-100" : "opacity-0"}>
          {hoverOutCoord
            ? `⟶ tracing output [${hoverOutCoord}] back through inputs`
            : ""}
        </span>
      </div>
    </section>
  );
}

function Operator({ symbol }: { symbol: string }) {
  if (!symbol) return null;
  return <div className="select-none pb-2 font-mono text-base text-zinc-500">{symbol}</div>;
}

const SKIP_MAX_PX = 80;

function Tile({
  node, cellPx, tensorCache, currentModel, currentStep, onSelect,
  highlightOutput = false, highlights = null,
}: {
  node: IRNode;
  cellPx: number;
  tensorCache: Record<string, { shape: [number, number]; data: (number | null)[] }>;
  currentModel: string;
  currentStep: number;
  onSelect: (id: string) => void;
  highlightOutput?: boolean;
  highlights?: HighlightRect[] | null;
}) {
  const setHoveredCell = useStore((s) => s.setHoveredCell);

  // STABLE hover handler — must keep its identity across renders so the
  // MatrixHeatmap's "fire onHoverCell when `hover` changes" effect doesn't
  // re-fire on every parent render and clobber the global hovered cell.
  const handleHover = useCallback(
    (c: { i: number; j: number } | null) => {
      setHoveredCell(c ? { nodeId: node.id, i: c.i, j: c.j } : null);
    },
    [node.id, setHoveredCell],
  );

  // Narrowed selector: this tile only re-renders when ITS mirror state
  // actually flips. Returning a primitive string keeps zustand's default ===
  // comparison effective. Without this, every cell hover anywhere on the page
  // re-renders all 150+ tiles → all canvases redraw → laggy.
  const mirrorCoord = useStore((s) =>
    s.hoveredCell?.nodeId === node.id ? `${s.hoveredCell.i},${s.hoveredCell.j}` : null
  );

  const isWeight = node.data_kind === "weight";
  const cacheKey = isWeight
    ? `${currentModel}|w|${node.id}`
    : `${currentModel}|${currentStep}|${node.id}`;
  const tensor = tensorCache[cacheKey];
  const [rows, cols] = node.shape as [number, number];
  const isSkipped = !!node.skipped;
  const labelLeaf = node.id.split(".").slice(-1)[0];

  // Memoize the array passed to MatrixHeatmap so its draw effect only re-fires
  // when the highlight content actually changes (not on every parent render).
  const allHighlights = useMemo<HighlightRect[]>(() => {
    const mirror: HighlightRect[] = mirrorCoord
      ? (() => {
          const [mi, mj] = mirrorCoord.split(",").map(Number);
          return [{ i0: mi, i1: mi + 1, j0: mj, j1: mj + 1 }];
        })()
      : EMPTY_HL;
    if (mirror.length === 0 && (!highlights || highlights.length === 0)) return EMPTY_HL;
    if (mirror.length === 0) return highlights ?? EMPTY_HL;
    if (!highlights || highlights.length === 0) return mirror;
    return mirror.concat(highlights);
  }, [mirrorCoord, highlights]);

  return (
    <div className="flex flex-col items-center gap-1">
      <div
        className={`shrink-0 ${highlightOutput ? "ring-1 ring-amber-400/60" : ""}`}
        title={`${node.id}  [${rows}×${cols}]${node.skipped ? `\nskipped: ${node.skipped}` : ""}`}
        onClick={(e) => { e.stopPropagation(); onSelect(node.id); }}
      >
        {tensor ? (
          <MatrixHeatmap
            tensor={tensor}
            rowAxis={node.axes[0]}
            colAxis={node.axes[1]}
            selectedCell={null}
            onSelectCell={() => onSelect(node.id)}
            fixedCell={cellPx}
            showHoverOverlay={false}
            showFooter={false}
            compact
            scheme={inferScheme(node)}
            highlights={allHighlights}
            onHoverCell={handleHover}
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
      <div className="font-mono text-[9px] leading-tight">
        <span className={isWeight ? "text-emerald-300" : "text-zinc-300"}>{labelLeaf}</span>
        <span className="ml-1 text-zinc-600">[{rows}×{cols}]</span>
      </div>
    </div>
  );
}
