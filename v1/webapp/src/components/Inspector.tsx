import { useStore } from "../state/store";
import type { Axis, IRNode, Tensor2D } from "../ir/types";
import { get } from "../ir/types";
import { parseAttnNodeId } from "../util/attention";
import { getNodeMetadata, KIND_BG_COLOR, KIND_TEXT_COLOR, type ValueDomain } from "../util/nodeMetadata";

interface Props { node: IRNode; tensor: Tensor2D | null }

function escTok(s: string): string {
  if (!s) return "";
  if (s === "\n") return "↵";
  if (s === " ") return "·";
  return s.startsWith(" ") ? "·" + s.slice(1) : s;
}

function axisLabel(a: Axis, i: number): string {
  if ("labels" in a) {
    const s = a.labels[i] ?? String(i);
    return s === "\n" ? "\\n" : s === " " ? "·" : s;
  }
  return String(i);
}

function fillFormula(node: IRNode, i: number, j: number): string {
  return node.formula_template
    .replace(/\bi\b/g, String(i))
    .replace(/\bj\b/g, String(j))
    .replace(/\bt\b/g, String(i));
}

function fmt(v: number | null | undefined): string {
  if (v === null || v === undefined) return "−∞ (masked)";
  if (!Number.isFinite(v as number)) return String(v);
  return (v as number).toFixed(6);
}

export function Inspector({ node, tensor }: Props) {
  const selectedCell = useStore((s) => s.selectedCell);
  const hoveredCell = useStore((s) => s.hoveredCell);
  const ir = useStore((s) => s.ir)!;
  const tensorCache = useStore((s) => s.tensorCache);
  const currentModel = useStore((s) => s.currentModel);
  const currentStep = useStore((s) => s.currentStep);
  // Hover info takes precedence over selection while a cell is being hovered
  // anywhere on the page. The hovered cell may belong to a *different* node
  // than the one currently selected (e.g. you've selected `q` but you're
  // mousing over `Wq`) — show that node's name + value.
  let liveCell: { node: IRNode; tensor: Tensor2D | null; i: number; j: number; source: "hover" | "select" } | null = null;

  if (hoveredCell) {
    const hoveredNode = ir.nodes.find((n) => n.id === hoveredCell.nodeId) ?? null;
    if (hoveredNode) {
      const cacheKey = hoveredNode.data_kind === "weight"
        ? `${currentModel}|w|${hoveredNode.id}`
        : `${currentModel}|${currentStep}|${hoveredNode.id}`;
      liveCell = {
        node: hoveredNode,
        tensor: tensorCache[cacheKey] ?? null,
        i: hoveredCell.i,
        j: hoveredCell.j,
        source: "hover",
      };
    }
  } else if (selectedCell && tensor) {
    liveCell = { node, tensor, i: selectedCell.i, j: selectedCell.j, source: "select" };
  }

  // Attention-aware cell info: when the active cell belongs to a
  // scores / scores_masked / probs node, render the row/col as token names
  // ("son" attends to "his") and tag the tile with layer / head / kind.
  const liveAttn = liveCell ? parseAttnNodeId(liveCell.node.id) : null;
  const queryTokenStr = liveCell && "labels" in liveCell.node.axes[0]
    ? (liveCell.node.axes[0] as { labels: string[] }).labels[liveCell.i] ?? null
    : null;
  const keyTokenStr = liveCell && "labels" in liveCell.node.axes[1]
    ? (liveCell.node.axes[1] as { labels: string[] }).labels[liveCell.j] ?? null
    : null;

  // For attention-probability rows, surface the top-k attended key tokens
  // for the active query row — this is the headline interpretive answer to
  // "where is this position looking?".
  let topAttended: { j: number; tokenStr: string; prob: number }[] = [];
  if (liveAttn?.kind === "probs" && liveCell?.tensor) {
    const cols = liveCell.tensor.shape[1];
    const rowOff = liveCell.i * cols;
    const labels = "labels" in liveCell.node.axes[1]
      ? (liveCell.node.axes[1] as { labels: string[] }).labels : [];
    const all: { j: number; v: number }[] = [];
    for (let j = 0; j < cols; j++) {
      const v = liveCell.tensor.data[rowOff + j];
      if (v === null || !Number.isFinite(v as number)) continue;
      all.push({ j, v: v as number });
    }
    all.sort((a, b) => b.v - a.v);
    topAttended = all.slice(0, 5).map((x) => ({
      j: x.j, tokenStr: labels[x.j] ?? String(x.j), prob: x.v,
    }));
  }

  const cellInfo = liveCell ? (
    <div className="space-y-2">
      <div className="flex items-baseline justify-between">
        <div className="text-[11px] uppercase tracking-wide text-zinc-500">
          {liveCell.source === "hover" ? "Hovered cell" : "Selected cell"}
        </div>
        {liveCell.source === "hover" && liveCell.node.id !== node.id && (
          <div className="font-mono text-[10px] text-zinc-500">in {liveCell.node.id}</div>
        )}
      </div>
      {liveAttn && queryTokenStr !== null && keyTokenStr !== null && (
        <div className="rounded border border-orange-500/30 bg-orange-500/[0.06] p-2 font-mono text-xs">
          <div className="text-orange-200">
            "<span className="text-orange-100">{escTok(queryTokenStr)}</span>"
            <span className="text-zinc-500"> attends to </span>
            "<span className="text-orange-100">{escTok(keyTokenStr)}</span>"
          </div>
          <div className="mt-1 text-[10px] text-zinc-500">
            block <span className="text-zinc-300">{liveAttn.layer}</span> ·
            head <span className="text-zinc-300">{liveAttn.head}</span> ·
            <span className="text-zinc-300">
              {liveAttn.kind === "probs" ? "attention probability"
                : liveAttn.kind === "masked" ? "masked attention score"
                : "raw attention score"}
            </span>
          </div>
        </div>
      )}
      <div className="rounded bg-zinc-900 p-2 font-mono text-xs">
        <div>row {liveCell.i} ({axisLabel(liveCell.node.axes[0], liveCell.i)})</div>
        <div>col {liveCell.j} ({axisLabel(liveCell.node.axes[1], liveCell.j)})</div>
        <div className="mt-1 text-amber-300">
          value = {liveCell.tensor ? fmt(get(liveCell.tensor, liveCell.i, liveCell.j)) : "(loading…)"}
        </div>
      </div>
      {topAttended.length > 0 && (
        <div className="rounded bg-zinc-900 p-2 font-mono text-[11px]">
          <div className="mb-1 text-[10px] uppercase tracking-wide text-zinc-500">
            top attended (row {liveCell.i})
          </div>
          {topAttended.map((t) => (
            <div key={t.j} className="flex items-baseline justify-between text-zinc-300">
              <span>
                <span className="text-zinc-500">{t.j.toString().padStart(2)} </span>
                "<span className="text-orange-200">{escTok(t.tokenStr)}</span>"
              </span>
              <span className="text-zinc-500">{(t.prob * 100).toFixed(1)}%</span>
            </div>
          ))}
        </div>
      )}
      {liveCell.source === "select" && (
        <>
          <div className="text-[11px] uppercase tracking-wide text-zinc-500">Formula</div>
          <pre className="overflow-x-auto rounded bg-zinc-900 p-2 font-mono text-xs text-zinc-300 whitespace-pre-wrap">
{fillFormula(liveCell.node, liveCell.i, liveCell.j)}
          </pre>
        </>
      )}
    </div>
  ) : null;

  return (
    <div className="flex h-full flex-col gap-3 overflow-auto p-3 text-sm">
      <div>
        <div className="text-[11px] uppercase tracking-wide text-zinc-500">Node</div>
        <div className="font-mono text-base text-zinc-100">{node.label}</div>
        <div className="font-mono text-xs text-zinc-500">{node.id}</div>
      </div>

      <SemanticHeader node={node} />

      <Legend valueDomain={getNodeMetadata(node).valueDomain} />

      {node.inputs.length > 0 && (
        <div>
          <div className="text-[11px] uppercase tracking-wide text-zinc-500">Inputs</div>
          <ul className="mt-1 space-y-0.5 font-mono text-xs">
            {node.inputs.map((inp) => (
              <li key={inp} className="text-zinc-400">{inp}</li>
            ))}
          </ul>
        </div>
      )}

      <div>
        <div className="text-[11px] uppercase tracking-wide text-zinc-500">Formula template</div>
        <pre className="overflow-x-auto rounded bg-zinc-900 p-2 font-mono text-xs text-zinc-300 whitespace-pre-wrap">
{node.formula_template}
        </pre>
      </div>

      {cellInfo ?? (
        <div className="rounded border border-dashed border-zinc-800 p-3 text-center text-xs text-zinc-500">
          Hover or click a cell in the heatmap to inspect.
        </div>
      )}

      <div className="mt-auto pt-2">
        <div className="text-[11px] uppercase tracking-wide text-zinc-500">Model</div>
        <div className="font-mono text-[11px] text-zinc-400">
          {ir.model.name} · n_layer={ir.model.n_layer} · n_head={ir.model.n_head} · n_embd={ir.model.n_embd}
        </div>
      </div>
    </div>
  );
}

/** Compact "kind / role / shape · axes" header replacing the old 4-badge grid.
 * Pulls everything from getNodeMetadata so panel headers, single-mode header,
 * and the inspector all read the same descriptions. */
function SemanticHeader({ node }: { node: IRNode }) {
  const m = getNodeMetadata(node);
  const axes = m.axisMeanings.map((a, i) => `${a}=${node.shape[i]}`).join(" × ");
  return (
    <div className="flex flex-col gap-1.5 rounded border border-zinc-800 bg-zinc-900 p-2">
      <div className="flex flex-wrap items-baseline gap-x-2 gap-y-1">
        <span
          className={`rounded border px-1.5 py-0.5 font-mono text-[10px] uppercase tracking-wide ${KIND_TEXT_COLOR[m.kind]} ${KIND_BG_COLOR[m.kind]}`}
        >
          {m.kind}
        </span>
        <span className="font-mono text-xs text-zinc-200">{m.role}</span>
      </div>
      <div className="font-mono text-[10px] text-zinc-500">[{axes}]</div>
      <div className="text-[11px] leading-snug text-zinc-400">{m.explanation}</div>
    </div>
  );
}

/** Per-value-domain legend strip explaining what the colors mean. */
function Legend({ valueDomain }: { valueDomain: ValueDomain }) {
  const swatch = (cls: string) =>
    <span className={`inline-block h-2.5 w-4 rounded-sm align-middle ${cls}`} />;

  let body: JSX.Element;
  switch (valueDomain) {
    case "signed":
      body = (
        <span>
          {swatch("bg-blue-500")}<span className="ml-1 mr-2">negative</span>
          {swatch("bg-zinc-800")}<span className="ml-1 mr-2">≈ zero</span>
          {swatch("bg-red-500")}<span className="ml-1">positive</span>
        </span>
      );
      break;
    case "probability":
      body = (
        <span>
          {swatch("bg-zinc-800")}<span className="ml-1 mr-2">low attention</span>
          {swatch("bg-orange-400")}<span className="ml-1">high attention</span>
          <span className="ml-2 text-zinc-600">each row sums to 1</span>
        </span>
      );
      break;
    case "mask":
      body = (
        <span>
          {swatch("bg-blue-500")}<span className="ml-1 mr-2">negative</span>
          {swatch("bg-red-500")}<span className="ml-1 mr-2">positive</span>
          {swatch("bg-zinc-950 border border-zinc-700")}<span className="ml-1">masked (−∞)</span>
        </span>
      );
      break;
    case "logit":
      body = (
        <span>
          {swatch("bg-blue-500")}<span className="ml-1 mr-2">negative</span>
          {swatch("bg-red-500")}<span className="ml-1 mr-2">positive</span>
          <span className="text-zinc-600">argmax over the last row → next token</span>
        </span>
      );
      break;
  }
  return (
    <div className="rounded border border-zinc-800 bg-zinc-900 p-2 text-[11px] text-zinc-300">
      <div className="mb-1 text-[10px] uppercase tracking-wide text-zinc-500">Legend</div>
      {body}
    </div>
  );
}
