import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useStore } from "../state/store";
import { MatrixHeatmap, type HighlightRect } from "./MatrixHeatmap";
import type { IRNode, NodeType, Tensor2D } from "../ir/types";
import { getGPU, isGPUSupported } from "../gpu/device";
import { loadWeights, type WeightSet } from "../gpu/weights";
import { disposePass, forwardOnce, readBuffer, type PassBuffers, type ModelArchitecture } from "../gpu/forward";
import { summarizeDiffs, verifyAgainstPyTorch } from "../gpu/verify";
import { computeContributions } from "../util/contributions";
import { inferScheme } from "../util/attention";
import { AxesChip, KindChip } from "./NodeChips";
import { LiveViewport } from "../gpu/viewport/LiveViewport";

// Stable empty array for highlight props.
const EMPTY_HL: HighlightRect[] = [];

/** Live mode: every cell rendered is computed in WebGPU on the fly.
 *
 * - On mount: init WebGPU, load model weights as storage buffers, run a
 *   forward pass on the current session's prompt, optionally verify against
 *   the PyTorch JSON trace (one-time, gated by a button).
 * - "▶ next token" runs another forward pass with one extra token appended;
 *   the new pass is held in JS memory along with prior passes (each pass
 *   owns its own GPUBuffers).
 * - Panel layout reuses flow-view structure: per-op panels, weights as
 *   inputs (read once from the WeightSet), activations as the per-pass
 *   buffers. Tile data comes from a lazy GPU readback into a Float32Array.
 */

const OP_SYMBOL: Partial<Record<NodeType, string>> = {
  embedding_lookup: "lookup", add: "+", layernorm: "LN",
  matmul: "×", attention_score: "QKᵀ/√d", causal_mask: "mask",
  softmax: "σ", concat: "cat", gelu: "GELU", weight: "",
};

interface LivePass {
  index: number;            // 0 = the prompt-only pass
  tokenIds: number[];       // input token ids for this pass
  buffers: PassBuffers;     // every intermediate, on GPU
  predictedId: number;
  predictedStr: string;
  predictedProb: number;
  /** Cache of readbacks so we don't re-copy a tile every render. */
  tileCache: Map<string, Float32Array>;
}

// Push a freshly-readback tile into the global tensorCache so the Inspector
// (which reads via cache key `${model}|${step}|${id}`) finds live values.
// We use the active-pass index as the "step" portion of the key — when the
// user switches between live passes, the cache entry is overwritten with
// the new pass's data, which is what the Inspector should reflect.
function pushToGlobalCache(
  model: string,
  passIndex: number,
  node: IRNode,
  data: { shape: [number, number]; data: (number | null)[] },
) {
  const key = node.data_kind === "weight"
    ? `${model}|w|${node.id}`
    : `${model}|${passIndex}|${node.id}`;
  useStore.setState((s) => ({ tensorCache: { ...s.tensorCache, [key]: data as Tensor2D } }));
}

export function LiveView() {
  const session = useStore((s) => s.session);
  const ir = useStore((s) => s.ir);
  const currentModel = useStore((s) => s.currentModel);
  const cellPx = useStore((s) => s.flowCellPx);
  const selectedNodeId = useStore((s) => s.selectedNodeId);
  const selectNode = useStore((s) => s.selectNode);

  const [error, setError] = useState<string | null>(null);
  const [status, setStatus] = useState<string>("initializing GPU…");
  const [weights, setWeights] = useState<WeightSet | null>(null);
  const [passes, setPasses] = useState<LivePass[]>([]);
  const [activeIdx, setActiveIdx] = useState(0);
  const [busy, setBusy] = useState(false);
  // Loaded once per model. Char models have 34 entries, gpt2 has ~50K.
  const [bpeVocab, setBpeVocab] = useState<string[] | null>(null);
  // Synchronous in-flight gate. setState is async, so a rapid second click
  // can fire before React re-renders the button as disabled. A ref updates
  // immediately and the second invocation can early-return without trying
  // to allocate parallel GPU buffers (which would crash the page).
  const inflightRef = useRef(false);
  const [verify, setVerify] = useState<string | null>(null);
  // Single global WebGPU-render toggle lives in the store and is driven from
  // the top-level view bar. When on, panel rendering goes through the unified
  // WebGPU canvas (no per-frame readback); off keeps the legacy PassPanels
  // path with Canvas-2D + per-tile readbacks.
  const useGpuRender = useStore((s) => s.useGpuRender);

  // Live mode is LM-only; the LM-specific fields on ModelMeta are guaranteed
  // present here. Cast through `!` to satisfy the now-optional types.
  const arch: ModelArchitecture | null = session
    ? {
        n_layer: session.model.n_layer!,
        n_head: session.model.n_head!,
        n_embd: session.model.n_embd!,
        block_size: session.model.block_size!,
        vocab_size: session.model.vocab_size!,
      }
    : null;

  // Vocab for decoding sampled token IDs. ir.vocab carries it for char
  // models; for BPE we lazily fetch demo_data/<model>/vocab.json.
  const vocab = ir?.vocab ?? bpeVocab;

  // ---- One-time init: load weights + run prompt-only pass ------------------
  // Designed to survive React StrictMode's double effect invocation: the
  // cleanup of the first run cancels its async chain, but the second run is
  // not blocked by any "already started" guard. Whichever invocation isn't
  // cancelled is the one that actually populates state. Resources allocated
  // by the cancelled run are disposed in the bail branches.
  useEffect(() => {
    if (!session || !currentModel || !arch) return;
    // Skip re-init if we already have the right setup mounted in state.
    if (
      weights?.modelName === currentModel
      && passes.length > 0
      && passes[0].tokenIds.length === session.prompt_tokens.length
      && passes[0].tokenIds.every((t, i) => t === session.prompt_tokens[i])
    ) return;

    let cancelled = false;
    let createdBuffers: PassBuffers | null = null;
    (async () => {
      try {
        if (!isGPUSupported()) throw new Error("WebGPU is not available in this browser");
        setStatus("initializing WebGPU device…");
        await getGPU();
        if (cancelled) return;

        // Wipe prior passes (model changed).
        setPasses((prev) => { prev.forEach((p) => disposePass(p.buffers)); return []; });

        setStatus("uploading weights to GPU…");
        const ws = await loadWeights(currentModel, (done, total, bytes) => {
          if (cancelled) return;
          setStatus(`uploading weights: ${done}/${total} files · ${(bytes / 1024 / 1024).toFixed(1)} MB`);
        });
        if (cancelled) return;
        setWeights(ws);

        // Fetch vocab once per model. Char models have 34 entries; gpt2 has
        // ~50K (~700KB JSON). Cached by the browser.
        if (!ir?.vocab) {
          try {
            const vRes = await fetch(`demo_data/${currentModel}/vocab.json`);
            if (vRes.ok) {
              const v: { vocab: string[] } = await vRes.json();
              if (!cancelled) setBpeVocab(v.vocab);
            }
          } catch { /* non-fatal — chips just show "?" */ }
        }

        setStatus("running first forward pass…");
        const t0 = performance.now();
        const buffers = await forwardOnce(arch, ws, session.prompt_tokens);
        createdBuffers = buffers;
        const dt = performance.now() - t0;

        const pred = await pickArgmaxLast(buffers, arch);
        if (cancelled) { disposePass(buffers); createdBuffers = null; return; }
        const predStr = vocab?.[pred.id] ?? "?";
        const first: LivePass = {
          index: 0,
          tokenIds: session.prompt_tokens,
          buffers,
          predictedId: pred.id,
          predictedStr: predStr,
          predictedProb: pred.prob,
          tileCache: new Map(),
        };
        createdBuffers = null;          // ownership transferred to React state
        setPasses([first]);
        setActiveIdx(0);
        setStatus(`ready · first pass ${dt.toFixed(1)} ms`);
        setError(null);
      } catch (e: unknown) {
        if (cancelled) return;
        setError(e instanceof Error ? e.message : String(e));
        setStatus("");
      }
    })();
    return () => {
      cancelled = true;
      // If we created buffers but never transferred them to state, free them.
      if (createdBuffers) disposePass(createdBuffers);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [session?.prompt, currentModel]);

  // ---- "Next token" --------------------------------------------------------
  const nextToken = useCallback(async () => {
    if (inflightRef.current) return;        // synchronous gate — see ref decl
    if (!arch || !weights || passes.length === 0) return;
    inflightRef.current = true;
    setBusy(true);
    try {
      const last = passes[passes.length - 1];
      const nextIds = last.tokenIds.concat([last.predictedId]).slice(-arch.block_size);
      const t0 = performance.now();
      const buffers = await forwardOnce(arch, weights, nextIds);
      const dt = performance.now() - t0;
      const pred = await pickArgmaxLast(buffers, arch);
      const predStr = vocab?.[pred.id] ?? "?";
      const np: LivePass = {
        index: last.index + 1,
        tokenIds: nextIds,
        buffers,
        predictedId: pred.id,
        predictedStr: predStr,
        predictedProb: pred.prob,
        tileCache: new Map(),
      };
      setPasses((prev) => [...prev, np]);
      setActiveIdx(passes.length); // new last
      setStatus(`pass ${np.index} · ${dt.toFixed(1)} ms`);
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      inflightRef.current = false;
      setBusy(false);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [arch, weights, passes, vocab]);

  // ---- Verify against PyTorch ---------------------------------------------
  const runVerify = useCallback(async () => {
    if (!arch || passes.length === 0 || !currentModel || !session) return;
    setVerify("comparing GPU output to PyTorch JSON…");
    const reports = await verifyAgainstPyTorch(currentModel, 0, passes[0].buffers);
    setVerify(summarizeDiffs(reports));
    // eslint-disable-next-line no-console
    console.log("[live verify]", reports);
  }, [arch, passes, currentModel, session]);

  // ---- Cleanup all passes when component unmounts --------------------------
  // Two things to clean up: (1) the GPU buffers owned by each pass, and (2)
  // any cache entries LiveViewport registered that point to those buffers.
  // Without (2), switching back to flow mode would render against destroyed
  // buffers — the bug where flow/live mode-switch shows nothing until a page
  // reload. Static (cache-owned) entries are left alone so flow's uploads
  // survive the round-trip.
  useEffect(() => () => {
    setPasses((prev) => { prev.forEach((p) => disposePass(p.buffers)); return prev; });
    const model = useStore.getState().currentModel;
    if (model) {
      import("../gpu/tensorCache").then(({ disposeNonOwnedByPrefix }) => {
        disposeNonOwnedByPrefix(`${model}|`);
      }).catch(() => { /* gpu module may not have loaded — fine */ });
    }
  }, []);

  // Keep the global currentStep aligned to the active live pass. This makes
  // the Inspector show live values for the hovered cell (it reads
  // tensorCache with key `${model}|${currentStep}|${id}` — see pushToGlobalCache
  // below for the matching write). Bypasses session.n_steps bounds since
  // live passes can extend beyond the original PyTorch trace.
  useEffect(() => {
    if (passes.length === 0) return;
    useStore.setState({ currentStep: passes[activeIdx]?.index ?? 0 });
  }, [activeIdx, passes]);

  // Publish a compact view of live state + action callbacks to the store so
  // the top-of-page nav row (App.tsx) can render the next-token / passes /
  // status controls in the same slot StepPicker uses for static modes.
  // GPU buffers stay owned here in LiveView; the published `passes` is a
  // plain summary array that's safe for the nav to render from.
  const totalGpuMb = passes.reduce((m, p) => m + p.buffers.totalBytes, 0) / (1024 * 1024);
  const weightMb = weights ? weights.totalBytes / (1024 * 1024) : 0;
  useEffect(() => {
    useStore.getState().setLiveControl({
      passes: passes.map((p) => ({
        index: p.index, predictedStr: p.predictedStr, predictedProb: p.predictedProb,
      })),
      activeIdx,
      busy,
      status,
      weightMb,
      totalGpuMb,
      nextToken,
      runVerify,
      setActiveIdx,
    });
  }, [passes, activeIdx, busy, status, weightMb, totalGpuMb, nextToken, runVerify]);
  useEffect(() => () => useStore.getState().setLiveControl(null), []);

  if (!session || !arch) return null;

  if (error) {
    return (
      <div className="grid h-full place-items-center p-6 text-center">
        <div>
          <div className="mb-2 font-semibold text-red-400">Live mode unavailable</div>
          <div className="font-mono text-xs text-zinc-400">{error}</div>
        </div>
      </div>
    );
  }

  const activePass = passes[activeIdx];

  return (
    <div className="flex h-full flex-col">
      {/* Top control strip + passes strip live in App.tsx nav row 4 — they
          read state from store.liveControl, published by the effect above. */}

      {/* Verify result drawer */}
      {verify && (
        <div className="border-b border-zinc-800 bg-zinc-950/60 px-3 py-2 font-mono text-[10px] text-zinc-300 whitespace-pre-wrap">
          {verify}
        </div>
      )}

      {/* Panels — Canvas-2D path (PassPanels with per-tile readbacks) by
          default, or the WebGPU viewport (zero per-frame readback) when the
          toggle is on. The toggle is *the* "rendering IS computation"
          switch — when on, the same GPU buffers the forward pass writes are
          sampled directly by the render fragment shader. */}
      {/* min-h-0 is essential: without it the flex-1 child grows to fit
          its content (the viewport's contentH for many panels can be tens
          of thousands of px), and the WebGPU canvas would try to allocate
          a texture larger than the device limit. min-h-0 lets it shrink to
          the remaining flex space, so the inner viewport scrolls instead. */}
      <div className={useGpuRender ? "flex-1 min-h-0" : "flex-1 overflow-auto p-3"}>
        {!ir ? (
          <div className="grid h-full place-items-center font-mono text-xs text-zinc-500">no IR</div>
        ) : !activePass ? (
          <div className="grid h-full place-items-center font-mono text-xs text-zinc-500">no live pass yet</div>
        ) : useGpuRender && weights ? (
          <LiveViewport
            weights={weights}
            pass={activePass.buffers}
            passIndex={activePass.index}
          />
        ) : (
          <PassPanels
            ir={ir}
            pass={activePass}
            weights={weights!}
            cellPx={cellPx}
            selectedNodeId={selectedNodeId}
            onSelectNode={selectNode}
            currentModel={currentModel!}
          />
        )}
      </div>
    </div>
  );
}

// -- Helpers -----------------------------------------------------------------

function esc(s: string): string {
  if (!s) return "";
  if (s === "\n") return "↵";
  if (s === " ") return "·";
  return s.startsWith(" ") ? "·" + s.slice(1) : s;
}

async function pickArgmaxLast(buffers: PassBuffers, arch: ModelArchitecture): Promise<{ id: number; prob: number }> {
  const { device } = await getGPU();
  const logits = buffers.byId.get("logits");
  if (!logits) throw new Error("forward pass produced no logits");
  const all = await readBuffer(device, logits.buffer, logits.shape[0] * logits.shape[1]);
  const T = logits.shape[0];
  const V = logits.shape[1];
  const off = (T - 1) * V;
  // softmax for the chosen-prob report (greedy = argmax).
  let maxV = -Infinity, maxI = 0;
  for (let v = 0; v < V; v++) { if (all[off + v] > maxV) { maxV = all[off + v]; maxI = v; } }
  let sum = 0;
  for (let v = 0; v < V; v++) sum += Math.exp(all[off + v] - maxV);
  const prob = 1 / sum;
  return { id: maxI, prob };
}

// -- Panels (ported from FlowView, reads tile data from GPU readbacks) -------

function PassPanels({
  ir, pass, weights, cellPx, selectedNodeId, onSelectNode, currentModel,
}: {
  ir: { nodes: IRNode[]; vocab: string[] | null };
  pass: LivePass;
  weights: WeightSet;
  cellPx: number;
  selectedNodeId: string | null;
  onSelectNode: (id: string) => void;
  currentModel: string;
}) {
  const byId = useMemo(() => {
    const m = new Map<string, IRNode>();
    for (const n of ir.nodes) m.set(n.id, n);
    return m;
  }, [ir]);
  const panels = ir.nodes.filter((n) => n.data_kind !== "weight");

  return (
    <div className="flex flex-col gap-3">
      {panels.map((node, i) => (
        <Panel
          key={node.id}
          index={i}
          node={node}
          byId={byId}
          pass={pass}
          weights={weights}
          cellPx={cellPx}
          isSelected={selectedNodeId === node.id}
          onSelect={onSelectNode}
          currentModel={currentModel}
        />
      ))}
    </div>
  );
}

function Panel({
  index, node, byId, pass, weights, cellPx, isSelected, onSelect, currentModel,
}: {
  index: number;
  node: IRNode;
  byId: Map<string, IRNode>;
  pass: LivePass;
  weights: WeightSet;
  cellPx: number;
  isSelected: boolean;
  onSelect: (id: string) => void;
  currentModel: string;
}) {
  const inputs = node.inputs.map((id) => byId.get(id)).filter((n): n is IRNode => !!n);
  const symbol = OP_SYMBOL[node.type] ?? node.type;

  // Same narrow-selector trick as FlowView: only re-render when THIS panel's
  // output is the cell currently hovered anywhere on the page.
  const hoverOutCoord = useStore((s) =>
    s.hoveredCell?.nodeId === node.id ? `${s.hoveredCell.i},${s.hoveredCell.j}` : null
  );
  const isOutputHovered = hoverOutCoord !== null;

  const inputHighlights = useMemo(() => {
    if (!hoverOutCoord) return new Map<string, HighlightRect[]>();
    const [i, j] = hoverOutCoord.split(",").map(Number);
    return computeContributions(node.type, node, { i, j }, inputs, pass.tokenIds);
  }, [hoverOutCoord, node, inputs, pass.tokenIds]);

  return (
    <section
      className={`rounded-md border p-3 ${
        isSelected ? "border-amber-500/60 bg-amber-500/[0.04]" : "border-zinc-800 bg-zinc-900/30"
      }`}
      onClick={() => onSelect(node.id)}
    >
      <header className="mb-2 flex flex-wrap items-center gap-x-2 gap-y-1">
        <span className="font-mono text-[10px] text-zinc-500">{String(index + 1).padStart(2, "0")}</span>
        <KindChip node={node} />
        <span className="font-mono text-xs text-zinc-100">{node.label}</span>
        <AxesChip node={node} />
        <span className="rounded bg-zinc-800/80 px-2 py-0.5 font-mono text-[10px] text-zinc-300"
              title={node.formula_template}>{node.formula_template}</span>
        <span className="ml-auto font-mono text-[10px] text-emerald-300">live</span>
      </header>
      <div className="flex flex-wrap items-end gap-3">
        {inputs.map((inp, k) => (
          <div key={inp.id} className="flex items-end gap-2">
            <Tile
              node={inp} pass={pass} weights={weights} cellPx={cellPx}
              onSelect={onSelect} currentModel={currentModel}
              highlights={inputHighlights.get(inp.id) ?? null}
            />
            <Operator symbol={k < inputs.length - 1 ? "," : symbol} />
          </div>
        ))}
        {inputs.length > 0 && <Operator symbol="=" />}
        <Tile
          node={node} pass={pass} weights={weights} cellPx={cellPx}
          onSelect={onSelect} currentModel={currentModel}
          highlightOutput
        />
      </div>

      {/* Reserved hint slot — fades content on hover, height stays constant. */}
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
  node, pass, weights, cellPx, onSelect, currentModel,
  highlightOutput = false, highlights = null,
}: {
  node: IRNode;
  pass: LivePass;
  weights: WeightSet;
  cellPx: number;
  onSelect: (id: string) => void;
  currentModel: string;
  highlightOutput?: boolean;
  highlights?: HighlightRect[] | null;
}) {
  const setHoveredCell = useStore((s) => s.setHoveredCell);

  // Stable hover handler — see FlowView for the same useCallback rationale.
  const handleHover = useCallback(
    (c: { i: number; j: number } | null) => {
      setHoveredCell(c ? { nodeId: node.id, i: c.i, j: c.j } : null);
    },
    [node.id, setHoveredCell],
  );

  // Mirror highlight: same cell across panels.
  const mirrorCoord = useStore((s) =>
    s.hoveredCell?.nodeId === node.id ? `${s.hoveredCell.i},${s.hoveredCell.j}` : null
  );

  const isWeight = node.data_kind === "weight";
  const [rows, cols] = node.shape as [number, number];
  const labelLeaf = node.id.split(".").slice(-1)[0];
  // Respect the IR's "skipped" flag — these are tensors the static viewer
  // declined to ship as JSON because of max_tensor_cells. In live mode the
  // GPU has the actual data, but reading back e.g. wte (147 MB) freezes the
  // page when many such tiles render at once. Show the same dashed
  // placeholder static modes use.
  const isSkipped = !!node.skipped;
  const tensor = useTensorReadback(node, pass, weights, currentModel, isSkipped);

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
        title={`${node.id}  [${rows}×${cols}]`}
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
          <div className="bg-zinc-900/40" style={{
            width: Math.min(cols * cellPx, SKIP_MAX_PX * 2),
            height: Math.min(rows * cellPx, SKIP_MAX_PX * 2),
          }} />
        )}
      </div>
      <div className="font-mono text-[9px] leading-tight">
        <span className={isWeight ? "text-emerald-300" : "text-zinc-300"}>{labelLeaf}</span>
        <span className="ml-1 text-zinc-600">[{rows}×{cols}]</span>
      </div>
    </div>
  );
}

/** Lazily reads the tile's tensor from GPU on first render, caches in the
 * pass-level tileCache so subsequent tile renders are instant. Also pushes
 * the data into the global tensorCache so the right-side Inspector can
 * render the live value when the user hovers over a cell.
 *
 * `skip` short-circuits the readback for tensors marked "skipped" in the IR
 * (typically huge weights like wte / Wfc / Wproj that exceed
 * max_tensor_cells). The data still exists on GPU for compute, but reading
 * back hundreds of MB across many tiles freezes the browser. */
function useTensorReadback(
  node: IRNode,
  pass: LivePass,
  weights: WeightSet,
  currentModel: string,
  skip = false,
): { shape: [number, number]; data: (number | null)[] } | null {
  const [data, setData] = useState<{ shape: [number, number]; data: (number | null)[] } | null>(null);

  useEffect(() => {
    if (skip) { setData(null); return; }
    let cancelled = false;
    (async () => {
      const cached = pass.tileCache.get(node.id);
      if (cached) {
        const packedData = packed(node.shape as [number, number], cached);
        setData(packedData);
        pushToGlobalCache(currentModel, pass.index, node, packedData);
        return;
      }
      let buf: GPUBuffer | undefined;
      let shape: [number, number] | undefined;
      if (node.data_kind === "weight") {
        const w = weights.byId.get(node.id);
        if (w) { buf = w.buffer; shape = w.shape as [number, number]; }
      } else {
        const a = pass.buffers.byId.get(node.id);
        if (a) { buf = a.buffer; shape = a.shape; }
      }
      if (!buf || !shape) { setData(null); return; }
      const { device } = await getGPU();
      const arr = await readBuffer(device, buf, shape[0] * shape[1]);
      if (cancelled) return;
      pass.tileCache.set(node.id, arr);
      const packedData = packed(shape, arr);
      setData(packedData);
      pushToGlobalCache(currentModel, pass.index, node, packedData);
    })();
    return () => { cancelled = true; };
  }, [node.id, pass, weights, currentModel, skip]);

  return data;
}

function packed(shape: [number, number], arr: Float32Array): { shape: [number, number]; data: (number | null)[] } {
  // MatrixHeatmap expects (number | null)[] where null means "masked".
  // Map true -inf, NaN, AND the WGSL causal-mask sentinel (-3.4e38 / -FLT_MAX
  // territory) all to null so they don't pollute the colormap absMax.
  const data: (number | null)[] = new Array(arr.length);
  for (let i = 0; i < arr.length; i++) {
    const v = arr[i];
    data[i] = Number.isFinite(v) && v > -1e30 ? v : null;
  }
  return { shape, data };
}
