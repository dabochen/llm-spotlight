import { useEffect, useState } from "react";
import { useStore } from "./state/store";
import { ModelTree } from "./components/ModelTree";
import { Timeline } from "./components/Timeline";
import { Inspector } from "./components/Inspector";
import { MatrixHeatmap } from "./components/MatrixHeatmap";
import { PromptBox } from "./components/PromptBox";
import { DiffusionControls } from "./components/DiffusionControls";
import { StepPicker } from "./components/StepPicker";
import { FlowView } from "./components/FlowView";
import { LiveView } from "./components/LiveView";
import { LiveDiTView } from "./components/LiveDiTView";
import { ModelSelector, ConfigStrip } from "./components/ModelSelector";
import { isGPUSupported } from "./gpu/device";
import { inferScheme } from "./util/attention";
import { AxesChip, KindChip } from "./components/NodeChips";
import { SingleTileViewport } from "./gpu/viewport/SingleTileViewport";
import { FlowViewport } from "./gpu/viewport/FlowViewport";
import type { Tensor2D } from "./ir/types";

function escChar(s: string): string {
  if (!s) return "";
  if (s === "\n") return "\\n";
  if (s === " ") return "·";
  // BPE tokens often start with a leading space (" the", " king"). Show that
  // explicitly with a bullet and keep the rest of the token visible.
  let out = s.startsWith(" ") ? "·" + s.slice(1) : s;
  return out.replace(/\n/g, "\\n");
}

type Mode = "single" | "flow" | "live";

/** Renders an "image" data_kind node (e.g. the VAE-decoded final RGB
 * image for diffusion). The IR node's `data_ref` is relative to the
 * step directory (e.g. "../final.png" → resolves to demo_data/<model>/final.png).
 * We render it inline with a brief explanation of how it's derived from
 * the previous tensor in the chain. */
function ImageNodeView({ node }: { node: import("./ir/types").IRNode }) {
  const currentModel = useStore((s) => s.currentModel);
  const currentStep = useStore((s) => s.currentStep);
  const session = useStore((s) => s.session);
  if (!currentModel || !node.data_ref) return null;
  // data_ref is relative to step_<step>/ — resolve via simple join.
  // Append ?v=<elapsed_seconds> as a cache-buster so the browser doesn't
  // serve the previous run's PNG when the user regenerates (the file path
  // is stable but the content changes — without this, `<img src>` skips
  // the network request and shows stale data).
  const ver = session?.elapsed_seconds ?? 0;
  const url = `demo_data/${currentModel}/step_${currentStep}/${node.data_ref}?v=${ver}`;
  const inputId = node.inputs[0];
  return (
    <div className="flex h-full flex-col">
      <div className="flex flex-wrap items-center gap-x-2 gap-y-1 border-b border-zinc-800 px-3 py-1.5">
        <KindChip node={node} />
        <span className="font-mono text-xs text-zinc-100">{node.label}</span>
        <AxesChip node={node} />
        <span className="font-mono text-[10px] text-zinc-500">{node.id}</span>
        <span className="ml-auto rounded border border-emerald-500/40 bg-emerald-500/10 px-2 py-0.5 font-mono text-[10px] text-emerald-200">
          PNG · {node.shape.join("×")}
        </span>
      </div>
      <div className="flex flex-1 flex-col items-center justify-center gap-3 overflow-auto p-6">
        <img
          src={url}
          alt={node.label}
          className="max-h-[70%] max-w-[70%] rounded border border-zinc-700 bg-zinc-900 shadow-lg"
          style={{ imageRendering: "pixelated" }}
        />
        <div className="max-w-2xl space-y-2 text-center">
          <div className="font-mono text-[11px] text-zinc-300">{node.formula_template}</div>
          {inputId && (
            <div className="text-[11px] text-zinc-500">
              derived from <code className="rounded bg-zinc-900 px-1 font-mono text-zinc-300">{inputId}</code>
              {" "}— the final-step latent before VAE decoding
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

/** Live-mode equivalent of StepPicker — sits in nav row 4 when viewMode is
 * "live". Reads its data + callbacks from store.liveControl, which is
 * published by LiveView in the main pane. When LiveView isn't mounted yet
 * (initial page load before mode switch), the bar renders an empty slot to
 * preserve layout height. */
function LiveControlBar() {
  const lc = useStore((s) => s.liveControl);
  if (!lc) {
    return <div className="col-span-3 border-b border-zinc-800 bg-zinc-900/60 px-3 py-2 text-[11px] text-zinc-600">live: initializing…</div>;
  }
  return (
    <div className="col-span-3 flex flex-wrap items-center gap-2 border-b border-zinc-800 bg-zinc-900/60 px-3 py-2 text-xs">
      <button
        onClick={lc.nextToken}
        disabled={lc.busy || lc.passes.length === 0}
        className="rounded border border-amber-500 bg-amber-500/10 px-3 py-1 font-medium text-amber-200 hover:bg-amber-500/20 disabled:opacity-40"
      >
        {lc.busy ? "…" : "▶ next token"}
      </button>
      <button
        onClick={lc.runVerify}
        disabled={lc.passes.length === 0}
        className="rounded border border-zinc-700 px-2 py-1 text-zinc-300 hover:border-zinc-500 hover:text-zinc-100 disabled:opacity-40"
        title="Compare GPU outputs of pass 0 against the PyTorch JSON trace cell-by-cell"
      >
        verify vs pytorch
      </button>
      {lc.passes.length > 0 && (
        <div className="flex flex-wrap items-center gap-1">
          <span className="text-[10px] uppercase tracking-wide text-zinc-500">passes</span>
          {lc.passes.map((p, i) => (
            <button
              key={p.index}
              onClick={() => lc.setActiveIdx(i)}
              className={`rounded px-2 py-0.5 font-mono text-[11px] ${
                i === lc.activeIdx ? "bg-amber-500 text-zinc-900" : "bg-amber-500/15 text-amber-200 hover:bg-amber-500/30"
              }`}
              title={`predicted "${escChar(p.predictedStr)}" p=${p.predictedProb.toFixed(3)}`}
            >
              {p.index === 0 ? "init" : `+${escChar(p.predictedStr)}`}
            </button>
          ))}
        </div>
      )}
      <span className="font-mono text-[11px] text-zinc-500">
        weights {lc.weightMb.toFixed(2)} MB · activations {lc.totalGpuMb.toFixed(2)} MB on GPU
      </span>
      <span className="ml-auto font-mono text-[11px] text-zinc-500">{lc.status}</span>
    </div>
  );
}

/** Full-page CTA shown when the user picks a model whose demo_data isn't on
 * disk yet (the gpt2_small "fresh clone" case). Keeps the model dropdown
 * accessible so the user can switch back to a loaded model without a refresh. */
function NeedsDownloadScreen({ model }: { model: ReturnType<typeof useStore.getState>["models"][number] }) {
  const fetchModel = useStore((s) => s.fetchModel);
  const fetchingModel = useStore((s) => s.fetchingModel);
  const generating = useStore((s) => s.generating);
  const generateDiffusion = useStore((s) => s.generateDiffusion);
  const sessionError = useStore((s) => s.sessionError);
  const isFetchingThis = fetchingModel === model.name;
  // Rough estimate: ckpt + serialized tensors per model.
  const sizeHint =
    model.name === "gpt2_small" ? "~600 MB" :
    model.name === "dit_xl_2" ? "~2.8 GB (DiT ckpt + SD VAE)" : "";

  // Three distinct states this screen handles:
  //   1. has_ckpt=false               → big "Download" button (fetches ckpt + runs a sample session)
  //   2. has_ckpt=true,  has_session=false → "Generate sample" button (run inference now)
  //   3. fetchingModel===this.name    → spinner / disabled
  const ckptReady = !!model.has_ckpt;
  const isDiT = model.kind === "diffusion";
  const isWorking = !!fetchingModel || generating;

  return (
    <div className="grid h-full place-items-center p-6 text-center">
      <div className="max-w-md space-y-4">
        <div>
          <div className="mb-1 font-semibold text-zinc-100">{model.display_name}</div>
          <div className="font-mono text-xs text-zinc-500">
            {model.name} · {ckptReady ? "weights downloaded" : "not downloaded yet"}
          </div>
        </div>

        {ckptReady && isDiT ? (
          <>
            <div className="rounded border border-emerald-500/30 bg-emerald-500/[0.04] p-3 text-left text-xs text-zinc-300">
              <div className="mb-1 font-semibold text-emerald-300">Weights ready ✓</div>
              <div>
                The DiT-XL/2 checkpoint (2.7 GB) is on disk and verified
                loadable. Click below to run a 50-step DDPM denoise
                (~20–30 s on CPU) — the trace and final image will be
                captured for visualization.
              </div>
            </div>
          </>
        ) : ckptReady ? (
          <p className="text-sm text-zinc-400">
            Weights are on disk but no sample session has been generated yet.
            Click below to generate one.
          </p>
        ) : (
          <p className="text-sm text-zinc-400">
            This model's weights and demo data aren't bundled with the repo
            {sizeHint && <> ({sizeHint})</>}. Download once and the rest of the
            UI works normally — switching between modes, generating new tokens,
            inspecting tensors, etc.
          </p>
        )}

        {/* Action button.
              - DiT + ckpt ready (no session): trigger generateDiffusion with
                a default class. /api/generate dispatches on model.kind.
              - Otherwise (no ckpt, or LM model needing a session):
                fetchModel runs the download + default-prompt session. */}
        {ckptReady && isDiT ? (
          <button
            onClick={() => generateDiffusion(207, 50, 0)}
            disabled={isWorking}
            className="rounded border border-amber-500 bg-amber-500/10 px-4 py-2 text-sm font-medium text-amber-200 hover:bg-amber-500/20 disabled:opacity-50"
          >
            {generating ? "Denoising… (this takes ~25 s on CPU)" : "Generate sample (class 207, 50 steps)"}
          </button>
        ) : (
          <button
            onClick={() => fetchModel(model.name)}
            disabled={isWorking}
            className="rounded border border-amber-500 bg-amber-500/10 px-4 py-2 text-sm font-medium text-amber-200 hover:bg-amber-500/20 disabled:opacity-50"
          >
            {isFetchingThis
              ? "Working…"
              : ckptReady
                ? `Generate sample for ${model.display_name}`
                : `Download ${model.display_name}${sizeHint ? ` (${sizeHint})` : ""}`}
          </button>
        )}

        {sessionError && (
          <div className="font-mono text-[11px] text-red-400">error: {sessionError}</div>
        )}

        <div className="flex items-center justify-center gap-2 pt-2 text-[11px] text-zinc-600">
          <span>switch model:</span>
          <ModelSelector />
        </div>
      </div>
    </div>
  );
}

function ViewSwitcher({
  mode, onChange, liveTokenizer, modelKind,
}: { mode: Mode; onChange: (m: Mode) => void; liveTokenizer: string | null; modelKind: "lm" | "diffusion" }) {
  const liveOk = isGPUSupported();
  // Live mode supports both kinds now:
  //   - LM: autoregressive next-token forward pass (existing).
  //   - Diffusion: iterative DDPM denoising via DiT WGSL kernels (Phase 3,
  //     under construction — the LiveDiTView shows a progress placeholder
  //     while individual kernels are being landed).
  const liveDisabledReason = !liveOk
    ? "WebGPU not available — try a recent Chrome / Edge / Firefox Nightly"
    : "";
  // Tokenizer + modelKind no longer gate live mode — both char/gpt2 BPE
  // and DiT diffusion live paths exist now. Kept the params for future
  // mode-specific hints (e.g. "DiT live runs ~30s per denoise step").
  void liveTokenizer;
  void modelKind;

  const Btn = ({ value, label, disabled = false, title = "" }: {
    value: Mode; label: string; disabled?: boolean; title?: string
  }) => (
    <button
      onClick={() => !disabled && onChange(value)}
      disabled={disabled}
      title={title}
      className={`px-2 py-1 text-xs ${
        mode === value
          ? "bg-amber-500/20 text-amber-200"
          : disabled
            ? "text-zinc-600 cursor-not-allowed"
            : "text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200"
      }`}
    >
      {label}
    </button>
  );
  return (
    <div className="flex overflow-hidden rounded border border-zinc-700">
      <Btn value="single" label="single" />
      <Btn value="flow" label="flow" />
      <Btn value="live" label="live" disabled={!liveOk} title={liveDisabledReason} />
    </div>
  );
}

export default function App() {
  const session = useStore((s) => s.session);
  const sessionError = useStore((s) => s.sessionError);
  const modelsError = useStore((s) => s.modelsError);
  const ir = useStore((s) => s.ir);
  const irError = useStore((s) => s.irError);
  const bootstrap = useStore((s) => s.bootstrap);
  const selectedNodeId = useStore((s) => s.selectedNodeId);
  const selectedCell = useStore((s) => s.selectedCell);
  const selectCell = useStore((s) => s.selectCell);
  const ensureTensor = useStore((s) => s.ensureTensor);
  const currentStep = useStore((s) => s.currentStep);
  const viewMode = useStore((s) => s.viewMode);
  const setViewMode = useStore((s) => s.setViewMode);
  const flowCellPx = useStore((s) => s.flowCellPx);
  const setFlowCellPx = useStore((s) => s.setFlowCellPx);
  const loadingAtlas = useStore((s) => s.loadingAtlas);
  const storedUseGpuRender = useStore((s) => s.useGpuRender);
  const setUseGpuRender = useStore((s) => s.setUseGpuRender);
  // Force WebGPU render ON for diffusion sessions. The Canvas-2D path's
  // per-cell highlight overlays struggle with DiT's huge 256×1152 tiles
  // (stack of HTML canvases vs single shared GPU canvas), and the WebGPU
  // contribution overlay is much sharper at this scale. The toggle is
  // hidden when in DiT mode so the user can't accidentally fall back.
  const sessionKind = session?.kind ?? session?.model.kind ?? "lm";
  const isDiffusion = sessionKind === "diffusion";
  const useGpuRender = isDiffusion ? true : storedUseGpuRender;

  const [tensor, setTensor] = useState<Tensor2D | null>(null);
  const [loading, setLoading] = useState(false);

  const isLoading = loading || loadingAtlas;

  useEffect(() => { bootstrap(); }, [bootstrap]);

  // ←/→ arrow keys move between generation steps. Don't hijack arrows when the
  // user is typing into the prompt box (or any input/textarea/contenteditable).
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
      const t = e.target as HTMLElement | null;
      if (t) {
        const tag = t.tagName;
        if (tag === "INPUT" || tag === "TEXTAREA" || t.isContentEditable) return;
      }
      const s = useStore.getState();
      if (!s.session) return;
      // Live mode owns its own pass navigation; don't let the static chip
      // strip's arrow handler stomp on its currentStep.
      if (s.viewMode === "live") return;
      const next = s.currentStep + (e.key === "ArrowRight" ? 1 : -1);
      if (next >= 0 && next < s.session.n_steps) {
        e.preventDefault();
        s.setStep(next);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const node = ir?.nodes.find((n) => n.id === selectedNodeId) ?? null;

  useEffect(() => {
    let cancelled = false;
    if (!node) { setTensor(null); return; }
    if (!node.data_ref) { setTensor(null); setLoading(false); return; }
    setLoading(true);
    ensureTensor(node)
      .then((t) => { if (!cancelled) setTensor(t); })
      .catch(() => { if (!cancelled) setTensor(null); })
      .finally(() => { if (!cancelled) setLoading(false); });
    return () => { cancelled = true; };
  }, [node, ensureTensor, currentStep]);

  if (modelsError) {
    return (
      <div className="grid h-full place-items-center p-6 text-center">
        <div>
          <div className="mb-2 font-semibold text-red-400">Failed to load model registry</div>
          <div className="font-mono text-xs text-zinc-400">{modelsError}</div>
          <div className="mt-3 text-xs text-zinc-500">
            Start the server: <code className="rounded bg-zinc-900 px-1">python3 v1/exporter/server.py</code>
          </div>
        </div>
      </div>
    );
  }

  if (!session) {
    // Two no-session cases worth distinguishing:
    //   1. Selected model has no demo_data on disk → render the download
    //      CTA. NeedsDownloadScreen surfaces sessionError inline so a fetch
    //      failure doesn't replace the whole UI with a generic error
    //      screen — the user can retry from the same screen they started.
    //   2. Genuinely-broken session for a model that *should* have one
    //      (server down, malformed JSON, etc.) → fall through to the
    //      legacy error screen below.
    const selectedModel = useStore.getState().models.find((m) => m.name === useStore.getState().currentModel);
    if (selectedModel && selectedModel.has_session === false) {
      return <NeedsDownloadScreen model={selectedModel} />;
    }
    if (sessionError) {
      return (
        <div className="grid h-full place-items-center p-6 text-center">
          <div>
            <div className="mb-2 font-semibold text-red-400">No session for this model</div>
            <div className="font-mono text-xs text-zinc-400">{sessionError}</div>
            <div className="mt-3 text-xs text-zinc-500">
              Generate one: type a prompt above and click <span className="text-amber-300">generate</span>,
              or run <code className="rounded bg-zinc-900 px-1">python3 v1/exporter/generate.py --model &lt;name&gt; --prompt "..." --n 20</code>
            </div>
          </div>
        </div>
      );
    }
    return <div className="grid h-full place-items-center text-zinc-500">Loading…</div>;
  }

  const lastTopK = session.steps[currentStep]?.top_k;

  return (
    <div className="grid h-full grid-rows-[auto_auto_auto_auto_1fr_auto]" style={{ gridTemplateColumns: "160px 1fr 320px" }}>
      {/* Row 1 — Identity + session controls.
          Title on the left; model picker and prompt-generation form on the
          right. This is the "what session am I running" row — model identity
          + the controls that produce a new session live together. */}
      <header className="col-span-3 flex flex-wrap items-center justify-between gap-x-4 gap-y-2 border-b border-zinc-800 bg-zinc-900 px-3 py-2">
        <div className="flex items-baseline gap-3">
          <span className="font-semibold tracking-tight">LLM Spotlight</span>
          <span className="text-xs text-zinc-500">v1</span>
          <span
            className={`inline-block w-[80px] font-mono text-[11px] text-amber-400 transition-opacity ${
              isLoading ? "opacity-100" : "opacity-0"
            }`}
            aria-hidden={!isLoading}
          >
            loading…
          </span>
        </div>
        <div className="flex flex-wrap items-center gap-3">
          <ModelSelector />
          {/* PromptBox is LM-shaped (prompt + n + temperature + top-k).
              For diffusion models swap in a class-label / step / seed bar
              that drives the parallel /api/generate code path. */}
          {(session?.kind ?? session?.model.kind ?? "lm") === "diffusion"
            ? <DiffusionControls />
            : <PromptBox />}
        </div>
      </header>

      {/* Row 2 — Read-only model metadata for the model loaded above. */}
      <div className="col-span-3">
        <ConfigStrip />
      </div>

      {/* Row 3 — View bar: how the model is being rendered.
          ViewSwitcher + a single global WebGPU-render toggle (one button
          replaces the prior three duplicates in single/flow/live) + any
          per-mode controls (cell-size for flow). Kept slim so it doesn't
          steal vertical space from the main viewport. */}
      <div className="col-span-3 flex flex-wrap items-center gap-3 border-b border-zinc-800 bg-zinc-900/40 px-3 py-1.5">
        <ViewSwitcher
          mode={viewMode}
          onChange={setViewMode}
          liveTokenizer={session?.model.tokenizer ?? null}
          modelKind={session?.kind ?? session?.model.kind ?? "lm"}
        />
        {/* Toggle hidden for diffusion models — WebGPU is forced on there
            (see useGpuRender derivation above). The Canvas-2D path doesn't
            scale well to DiT's 256×1152 tiles. */}
        {isGPUSupported() && !isDiffusion && (
          <button
            onClick={() => setUseGpuRender(!storedUseGpuRender)}
            className={`rounded border px-2 py-0.5 font-mono text-[10px] ${
              storedUseGpuRender
                ? "border-emerald-500/60 bg-emerald-500/10 text-emerald-200"
                : "border-zinc-700 text-zinc-400 hover:border-zinc-500 hover:text-zinc-200"
            }`}
            title="Render via the WebGPU viewport instead of Canvas-2D tiles. Applies to single, flow, and live modes."
          >
            {storedUseGpuRender ? "WebGPU render ON" : "WebGPU render OFF"}
          </button>
        )}
        {isDiffusion && (
          <span
            className="rounded border border-emerald-500/40 bg-emerald-500/10 px-2 py-0.5 font-mono text-[10px] text-emerald-200"
            title="Diffusion sessions force WebGPU rendering — Canvas-2D doesn't scale to DiT's large per-patch tiles."
          >
            WebGPU render ON (diffusion)
          </span>
        )}
        {viewMode === "flow" && (
          <label className="flex items-center gap-1 text-[11px] text-zinc-500">
            cell
            <input
              type="range"
              min={2}
              max={16}
              value={flowCellPx}
              onChange={(e) => setFlowCellPx(Number(e.target.value))}
              className="h-1 w-24 accent-amber-500"
            />
            <span className="font-mono text-zinc-400">{flowCellPx}px</span>
          </label>
        )}
        {/* GPT-2's tensors span a wide range of shapes (token_ids: T×1 vs
            wte: 50K×768), so panel rows have a lot of empty canvas around
            the smaller tiles. Surface this once with an inline hint so the
            user knows scrolling is expected, not a render bug. */}
        {session?.model.name === "gpt2_small" && (viewMode === "flow" || viewMode === "live") && (
          <span
            className="ml-auto cursor-help rounded border border-amber-500/40 bg-amber-500/10 px-2 py-0.5 font-mono text-[10px] text-amber-200"
            title={
              "GPT-2's tensors vary widely in shape — small tiles (e.g. token_ids T×1) "
              + "sit next to large ones (e.g. wte 50,257×768), so much of the canvas appears "
              + "empty (dark) between panels. Scroll horizontally and vertically to navigate "
              + "between matrices."
            }
          >
            ⓘ large tensors — scroll to navigate
          </span>
        )}
      </div>

      {/* Row 4 — Generation-step navigation.
          Three branches:
            1. Static (single, flow) modes — StepPicker (token chips for
               LM, denoising slider for diffusion via DenoisingStepNav).
            2. LM live mode — LiveControlBar (next-token button +
               per-pass chip strip + status), sourced from store.liveControl
               that LiveView publishes to.
            3. Diffusion live mode — same DenoisingStepNav as static, since
               the live DiT orchestrator (Phase 3) will eventually share
               step state with the static path. */}
      {viewMode !== "live" || isDiffusion ? (
        <div className="col-span-3 border-b border-zinc-800 bg-zinc-900/60 px-3 py-2">
          <StepPicker />
        </div>
      ) : (
        <LiveControlBar />
      )}

      <aside className="row-start-5 border-r border-zinc-800 bg-zinc-950 overflow-hidden">
        <ModelTree />
      </aside>

      <main className="row-start-5 bg-zinc-950 relative overflow-hidden">
        {viewMode === "flow" ? (
          useGpuRender ? <FlowViewport /> : <FlowView />
        ) : viewMode === "live" ? (
          isDiffusion ? <LiveDiTView /> : <LiveView />
        ) : (
          <>
            {irError && (
              <div className="absolute inset-0 grid place-items-center text-center text-xs text-red-400">
                <div>{irError}</div>
              </div>
            )}
            {/* Image nodes (e.g. the diffusion final.png) bypass the
                tensor-rendering path entirely — we just <img> the file. */}
            {!irError && node && node.data_kind === "image" && node.data_ref ? (
              <ImageNodeView node={node} />
            ) :
            /* Branch for tensors the static trace skipped (data_ref null).
                The Canvas-2D path can't show them — there's no JSON to read.
                But the WebGPU path CAN render weights even when skipped, by
                fetching the .bin directly into a GPUBuffer (the fragment
                shader only touches visible pixels, so a 50K×768 wte is fine).
                So we only short-circuit to "tensor not stored" when EITHER
                WebGPU is off OR the node is an activation. */
            !irError && node && node.data_ref === null
                && !(useGpuRender && node.data_kind === "weight") ? (
              <div className="grid h-full place-items-center p-6 text-center">
                <div className="max-w-md">
                  <div className="mb-2 font-mono text-sm text-amber-300">tensor not stored</div>
                  <div className="font-mono text-xs text-zinc-400">{node.skipped ?? "unavailable"}</div>
                  <div className="mt-3 text-[11px] text-zinc-500">
                    For large models the trace policy in this model's config.json caps tensor
                    storage. The shape and formula are still available in the right panel.
                    {node.data_kind === "weight" && " Toggle WebGPU render on to load this weight directly into a GPU buffer."}
                  </div>
                </div>
              </div>
            ) : !irError && node && (tensor || (useGpuRender && node.data_kind === "weight")) ? (
              <div className="flex h-full flex-col">
                <div className="flex flex-wrap items-center gap-x-2 gap-y-1 border-b border-zinc-800 px-3 py-1.5">
                  <KindChip node={node} />
                  <span className="font-mono text-xs text-zinc-100">{node.label}</span>
                  <AxesChip node={node} />
                  <span className="font-mono text-[10px] text-zinc-500">{node.id}</span>
                </div>
                <div className="flex-1 min-h-0">
                  {useGpuRender ? (
                    // Remount on step or node change — same pattern the
                    // Canvas-2D path uses below. Forces a clean async upload
                    // cycle (fresh GPUBuffer, fresh bind groups) instead of
                    // racing the existing buffer's destroy/replace dance.
                    // Without this, switching tokens left the prior step's
                    // data on screen until WebGPU was toggled off/on.
                    <SingleTileViewport
                      key={`${currentStep}|${node.id}`}
                      node={node}
                      tensor={tensor}
                    />
                  ) : tensor ? (
                    <MatrixHeatmap
                      key={`${currentStep}|${node.id}`}
                      tensor={tensor}
                      rowAxis={node.axes[0]}
                      colAxis={node.axes[1]}
                      selectedCell={selectedCell}
                      onSelectCell={selectCell}
                      scheme={inferScheme(node)}
                    />
                  ) : null}
                </div>
              </div>
            ) : !irError && (
              <div className="grid h-full place-items-center text-zinc-500">
                {node ? "Loading tensor…" : "Select a node from the tree or timeline."}
              </div>
            )}
            {lastTopK && node?.id === "logits" && (
              <div className="pointer-events-none absolute bottom-1 left-3 font-mono text-[10px] text-zinc-500">
                top-5: {lastTopK.map((p, i) => (
                  <span key={i} className="ml-2">
                    <span className="text-zinc-300">"{escChar(p.token_str)}"</span>{" "}
                    <span className="text-zinc-600">{p.prob.toFixed(2)}</span>
                  </span>
                ))}
              </div>
            )}
          </>
        )}
      </main>

      <aside className="row-start-5 border-l border-zinc-800 bg-zinc-950 overflow-hidden">
        {node && <Inspector node={node} tensor={tensor} />}
      </aside>

      {/* row-start-6 is load-bearing: in live mode the StepPicker (row 4) is
          conditionally hidden, leaving an empty `auto` track. Without an
          explicit row-start, the col-span-3 footer would auto-flow into that
          empty slot and Timeline would render at the top of the page instead
          of below the main grid. Pinning to row 6 keeps the footer anchored
          regardless of which optional rows are present. */}
      <footer className="col-span-3 row-start-6 border-t border-zinc-800 bg-zinc-900">
        <Timeline />
      </footer>
    </div>
  );
}
