import { create } from "zustand";
import type {
  IR, IRNode, ModelMeta, ModelsManifest, Session, Tensor2D, TensorPayload,
} from "../ir/types";

interface SelectedCell { i: number; j: number }
interface HoveredCell { nodeId: string; i: number; j: number }
export type ViewMode = "single" | "flow" | "live";

/** Live-mode summary registered by LiveView so the top-of-page nav row can
 * render the next-token / passes / status controls in the same slot the
 * StepPicker occupies for static modes. LiveView still owns all the GPU
 * state — this is just a UI pump. Cleared when LiveView unmounts. */
export interface LiveControl {
  passes: { index: number; predictedStr: string; predictedProb: number }[];
  activeIdx: number;
  busy: boolean;
  status: string;
  weightMb: number;
  totalGpuMb: number;
  nextToken: () => void;
  runVerify: () => void;
  setActiveIdx: (i: number) => void;
}

interface State {
  // Model registry
  models: ModelMeta[];
  currentModel: string | null;
  modelsError: string | null;

  // Session for current model
  session: Session | null;
  sessionError: string | null;
  generating: boolean;

  // Per-step trace navigation
  currentStep: number;
  ir: IR | null;
  irError: string | null;
  // IRs for every step. Lazy: loaded by ensureAllStepIRs() (used by flow view).
  allStepIRs: Record<number, IR>;
  selectedNodeId: string | null;
  selectedCell: SelectedCell | null;
  // Global hover state — set by any tile, read by all tiles (cross-panel
  // mirroring), the Panel (within-panel contribution highlighting), and the
  // Inspector (live cell value readout).
  hoveredCell: HoveredCell | null;

  // View
  viewMode: ViewMode;
  atlasCellPx: number;
  flowCellPx: number;          // separate cell-size for flow view (rows are very wide)
  /** Single global toggle for the WebGPU render pipeline. Applies to all
   * three view modes (single, flow, live). Lifted out of per-component state
   * so the nav has one canonical control instead of three separate buttons. */
  useGpuRender: boolean;
  /** Published by LiveView on mount; null when LiveView isn't mounted. */
  liveControl: LiveControl | null;

  // tensorCache key: weights = `${model}|w|${id}`, activations = `${model}|${step}|${id}`.
  tensorCache: Record<string, Tensor2D>;
  loadingTensor: string | null;
  loadingAtlas: boolean;
  loadingFlow: boolean;

  // Actions
  bootstrap: () => Promise<void>;
  setModel: (name: string) => Promise<void>;
  setStep: (idx: number) => Promise<void>;
  generate: (prompt: string, n: number, temperature?: number, topK?: number | null) => Promise<void>;
  /** Diffusion-mode equivalent of generate. Posts {class_label, num_steps,
   * seed} to /api/generate (server dispatches on model.kind). Reuses the
   * same generating/sessionError state as the LM path. */
  generateDiffusion: (classLabel: number, numSteps?: number, seed?: number) => Promise<void>;
  /** One-shot: download a model's weights + export a default session, so it
   * has demo data to render. Used by the "Download model" button when the
   * selected model has no demo_data on disk (e.g. fresh clone + gpt2_small). */
  fetchModel: (name: string) => Promise<void>;
  /** True while a fetchModel call is in-flight. UI uses this to show a
   * spinner / disable the download button. */
  fetchingModel: string | null;
  selectNode: (id: string) => void;
  selectCell: (cell: SelectedCell | null) => void;
  setHoveredCell: (c: HoveredCell | null) => void;
  ensureTensor: (node: IRNode) => Promise<Tensor2D>;
  setViewMode: (mode: ViewMode) => void;
  setAtlasCellPx: (px: number) => void;
  setFlowCellPx: (px: number) => void;
  setUseGpuRender: (v: boolean) => void;
  setLiveControl: (c: LiveControl | null) => void;
  preloadAllTensors: () => Promise<void>;
  ensureAllStepIRs: () => Promise<void>;
  preloadAllStepsTensors: () => Promise<void>;
}

const DATA_BASE = "demo_data";

async function fetchModels(): Promise<ModelsManifest> {
  // Prefer the live server (knows everything in v1/models/, even without sessions).
  try {
    const res = await fetch("/api/models");
    if (res.ok) return res.json();
  } catch {}
  // Fallback: static manifest written by generate.py last time it ran.
  const res2 = await fetch(`${DATA_BASE}/_models.json`);
  if (!res2.ok) throw new Error(`no model registry available (HTTP ${res2.status})`);
  return res2.json();
}

async function fetchSession(model: string): Promise<Session> {
  const res = await fetch(`${DATA_BASE}/${model}/session.json`);
  if (!res.ok) throw new Error(`session for "${model}" not found (HTTP ${res.status}). Generate one first.`);
  return res.json();
}

async function fetchIR(model: string, stepIdx: number): Promise<IR> {
  const res = await fetch(`${DATA_BASE}/${model}/step_${stepIdx}/model_ir.json`);
  if (!res.ok) throw new Error(`step_${stepIdx}/model_ir.json: HTTP ${res.status}`);
  return res.json();
}

export const useStore = create<State>((set, get) => ({
  models: [],
  currentModel: null,
  modelsError: null,

  session: null,
  sessionError: null,
  generating: false,
  fetchingModel: null,

  currentStep: 0,
  ir: null,
  irError: null,
  allStepIRs: {},
  selectedNodeId: null,
  selectedCell: null,
  hoveredCell: null,

  viewMode: "single",
  atlasCellPx: 2,
  flowCellPx: 4,
  useGpuRender: false,
  liveControl: null,

  tensorCache: {},
  loadingTensor: null,
  loadingAtlas: false,
  loadingFlow: false,

  bootstrap: async () => {
    try {
      const reg = await fetchModels();
      set({ models: reg.models, modelsError: null });
      const initial = reg.default ?? reg.models[0]?.name;
      if (initial) await get().setModel(initial);
    } catch (e: unknown) {
      set({ modelsError: e instanceof Error ? e.message : String(e) });
    }
  },

  setModel: async (name) => {
    if (get().currentModel === name && get().session) return;
    // Live mode only supports char-tokenizer models; if the user switches to
    // a model that isn't compatible, drop back to flow so we don't try to
    // fetch nonexistent binaries.
    const target = get().models.find((m) => m.name === name);
    // Live mode only supports LM models with a char tokenizer. If the user
    // switches to a model that isn't compatible (a diffusion model OR a
    // BPE LM), drop back to flow so we don't try to run an LM-shaped live
    // forward pass against the wrong architecture.
    const downgrade = get().viewMode === "live"
      && (target?.kind === "diffusion" || target?.tokenizer !== "char");
    // Evict the prior model's GPU tensor cache so we don't carry hundreds
    // of MB of orphan buffers across a model switch.
    const prevModel = get().currentModel;
    if (prevModel && prevModel !== name) {
      try {
        const { disposeByPrefix } = await import("../gpu/tensorCache");
        disposeByPrefix(`${prevModel}|`);
      } catch { /* gpu module may not have loaded yet — fine */ }
    }
    set({
      currentModel: name,
      session: null,
      sessionError: null,
      ir: null,
      irError: null,
      allStepIRs: {},
      selectedNodeId: null,
      selectedCell: null,
      currentStep: 0,
      ...(downgrade ? { viewMode: "flow" as ViewMode } : {}),
    });
    // Don't try to fetch session.json for models that haven't been
    // downloaded yet — the UI will surface a "Download model" CTA instead
    // of a scary error screen. Treat any model with `has_session === false`
    // as a no-op pick.
    if (target && target.has_session === false) return;
    try {
      const session = await fetchSession(name);
      set({ session });
      await get().setStep(session.n_steps - 1);
    } catch (e: unknown) {
      set({ sessionError: e instanceof Error ? e.message : String(e) });
    }
  },

  setStep: async (idx) => {
    const session = get().session;
    const model = get().currentModel;
    if (!session || !model) return;
    if (idx < 0 || idx >= session.n_steps) return;
    set({ currentStep: idx, irError: null, selectedCell: null });
    try {
      const ir = await fetchIR(model, idx);
      const prevId = get().selectedNodeId;
      const stillThere = prevId && ir.nodes.some((n) => n.id === prevId);
      // Default node when the previous selection isn't in the new IR.
      // For diffusion: prefer "x_t" (the noisy latent) — visually meaningful.
      // For LM: nodes[0] is the input token embeds, the natural starting point.
      const fallbackId =
        ir.nodes.find((n) => n.id === "x_t")?.id
          ?? ir.nodes[0]?.id
          ?? null;
      set({
        ir,
        selectedNodeId: stillThere ? prevId : fallbackId,
      });
      if (get().viewMode === "flow") {
        get().preloadAllTensors();
      }
    } catch (e: unknown) {
      set({ irError: e instanceof Error ? e.message : String(e), ir: null });
    }
  },

  generate: async (prompt, n, temperature = 0.0, topK = null) => {
    const model = get().currentModel;
    if (!model) {
      set({ sessionError: "no model selected" });
      return;
    }
    set({ generating: true, sessionError: null });
    try {
      const res = await fetch("/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model, prompt, n, temperature, top_k: topK }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ error: `HTTP ${res.status}` }));
        throw new Error(err.error || `HTTP ${res.status}`);
      }
      const session: Session = await res.json();
      set({ session, tensorCache: {}, allStepIRs: {}, selectedCell: null });
      // Bust the GPU weight cache too — a fresh generate may have overwritten
      // the on-disk binaries, and the cached GPUBuffers would be stale or
      // incomplete. Same for the unified GPU tensor cache.
      try {
        const { disposeWeights } = await import("../gpu/weights");
        disposeWeights(model);
        const { disposeByPrefix } = await import("../gpu/tensorCache");
        disposeByPrefix(`${model}|`);
      } catch { /* gpu module may not have loaded yet — fine */ }
      await get().setStep(session.n_steps - 1);
    } catch (e: unknown) {
      set({ sessionError: e instanceof Error ? e.message : String(e) });
    } finally {
      set({ generating: false });
    }
  },

  generateDiffusion: async (classLabel, numSteps, seed = 0) => {
    const model = get().currentModel;
    if (!model) {
      set({ sessionError: "no model selected" });
      return;
    }
    set({ generating: true, sessionError: null });
    try {
      const res = await fetch("/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model,
          class_label: classLabel,
          num_steps: numSteps,
          seed,
        }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ error: `HTTP ${res.status}` }));
        throw new Error(err.error || `HTTP ${res.status}`);
      }
      const session: Session = await res.json();
      set({ session, tensorCache: {}, allStepIRs: {}, selectedCell: null });
      try {
        const { disposeByPrefix } = await import("../gpu/tensorCache");
        disposeByPrefix(`${model}|`);
      } catch { /* gpu module may not have loaded yet — fine */ }
      await get().setStep(session.n_steps - 1);
    } catch (e: unknown) {
      set({ sessionError: e instanceof Error ? e.message : String(e) });
    } finally {
      set({ generating: false });
    }
  },

  fetchModel: async (name) => {
    set({ fetchingModel: name, sessionError: null });
    try {
      const res = await fetch("/api/fetch_model", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: name }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ error: `HTTP ${res.status}` }));
        throw new Error(err.error || `HTTP ${res.status}`);
      }
      // Re-fetch the model registry so has_session flips to true and the
      // download button disappears, then load the now-present session.
      const reg = await fetchModels();
      set({ models: reg.models });
      // If the user's currently-selected model was the one we just fetched,
      // re-run setModel so the session + IR populate.
      if (get().currentModel === name) await get().setModel(name);
    } catch (e: unknown) {
      set({ sessionError: e instanceof Error ? e.message : String(e) });
    } finally {
      set({ fetchingModel: null });
    }
  },

  selectNode: (id) => set({ selectedNodeId: id, selectedCell: null }),
  selectCell: (cell) => set({ selectedCell: cell }),
  setHoveredCell: (c) => set({ hoveredCell: c }),
  setViewMode: (mode) => {
    set({ viewMode: mode });
    if (mode === "flow") get().preloadAllTensors();
    // Live mode's first pass uses the prompt only (T = prompt length); align
    // the IR to step 0 so seq-axis labels and tile shapes match. Without
    // this, switching to live with a later step selected would render with
    // stale axes (longer T) until the user clicked back to step 0.
    if (mode === "live") get().setStep(0);
  },
  setAtlasCellPx: (px) => set({ atlasCellPx: Math.max(1, Math.min(24, Math.round(px))) }),
  setFlowCellPx: (px) => set({ flowCellPx: Math.max(2, Math.min(16, Math.round(px))) }),
  setUseGpuRender: (v) => set({ useGpuRender: v }),
  setLiveControl: (c) => set({ liveControl: c }),

  preloadAllTensors: async () => {
    const { ir, currentStep, currentModel, ensureTensor, tensorCache } = get();
    if (!ir || !currentModel) return;
    const missing = ir.nodes.filter((n) => {
      if (!n.data_ref) return false;
      // Skip image nodes (PNGs, not JSON tensors); they're handled by the
      // viewport's special-case <img> renderer rather than the tensor cache.
      if (n.data_kind === "image") return false;
      const key = n.data_kind === "weight"
        ? `${currentModel}|w|${n.id}`
        : `${currentModel}|${currentStep}|${n.id}`;
      return !tensorCache[key];
    });
    if (missing.length === 0) return;
    set({ loadingAtlas: true });
    try {
      const queue = [...missing];
      const worker = async () => {
        while (queue.length) {
          const n = queue.shift()!;
          try { await ensureTensor(n); } catch {}
        }
      };
      await Promise.all(Array.from({ length: 6 }, worker));
    } finally {
      set({ loadingAtlas: false });
    }
  },

  ensureTensor: async (node) => {
    return fetchTensorAt(node, get().currentStep);
  },

  ensureAllStepIRs: async () => {
    const { session, currentModel, allStepIRs } = get();
    if (!session || !currentModel) return;
    const missing = Array.from({ length: session.n_steps }, (_, i) => i)
      .filter((i) => !allStepIRs[i]);
    if (missing.length === 0) return;
    const fetched: Record<number, IR> = {};
    await Promise.all(missing.map(async (i) => {
      try { fetched[i] = await fetchIR(currentModel, i); } catch {}
    }));
    set((s) => ({ allStepIRs: { ...s.allStepIRs, ...fetched } }));
  },

  preloadAllStepsTensors: async () => {
    const { allStepIRs, currentModel, tensorCache } = get();
    if (!currentModel) return;
    const tasks: Array<{ node: IRNode; step: number }> = [];
    for (const [stepStr, ir] of Object.entries(allStepIRs)) {
      const step = Number(stepStr);
      for (const n of ir.nodes) {
        if (!n.data_ref) continue;
        const key = n.data_kind === "weight"
          ? `${currentModel}|w|${n.id}`
          : `${currentModel}|${step}|${n.id}`;
        if (tensorCache[key]) continue;
        tasks.push({ node: n, step });
      }
    }
    if (tasks.length === 0) return;
    set({ loadingFlow: true });
    try {
      const queue = [...tasks];
      const worker = async () => {
        while (queue.length) {
          const t = queue.shift()!;
          try { await fetchTensorAt(t.node, t.step); } catch {}
        }
      };
      await Promise.all(Array.from({ length: 8 }, worker));
    } finally {
      set({ loadingFlow: false });
    }
  },
}));

// Shared fetcher that knows weights are step-independent and activations aren't.
async function fetchTensorAt(node: IRNode, stepIdx: number): Promise<Tensor2D> {
  const s = useStore.getState();
  const model = s.currentModel;
  if (!model) throw new Error("no model selected");
  if (!node.data_ref) {
    throw new Error(node.skipped ? `tensor not stored: ${node.skipped}` : "tensor not stored");
  }
  const isWeight = node.data_kind === "weight";
  const key = isWeight ? `${model}|w|${node.id}` : `${model}|${stepIdx}|${node.id}`;
  const cached = s.tensorCache[key];
  if (cached) return cached;
  useStore.setState({ loadingTensor: node.id });
  const url = isWeight
    ? `${DATA_BASE}/${model}/weights/${node.id}.json`
    : `${DATA_BASE}/${model}/step_${stepIdx}/${node.data_ref}`;
  const res = await fetch(url);
  if (!res.ok) throw new Error(`tensor ${node.id}: HTTP ${res.status}`);
  const payload: TensorPayload = await res.json();
  if (payload.shape.length !== 2) {
    throw new Error(`Tensor ${node.id} is not 2D (shape=${payload.shape})`);
  }
  const t2: Tensor2D = {
    shape: [payload.shape[0], payload.shape[1]],
    data: payload.data,
  };
  useStore.setState((cur) => ({
    tensorCache: { ...cur.tensorCache, [key]: t2 },
    loadingTensor: cur.loadingTensor === node.id ? null : cur.loadingTensor,
  }));
  return t2;
}
