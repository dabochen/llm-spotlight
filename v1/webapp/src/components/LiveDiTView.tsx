/** Live DiT view — runs the full DDPM denoising loop on WebGPU.
 *
 * Controls:
 *   ▶ Step          — run one denoising step (one DiT forward + DDPM posterior).
 *   ▶▶ Play / ⏸ Pause — chain steps until the schedule completes.
 *   ↺ Reset         — reseed from initial noise so the user can run again.
 *
 * The latent at each step is rendered as a 4-channel false-color preview
 * (channels 0..2 → R/G/B; channel 3 dropped). Not the same as a true VAE
 * decode, but it lets the user watch the structure emerge. */

import { useEffect, useRef, useState } from "react";
import { useStore } from "../state/store";
import { FlowViewport } from "../gpu/viewport/FlowViewport";
import { isGPUSupported, getGPU } from "../gpu/device";
import { loadDitWeights, type DitWeightSet } from "../gpu/weights_dit";
import { getPipelines } from "../gpu/pipelines";
import type { DitArchitecture } from "../gpu/forward_dit_entry";
import { createDitDenoiser, runDitDenoiseStep, type DenoiserHandle } from "../gpu/dit_denoiser";

export function LiveDiTView() {
  const session = useStore((s) => s.session);
  const currentModel = useStore((s) => s.currentModel);
  const setStoreStep = useStore((s) => s.setStep);

  const [weights, setWeights] = useState<DitWeightSet | null>(null);
  const [status, setStatus] = useState<string>("");
  const [busy, setBusy] = useState(false);
  const [stepIdx, setStepIdx] = useState(0);
  const [timestepValue, setTimestepValue] = useState<number | null>(null);
  const [preview, setPreview] = useState<Float32Array | null>(null);
  const [isPlaying, setIsPlaying] = useState(false);

  // Persist denoiser handle across renders without re-rendering on each step.
  const handleRef = useRef<DenoiserHandle | null>(null);
  // Cancellation flag for the auto-play loop. Mutating `isPlaying` directly
  // wouldn't help because the running async function captured the old value.
  const playRef = useRef(false);

  if (!session || session.kind !== "diffusion" || !currentModel) {
    return null;
  }

  const totalSteps = session.num_denoise_steps ?? 50;
  const classLabel = session.class_label ?? 207;
  const arch: DitArchitecture = {
    hidden: session.model.hidden_size ?? 1152,
    numHeads: session.model.num_heads ?? 16,
    depth: session.model.depth ?? 28,
    inChannels: session.model.in_channels ?? 4,
    inputSize: session.model.input_size ?? 32,
    patchSize: session.model.patch_size ?? 2,
    numClasses: session.model.num_classes ?? 1000,
    freqDim: 256,
  };
  const seed = (session as unknown as { sampling?: { seed?: number } })?.sampling?.seed ?? 0;

  const onLoadWeights = async () => {
    if (!isGPUSupported()) { setStatus("WebGPU not available"); return; }
    setBusy(true);
    setStatus("loading DiT weights…");
    try {
      const t0 = performance.now();
      const ws = await loadDitWeights(currentModel, (done, total, bytes) => {
        setStatus(`weights ${done}/${total} (${(bytes / 1024 / 1024).toFixed(0)} MB)`);
      });
      setWeights(ws);
      setStatus(
        `loaded ${ws.byId.size} tensors `
        + `(${(ws.totalBytes / 1024 / 1024).toFixed(0)} MB) in ${(performance.now() - t0).toFixed(0)} ms`
      );
    } catch (e) {
      setStatus(`load failed: ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      setBusy(false);
    }
  };

  /** Initialise (or reset) the denoiser from the static trace's initial
   * noise. Reusing PyTorch's exported x_T means step 0's eps prediction
   * is comparable to the static trace; subsequent steps diverge because
   * Mulberry32 ≠ torch.randn for the posterior noise terms. */
  const onReset = async () => {
    if (!weights) return;
    setBusy(true);
    setStatus("resetting…");
    try {
      const initialJson = await fetch(`demo_data/${currentModel}/step_0/tensors/x_t.json`)
        .then((r) => r.json());
      const initialLatent = new Float32Array(initialJson.data.length);
      for (let i = 0; i < initialJson.data.length; i++) {
        initialLatent[i] = initialJson.data[i] ?? 0;
      }
      handleRef.current = createDitDenoiser({
        arch, classLabel, numSteps: totalSteps, seed, initialLatent,
      });
      setStepIdx(0);
      setTimestepValue(handleRef.current.schedule.timesteps[0]);
      setPreview(initialLatent);
      setStatus(`ready — ${totalSteps} steps queued (seed ${seed}, class ${classLabel})`);
    } catch (e) {
      setStatus(`reset failed: ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      setBusy(false);
    }
  };

  // Lazily initialise on first weights load so the user doesn't need to
  // click "Reset" before "Step".
  useEffect(() => {
    if (weights && !handleRef.current) onReset();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [weights]);

  /** Run one denoising step. Returns true if this was the last step. */
  const stepOnce = async (): Promise<boolean> => {
    const h = handleRef.current;
    if (!h || !weights) return true;
    if (h.stepIdx >= h.schedule.timesteps.length) return true;
    const { device } = await getGPU();
    const pipelines = getPipelines(device);

    const ts = performance.now();
    const r = await runDitDenoiseStep(device, pipelines, weights, h);
    const dt = performance.now() - ts;

    setStepIdx(h.stepIdx);
    setTimestepValue(
      h.stepIdx < h.schedule.timesteps.length ? h.schedule.timesteps[h.stepIdx] : 0
    );
    setPreview(r.pred_xstart);
    // Advance the static viewer too so the matrices below the toolbar
    // walk through the static trace in lockstep with the live preview.
    // h.stepIdx now equals the index of the step we JUST finished + 1.
    const staticIdx = Math.min(h.stepIdx, (session.n_steps ?? 1) - 1);
    void setStoreStep(staticIdx);
    let maxAbs = 0;
    for (let i = 0; i < r.pred_xstart.length; i++) {
      const a = Math.abs(r.pred_xstart[i]);
      if (a > maxAbs) maxAbs = a;
    }
    setStatus(
      `step ${h.stepIdx}/${h.schedule.timesteps.length} (t=${r.timestepValue}) — ` +
      `${dt.toFixed(0)} ms, max|x_0|=${maxAbs.toFixed(2)}` +
      (r.done ? " — ✓ done" : "")
    );
    return r.done;
  };

  const onStep = async () => {
    if (busy || !weights) return;
    setBusy(true);
    try {
      if (!handleRef.current) await onReset();
      await stepOnce();
    } finally {
      setBusy(false);
    }
  };

  const onTogglePlay = async () => {
    if (!weights) return;
    if (isPlaying) {
      playRef.current = false;
      setIsPlaying(false);
      return;
    }
    if (busy) return;
    if (!handleRef.current) await onReset();
    setIsPlaying(true);
    playRef.current = true;
    setBusy(true);
    try {
      while (playRef.current) {
        const done = await stepOnce();
        if (done) break;
        // Yield to the browser between steps so React renders the
        // updated preview/progress and "Pause" can interrupt.
        await new Promise((res) => requestAnimationFrame(() => res(null)));
      }
    } catch (e) {
      console.error(e);
      setStatus(`play failed: ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      setBusy(false);
      setIsPlaying(false);
      playRef.current = false;
    }
  };

  const progress = totalSteps > 0 ? stepIdx / totalSteps : 0;

  return (
    <div className="relative flex h-full flex-col">
      <div className="border-b border-emerald-500/40 bg-emerald-500/[0.06] px-4 py-3 text-xs text-emerald-100">
        <div className="flex items-stretch gap-4">
          {/* Left column — controls + status + progress. Grows. */}
          <div className="flex flex-1 flex-col justify-between gap-2 min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-sm font-semibold">Live DiT-XL/2 — class {classLabel}</span>
              <button
                onClick={onLoadWeights}
                disabled={busy || !!weights}
                className="rounded border border-amber-500 bg-amber-500/10 px-2.5 py-1 font-mono text-[11px] text-amber-200 hover:bg-amber-500/20 disabled:opacity-40"
              >
                {weights ? "weights loaded ✓" : "Load weights (~2.5 GB)"}
              </button>
              <button
                onClick={onStep}
                disabled={busy || !weights || stepIdx >= totalSteps}
                className="inline-flex items-center gap-1.5 rounded border border-emerald-500/60 px-2.5 py-1 font-mono text-[11px] text-emerald-200 hover:bg-emerald-500/10 disabled:opacity-40"
                title="Run one denoising step (~5 seconds)."
              >
                {busy && !isPlaying ? <Spinner /> : "▶"} Step
              </button>
              <button
                onClick={onTogglePlay}
                disabled={(busy && !isPlaying) || !weights || (stepIdx >= totalSteps && !isPlaying)}
                className="inline-flex items-center gap-1.5 rounded border border-emerald-500 bg-emerald-500/10 px-2.5 py-1 font-mono text-[11px] text-emerald-200 hover:bg-emerald-500/20 disabled:opacity-40"
                title="Auto-advance until the schedule completes (~4-5 minutes total)."
              >
                {isPlaying ? <><Spinner /> Pause</> : "▶▶ Play"}
              </button>
              <button
                onClick={onReset}
                disabled={busy || !weights}
                className="rounded border border-zinc-600 px-2.5 py-1 font-mono text-[11px] text-zinc-300 hover:border-zinc-400 hover:text-zinc-100 disabled:opacity-40"
                title="Reseed from the initial noise."
              >
                ↺ Reset
              </button>
              <span className="font-mono text-[12px] text-emerald-200">
                {stepIdx}/{totalSteps}
                {timestepValue !== null && ` · t=${timestepValue}`}
              </span>
            </div>
            {status && (
              <div className="font-mono text-[10px] text-zinc-300 truncate">{status}</div>
            )}
            <div className="h-1.5 overflow-hidden rounded bg-emerald-950/50">
              <div
                className="h-full bg-emerald-500/70 transition-[width] duration-200"
                style={{ width: `${(progress * 100).toFixed(1)}%` }}
              />
            </div>
          </div>
          {/* Right column — live preview pinned to the right of the toolbar. */}
          <div className="flex shrink-0 flex-col items-center gap-1">
            <div className="font-mono text-[9px] uppercase tracking-wide text-zinc-400">
              live x₀ · ch 0-2 → RGB
            </div>
            <LatentPreview latent={preview} arch={arch} size={108} />
          </div>
        </div>
      </div>
      <div className="min-h-0 flex-1">
        <FlowViewport />
      </div>
    </div>
  );
}

/** Tiny inline spinner for async-button busy states. Pure CSS so we don't
 * pull in another component library. */
function Spinner() {
  return (
    <span
      className="inline-block h-3 w-3 animate-spin rounded-full border-[1.5px] border-current border-r-transparent"
      aria-label="loading"
    />
  );
}

/** Render a (4, H, W) latent as a small upscaled false-color image.
 * Channels 0..2 → R/G/B, each channel normalised to its own [min, max]
 * so structure is visible across the whole denoising trajectory regardless
 * of overall magnitude. */
function LatentPreview({
  latent, arch, size = 256,
}: { latent: Float32Array | null; arch: DitArchitecture; size?: number }) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const W = arch.inputSize;
  const H = arch.inputSize;
  const display = size;

  useEffect(() => {
    const c = canvasRef.current;
    if (!c) return;
    const ctx = c.getContext("2d");
    if (!ctx) return;
    if (!latent) {
      ctx.fillStyle = "#18181b";
      ctx.fillRect(0, 0, c.width, c.height);
      return;
    }
    const channelStride = W * H;
    const cmin = [Infinity, Infinity, Infinity];
    const cmax = [-Infinity, -Infinity, -Infinity];
    for (let ch = 0; ch < 3; ch++) {
      for (let i = 0; i < channelStride; i++) {
        const v = latent[ch * channelStride + i];
        if (Number.isFinite(v)) {
          if (v < cmin[ch]) cmin[ch] = v;
          if (v > cmax[ch]) cmax[ch] = v;
        }
      }
    }
    const img = ctx.createImageData(W, H);
    for (let i = 0; i < channelStride; i++) {
      for (let ch = 0; ch < 3; ch++) {
        const v = latent[ch * channelStride + i];
        const span = Math.max(1e-6, cmax[ch] - cmin[ch]);
        const norm = Number.isFinite(v) ? (v - cmin[ch]) / span : 0;
        img.data[i * 4 + ch] = Math.round(255 * Math.max(0, Math.min(1, norm)));
      }
      img.data[i * 4 + 3] = 255;
    }
    // Render at native res then scale up with nearest-neighbour for crisp pixels.
    const tmp = document.createElement("canvas");
    tmp.width = W;
    tmp.height = H;
    tmp.getContext("2d")!.putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.clearRect(0, 0, c.width, c.height);
    ctx.drawImage(tmp, 0, 0, c.width, c.height);
  }, [latent, W, H]);

  return (
    <canvas
      ref={canvasRef}
      width={display}
      height={display}
      className="rounded border border-zinc-700"
      style={{ width: display, height: display, imageRendering: "pixelated" }}
    />
  );
}
