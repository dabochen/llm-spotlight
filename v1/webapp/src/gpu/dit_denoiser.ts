/** DDPM denoising driver — drives forwardDitFull through the full
 * timestep schedule, applying the DDPM posterior at each step.
 *
 * Owns:
 *   - the current latent x_t (mutated in place across steps)
 *   - the respaced timestep schedule (50 steps for DiT default)
 *   - a seeded RNG for the posterior noise
 *
 * Stays orthogonal to the UI — the React component creates a handle and
 * advances it one step at a time (or in a tight loop for "auto-play").
 *
 * Compared with PyTorch's reference run, our trajectory will diverge after
 * the first step because Mulberry32 ≠ torch.randn — that's fine. Step 0
 * still matches PyTorch because no posterior noise has been added yet. */

import type { Pipelines } from "./pipelines";
import { forwardDitFull } from "./forward_dit_full";
import type { DitArchitecture } from "./forward_dit_entry";
import {
  ddpmPosteriorStep, makeSeededRandn, respaceSchedule, type RespacedSchedule,
} from "./diffusion_scheduler";
import type { DitWeightSet } from "./weights_dit";

export interface DenoiserHandle {
  arch: DitArchitecture;
  classLabel: number;
  schedule: RespacedSchedule;
  randn: () => number;
  /** Latent at the current step. Read by the next forwardDitFull call,
   *  replaced after the posterior step. Shape (in_ch · H · W,). */
  x_t: Float32Array;
  /** 0..schedule.timesteps.length. Equals timesteps.length when done. */
  stepIdx: number;
}

export function createDitDenoiser(opts: {
  arch: DitArchitecture;
  classLabel: number;
  numSteps?: number;
  seed?: number;
  initialLatent?: Float32Array;
}): DenoiserHandle {
  const numSteps = opts.numSteps ?? 50;
  const seed = opts.seed ?? 0;
  const schedule = respaceSchedule(numSteps, 1000);
  const randn = makeSeededRandn(seed);

  const latentSize = opts.arch.inChannels * opts.arch.inputSize * opts.arch.inputSize;
  let x_t: Float32Array;
  if (opts.initialLatent) {
    if (opts.initialLatent.length !== latentSize) {
      throw new Error(`initialLatent length ${opts.initialLatent.length} != ${latentSize}`);
    }
    x_t = new Float32Array(opts.initialLatent);
  } else {
    // Sample from N(0,1) using a separate RNG seeded the same way so the
    // initial noise is reproducible across runs of the same seed.
    const initRng = makeSeededRandn(seed);
    x_t = new Float32Array(latentSize);
    for (let i = 0; i < latentSize; i++) x_t[i] = initRng();
  }

  return {
    arch: opts.arch,
    classLabel: opts.classLabel,
    schedule,
    randn,
    x_t,
    stepIdx: 0,
  };
}

export interface StepResult {
  /** Model's eps prediction at this step (4 × 32 × 32). */
  eps: Float32Array;
  /** x_t-prev produced by the DDPM posterior. Same shape as eps. */
  x_prev: Float32Array;
  /** Recovered x_0 from (x_t, eps). Useful for live preview. */
  pred_xstart: Float32Array;
  /** True when this was the last step (x_prev is the final clean latent). */
  done: boolean;
  /** Original-timestep value passed to the model (e.g. 999, 979, …, 0). */
  timestepValue: number;
}

export async function runDitDenoiseStep(
  device: GPUDevice,
  pipelines: Pipelines,
  weights: DitWeightSet,
  h: DenoiserHandle,
): Promise<StepResult> {
  if (h.stepIdx >= h.schedule.timesteps.length) {
    throw new Error("denoiser already finished");
  }
  const k = h.stepIdx;
  const tValue = h.schedule.timesteps[k];

  const fwd = await forwardDitFull(
    device, pipelines, weights, h.arch, h.x_t, h.classLabel, tValue,
  );

  const x_prev = ddpmPosteriorStep(h.x_t, fwd.eps, h.schedule, k, h.randn);

  // Recompute pred_xstart for the live preview (cheap, ~4K mul-add per call).
  const aBar = h.schedule.alphas_cumprod[k];
  const sqrtAB = Math.sqrt(aBar);
  const sqrt1mAB = Math.sqrt(1 - aBar);
  const pred_xstart = new Float32Array(fwd.eps.length);
  for (let i = 0; i < pred_xstart.length; i++) {
    pred_xstart[i] = (h.x_t[i] - sqrt1mAB * fwd.eps[i]) / sqrtAB;
  }

  // Advance handle state.
  h.x_t = x_prev;
  h.stepIdx = k + 1;
  const done = h.stepIdx >= h.schedule.timesteps.length;

  return { eps: fwd.eps, x_prev, pred_xstart, done, timestepValue: tValue };
}
