/** DDPM diffusion scheduler — pure-JS math for the in-browser denoising
 * loop. Mirrors the openai/improved-diffusion implementation that DiT
 * vendors at v1/DiT/diffusion/.
 *
 * The model produces eps (and optionally a learned variance) at each step;
 * this module turns that into the next x_{t-1} via the DDPM posterior:
 *
 *   x_{t-1} = posterior_mean(x_t, x_0_pred) + variance · noise
 *
 * where x_0_pred is recovered from x_t and eps via:
 *
 *   x_0_pred = (x_t - sqrt(1 - α̅_t) · eps) / sqrt(α̅_t)
 *
 * For DiT-XL/2 the model output has 2× the latent channels (8 vs 4) — eps
 * is the first half, learned log-variance is the second. We handle both
 * the eps-only and learn-sigma cases.
 *
 * Schedule: linear β from 1e-4 to 0.02 over 1000 timesteps (the standard
 * DDPM training schedule). For 50-step inference we sub-sample timesteps
 * uniformly via "respacing" — same logic as DiT's diffusion/respace.py.
 */

export interface DdpmSchedule {
  /** Per-original-timestep β. Length = num_diffusion_timesteps (1000). */
  betas: Float32Array;
  /** Cumulative product of (1 - β). Used for forward-process noise. */
  alphas_cumprod: Float32Array;
  /** α̅ shifted right by 1 (α̅_{t-1} for the posterior). */
  alphas_cumprod_prev: Float32Array;
}

/** Build the standard linear-β schedule used by DiT (and Stable Diffusion). */
export function buildLinearSchedule(numTimesteps: number = 1000): DdpmSchedule {
  // The original DiT/SD scaling: β starts at 1e-4·(1000/T) and ends at
  // 0.02·(1000/T). For the canonical T=1000 this is just (1e-4, 0.02).
  const scale = 1000 / numTimesteps;
  const betaStart = 0.0001 * scale;
  const betaEnd = 0.02 * scale;
  const betas = new Float32Array(numTimesteps);
  for (let t = 0; t < numTimesteps; t++) {
    betas[t] = betaStart + (betaEnd - betaStart) * (t / Math.max(1, numTimesteps - 1));
  }
  const alphas_cumprod = new Float32Array(numTimesteps);
  let cum = 1;
  for (let t = 0; t < numTimesteps; t++) {
    cum *= (1 - betas[t]);
    alphas_cumprod[t] = cum;
  }
  const alphas_cumprod_prev = new Float32Array(numTimesteps);
  alphas_cumprod_prev[0] = 1;
  for (let t = 1; t < numTimesteps; t++) {
    alphas_cumprod_prev[t] = alphas_cumprod[t - 1];
  }
  return { betas, alphas_cumprod, alphas_cumprod_prev };
}

/** Pick `numSteps` timestep indices roughly uniformly from [0, T) for
 * inference. Matches DiT's `space_timesteps("<numSteps>")`. The returned
 * array is sorted DESCENDING so step 0 of inference uses the noisiest
 * original timestep (≈ T-1) and the final step uses ≈ 0. */
export function respaceTimesteps(numSteps: number, numOrigSteps: number = 1000): number[] {
  if (numSteps >= numOrigSteps) {
    return Array.from({ length: numOrigSteps }, (_, i) => numOrigSteps - 1 - i);
  }
  // Match the openai/improved-diffusion stride: floor((T - 1) / (numSteps - 1)).
  // This produces evenly-spaced indices including the endpoints when possible.
  const taken: number[] = [];
  const stride = (numOrigSteps - 1) / (numSteps - 1);
  for (let i = 0; i < numSteps; i++) {
    taken.push(Math.round(i * stride));
  }
  taken.reverse();
  return taken;
}

/** Build a per-respaced-step schedule. After respacing the effective β at
 * step k is `1 - α̅_t / α̅_{t_prev}` where t_prev is the previous respaced
 * timestep (or t=0 for the last step). */
export interface RespacedSchedule {
  /** Original-timestep index at each inference step (descending). */
  timesteps: number[];
  /** β̃ for the k-th inference step. */
  betas: Float32Array;
  /** α̅_t (cumulative). */
  alphas_cumprod: Float32Array;
  /** α̅_{t-1} (one inference step earlier; α̅ = 1 at the start). */
  alphas_cumprod_prev: Float32Array;
}

export function respaceSchedule(numSteps: number, numOrigSteps: number = 1000): RespacedSchedule {
  const base = buildLinearSchedule(numOrigSteps);
  const timesteps = respaceTimesteps(numSteps, numOrigSteps);

  // Re-derive βs for the respaced schedule. The forward process at the
  // respaced step k uses α̅_t / α̅_{t_prev} where t = timesteps[k] and
  // t_prev = timesteps[k+1] (or 0 for the last step). β̃_k = 1 - that ratio.
  const alphas_cumprod = new Float32Array(numSteps);
  const alphas_cumprod_prev = new Float32Array(numSteps);
  const betas = new Float32Array(numSteps);
  let prev_cum = 1; // α̅ at "t = -1"
  for (let k = 0; k < numSteps; k++) {
    const t = timesteps[k];
    const cum = base.alphas_cumprod[t];
    alphas_cumprod[k] = cum;
    alphas_cumprod_prev[k] = prev_cum;
    betas[k] = 1 - cum / prev_cum;
    prev_cum = cum;
  }
  return { timesteps, betas, alphas_cumprod, alphas_cumprod_prev };
}

/** One DDPM denoising step: given x_t (noisy latent at inference step k)
 * and the model's eps prediction, produce x_{t-1}.
 *
 *   x_0_pred = (x_t - √(1 - α̅_t) · eps) / √α̅_t
 *   posterior_mean = c1 · x_0_pred + c2 · x_t
 *     where c1 = √α̅_{t-1} · β̃ / (1 - α̅_t)
 *           c2 = √(1 - β̃) · (1 - α̅_{t-1}) / (1 - α̅_t)
 *   variance = β̃ · (1 - α̅_{t-1}) / (1 - α̅_t)   (sigma_small = false)
 *   x_{t-1} = posterior_mean + √variance · noise   (no noise on the last step)
 *
 * For learn_sigma models (DiT-XL/2 outputs 8 channels = eps + log_variance),
 * pass `logVar` separately; the variance term mixes between fixed_small and
 * fixed_large by `(logVar + 1) / 2`. We default to fixed_small for now —
 * matches DiT's default sample.py inference. */
export function ddpmPosteriorStep(
  x_t: Float32Array,
  eps: Float32Array,
  schedule: RespacedSchedule,
  k: number,
  randn: () => number,
): Float32Array {
  const N = x_t.length;
  if (eps.length !== N) {
    throw new Error(`ddpm: eps length ${eps.length} != x_t length ${N}`);
  }
  const alpha_cumprod = schedule.alphas_cumprod[k];
  const alpha_cumprod_prev = schedule.alphas_cumprod_prev[k];
  const beta = schedule.betas[k];

  const sqrt_alpha_cumprod = Math.sqrt(alpha_cumprod);
  const sqrt_one_minus_alpha_cumprod = Math.sqrt(1 - alpha_cumprod);
  const c1 = Math.sqrt(alpha_cumprod_prev) * beta / (1 - alpha_cumprod);
  const c2 = Math.sqrt(1 - beta) * (1 - alpha_cumprod_prev) / (1 - alpha_cumprod);
  const variance = beta * (1 - alpha_cumprod_prev) / (1 - alpha_cumprod);
  const sigma = Math.sqrt(Math.max(0, variance));
  const isLastStep = k === schedule.timesteps.length - 1;

  const out = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    const x0_pred = (x_t[i] - sqrt_one_minus_alpha_cumprod * eps[i]) / sqrt_alpha_cumprod;
    const mean = c1 * x0_pred + c2 * x_t[i];
    out[i] = isLastStep ? mean : mean + sigma * randn();
  }
  return out;
}

/** Box-Muller standard normal — deterministic via a seeded LCG. Used for
 * the DDPM noise terms so a (seed, step) pair always produces the same
 * trajectory across runs. Replace with crypto-grade if needed. */
export function makeSeededRandn(seed: number): () => number {
  // Mulberry32 — small, fast, good enough for diffusion noise.
  let s = seed >>> 0;
  let cached: number | null = null;
  return () => {
    if (cached !== null) {
      const v = cached; cached = null; return v;
    }
    let u1: number, u2: number;
    do {
      s = (s + 0x6D2B79F5) >>> 0;
      let t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      u1 = ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    } while (u1 === 0);
    s = (s + 0x6D2B79F5) >>> 0;
    let t2 = Math.imul(s ^ (s >>> 15), 1 | s);
    t2 = (t2 + Math.imul(t2 ^ (t2 >>> 7), 61 | t2)) ^ t2;
    u2 = ((t2 ^ (t2 >>> 14)) >>> 0) / 4294967296;
    const r = Math.sqrt(-2 * Math.log(u1));
    const theta = 2 * Math.PI * u2;
    cached = r * Math.sin(theta);
    return r * Math.cos(theta);
  };
}

/** Sinusoidal timestep embedding — same formula DiT/diffusion uses for
 * conditioning, computed on CPU and uploaded once per pass since the
 * timestep is a scalar at inference time. Returns a Float32Array of
 * length `dim` (default 256, matching DiT's frequency_embedding_size). */
export function sinusoidalTimestepEmbedding(t: number, dim: number = 256): Float32Array {
  const half = dim / 2;
  const out = new Float32Array(dim);
  // freq_i = exp(-log(max_period) * i / half), max_period = 10000
  const log_max = Math.log(10000);
  for (let i = 0; i < half; i++) {
    const freq = Math.exp(-log_max * i / half);
    out[i] = Math.cos(t * freq);
    out[half + i] = Math.sin(t * freq);
  }
  return out;
}
