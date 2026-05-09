import { useState } from "react";
import { useStore } from "../state/store";

/** A handful of recognizable ImageNet classes for the dropdown. The full
 * 1000-class list is too long for a dropdown; we surface the popular
 * demos + an "other" custom-id input for the rest. */
const DEMO_CLASSES: { id: number; label: string }[] = [
  { id: 207, label: "golden retriever" },
  { id: 360, label: "otter" },
  { id: 387, label: "lesser panda" },
  { id: 974, label: "geyser" },
  { id: 88,  label: "macaw" },
  { id: 979, label: "valley" },
  { id: 417, label: "balloon" },
  { id: 279, label: "Arctic fox" },
  { id: 9,   label: "ostrich" },
  { id: 248, label: "Eskimo dog" },
  { id: 928, label: "ice cream" },
  { id: 992, label: "agaric (mushroom)" },
];

/** Diffusion-mode replacement for PromptBox. The user picks a class and
 * a number of denoising steps, hits generate, and the server runs DiT +
 * captures per-step traces. Same visual rhythm as PromptBox so the header
 * doesn't reflow when switching model kind. */
export function DiffusionControls() {
  const session = useStore((s) => s.session);
  const generating = useStore((s) => s.generating);
  const generateDiffusion = useStore((s) => s.generateDiffusion);
  const sessionError = useStore((s) => s.sessionError);

  const initialClass = session?.class_label ?? DEMO_CLASSES[0].id;
  const initialSteps = session?.num_denoise_steps ?? 50;
  const [classId, setClassId] = useState<number>(initialClass);
  const [customId, setCustomId] = useState<string>("");
  const [steps, setSteps] = useState<number>(initialSteps);
  const [seed, setSeed] = useState<number>(0);

  const onSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (generating) return;
    const id = customId.trim() ? Math.max(0, Math.min(999, parseInt(customId, 10))) : classId;
    if (!Number.isFinite(id)) return;
    generateDiffusion(id, steps, seed);
  };

  return (
    <form onSubmit={onSubmit} className="flex flex-wrap items-center gap-2">
      <label
        className="flex items-center gap-1 text-[11px] text-zinc-500"
        title="ImageNet class label (0..999). DiT is class-conditioned; this picks what the model tries to draw."
      >
        class
        <select
          value={classId}
          onChange={(e) => { setClassId(Number(e.target.value)); setCustomId(""); }}
          disabled={generating}
          className="rounded border border-zinc-700 bg-zinc-950 px-1 py-1 font-mono text-xs text-zinc-100 focus:border-amber-500 focus:outline-none"
        >
          {DEMO_CLASSES.map((c) => (
            <option key={c.id} value={c.id}>
              {c.id} · {c.label}
            </option>
          ))}
        </select>
      </label>
      <label
        className="flex items-center gap-1 text-[11px] text-zinc-500"
        title="Custom ImageNet class id (0–999). Overrides the dropdown when set."
      >
        or
        <input
          type="number"
          min={0}
          max={999}
          value={customId}
          onChange={(e) => setCustomId(e.target.value)}
          placeholder="—"
          className="w-12 rounded border border-zinc-700 bg-zinc-950 px-1 py-1 font-mono text-xs text-zinc-100 placeholder:text-zinc-600 focus:border-amber-500 focus:outline-none"
          disabled={generating}
        />
      </label>
      <label
        className="flex items-center gap-1 text-[11px] text-zinc-500"
        title={[
          "Number of DDPM denoising steps. The model loops this many times,",
          "starting from pure noise and gradually producing the latent.",
          "Smaller = faster but noisier; larger = better quality, slower.",
          "10 steps takes seconds; 50 steps takes ~20s on CPU; 250 is the",
          "default in the DiT paper for benchmark numbers.",
        ].join("\n")}
      >
        steps
        <input
          type="number"
          min={4}
          max={250}
          value={steps}
          onChange={(e) => setSteps(Math.max(4, Math.min(250, Number(e.target.value) || 50)))}
          className="w-14 rounded border border-zinc-700 bg-zinc-950 px-1 py-1 font-mono text-xs text-zinc-100 focus:border-amber-500 focus:outline-none"
          disabled={generating}
        />
      </label>
      <label
        className="flex items-center gap-1 text-[11px] text-zinc-500"
        title="Random seed for the initial noise. Same seed + same class = same output."
      >
        seed
        <input
          type="number"
          min={0}
          value={seed}
          onChange={(e) => setSeed(Number(e.target.value) || 0)}
          className="w-12 rounded border border-zinc-700 bg-zinc-950 px-1 py-1 font-mono text-xs text-zinc-100 focus:border-amber-500 focus:outline-none"
          disabled={generating}
        />
      </label>
      <button
        type="submit"
        disabled={generating}
        className="rounded border border-amber-500 bg-amber-500/10 px-3 py-1 text-xs font-medium text-amber-200 hover:bg-amber-500/20 disabled:opacity-40"
      >
        {generating ? "denoising…" : "generate"}
      </button>
      {sessionError && (
        <span className="font-mono text-[11px] text-red-400" title={sessionError}>
          error: {sessionError.length > 60 ? sessionError.slice(0, 60) + "…" : sessionError}
        </span>
      )}
    </form>
  );
}
