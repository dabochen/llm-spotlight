import { useStore } from "../state/store";

function esc(s: string): string {
  if (!s) return "";
  if (s === "\n") return "↵";
  if (s === " ") return "·";
  let out = s.startsWith(" ") ? "·" + s.slice(1) : s;
  return out.replace(/\n/g, "↵");
}

export function StepPicker() {
  const session = useStore((s) => s.session);
  const currentStep = useStore((s) => s.currentStep);
  const setStep = useStore((s) => s.setStep);
  if (!session) return null;

  // Diffusion sessions have no tokens; render a denoising-step scrubber
  // instead of the per-token chip strip. Same nav-row footprint so the
  // grid doesn't reflow when switching model kind.
  if (session.kind === "diffusion") {
    return <DenoisingStepNav />;
  }

  const promptLen = session.prompt_strs.length;

  return (
    <div className="flex flex-col gap-1">
      <div className="flex items-baseline gap-2">
        <span className="text-[10px] uppercase tracking-wide text-zinc-500">Generation step</span>
        <span className="font-mono text-[11px] text-zinc-400">
          {currentStep + 1} / {session.n_steps}
        </span>
        <span className="text-[10px] text-zinc-500">
          (use <kbd className="rounded border border-zinc-700 bg-zinc-800 px-1 font-mono text-[10px]">←</kbd>{" "}
          <kbd className="rounded border border-zinc-700 bg-zinc-800 px-1 font-mono text-[10px]">→</kbd> to step)
        </span>
        <span className="ml-auto font-mono text-[11px] text-zinc-500">
          {session.elapsed_seconds.toFixed(2)}s · greedy
        </span>
      </div>

      <div className="flex flex-wrap gap-px font-mono text-xs leading-none">
        {/* Prompt chars: not clickable, shown for context */}
        {session.prompt_strs.map((c, i) => (
          <span
            key={`p${i}`}
            title={`prompt[${i}]`}
            className="rounded bg-zinc-800/60 px-1.5 py-1 text-zinc-300"
          >
            {esc(c)}
          </span>
        ))}
        {/* Generated chars: each is clickable -> selects the step that produced it */}
        {session.generated_strs.map((c, i) => {
          const isCurrent = i === currentStep;
          const step = session.steps[i];
          const conf = step.predicted_prob;
          return (
            <button
              key={`g${i}`}
              onClick={() => setStep(i)}
              title={`step ${i + 1}: input len=${step.input_token_ids.length}, p=${conf.toFixed(3)}`}
              className={`rounded px-1.5 py-1 transition-colors ${
                isCurrent
                  ? "bg-amber-500 text-zinc-900"
                  : "bg-amber-500/15 text-amber-200 hover:bg-amber-500/30"
              }`}
            >
              {esc(c)}
            </button>
          );
        })}
      </div>

      <div className="flex items-center gap-2 text-[11px] text-zinc-500">
        {session.steps[currentStep] ? (
          <>
            <span>
              input window:&nbsp;
              <span className="font-mono text-zinc-400">
                "{session.steps[currentStep].input_strs.map(esc).join("")}"
              </span>
            </span>
            {session.steps[currentStep].context_truncated && (
              <span className="rounded bg-amber-900/40 px-1 text-amber-300">context truncated to block_size</span>
            )}
            <span className="ml-auto">
              predicted:&nbsp;
              <span className="font-mono text-amber-300">
                "{esc(session.steps[currentStep].predicted_token_str)}"
              </span>
              &nbsp;p={session.steps[currentStep].predicted_prob.toFixed(3)}
            </span>
          </>
        ) : (
          // Live mode can advance currentStep beyond the static session's
          // n_steps (each "▶ next token" creates a pass with index n_steps,
          // n_steps+1, ...). The static chip strip just shows that the
          // current step is "off the strip" instead of crashing.
          <span className="font-mono text-zinc-600">
            step {currentStep} (no static-trace data — generated in live mode)
          </span>
        )}
      </div>
    </div>
  );
}

/** Diffusion equivalent of StepPicker: a slider scrubber over the
 * num_denoise_steps trajectory. Each step has an associated timestep_value
 * (the actual diffusion noise level, from ~999 down to ~0). The decoded
 * final image lives as the "decoded_image" IR node (shown in the left
 * tree + as the terminal node in flow mode), not in this nav row. */
function DenoisingStepNav() {
  const session = useStore((s) => s.session)!;
  const currentStep = useStore((s) => s.currentStep);
  const setStep = useStore((s) => s.setStep);

  const total = session.n_steps;
  const stepMeta = session.steps[currentStep];
  // SessionStep is a discriminated union in practice; the diffusion exporter
  // adds `timestep_value` and `denoising_step` fields. Read defensively.
  const t = (stepMeta as unknown as { timestep_value?: number })?.timestep_value;
  const cls = session.class_label;

  return (
    <div className="flex flex-col gap-1">
      <div className="flex items-baseline gap-2">
        <span className="text-[10px] uppercase tracking-wide text-zinc-500">Denoising step</span>
        <span className="font-mono text-[11px] text-zinc-400">
          {currentStep + 1} / {total}
        </span>
        <span className="text-[10px] text-zinc-500">
          (drag to scrub, or use ←/→)
        </span>
        <span className="ml-auto font-mono text-[11px] text-zinc-500">
          {session.elapsed_seconds.toFixed(2)}s · ddpm
        </span>
      </div>
      <div className="flex items-center gap-3">
        <input
          type="range"
          min={0}
          max={Math.max(0, total - 1)}
          value={currentStep}
          onChange={(e) => setStep(Number(e.target.value))}
          className="h-1 flex-1 accent-amber-500"
        />
        <span className="w-32 shrink-0 font-mono text-[11px] text-zinc-400">
          t = {t ?? "?"}
        </span>
      </div>
      <div className="flex items-center gap-2 text-[11px] text-zinc-500">
        <span>
          class:&nbsp;
          <span className="font-mono text-zinc-300">{cls ?? "?"}</span>
        </span>
        <span className="ml-auto text-zinc-600">
          x_t → ε predicted → x_{"{t-1}"} → decoded_image
        </span>
      </div>
    </div>
  );
}
