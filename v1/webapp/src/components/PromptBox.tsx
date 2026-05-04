import { useState } from "react";
import { useStore } from "../state/store";

export function PromptBox() {
  const session = useStore((s) => s.session);
  const generating = useStore((s) => s.generating);
  const generate = useStore((s) => s.generate);
  const sessionError = useStore((s) => s.sessionError);
  const models = useStore((s) => s.models);
  const currentModel = useStore((s) => s.currentModel);

  const activeModel = models.find((m) => m.name === currentModel);
  const maxN = activeModel?.max_gen_tokens ?? 50;
  const tokenizer = activeModel?.tokenizer ?? "char";
  const isChar = tokenizer === "char";

  const [prompt, setPrompt] = useState(session?.prompt ?? "the king is");
  const [n, setN] = useState(Math.min(20, maxN));
  const [temperature, setTemperature] = useState(0.0);
  const [topK, setTopK] = useState<number | "">("");

  // Re-clamp n when the active model changes (different cap).
  if (n > maxN) setN(maxN);

  const onSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!prompt.trim() || generating) return;
    const tk = typeof topK === "number" && topK > 0 ? topK : null;
    generate(prompt, Math.min(n, maxN), temperature, tk);
  };

  return (
    <form onSubmit={onSubmit} className="flex flex-wrap items-center gap-2">
      <input
        value={prompt}
        onChange={(e) => setPrompt(e.target.value)}
        placeholder={isChar ? "prompt (lowercase, basic punct only)" : "prompt (any text)"}
        title={
          isChar
            ? [
                "PROMPT — the starting text fed to the model.",
                "",
                "This model uses a CHARACTER tokenizer (vocab = 34).",
                "Allowed: a-z, space, . , ! ? ' - newline.",
                "Anything outside this set is silently stripped (uppercase → lowercase).",
                "",
                "Examples: 'the king is', 'romeo and', 'to be or not to'",
              ].join("\n")
            : [
                "PROMPT — the starting text fed to the model.",
                "",
                "This model uses the GPT-2 BPE tokenizer (vocab = 50,257).",
                "Any text is accepted — case-sensitive, punctuation, etc.",
                "Each prompt becomes a small number of subword tokens.",
                "",
                "Examples: 'The king is', 'In the beginning', 'def fibonacci(n):'",
              ].join("\n")
        }
        className="w-60 rounded border border-zinc-700 bg-zinc-950 px-2 py-1 font-mono text-xs text-zinc-100 placeholder:text-zinc-600 focus:border-amber-500 focus:outline-none"
        disabled={generating}
      />
      <label
        className="flex items-center gap-1 text-[11px] text-zinc-500"
        title={[
          `N — number of new tokens to generate (max for this model: ${maxN}).`,
          "",
          "Each n = one full forward pass through the model = one extra step in",
          "the chip strip + one more step_<i>/ folder of tensors.",
          "",
          isChar
            ? "Char tokenizer: each token is a single character."
            : "BPE tokenizer: each token is a subword (often a whole word with a leading space).",
        ].join("\n")}
      >
        n
        <input
          type="number"
          min={1}
          max={maxN}
          value={n}
          onChange={(e) => setN(Math.max(1, Math.min(maxN, Number(e.target.value) || 1)))}
          className="w-12 rounded border border-zinc-700 bg-zinc-950 px-1 py-1 font-mono text-xs text-zinc-100 focus:border-amber-500 focus:outline-none"
          disabled={generating}
        />
      </label>
      <label
        className="flex items-center gap-1 text-[11px] text-zinc-500"
        title={[
          "T — sampling TEMPERATURE. Divides logits before softmax.",
          "",
          "Range: 0.00 – 1.50  (slider step 0.05).",
          "",
          "0.00       greedy — argmax every step. Deterministic.",
          "           Small models loop ('the stand the stand…').",
          "0.30-0.60  conservative — mostly the top choice with rare swaps.",
          "0.70-0.90  recommended for this tiny model. Coherent but varied.",
          "1.00       sample directly from raw distribution.",
          "1.20-1.50  spicier — more rare characters, less coherent.",
          "",
          "Higher T flattens the distribution; lower T sharpens it.",
        ].join("\n")}
      >
        T
        <input
          type="range"
          min={0}
          max={1.5}
          step={0.05}
          value={temperature}
          onChange={(e) => setTemperature(Number(e.target.value))}
          className="h-1 w-20 accent-amber-500"
          disabled={generating}
        />
        <span className="w-8 font-mono text-zinc-400">{temperature.toFixed(2)}</span>
      </label>
      <label
        className="flex items-center gap-1 text-[11px] text-zinc-500"
        title={[
          "TOP-K — restrict sampling to the k most-likely chars.",
          "",
          "Range: 1 – 34  (vocab size). Blank = no restriction (full vocab).",
          "",
          "1          equivalent to greedy (always pick the top choice).",
          "5-10       recommended pairing with T=0.7–0.9. Cuts off the tail",
          "           of low-probability garbage chars while keeping variety.",
          "20-34      mostly cosmetic; nearly the same as 'no restriction'.",
          "",
          "Has no effect when T=0 (greedy ignores it).",
          "Use top-k to trade off coherence (low k) vs diversity (high k).",
        ].join("\n")}
      >
        top-k
        <input
          type="number"
          min={1}
          max={34}
          value={topK}
          placeholder="—"
          onChange={(e) => {
            const v = e.target.value;
            if (v === "") setTopK("");
            else setTopK(Math.max(1, Math.min(34, Number(v) || 1)));
          }}
          className="w-12 rounded border border-zinc-700 bg-zinc-950 px-1 py-1 font-mono text-xs text-zinc-100 placeholder:text-zinc-600 focus:border-amber-500 focus:outline-none"
          disabled={generating}
        />
      </label>
      <button
        type="submit"
        disabled={generating || !prompt.trim()}
        className="rounded border border-amber-500 bg-amber-500/10 px-3 py-1 text-xs font-medium text-amber-200 hover:bg-amber-500/20 disabled:opacity-40"
      >
        {generating ? "generating…" : "generate"}
      </button>
      {sessionError && (
        <span className="font-mono text-[11px] text-red-400" title={sessionError}>
          error: {sessionError.length > 60 ? sessionError.slice(0, 60) + "…" : sessionError}
        </span>
      )}
    </form>
  );
}
