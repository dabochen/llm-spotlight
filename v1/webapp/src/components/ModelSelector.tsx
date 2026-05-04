import { useStore } from "../state/store";

export function ModelSelector() {
  const models = useStore((s) => s.models);
  const currentModel = useStore((s) => s.currentModel);
  const setModel = useStore((s) => s.setModel);
  const generating = useStore((s) => s.generating);

  if (models.length === 0) return null;

  return (
    <label className="flex items-center gap-1 text-[11px] text-zinc-500" title="switch model variant">
      model
      <select
        value={currentModel ?? ""}
        onChange={(e) => setModel(e.target.value)}
        disabled={generating}
        className="rounded border border-zinc-700 bg-zinc-950 px-1 py-1 font-mono text-xs text-zinc-100 focus:border-amber-500 focus:outline-none"
      >
        {models.map((m) => (
          <option key={m.name} value={m.name}>
            {m.display_name}
          </option>
        ))}
      </select>
    </label>
  );
}

/** Compact one-line config readout for the currently active model. */
export function ConfigStrip() {
  const session = useStore((s) => s.session);
  if (!session) return null;
  const m = session.model;
  const fmt = (n: number) => n.toLocaleString();
  return (
    <div className="flex flex-wrap items-baseline gap-x-4 gap-y-1 px-3 py-1 border-b border-zinc-800 bg-zinc-900/40 font-mono text-[11px] text-zinc-400">
      <Stat label="model" value={m.display_name} accent />
      <Stat label="n_layer" value={String(m.n_layer)} />
      <Stat label="n_head" value={String(m.n_head)} />
      <Stat label="n_embd" value={String(m.n_embd)} />
      <Stat label="head_dim" value={String(m.head_dim)} />
      <Stat label="block_size" value={String(m.block_size)} />
      <Stat label="vocab" value={String(m.vocab_size)} />
      <Stat label="params" value={`~${fmt(m.estimated_params)}`} />
      <Stat label="weights" value={m.weights_source} />
      {m.description && (
        <span className="ml-auto text-zinc-500" title={m.description}>
          {m.description.length > 60 ? m.description.slice(0, 60) + "…" : m.description}
        </span>
      )}
    </div>
  );
}

function Stat({ label, value, accent = false }: { label: string; value: string; accent?: boolean }) {
  return (
    <span>
      <span className="text-zinc-600">{label}</span>{" "}
      <span className={accent ? "text-amber-300" : "text-zinc-200"}>{value}</span>
    </span>
  );
}
