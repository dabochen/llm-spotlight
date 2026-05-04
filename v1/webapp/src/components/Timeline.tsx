import { useStore } from "../state/store";

export function Timeline() {
  const ir = useStore((s) => s.ir);
  const selectedNodeId = useStore((s) => s.selectedNodeId);
  const selectNode = useStore((s) => s.selectNode);
  if (!ir) return null;
  const idx = ir.nodes.findIndex((n) => n.id === selectedNodeId);

  return (
    <div className="flex h-full items-center gap-1 overflow-x-auto px-2 py-2">
      <button
        onClick={() => idx > 0 && selectNode(ir.nodes[idx - 1].id)}
        className="shrink-0 rounded border border-zinc-700 px-2 py-1 text-xs hover:bg-zinc-800 disabled:opacity-30"
        disabled={idx <= 0}
      >
        ◀
      </button>
      <div className="flex gap-1">
        {ir.nodes.map((n, i) => {
          const sel = n.id === selectedNodeId;
          return (
            <button
              key={n.id}
              onClick={() => selectNode(n.id)}
              title={n.label}
              className={`shrink-0 whitespace-nowrap rounded border px-2 py-1 font-mono text-[11px] ${
                sel
                  ? "border-amber-400 bg-amber-500/20 text-amber-100"
                  : "border-zinc-700 text-zinc-400 hover:border-zinc-500 hover:text-zinc-200"
              }`}
            >
              <span className="mr-1 text-zinc-500">{i + 1}</span>
              {n.label}
            </button>
          );
        })}
      </div>
      <button
        onClick={() => idx < ir.nodes.length - 1 && selectNode(ir.nodes[idx + 1].id)}
        className="shrink-0 rounded border border-zinc-700 px-2 py-1 text-xs hover:bg-zinc-800 disabled:opacity-30"
        disabled={idx < 0 || idx >= ir.nodes.length - 1}
      >
        ▶
      </button>
    </div>
  );
}
