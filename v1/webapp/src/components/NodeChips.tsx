/** Small chip components used in panel headers + main-pane title. */

import type { IRNode } from "../ir/types";
import { getNodeMetadata, KIND_BG_COLOR, KIND_TEXT_COLOR } from "../util/nodeMetadata";

export function KindChip({ node }: { node: IRNode }) {
  const m = getNodeMetadata(node);
  return (
    <span
      className={`rounded border px-1.5 py-0.5 font-mono text-[10px] uppercase tracking-wide ${KIND_TEXT_COLOR[m.kind]} ${KIND_BG_COLOR[m.kind]}`}
      title={m.explanation}
    >
      {m.kind}
    </span>
  );
}

export function AxesChip({ node }: { node: IRNode }) {
  const m = getNodeMetadata(node);
  const axes = m.axisMeanings
    .map((label, i) => `${label}=${node.shape[i]}`)
    .join(" × ");
  return (
    <span className="rounded bg-zinc-800/60 px-1.5 py-0.5 font-mono text-[10px] text-zinc-400" title="axis meaning · size">
      [{axes}]
    </span>
  );
}

export function RoleChip({ node }: { node: IRNode }) {
  const m = getNodeMetadata(node);
  return (
    <span className="font-mono text-[11px] text-zinc-300" title={m.role}>
      {m.role}
    </span>
  );
}
