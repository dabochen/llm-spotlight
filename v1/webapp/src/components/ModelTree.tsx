import { useMemo, useState } from "react";
import type { IRNode } from "../ir/types";
import { useStore } from "../state/store";

interface TreeNode {
  name: string;
  fullId?: string;
  children: Map<string, TreeNode>;
}

function insert(root: TreeNode, parts: string[], fullId: string) {
  let cur = root;
  for (let i = 0; i < parts.length; i++) {
    const p = parts[i];
    if (!cur.children.has(p)) cur.children.set(p, { name: p, children: new Map() });
    cur = cur.children.get(p)!;
    if (i === parts.length - 1) cur.fullId = fullId;
  }
}

function buildTree(nodes: IRNode[]): TreeNode {
  const root: TreeNode = { name: "model", children: new Map() };
  for (const n of nodes) insert(root, n.id.split("."), n.id);
  return root;
}

export function ModelTree() {
  const ir = useStore((s) => s.ir);
  const selectedNodeId = useStore((s) => s.selectedNodeId);
  const selectNode = useStore((s) => s.selectNode);
  const tree = useMemo(() => (ir ? buildTree(ir.nodes) : null), [ir]);

  if (!tree) return null;
  return (
    <div className="h-full overflow-auto p-2 font-mono text-xs">
      <Branch node={tree} depth={0} selectedId={selectedNodeId} onSelect={selectNode} />
    </div>
  );
}

function Branch({
  node,
  depth,
  selectedId,
  onSelect,
}: {
  node: TreeNode;
  depth: number;
  selectedId: string | null;
  onSelect: (id: string) => void;
}) {
  const [open, setOpen] = useState(true);
  const isLeaf = node.children.size === 0 && node.fullId;
  const isSelected = node.fullId && selectedId === node.fullId;

  if (isLeaf) {
    return (
      <div
        onClick={() => onSelect(node.fullId!)}
        className={`cursor-pointer rounded px-1 py-0.5 ${
          isSelected ? "bg-amber-500/20 text-amber-200" : "hover:bg-zinc-800"
        }`}
        style={{ paddingLeft: depth * 10 + 4 }}
      >
        {node.name}
      </div>
    );
  }

  return (
    <div>
      <div
        onClick={() => setOpen((o) => !o)}
        className="cursor-pointer rounded px-1 py-0.5 text-zinc-400 hover:bg-zinc-800"
        style={{ paddingLeft: depth * 10 + 4 }}
      >
        {open ? "▾" : "▸"} {node.name}
        {node.fullId && (
          <span
            onClick={(e) => {
              e.stopPropagation();
              onSelect(node.fullId!);
            }}
            className={`ml-1 rounded px-1 ${isSelected ? "bg-amber-500/20 text-amber-200" : "text-zinc-500 hover:text-zinc-200"}`}
          >
            ◉
          </span>
        )}
      </div>
      {open && (
        <div>
          {[...node.children.values()].map((c) => (
            <Branch
              key={c.name}
              node={c}
              depth={depth + 1}
              selectedId={selectedId}
              onSelect={onSelect}
            />
          ))}
        </div>
      )}
    </div>
  );
}
