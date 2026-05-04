export type Axis =
  | { name: string; labels: string[] }
  | { name: string; size: number };

export type NodeType =
  | "embedding_lookup"
  | "add"
  | "layernorm"
  | "matmul"
  | "attention_score"
  | "causal_mask"
  | "softmax"
  | "concat"
  | "gelu"
  | "weight";

export type DataKind = "activation" | "weight";

export interface IRNode {
  id: string;
  type: NodeType;
  label: string;
  inputs: string[];
  formula_template: string;
  shape: number[];
  axes: Axis[];
  data_ref: string | null;       // null when the tensor was skipped or not traced
  data_kind?: DataKind;          // "activation" (default) or "weight"
  skipped?: string;
  visual: { default_view: string };
}

export interface IREdge { from: string; to: string }

export interface TopK { token_id: number; token_str: string; prob: number }

export interface ModelMeta {
  name: string;
  display_name: string;
  description: string;
  tokenizer: string;          // "char" | "gpt2"
  source: string;             // "trained" | "pretrained"
  n_layer: number;
  n_head: number;
  n_embd: number;
  head_dim: number;
  block_size: number;
  vocab_size: number;
  dropout: number;
  bias: boolean;
  estimated_params: number;
  max_gen_tokens: number;
  has_ckpt: boolean;
  has_session?: boolean;
  trace?: { blocks: number[] | null; heads: number[] | null; max_tensor_cells: number | null };
}

export interface ModelsManifest {
  default: string;
  models: ModelMeta[];
}

export interface IR {
  model: {
    name: string;
    type: string;
    n_layer: number;
    n_head: number;
    n_embd: number;
    block_size: number;
    vocab_size: number;
    weights_source?: string;
  };
  input: { prompt: string; tokens: number[]; token_strs: string[] };
  prediction: { next_token_id: number; next_token_str: string; top_k?: TopK[] };
  vocab: string[];
  nodes: IRNode[];
  edges: IREdge[];
}

export interface SessionStep {
  idx: number;
  input_token_ids: number[];
  input_strs: string[];
  context_truncated: boolean;
  predicted_token_id: number;
  predicted_token_str: string;
  predicted_prob: number;
  argmax_token_id: number;
  argmax_token_str: string;
  top_k: TopK[];
}

export interface Session {
  model: ModelMeta & { weights_source: string };
  prompt: string;
  prompt_tokens: number[];
  prompt_strs: string[];
  generated_tokens: number[];
  generated_strs: string[];
  completion: string;
  n_steps: number;
  sampling: { temperature: number; top_k: number | null };
  elapsed_seconds: number;
  steps: SessionStep[];
}

export interface TensorPayload {
  shape: number[];
  dtype: string;
  // Cells may be null (used for masked -inf positions).
  data: (number | null)[];
}

export interface Tensor2D {
  shape: [number, number];
  data: (number | null)[];
}

export function get(t: Tensor2D, i: number, j: number): number | null {
  return t.data[i * t.shape[1] + j];
}
