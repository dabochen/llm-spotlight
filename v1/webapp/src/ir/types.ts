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
  | "weight"
  | "activation"
  // DiT-specific op types — drive contribution overlays + operator symbols
  // for the diffusion-transformer integration. See util/contributions.ts.
  | "dit_adaln"
  | "dit_modulate_msa"
  | "dit_modulate_mlp"
  | "dit_attention"
  | "dit_residual_msa"
  | "dit_residual_mlp"
  | "dit_mlp"
  | "dit_patch_embed"
  | "dit_final"
  | "dit_ddpm_step"
  | "vae_decode";

/** What `data_ref` points at for a given IR node:
 *   - "activation": per-step JSON tensor under step_<i>/tensors/
 *   - "weight":     persistent JSON tensor under weights/ (or .bin for GPU path)
 *   - "image":      a rendered PNG (the VAE-decoded final image for diffusion).
 *                   The viewport renders these as <img> tags, not as heatmaps. */
export type DataKind = "activation" | "weight" | "image";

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
  /** "lm" (autoregressive transformer — nanoGPT, GPT-2) or "diffusion"
   * (DiT-style — class-conditioned image generation). Determines which
   * UX surfaces apply (token chips vs denoising slider, etc.). Defaults
   * to "lm" if absent for backward compat with older registries. */
  kind?: "lm" | "diffusion";
  source: string;             // "trained" | "pretrained"
  estimated_params: number;
  has_ckpt: boolean;
  has_session?: boolean;
  trace?: { blocks: number[] | null; heads: number[] | null; max_tensor_cells: number | null };
  // LM-specific (present when kind === "lm" or undefined)
  tokenizer?: string;         // "char" | "gpt2"
  n_layer?: number;
  n_head?: number;
  n_embd?: number;
  head_dim?: number;
  block_size?: number;
  vocab_size?: number;
  dropout?: number;
  bias?: boolean;
  max_gen_tokens?: number;
  // Diffusion-specific (present when kind === "diffusion")
  depth?: number;
  hidden_size?: number;
  num_heads?: number;
  mlp_ratio?: number;
  mlp_hidden?: number;
  patch_size?: number;
  input_size?: number;
  in_channels?: number;
  num_classes?: number;
  learn_sigma?: boolean;
  num_denoise_steps?: number;
  num_patches?: number;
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
  /** "lm" → autoregressive (token chips, prompt input). "diffusion" →
   * DiT (denoising-step slider, class label). Optional for backward
   * compatibility with existing LM sessions that pre-date the field. */
  kind?: "lm" | "diffusion";
  prompt: string;
  prompt_tokens: number[];
  prompt_strs: string[];
  generated_tokens: number[];
  generated_strs: string[];
  completion: string;
  n_steps: number;
  sampling: { temperature?: number; top_k?: number | null; sampler?: string; num_steps?: number; seed?: number };
  elapsed_seconds: number;
  steps: SessionStep[];
  // Diffusion-only fields (present when kind === "diffusion")
  class_label?: number;
  num_denoise_steps?: number;
  /** Path (relative to `demo_data/<model>/`) of the VAE-decoded final
   * RGB image. Null/missing if the VAE wasn't available at generate time
   * (so the trace is still useful even without an image preview). */
  final_image?: string | null;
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
