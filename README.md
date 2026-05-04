# LLM Spotlight

Interactive visualizer for the inside of a transformer. Click any cell of any tensor, see its value and the formula that produced it. Ships with a tiny pre-trained nanoGPT (~100K params) and optionally GPT-2 small (124M).

<!-- TODO: add a screenshot at docs/screenshot.png and uncomment:
![LLM Spotlight](./docs/screenshot.png)
-->

## Quick start

```bash
# 1. clone + bring in nanoGPT (gitignored to keep this repo small)
git clone https://github.com/dabochen/llm-spotlight.git
cd llm-spotlight
git clone --depth 1 https://github.com/karpathy/nanoGPT.git v1/nanoGPT

# 2. start the API server (loads model checkpoints, runs forward passes)
cd v1/exporter
pip install -r requirements.txt
python3 server.py            # binds 127.0.0.1:8000

# 3. start the webapp (in another terminal)
cd v1/webapp
npm install
npm run dev                  # opens http://localhost:5173
```

A pre-trained nanoGPT checkpoint is already committed, so you can skip training. To retrain from scratch (~2 min on Apple Silicon): `python3 v1/exporter/train.py`.

## View modes

The app has three view modes, switched from the toolbar at the top.

### single
Pick one tensor from the left tree (or click any node in the bottom strip), see it as a single heatmap with axis labels. Best for inspecting one matrix in detail — hover for cell values, click to pin.

### flow
Every operation in the model laid out as `[input₁]  ⊙  [input₂]  =  [output]` panels, stacked top-to-bottom in computation order. Hovering a cell on an output tile highlights the input cells that contributed to it (per-op semantics — matmul highlights the row + column, attention highlights the source position, etc.).

### live
Same panel layout as flow, but the values are computed in your browser via WebGPU on demand. Click `▶ next token` to extend the sequence — every panel re-renders against the new forward pass. No round-trip to the server. Char-tokenizer models get the full live path; GPT-2 small works in flow mode but live needs a beefy machine.

## Render backends: WebGPU on/off

The view-bar toggle controls how tiles are drawn:

- **WebGPU render OFF** (default): tiles are rasterized via Canvas 2D. Tensor data is read back to JS, then drawn. Works on every browser, slower for large tensors.
- **WebGPU render ON**: a single full-viewport WebGPU canvas samples the GPU buffers directly via a fragment shader — no readback. Tens of thousands of tiles render in one frame. In live mode, the same buffers the forward pass writes are sampled by the renderer ("rendering IS computation"). Required to view GPT-2's big weights (`wte`, `Wfc`, `Wproj`).

You can toggle freely; both backends produce identical visuals.

## Models

Switchable from the model dropdown in the header:

- **nanoGPT** — 2 layers, 2 heads, 64 dims, ~100K params, character-level tokenizer (val loss 1.75 on tinyShakespeare). The default. Everything visualizes; live mode is real-time.
- **GPT-2 small (124M)** — real OpenAI weights via nanoGPT's `from_pretrained`. Trace policy caps stored tensors to first/last block, head 0. Use WebGPU on; expect to scroll between panels (tile sizes follow tensor shapes — `token_ids` is T×1, `wte` is 50,257×768).

### GPT-2 trace policy

By default GPT-2's tree shows **only blocks 0 and 11** (out of 12) and **only head 0** (out of 12) within each kept block. The model still runs all 144 attention heads on every forward pass — you just don't see the intermediates from the middle 10 blocks or the other 11 heads. This keeps the per-session export to ~600 MB instead of tens of GB.

To capture everything, edit `v1/models/gpt2_small/config.json`:

```json
"trace": {
  "blocks": null,        // was [0, 11] — null = keep all 12
  "heads": null,         // was [0]      — null = keep all 12
  "max_tensor_cells": null
}
```

Then re-fetch via the in-app "Download model" button (or `python3 v1/exporter/generate.py --model gpt2_small --prompt "..."`). Expect demo_data to grow ~30–50× and the page to take longer to load.

To bring back models you've removed from the registry: rename `v1/models/<name>/config.json.archived` → `config.json` and restart the server.

## Project layout

```
v1/
  nanoGPT/    upstream clone (gitignored)
  exporter/   Python: train, run forward passes, serve /api
  models/     trained checkpoints + per-model configs
  webapp/     React + Vite + WebGPU viewer
```

Per-model artifacts live under `v1/webapp/public/demo_data/<model>/`: a `session.json`, per-step `model_ir.json` (the computation graph), per-step tensor JSON dumps, and weight `.bin` files for the GPU path.

## Requirements

- Python 3.10+, PyTorch 2.0+
- Node 18+
- A WebGPU-capable browser for the WebGPU backend and live mode (recent Chrome / Edge / Firefox Nightly / Safari Tech Preview).

## License

MIT — see [LICENSE](./LICENSE). Includes a copy of [nanoGPT](https://github.com/karpathy/nanoGPT) (also MIT) when you clone it as instructed above.
