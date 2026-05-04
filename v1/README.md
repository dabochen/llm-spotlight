# LLM Spotlight · v1

Tiny nanoGPT visualizer. Three pieces:

```
v1/
  nanoGPT/    — upstream clone (we import model.py)
  exporter/   — Python: train + capture forward-pass trace
  webapp/     — React + Vite + Canvas viewer
```

## Quick start

```bash
# 0. (Fresh clone only) re-fetch upstream nanoGPT — gitignored to keep this repo small
git clone --depth 1 https://github.com/karpathy/nanoGPT.git v1/nanoGPT

# 1. Train (downloads ~1MB of tiny shakespeare on first run, ~2 min on Apple Silicon).
#    A trained ckpt.pt is already committed — skip this step unless you want to retrain.
cd v1/exporter
python3 -u train.py

# 2a. Live mode: start the inference server (loads ckpt once)
python3 server.py
# leaves a process running on 127.0.0.1:8000

# 2b. (Or) static mode: bake one session to disk without the server
python3 generate.py --prompt "the king is" --n 20

# 3. View
cd ../webapp
npm install      # first time only
npm run dev
# open http://localhost:5173 — type a prompt, click Generate
```

## Three pieces, three layers

- `train.py` writes `ckpt.pt`
- `generate.py` runs N forward passes (autoregressive), writes `webapp/public/demo_data/session.json` + `step_<i>/{model_ir.json,tensors/*.json}`
- `server.py` exposes `POST /api/generate` so the browser can re-run generation on demand. Vite proxies `/api` → `127.0.0.1:8000`.

The webapp loads `session.json`, lets you click any *generated* character to inspect the trace that produced it, and within each step lets you click any node + cell to see its formula and value.

## Model config

Defined once in `exporter/mri_config.py` so train and export agree:

```
n_layer=2, n_head=2, n_embd=64, block_size=16, vocab_size=34 (char-level)
```

Lowercase ASCII + a few punctuation chars. Anything else in input is stripped.

## What gets captured

Per forward pass the exporter captures every intermediate tensor and emits:
- `webapp/public/demo_data/model_ir.json` — node graph + shapes + formula templates
- `webapp/public/demo_data/tensors/<node_id>.json` — actual values

Captured nodes (per block): `ln1`, per-head `q/k/v/scores/scores_masked/probs/output`, `attn.concat`, `attn.proj`, `resid1`, `ln2`, `mlp.fc`, `mlp.gelu`, `mlp.proj`, `resid2`. Plus `token_embedding`, `position_embedding`, `x_embedded`, `ln_f`, `logits`.

## Scope (v1)

- Pre-baked single-prompt trace (no live re-inference from the browser)
- 2D matrices only — heads visualized one at a time
- Random or trained weights, switchable via `--random` flag on the exporter
