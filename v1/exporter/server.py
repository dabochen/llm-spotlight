"""Tiny stdlib HTTP server for the webapp.

  GET  /api/models                 -> list of model variants + has_ckpt / has_session
  POST /api/generate {model, prompt, n, temperature?, top_k?, random?}
                                    -> writes a session under demo_data/<model>/, returns it
  POST /api/fetch_model {model}    -> downloads weights (e.g. GPT-2 from HuggingFace)
                                      and exports a default session, so the webapp
                                      has demo data to render. Idempotent.
  GET  /api/status                 -> ready check (no model load)

Bind: 127.0.0.1:8000. Vite proxies /api -> here.
"""

from __future__ import annotations

import json
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from generate import DATA_ROOT, generate_session
from mri_config import DEFAULT_MODEL, list_models

HOST = "127.0.0.1"
PORT = 8000

_lock = threading.Lock()  # serialize generation (each call wipes a session dir)


def _send_json(handler: BaseHTTPRequestHandler, status: int, payload: dict) -> None:
    body = json.dumps(payload).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Access-Control-Allow-Origin", "*")
    handler.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
    handler.send_header("Access-Control-Allow-Headers", "Content-Type")
    handler.end_headers()
    handler.wfile.write(body)


class Handler(BaseHTTPRequestHandler):
    server_version = "MRI/0.2"

    def log_message(self, fmt, *args):
        sys.stderr.write(f"[{self.address_string()}] {fmt % args}\n")

    def do_OPTIONS(self):
        _send_json(self, 204, {})

    def do_GET(self):
        if self.path == "/api/status":
            _send_json(self, 200, {"ready": True})
            return
        if self.path == "/api/models":
            try:
                models = []
                for m in list_models():
                    d = m.to_public_dict()
                    # `has_session` tells the UI whether demo_data exists on
                    # disk for this model. When false, the webapp surfaces a
                    # download button that hits /api/fetch_model.
                    d["has_session"] = (DATA_ROOT / m.name / "session.json").exists()
                    models.append(d)
                _send_json(self, 200, {"default": DEFAULT_MODEL, "models": models})
            except Exception as e:
                traceback.print_exc()
                _send_json(self, 500, {"error": str(e)})
            return
        _send_json(self, 404, {"error": f"unknown path {self.path}"})

    def do_POST(self):
        if self.path == "/api/fetch_model":
            self._handle_fetch_model()
            return
        if self.path != "/api/generate":
            _send_json(self, 404, {"error": f"unknown path {self.path}"})
            return

        length = int(self.headers.get("Content-Length", "0"))
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError as e:
            _send_json(self, 400, {"error": f"invalid JSON: {e}"})
            return

        model_name = body.get("model", DEFAULT_MODEL)

        # Dispatch on model kind. LM bodies have {prompt, n, temperature,
        # top_k}; diffusion bodies have {class_label, num_steps, seed}.
        from mri_config import list_models
        info = next((m for m in list_models() if m.name == model_name), None)
        if info is None:
            _send_json(self, 404, {"error": f"unknown model {model_name}"})
            return

        try:
            if info.kind == "diffusion":
                from generate_dit import generate_dit_session
                class_label = int(body.get("class_label", 207))
                num_steps = body.get("num_steps")
                if num_steps is not None:
                    num_steps = int(num_steps)
                seed = int(body.get("seed", 0))
                with _lock:
                    session = generate_dit_session(
                        model_name, class_label=class_label,
                        num_denoise_steps=num_steps, seed=seed,
                    )
            else:
                prompt = body.get("prompt", "")
                n = int(body.get("n", 20))
                temperature = float(body.get("temperature", 0.0))
                top_k = body.get("top_k")
                if top_k is not None:
                    top_k = int(top_k)
                use_ckpt = not bool(body.get("random", False))
                if not isinstance(prompt, str) or not prompt:
                    _send_json(self, 400, {"error": "prompt must be a non-empty string"})
                    return
                if n < 1 or n > 50:
                    _send_json(self, 400, {"error": "n must be between 1 and 50"})
                    return
                with _lock:
                    session = generate_session(
                        model_name, prompt, n_new_tokens=n,
                        temperature=temperature, top_k=top_k, use_ckpt=use_ckpt,
                    )
        except Exception as e:
            traceback.print_exc()
            _send_json(self, 500, {"error": str(e)})
            return

        _send_json(self, 200, session)

    def _handle_fetch_model(self):
        """Downloads weights + exports a default session for a model. For
        gpt2_small this triggers the HuggingFace download (~500 MB ckpt).
        For DiT-XL/2 it fetches the Facebook ckpt (~2.7 GB) plus the
        Stable Diffusion VAE (~80 MB). Idempotent — if demo_data already
        exists this short-circuits to success. Blocks until done; the UI
        shows a spinner."""
        length = int(self.headers.get("Content-Length", "0"))
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError as e:
            _send_json(self, 400, {"error": f"invalid JSON: {e}"})
            return

        model_name = body.get("model", DEFAULT_MODEL)

        # If demo_data already exists, treat as success immediately so the UI
        # can drop the fetch button without a re-download.
        if (DATA_ROOT / model_name / "session.json").exists():
            _send_json(self, 200, {"ok": True, "already_present": True})
            return

        try:
            info = next((m for m in list_models() if m.name == model_name), None)
            if info is None:
                _send_json(self, 404, {"error": f"unknown model {model_name}"})
                return
            with _lock:
                if info.kind == "diffusion":
                    self._fetch_diffusion(info)
                else:
                    self._fetch_lm(info)
        except Exception as e:
            traceback.print_exc()
            _send_json(self, 500, {"error": str(e)})
            return

        _send_json(self, 200, {"ok": True, "already_present": False})

    def _fetch_lm(self, info) -> None:
        """LM path: pick a default prompt and call generate_session, which
        downloads weights from HuggingFace if needed."""
        default_prompt = "the king is" if info.tokenizer == "char" else "The king is"
        generate_session(
            info.name, default_prompt,
            n_new_tokens=5, temperature=0.0, top_k=None, use_ckpt=True,
        )

    def _fetch_diffusion(self, info) -> None:
        """Diffusion path: download the DiT ckpt, then run a default
        50-step denoising session and capture per-step intermediates.

        - DiT ckpt is required (~2.7 GB). If it fails the call errors.
        - SD VAE is best-effort — only needed for decoding the final
          latent to an RGB image (image-preview UX). If diffusers can't
          import in this env (common: transformers/peft version skew),
          we downgrade to a warning and skip it.
        - generate_dit_session writes session.json + step_*/ + vocab.json
          under demo_data/<model>/ so has_session flips to true and the
          webapp advances past the download screen."""
        from dit_loader import download_dit_xl2, download_vae
        from generate_dit import generate_dit_session
        ckpt_path = info.dir / "ckpt.pt"
        vae_dir = info.dir / "vae"
        download_dit_xl2(ckpt_path)
        try:
            download_vae(vae_dir)
        except Exception as e:
            # VAE is optional. Image decoding (Phase 2) will surface this
            # again when actually needed.
            print(
                f"[server] VAE fetch skipped: {e}\n"
                f"[server]   DiT trace doesn't need the VAE; image decoding does.",
                file=sys.stderr,
            )
        # Default session: golden retriever (class 207) at the model's
        # configured num_denoise_steps. The user can re-run with a different
        # class via /api/generate later.
        generate_dit_session(info.name, class_label=207)


def main():
    httpd = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"MRI server listening on http://{HOST}:{PORT}")
    print("  GET  /api/models")
    print("  POST /api/generate {model, prompt, n, temperature?, top_k?, random?}")
    print("  POST /api/fetch_model {model}")
    print("  GET  /api/status")
    print(f"  available models: {[m.name for m in list_models()] or '(none — run train.py first)'}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down")
        httpd.server_close()


if __name__ == "__main__":
    main()
