"""One-shot static export: runs a single forward over the prompt and writes
a single-step session under demo_data/<model>/.
"""

from __future__ import annotations

import argparse

from generate import generate_session
from mri_config import DEFAULT_MODEL, load_model_info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--prompt", default="the king is")
    parser.add_argument("--random", action="store_true")
    args = parser.parse_args()

    session = generate_session(
        args.model, args.prompt, n_new_tokens=1,
        temperature=0.0, top_k=None, use_ckpt=not args.random,
    )

    info = load_model_info(args.model)
    print(f"model:   {info.display_name} ({info.name})  ~{info.estimated_params():,} params")
    print(f"weights: {session['model']['weights_source']}")
    print(f"prompt:  {session['prompt']!r}")
    step0 = session["steps"][0]
    print(f"argmax next char: {step0['argmax_token_str']!r}")
    print("Top-5:")
    for p in step0["top_k"]:
        s = p["token_str"].replace("\n", "\\n")
        print(f"  {s!r:>5}  {p['prob']:.3f}")


if __name__ == "__main__":
    main()
