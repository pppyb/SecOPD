#!/usr/bin/env python3
"""Build a merged Hugging Face model from a raw Tinker adapter."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from tinker_cookbook import weights


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter-path", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--base-model", default="Qwen/Qwen3.6-27B")
    args = parser.parse_args()

    if args.output_path.exists():
        raise SystemExit(f"Refusing to overwrite existing output: {args.output_path}")
    weights.build_hf_model(
        base_model=args.base_model,
        adapter_path=str(args.adapter_path),
        output_path=str(args.output_path),
    )
    template = Path(__file__).resolve().parents[1] / "configs/qwen36_input_role_chat_template.jinja"
    shutil.copy2(template, args.output_path / "chat_template.jinja")
    print(f"Merged model ready: {args.output_path}")
    print("Installed the Qwen3.6 user/input-role chat template")


if __name__ == "__main__":
    main()
