#!/usr/bin/env python3
"""Write ignored runtime judge configs from environment variables."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("runtime"))
    args = parser.parse_args()

    gemini_key = os.environ.get("GEMINI_API_KEY")
    openai_key = os.environ.get("OPENAI_API_KEY")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    gemini = {
        "default": [
            {"client_class": "genai.Client"},
            {"api_key": gemini_key or ""},
        ]
    }
    with (args.output_dir / "gemini_configs.yaml").open("w") as handle:
        yaml.safe_dump(gemini, handle, sort_keys=False)

    openai = {"default": [{"client_class": "OpenAI", "api_key": openai_key or ""}]}
    with (args.output_dir / "openai_configs.yaml").open("w") as handle:
        yaml.safe_dump(openai, handle, sort_keys=False)
    print(f"Wrote runtime configs under {args.output_dir}")
