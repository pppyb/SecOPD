#!/usr/bin/env python3
"""Create a symlink-only model staging directory to isolate evaluator outputs."""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()

    source = args.source.resolve()
    destination = args.destination.resolve()
    if not source.is_dir():
        raise SystemExit(f"Missing source model: {source}")
    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.iterdir()):
        raise SystemExit(f"Refusing to use non-empty staging directory: {destination}")

    allowed_suffixes = {".json", ".jinja", ".txt", ".model", ".safetensors"}
    for item in source.iterdir():
        if item.is_file() and item.suffix in allowed_suffixes:
            os.symlink(item, destination / item.name)

    required = ["config.json"]
    missing = [name for name in required if not (destination / name).exists()]
    if missing:
        raise SystemExit(f"Staged model is missing: {', '.join(missing)}")
    print(f"Staged model assets in {destination}")
