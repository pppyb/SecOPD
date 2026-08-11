#!/usr/bin/env python3
"""Export a Tinker checkpoint to a correctly mapped Qwen3.6 PEFT adapter."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from tinker_cookbook import weights


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tinker-path", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-model", default="Qwen/Qwen3.6-27B")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    raw_dir = args.output_dir / "raw"
    adapter_dir = args.output_dir / "adapter"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if not (raw_dir / "adapter_model.safetensors").exists():
        weights.download(tinker_path=args.tinker_path, output_dir=str(raw_dir))

    if adapter_dir.exists():
        if not args.force:
            raise SystemExit(f"{adapter_dir} exists; pass --force to replace it")
        shutil.rmtree(adapter_dir)

    weights.build_lora_adapter(
        base_model=args.base_model,
        adapter_path=str(raw_dir),
        output_path=str(adapter_dir),
    )
    print(f"Adapter ready: {adapter_dir}")


if __name__ == "__main__":
    main()
