#!/usr/bin/env python3
"""Fail if release files contain credentials, private paths, or unexpected artifacts."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", ".vendor", ".venv", "runtime", "outputs"}
SECRET_PATTERNS = {
    "OpenAI key": re.compile(r"sk-(?:proj-)?[A-Za-z0-9_-]{20,}"),
    "Gemini key": re.compile(r"AQ\.[A-Za-z0-9_-]{20,}"),
    "W&B key": re.compile(r"wandb_v1_[A-Za-z0-9_-]{20,}"),
    "Hugging Face token": re.compile(r"hf_[A-Za-z0-9]{20,}"),
    "Tinker key": re.compile(r"tml-[A-Za-z0-9_-]{20,}"),
}
PRIVATE_PATHS = re.compile(r"/(?:home/(?:user|ubuntu|yibop)|scr2)/")
IPV4 = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")
ALLOWED_IPS = {"0.0.0.0", "127.0.0.1"}
ALLOWED_BINARY_FILES = {
    Path("docs/assets/motivation.png"),
    Path("docs/assets/overview.png"),
    Path("docs/assets/secopd-overview.mp4"),
    Path("docs/assets/sep-tradeoff.png"),
}


def tracked_files() -> list[Path]:
    result = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return [ROOT / line for line in result.stdout.splitlines() if line]


def main() -> None:
    errors: list[str] = []
    for path in tracked_files():
        relative = path.relative_to(ROOT)
        if any(part in SKIP_DIRS for part in relative.parts) or not path.is_file():
            continue
        if path.stat().st_size > 20 * 1024 * 1024:
            errors.append(f"large file ({path.stat().st_size} bytes): {relative}")
            continue
        try:
            text = path.read_text()
        except UnicodeDecodeError:
            if relative in ALLOWED_BINARY_FILES:
                continue
            errors.append(f"binary file: {relative}")
            continue
        for label, pattern in SECRET_PATTERNS.items():
            if pattern.search(text):
                errors.append(f"{label} pattern: {relative}")
        if PRIVATE_PATHS.search(text):
            errors.append(f"private machine path: {relative}")
        # Requirements lock files contain many four-component CUDA versions
        # that are syntactically indistinguishable from IPv4 addresses.
        if relative.parts[0] != "requirements":
            for match in IPV4.finditer(text):
                if match.group() not in ALLOWED_IPS:
                    errors.append(f"non-local IP address {match.group()}: {relative}")

    if errors:
        raise SystemExit("Release audit failed:\n- " + "\n- ".join(sorted(set(errors))))
    print(f"Release audit passed for {len(tracked_files())} files")


if __name__ == "__main__":
    main()
