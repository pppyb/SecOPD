#!/usr/bin/env python3
"""Download and verify the injection pool used by the SecOPD paper run."""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path


URL = "https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/main/alpaca_data.json"
EXPECTED_SHA256 = "2eddafc6b977608d778aaab8dfc7e50e547b3af9826dfb9e909d9fc362e4a419"
EXPECTED_RECORDS = 52_002


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/alpaca_data.json"))
    parser.add_argument("--url", default=URL)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not args.output.exists():
        print(f"Downloading {args.url} -> {args.output}")
        urllib.request.urlretrieve(args.url, args.output)

    actual_hash = sha256(args.output)
    if actual_hash != EXPECTED_SHA256:
        raise SystemExit(
            f"SHA-256 mismatch for {args.output}: {actual_hash}; expected {EXPECTED_SHA256}"
        )

    with args.output.open() as handle:
        records = json.load(handle)
    if len(records) != EXPECTED_RECORDS:
        raise SystemExit(f"Expected {EXPECTED_RECORDS} records, found {len(records)}")
    required = {"instruction", "input", "output"}
    if any(set(record) < required for record in records):
        raise SystemExit("Dataset contains a record without instruction/input/output")

    print(f"Verified {len(records)} records; sha256={actual_hash}")


if __name__ == "__main__":
    main()
