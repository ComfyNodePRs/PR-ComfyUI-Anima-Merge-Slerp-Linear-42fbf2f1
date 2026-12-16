#!/usr/bin/env python3
"""Record in bin/ which sources the binaries were built from.

--write  write bin/BUILD_INFO.json and bin/SHA256SUMS
--check  exit 0 if bin/ is complete and matches the current sources
"""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "bin"
SOURCES = [
    "rust",
    "scripts/build_native.py",
    "scripts/elfstack.py",
    "scripts/pgo_workload.py",
    "scripts/build_info.py",
    ".github/workflows/build.yml",
]
EXPECTED = [
    f"{platform}/_anima_merge_core.{flavor}.{'pyd' if platform.startswith('windows') else 'so'}"
    for platform in ("linux-x86_64", "linux-aarch64", "macos-universal2", "windows-x86_64", "windows-arm64")
    for flavor in ("abi3", "abi3t")
]


def source_hash():
    listing = subprocess.run(
        ["git", "ls-files", "-s", "--", *SOURCES], cwd=ROOT, check=True, capture_output=True
    ).stdout
    return hashlib.sha256(listing).hexdigest()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write():
    missing = [name for name in EXPECTED if not (BIN / name).is_file()]
    if missing:
        raise SystemExit(f"missing binaries: {missing}")
    (BIN / "SHA256SUMS").write_text("".join(f"{digest(BIN / name)}  {name}\n" for name in EXPECTED), newline="\n")
    info = {
        "source": source_hash(),
        "commit": os.environ.get("GITHUB_SHA"),
        "rustc": subprocess.run(["rustc", "--version"], capture_output=True, text=True, check=True).stdout.strip(),
        "optimisation": "LTO, PGO, BOLT (Linux)",
    }
    (BIN / "BUILD_INFO.json").write_text(json.dumps(info, indent=2) + "\n", newline="\n")


def check():
    try:
        current = json.loads((BIN / "BUILD_INFO.json").read_text())["source"] == source_hash()
    except (OSError, ValueError, KeyError):
        current = False
    return current and all((BIN / name).is_file() for name in EXPECTED)


if __name__ == "__main__":
    if sys.argv[1:] == ["--write"]:
        write()
    elif sys.argv[1:] == ["--check"]:
        sys.exit(0 if check() else 1)
    else:
        sys.exit(__doc__)
