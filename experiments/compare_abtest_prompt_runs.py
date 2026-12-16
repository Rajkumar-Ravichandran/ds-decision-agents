#!/usr/bin/env python3
"""Compare paired guided and unprescribed A/B-agent prompt runs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dsal.abtest.ablation import compare_run_directories
from dsal.paths import RUNS_DIR
from dsal.run_paths import run_directory


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--guided", required=True, help="guided run directory name")
    parser.add_argument("--unprescribed", required=True, help="unprescribed run directory name")
    parser.add_argument("--out", required=True, type=Path, help="new JSON report path")
    args = parser.parse_args()

    try:
        report = compare_run_directories(
            run_directory(RUNS_DIR, args.guided), run_directory(RUNS_DIR, args.unprescribed)
        )
        with args.out.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(report, handle, indent=2, sort_keys=True)
            handle.write("\n")
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"Wrote comparison to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
