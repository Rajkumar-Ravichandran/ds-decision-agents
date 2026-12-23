#!/usr/bin/env python3
"""Build causal abstain portable summary and optional TraceBench discover + ship gate."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--require-zero-false-success",
        action="store_true",
        help="exit 1 when portable summary has any false success",
    )
    parser.add_argument(
        "--tracebench-import",
        action="store_true",
        help="run abstain-discover-import and discover-ship-gate when TraceBench sibling exists",
    )
    args = parser.parse_args(argv)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    portable_path = out_dir / "abstain-portable.json"

    build = subprocess.run(
        [
            sys.executable,
            str(ROOT / "eval" / "build_abstain_discover_summary.py"),
            "--run-id",
            args.run_id,
            "--rows",
            str(args.rows),
            "--out",
            str(portable_path),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if build.returncode != 0:
        sys.stderr.write(build.stderr or build.stdout)
        return build.returncode

    portable = json.loads(portable_path.read_text(encoding="utf-8"))
    false_successes = portable["summary"]["false_successes"]
    if args.require_zero_false_success and false_successes:
        print(f"{false_successes} causal false success(es)", file=sys.stderr)
        return 1

    if not args.tracebench_import:
        print(json.dumps({"status": "ok", "false_successes": false_successes}))
        return 0

    tracebench_root = Path(os.environ.get("TRACEBENCH_ROOT", ROOT.parent / "TraceBench"))
    tracebench_src = tracebench_root / "src"
    if not tracebench_src.is_dir():
        print("TraceBench sibling missing; portable summary only", file=sys.stderr)
        return 0

    env = os.environ.copy()
    env["PYTHONPATH"] = str(tracebench_src) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    discover_path = out_dir / "abstain-discover.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "tracebench",
            "abstain-discover-import",
            str(portable_path),
            "--json-out",
            str(discover_path),
        ],
        cwd=tracebench_root,
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr or proc.stdout)
        return proc.returncode

    ship = subprocess.run(
        [
            sys.executable,
            "-m",
            "tracebench",
            "discover-ship-gate",
            str(discover_path),
            "--json-out",
            str(out_dir / "ship-receipt.json"),
        ],
        cwd=tracebench_root,
        env=env,
        capture_output=True,
        text=True,
    )
    if ship.returncode != 0:
        sys.stderr.write(ship.stderr or ship.stdout)
        if not args.require_zero_false_success and false_successes:
            print(
                json.dumps(
                    {
                        "status": "expected_hold",
                        "false_successes": false_successes,
                        "discover": str(discover_path),
                    }
                )
            )
            return 0
        return ship.returncode

    print(json.dumps({"status": "ship", "false_successes": false_successes}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())