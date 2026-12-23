#!/usr/bin/env python3
"""Grade a TraceBench RELAI discover JSON for ship/hold."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from dsal.relai_discover_ship_receipt import grade_relai_discover_for_ship


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: verify_relai_discover_ship.py <discover.json>", file=sys.stderr)
        return 2
    path = Path(sys.argv[1])
    audit = json.loads(path.read_text(encoding="utf-8"))
    receipt = grade_relai_discover_for_ship(audit)
    print(
        f"decision={receipt.decision} passed={receipt.passed} "
        f"high_findings={receipt.high_confidence_findings}",
    )
    for reason in receipt.reasons:
        print(f"  - {reason}")
    return 0 if receipt.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())