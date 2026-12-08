#!/usr/bin/env python3
"""Regenerate tests/data/architecture_baseline.json (engine governance).

Only run this when deliberately changing the architecture (creating a new
engine, moving a module, removing a cycle). Review the diff of the JSON to
confirm the change is intended — the architecture tests fail if the code
drifts away from this snapshot.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from architecture_governance import snapshot  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "tests" / "data" / "architecture_baseline.json"


def main() -> int:
    data = snapshot()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    print(f"wrote {OUT}")
    print(f"  sccs (cycles):              {len(data['sccs'])}")
    print(f"  cross-engine internal imps: {len(data['cross_engine_internal_imports'])}")
    print(f"  packages with __all__:      {len(data['public_api'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())