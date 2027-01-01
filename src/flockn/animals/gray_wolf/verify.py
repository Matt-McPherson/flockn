"""Check both exported meshes, skins and baked poses against the assembly reports."""

import argparse
import json
from pathlib import Path

import audit
import fitted
import numpy as np


def verify(folder, full):
    results = {}
    results["Game"], game = audit.inspect(folder, "Game", full)
    results["Master"], master = audit.inspect(folder, "Master", full)
    assert game.bones == master.bones and np.array_equal(game.ib, master.ib)
    a, b = game.clips(), master.clips()
    assert a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)
    if full:
        for tier in results:
            fitted.inspect(folder, tier)
    print("Identical bind matrices and all playback poses")
    (folder / "quality.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("This test requires Python assertions (remove -O).")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Output folder from build.py")
    parser.add_argument(
        "--full",
        action="store_true",
        help="Check both torso meshes and sample attachments and intersections",
    )
    args = parser.parse_args()
    verify(args.folder, args.full)
