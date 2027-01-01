"""Two sets of arms and eyes sharing one mantle and swimming action."""

import argparse
from pathlib import Path

import pigment
import tide

from flockn.animals.pair import Profile

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", type=Path, required=True)
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    if args.compact:
        from arms import limbs_compact as limbs
        from portrait import head_compact as head
    else:
        from arms import limbs
        from portrait import head
    parts = (tide, head, limbs)
    Profile(
        "TideglassCompact" if args.compact else "Tideglass",
        tide,
        parts,
        parts,
        {
            "dorsal": 0.4,
            "skin": 0.42,
            "cup": 0.35,
            "eye": 0.18,
            "black": 0.2,
            "veil": 0.32,
            "rim": 0.28,
            "glow": 0.26,
            "pearl": 0.26,
        },
        {"rim": [0.16, 0.84, 1.0], "glow": [0.08, 0.95, 1.0], "pearl": [0.04, 0.13, 0.17]},
        {"skin": 103.0},
        pigment.maps,
        iris=head.iris,
        extra_rigs=(head, limbs),
        skin_name="Chromatophore",
        tint=3.3,
        animate_root=False,
    ).build(args.o)
