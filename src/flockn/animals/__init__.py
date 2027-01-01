"""Standalone creature studies. Run each solver in its own Python process."""

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory


@dataclass(frozen=True)
class Study:
    family: str
    folder: str
    label: str
    paired: bool = True

    def generate(self, detail=None):
        """Isolate study-local modules and release solver memory before delivery."""
        root = Path(__file__).resolve().parent
        if detail is not None and (self.paired or detail not in ("master", "game", "both")):
            raise ValueError("Fixed pair or invalid detail level")
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "model"
            env = {**os.environ, "PYTHONPATH": str(root.parents[1])}

            def run(script, *args):
                subprocess.run(
                    [sys.executable, str(script), "-o", str(out), *args],
                    cwd=tmp,
                    check=True,
                    env=env,
                )

            if self.folder == "dragon":
                from flockn.dragon import build_dragon

                out.mkdir()
                (out / "Emberling.glb").write_bytes(build_dragon())
            else:
                options = ["--compact"] if self.label == "TideglassCompact" else []
                run(root / self.folder / "build.py", *options)
            tiers = ["Master", "Game"] if self.paired else [""]
            if detail in ("game", "both"):
                run(root / "basalt_drake" / "bake.py", self.label)
                tiers.append("Game")
            expected = {self.label + tier + ".glb" for tier in tiers}
            if {p.name for p in out.glob("*.glb")} != expected:
                raise ValueError(f"Expected {sorted(expected)}")
            for path in sorted(out.iterdir()):
                if detail == "game" and path.name == self.label + ".glb":
                    continue
                if path.suffix in (".glb", ".json"):
                    yield path.name, path.read_bytes()


STUDIES = {
    "gray-wolf": Study("quadruped", "gray_wolf", "Flint"),
    "chinese-crested": Study("quadruped", "chinese_crested", "Pip"),
    "bay-horse": Study("quadruped", "bay_horse", "BayHorse"),
    "spider": Study("eight-legged", "coppercap", "Coppercap"),
    "silverback": Study("knuckle-walker", "silverback", "Basalt"),
    "thunderback": Study("knuckle-walker", "thunderback", "Cairn"),
    "tideglass": Study("swimmer", "tideglass", "Tideglass"),
    "tideglass-compact": Study("swimmer", "tideglass", "TideglassCompact"),
    "emberling": Study("skinned-flight", "dragon", "Emberling", False),
    "basalt-drake": Study("skinned-flight", "basalt_drake", "BasaltDrake", False),
}
