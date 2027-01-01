"""Build portable, self-contained glTF animals without a project checkout."""

import argparse
import json
import shutil
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path

from .animals import STUDIES

COLORS = ("scarlet", "green", "teal", "gold")
SHOREBIRDS = ("gull", "pelican")
ALIASES = {"wolf": "gray-wolf", "dog": "chinese-crested", "horse": "bay-horse"}


def build_parrot(color, detail, atlas, maps):
    from .master import build_master

    master = build_master(color)
    if detail in ("master", "both"):
        yield f"{color}_master.glb", master
    if detail in ("game", "both"):
        from .retopo import retopologize

        glb, albedo, normals, stats = retopologize(master, size=atlas)
        yield f"{color}.glb", glb
        if maps:
            yield f"{color}_albedo.png", albedo
            yield f"{color}_normal.png", normals
            yield f"{color}_parts.json", (json.dumps(stats, indent=2) + "\n").encode()


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="flockn",
        description="Generate animal GLBs. Based on BlockN by Jordan Newman.",
        epilog="'all' builds birds only. Game parrots need Node.js 22; game dragons also need xatlas. Use a new folder per study.",
    )
    parser.add_argument("--version", action="version", version=f"FlockN {version('flockn')}")
    parser.add_argument("species", choices=("parrot", *SHOREBIRDS, "all", *STUDIES, *ALIASES))
    parser.add_argument(
        "--color", choices=(*COLORS, "all"), help="Default: scarlet, or all for 'all'."
    )
    parser.add_argument(
        "--detail",
        choices=("game", "master", "both"),
        help="Parrots (default game) and dragons (default master).",
    )
    parser.add_argument(
        "--atlas", type=int, choices=(512, 1024), help="Baked map size. Default: 512."
    )
    parser.add_argument("--maps", action="store_true", help="Also save PNG maps and chart data.")
    parser.add_argument("-o", "--out", type=Path, default=Path("out"), help="Output directory.")
    parser.add_argument("--force", action="store_true", help="Replace existing output files.")
    args = parser.parse_args(argv)
    args.species = ALIASES.get(args.species, args.species)
    parrot = args.species in ("parrot", "all")
    study = STUDIES.get(args.species)
    dragon = study is not None and study.family == "skinned-flight"
    detail = args.detail or "game"
    if not parrot and (args.color or args.maps or args.atlas):
        parser.error("Only the parrot has color, atlas and map options.")
    if not parrot and not dragon and args.detail:
        parser.error("Only parrots and dragons take --detail.")
    if dragon and args.detail in ("game", "both"):
        if find_spec("xatlas") is None or not shutil.which("node"):
            parser.error(
                'Dragon baking needs Node.js 22 and xatlas. Install ".[dragons]" or use --detail master.'
            )
    if detail == "master" and (args.maps or args.atlas):
        parser.error("Use --detail game or both for texture baking.")
    if parrot and detail != "master" and not shutil.which("node"):
        parser.error("Install Node.js 22 for baking or use --detail master.")
    if args.out.exists() and not args.out.is_dir():
        parser.error(f"Not a directory: {args.out}")
    color = args.color or ("all" if args.species == "all" else "scarlet")
    colors = COLORS if color == "all" else (color,)

    # Generate in memory, then check every destination before writing the batch.
    outputs = {}
    if parrot:
        for skin in colors:
            outputs.update(build_parrot(skin, detail, args.atlas or 512, args.maps))
    if study:
        outputs.update(study.generate(args.detail))
    if args.species in (*SHOREBIRDS, "all"):
        from .puppet import assemble

        for species in SHOREBIRDS if args.species == "all" else (args.species,):
            outputs[f"{species}.glb"] = assemble(species)
    args.out.mkdir(parents=True, exist_ok=True)
    for name in outputs:
        path = args.out / name
        if path.is_symlink() or (path.exists() and not path.is_file()):
            parser.error(f"Not a regular file: {path}")
        if path.exists() and not args.force:
            parser.error(f"File already exists: {path}. Choose another --out or pass --force.")
    for name, data in outputs.items():
        path = args.out / name
        with path.open("wb" if args.force else "xb") as file:
            file.write(data)
        print(f"{path} ({len(data):,} bytes)")
    return 0
