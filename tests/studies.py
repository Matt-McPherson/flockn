"""Check one exported study pair, or build and verify the full experiment set."""

import argparse
import json
from pathlib import Path

import numpy as np

from flockn.animals import STUDIES
from flockn.cli import ALIASES, main
from flockn.gltf_io import Model

EXPECTED = {
    "gray-wolf": (286444, 52566, 47, "Idle Listen Howl Walk Trot"),
    "chinese-crested": (248026, 42628, 44, "Idle Listen PlayBow Walk Trot"),
    "bay-horse": (239446, 41956, 56, "Idle Walk Trot Canter Gallop"),
    "spider": (128099, 32489, 35, "Watch Scuttle Leap"),
    "silverback": (335275, 53215, 21, "Survey Stride Roar"),
    "thunderback": (618531, 78703, 21, "Survey Stride Roar"),
    "tideglass": (133360, 27608, 190, "Hover Swim Signal"),
    "tideglass-compact": (112752, 29152, 176, "Hover Swim Signal"),
    "emberling": (43762, 8792, 42, "Curious Chirp Fly Glide"),
    "basalt-drake": (148774, 16084, 45, "Watch Threat Fly Glide"),
}


def check(name, folder):
    name = ALIASES.get(name, name)
    study = STUDIES[name]
    full, reduced, joints, clips = EXPECTED[name]
    label = study.label
    master = Model(
        folder / (label + ("Master.glb" if study.paired else ".glb")), load_textures=False
    )
    game = Model(folder / (label + "Game.glb"), load_textures=False)
    assert (master.faces, game.faces) == (full, reduced), name
    assert master.bones == game.bones and len(set(game.bones)) == len(game.bones) == joints
    assert np.array_equal(master.ib, game.ib)
    for model in (master, game):
        assert "based on BlockN by Jordan Newman" in model.doc["asset"]["generator"]
        assert not any("uri" in item for item in model.doc["images"] + model.doc["buffers"])
        for q in model.prims:
            assert q["tex"] is None and q["normal_tex"] is None
            assert np.isfinite(q["p"]).all() and np.isfinite(q["n"]).all()
            assert q["j"].max() < joints and q["w"].min() >= 0
            np.testing.assert_allclose(q["w"].sum(1), 1.0, atol=1e-6)
    a, b = master.clips(), game.clips()
    assert a.keys() == b.keys() == set(clips.split())
    for clip in a:
        assert np.array_equal(a[clip], b[clip]), clip
    if study.paired:
        report = json.loads((folder / "clips.json").read_bytes())
        assert report["rig"] == joints
        assert report["lengths"] == {clip: len(seq) - 1 for clip, seq in a.items()}
        if study.family == "quadruped":
            assert 0 < report["speed"]["Walk"] < report["speed"]["Trot"]
        elif study.family == "eight-legged":
            assert report["speed"]["Scuttle"] == 0.05
        elif study.family == "knuckle-walker":
            assert np.isclose(report["speed"]["Stride"], 0.356 if name == "silverback" else 3.12)
    frames = sum(map(len, a.values()))
    print(
        f"Verified {name}: {full} -> {reduced} triangles, {joints} joints, {frames} matching poses"
    )
    return frames


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O: the checks require Python assertions.")
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", nargs=2, metavar=("TARGET", "EXISTING_DIRECTORY"))
    mode.add_argument("-o", "--out", type=Path, help="New directory for all study pairs")
    args = parser.parse_args()
    if args.check:
        target, path = args.check
        if target not in STUDIES and target not in ALIASES:
            parser.error("Expected a non-bird study target from flockn --help")
        check(target, Path(path))
    else:
        args.out.mkdir(parents=True)
        assert STUDIES.keys() == EXPECTED.keys()
        total = 0
        for name, study in STUDIES.items():
            folder = args.out / name
            extra = [] if study.paired else ["--detail", "both"]
            main([name, "-o", str(folder), *extra])
            total += check(name, folder)
        print(f"Verified {len(STUDIES)} pairs, {total} matching poses")
