# Pip · Chinese Crested

Pip is a deliberately hairless study of canine skin and motion. Without a
crest, socks or tail plume, you can see how the shoulders move under the
skin and how the neck meets the head. The mottling is generated in the
rest pose so the marks move with the skin.

![Pip in Godot: master above, game mesh below](portrait.jpg)

| File | Triangles | Vertices | Joints |
| --- | ---: | ---: | ---: |
| PipGame.glb | 42,628 | 28,126 | 44 |
| PipMaster.glb | 248,026 | 141,930 | 44 |

Both GLBs contain the textures, skin and five in-place clips: **Idle**,
**Listen**, **PlayBow**, **Walk** and **Trot**. Units are metres, +Y is up
and −Z is forward. Move the actor forward at **0.43636 m/s** for Walk or
**0.908 m/s** for Trot at normal playback. The exact values are in
`clips.json` and the animation extras. The paws move as units and the mouth
stays closed. These movements are procedural, not motion capture.

## Rebuild and check

Run from the repository root in a Python 3.11 virtual environment. Use a
new output directory. After installation the build runs offline; the eye
checks use Node.js 22 with no npm packages.

```sh
python -m pip install ".[test]"
flockn dog -o out/pip
python src/flockn/animals/chinese_crested/verify.py out/pip --full
```

The release build used NumPy 2.4.6, SciPy 1.17.1, trimesh 5.2.5, Pillow
13.0.0 and NetworkX 3.6.1. For reproducible numerical results, set
`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`.

In the [generator](../../src/flockn/animals/chinese_crested), `dog.py`
defines the landmarks in millimetres. `model/` generates the
surfaces, `dermis.py` bakes the skin maps, and `flex.py` distributes the
pull of each upper arm across the chest. `motion.py` solves the limbs and
animates the face, ears and tail. `build.py` writes and replays each
placement file before exporting the GLB and its JSON report. No reference
photos, external meshes or separate BlockN installation are needed.

`verify.py` reopens both meshes, checks seams, planted paws, eyelid
closure and matching poses, then writes `quality.json`. `--full` adds
sampled attachment and intersection tests. To play all five clips on both
meshes in Godot 4.8, run:

```sh
godot --headless --path examples/chinese_crested/godot --script res://playback.gd -- "$PWD/out/pip"
```

![Pip's game mesh at 45-degree intervals in Godot](turnaround.jpg)

FlockN is based on [BlockN](https://github.com/newjordan/BlockN) by
[Jordan Newman](https://github.com/newjordan). See [LICENSE](../../LICENSE)
and [NOTICE](../../NOTICE).
