# Flint · Gray wolf

Flint has a silver winter coat, dark saddle, pale cheek fans and a
charcoal-tipped brush. A moving jaw, teeth and tongue support a sustained
howl. The underlying canine rig adapts the sliding shoulder controls from
Pip, the hairless Chinese Crested study, and adds thigh controls.

![Flint in Godot: profile, close-up, game mesh and howl](portrait.jpg)

| File | Triangles | Vertices | Joints |
| --- | ---: | ---: | ---: |
| FlintGame.glb | 52,566 | 48,566 | 47 |
| FlintMaster.glb | 286,444 | 219,428 | 47 |

Both meshes include textures, skin and five in-place clips: **Idle**,
**Listen**, **Howl**, **Walk** and **Trot**. Units are metres, +Y is up and
−Z is forward. Move the actor at **1.0125 m/s** for Walk or **2.22 m/s** for
Trot at normal playback. See `clips.json` and the animation extras. Preserve
the alpha mask on the guard hairs and the second UV set on the nose.

Walk and Trot use procedural canine motion, not measured wolf gait. The
walk has a stiff foreleg swing. Ground-contact checks measure paw slip,
not the naturalness of the stride. The GLBs contain no audio.

## Rebuild and check

Run from the repository root in a Python 3.11 virtual environment. Use a
new output directory. After installation the build runs offline; the eye
checks use Node.js 22 with no npm packages.

```sh
python -m pip install ".[test]"
flockn wolf -o out/flint
python src/flockn/animals/gray_wolf/verify.py out/flint --full
```

The release build used NumPy 2.4.6, SciPy 1.17.1, trimesh 5.2.5, Pillow
13.0.0 and NetworkX 3.6.1. For reproducible numerical results, set
`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`.

In the [generator](../../src/flockn/animals/gray_wolf), `dog.py` defines
the landmarks in millimetres. `mantle/`, `head/` and
`extremities/` generate the surfaces. `coat.py` bakes the undercoat and
adds individually skinned guard hairs. `flex.py` and `motion.py` control
the skin and joints. `build.py` writes and replays each placement file
before exporting the GLB and its JSON report. No external meshes, reference
images or separate BlockN installation are needed.

`verify.py` reopens both meshes, checks seams, planted paws, eyelid
closure and matching poses, then writes `quality.json`. `--full` adds
sampled checks at the chest, throat, eyes, ears and moving mouth surfaces.
To play all five clips on both meshes in Godot 4.8, run:

```sh
godot --headless --path examples/gray_wolf/godot --script res://playback.gd -- "$PWD/out/flint"
```

![Flint's game mesh at 45-degree intervals in Godot](turnaround.jpg)

FlockN is based on [BlockN](https://github.com/newjordan/BlockN) by
[Jordan Newman](https://github.com/newjordan). See [LICENSE](../../LICENSE)
and [NOTICE](../../NOTICE).
