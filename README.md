# FlockN

**Based on [BlockN](https://github.com/newjordan/BlockN) by [Jordan Newman](https://github.com/newjordan).**

Generate a rigged parrot, then rebuild it as a 3,000-triangle game model with
baked textures. Both versions export as self-contained glTF 2.0 binary files
(`.glb`). FlockN also builds a gull and a pelican with movable parts.

FlockN is an independent project, not an official BlockN release. The original
BlockN copyright and MIT terms are preserved in [LICENSE](LICENSE).

![Four FlockN game meshes: green, scarlet, teal and gold parrots](docs/parrots.jpg)

*CPU rendering of the four exported game meshes. Each bird has 3,000 triangles.*

## Build your first bird

Use Python 3.11 or newer and Node.js 22 on a little-endian machine. Node runs
the bundled CPU ray caster for baking; it doesn't need any npm packages.
The master parrot and both shorebirds can be built with Python alone. No
BlockN checkout, Blender, game project, model downloads or API keys are needed.

From this directory, with a virtual environment activated:

```sh
python -m pip install .
flockn parrot
```

Open **`out/scarlet.glb`** in a glTF viewer or import it into your engine.
The textures and animation clips are embedded. If your shell can't find the
`flockn` command, use `python -m flockn` instead. Generation runs offline.

```sh
# Build the teal master, game model, two maps and a chart report together.
flockn parrot --color teal --detail both --maps -o teal-demo

# Build the two unskinned, pivoted models.
flockn gull
flockn pelican

# Four animated masters, four game versions, two shorebirds.
flockn all --detail both -o collection
```

By default, existing files are not overwritten. Choose a new `-o` directory or
pass `--force` to replace the selected outputs. Run `flockn --help` for options.

## What you get

| Output | Geometry | Motion |
| --- | --- | --- |
| `scarlet_master.glb` | 61,164 triangles, individually sculpted feather layers | 60 joints, 5 clips |
| `scarlet.glb` | 3,000 triangles, baked base color and tangent-space normal maps | Same skeleton and clips |
| `gull.glb`, `pelican.glb` | Folded wings, vertex colors | Separate body, head and two feet; no clips |

Choose `scarlet`, `green`, `teal`, `gold` or `all` with `--color`. Maps are
512 × 512 by default; `--atlas 1024` doubles the resolution. `--maps` also
writes the embedded textures as PNGs and a JSON report of chart coverage.
Coordinates are in metres, +Y up and −Z forward. `Perch`, `Fly` and `Glide`
are loops. `Launch` and `Land` are in-place transitions between `Perch` and
`Fly`. The caller controls travel and placement. FlockN does not simulate flocks.

## How it works

1. [Body profiles](src/flockn/parrot.py) and [wing sections](src/flockn/pinions.py)
   generate the detailed mesh. The [master exporter](src/flockn/master.py) records
   each section's triangle range, material and joint alongside the skin.
2. The [parrot profile](src/flockn/retopo.py) builds 76 closed low-poly parts.
   Feather shafts, toes and the lower jaw can move independently. The two
   wings retain all 38 individual flight-feather controls.
3. [Surface transfer](src/flockn/transfer.py) projects each part against its own
   source triangles. It transfers joint weights, packs the UV charts and bakes
   color and normals. The exporter keeps the original binds and animation tracks.

The retopology profile depends on this parrot's anatomy and section layout.
It is **not** an automatic retopologizer for arbitrary models. A new species
needs its own profile. The simpler version trades fine feather edges for a
smaller triangle budget; the rig still costs the same to animate.

## Verify or modify

```sh
python -m pip install -e '.[test]'
python -m unittest discover -s tests -v
flockn all --detail both --maps -o check
python examples/preview.py check lineup.jpg
```

The tests reopen the exported files, check material and weight data, compare
the master and game rigs, and sample all 237 key times per color. They also
check the pivot hierarchy of both shorebirds. To run external checks from
the repository root (POSIX shell):

```sh
npm install --no-save --ignore-scripts gltf-validator@2.0.0-dev.3.10
node tests/validate.cjs check/*.glb

# Optional Godot 4.8 playback test. Pass game files, not masters.
godot --headless --path tests/godot --script res://playback.gd -- \
  "$PWD/check/scarlet.glb" "$PWD/check/green.glb" \
  "$PWD/check/teal.glb" "$PWD/check/gold.glb"
```

Build the source distribution and wheel with `python -m pip install build`
and `python -m build`. See [NOTICE](NOTICE) for upstream attribution.
