# FlockN

**Based on [BlockN](https://github.com/newjordan/BlockN) by [Jordan Newman](https://github.com/newjordan).**

FlockN builds animated animals from Python. Pick a species and export a GLB
with the geometry, textures, skeleton and motion inside. Try a wolf howling,
a jumping spider taking off, or the parrot below: **61,164 triangles for a
close-up, 3,000 for gameplay**, with the same 60 joints and five animations.

![The full-detail parrot and its game mesh unfold their wings, fly and land side by side](docs/parrot.gif)

*CPU preview of two exported GLBs. Left: 61,164 triangles. Right: 3,000.
The wingbeats are slowed down so you can compare the feathers.*

[Quick start](#quick-start) · [Animal experiments](#animal-experiments) · [Birds](#birds) · [Agent prompt](#agent-prompt) · [Diffusion examples](#diffusion-examples) · [Dragon studies](#dragon-studies) · [First Flame](#first-flame)

## Quick start

Download or clone this repository. From its root, use **Python 3.11+** in a
virtual environment and **Node.js 22** on a little-endian machine. Node runs
the included CPU texture baker. No npm packages, Blender, BlockN checkout,
GPU, model downloads or API keys are required to build the birds.

```sh
python -m pip install .
flockn parrot --color green --detail both --maps -o out/pair
```

Open **`out/pair/green.glb`** in a glTF viewer and play `Launch`, then `Fly`.
The textures, skin and animation tracks are inside the file. Try the same
clips on `green_master.glb` and look at the edges of the cheek feathers.
To make the animation at the top of this page, run:

```sh
python examples/compare.py out/pair/green_master.glb out/pair/green.glb out/pair/review.gif
```

**Python only?** Run `python -m flockn parrot --detail master -o out/full` to
get `out/full/scarlet_master.glb` without Node. You can also use `python -m flockn`
in place of `flockn` if the command isn't on your `PATH`. Generation runs
offline after installation. Choose a fresh `-o` directory for each run;
`--force` replaces existing outputs.

## Animal experiments

![Godot captures of Flint, Pip, Coppercap, a bay horse, Basalt, Cairn and the two Tideglass rigs](docs/animal-studies.jpg)

*Full-detail models in Godot, framed individually. These are renders of the
procedural meshes, not concept art. The animals are not shown to scale.*

These eight studies need **Python only** after installation. Each command
builds both levels with the same skeleton and animations. The two surfaces
are generated at different resolutions, not decimated from an imported mesh.
Give each study its own directory so the animation reports stay together.

```sh
flockn wolf -o out/flint
flockn dog -o out/pip
flockn spider -o out/coppercap
```

Open `out/coppercap/CoppercapGame.glb` and play `Leap`. Try the same clip on
`CoppercapMaster.glb` to see what changes in the brow hairs and leg tufts.
To check both exports from the checkout, run
`python tests/studies.py --check spider out/coppercap`.

| Base and generator | CLI target | Master → game triangles | Joints | In-place clips |
| --- | --- | ---: | ---: | --- |
| [Flint · gray wolf](examples/gray_wolf) | `wolf` or `gray-wolf` | 286,444 → 52,566 | 47 | Idle, Listen, Howl, Walk, Trot |
| [Pip · Chinese Crested](examples/chinese_crested) | `dog` or `chinese-crested` | 248,026 → 42,628 | 44 | Idle, Listen, PlayBow, Walk, Trot |
| [Coppercap · jumping spider](src/flockn/animals/coppercap) | `spider` | 128,099 → 32,489 | 35 | Watch, Scuttle, Leap |
| [Bay warmblood](examples/bay_horse) | `horse` or `bay-horse` | 239,446 → 41,956 | 56 | Idle, Walk, Trot, Canter, Gallop |
| [Basalt · gorilla](src/flockn/animals/silverback) | `silverback` | 335,275 → 53,215 | 21 | Survey, Stride, Roar |
| [Cairn · giant gorilla](src/flockn/animals/thunderback) | `thunderback` | 618,531 → 78,703 | 21 | Survey, Stride, Roar |
| [Tideglass · compact rig](src/flockn/animals/tideglass) | `tideglass-compact` | 112,752 → 29,152 | 176 | Hover, Swim, Signal |
| [Tideglass · extended rig](src/flockn/animals/tideglass) | `tideglass` | 133,360 → 27,608 | 190 | Hover, Swim, Signal |

**Using the rigs.** Units are metres, +Y is up and −Z is forward. For a
planted stride move the actor forward at `clips.json` → `speed` for the
active clip, scaled by playback rate. Coppercap scuttles at 0.05 m/s;
Basalt and Cairn stride at 0.356 and 3.12 m/s. The spider's leap is vertical.
Supply the swimming path yourself. The two Tideglass designs share their
mantle, but not the same arm and face joints. The one with fewer game
triangles actually needs more bones.

**Building another animal?** Start with a [motion family](src/flockn/animals/__init__.py).
Pip's bare skin made shoulder folds easy to spot. Flint reuses the sliding
upper-arm controls and adds thigh controls under the fur. Coppercap uses
eight four-joint chains; the knuckle-walkers plant the wrists as well as
the feet. [The shared exporter](src/flockn/animals/pair.py) shows how to
assemble a pair, replay the placements and bind the same motion to both.
These are experiments: inspect foot motion, fur and joint budgets at your
actual camera distance before putting many animals in a scene.

## Birds

![CPU renders of the four exported green, scarlet, teal and gold game parrots](docs/parrots.jpg)

| Model | Geometry | Motion |
| --- | --- | --- |
| Parrot master | 61,164 triangles · 32,876 vertices · layered feathers | 60 joints, including 38 flight-feather controls |
| Parrot game mesh | 3,000 triangles · 2,533 vertices · baked color and normal maps | Same bind pose, joints and five clips |
| Gull and pelican | Folded wings, vertex colors, separate body, head and feet | Four movable nodes each; no skeleton or clips |

```sh
# One scarlet game parrot, the default: out/scarlet.glb
flockn parrot

# Larger maps for a teal bird. Also save the two PNGs and a JSON chart report.
flockn parrot --color teal --atlas 1024 --maps -o out/teal

# Shorebirds need only Python.
flockn gull -o out/coast
flockn pelican -o out/coast

# 'all' keeps its original meaning: four parrot pairs plus two shorebirds.
flockn all --detail both --maps -o out/set
python examples/preview.py out/set out/lineup.jpg
```

Use `--color green`, `scarlet`, `teal`, `gold` or `all`. Choose `--detail game`,
`master` or `both`. The default bake is 512 × 512. `--maps` saves copies of
the embedded textures plus the per-part report, not extra files your engine
has to load. Run `flockn --help` for all options.

**Inspecting a skinned GLB in Python:** Use `flockn.gltf_io.Model(path, load_textures=False)`
for geometry or animation checks. `Model(path)` shares read-only
maps across primitives. The reader checks a 512 MiB per-process budget for
live decoded float maps before decoding a batch. Accessing `model.images`
also requests linear RGB versions of normal maps for re-encoding. Release
unused models and map references before loading more. This is not a limit
on total RAM, texture baking, or copies made by other tools.

**In your engine:** the birds use metres, +Y up and −Z forward. A perched
master is about 23 cm wide; in `Glide` it spans 1.02 m. Loop `Perch`, play
`Launch` once, then loop `Fly`. Blend into `Glide` for a coasting bird. Return
to `Fly` before playing `Land` once and looping `Perch` again. The clips are
in place: your game supplies the flight path, height and flock behaviour.

## Agent prompt

Give a coding agent the checkout and paste this prompt. The optional
[agent skill](.agents/skills/using-flockn/SKILL.md) includes the export recipes,
a rig comparison and instructions for designing new profiles. Agents that
don't discover project skills can read the file directly.

```text
Use the FlockN checkout to make a green parrot for a game. Read the README
and .agents/skills/using-flockn/SKILL.md first. Check the installed CLI and
use a fresh output folder. Do not overwrite any existing assets.

Build the detailed master and the 3,000-triangle game GLB with separate
512 px color and normal maps and the parts report. Reopen both GLBs.
Compare the joints, bind matrices and animation tracks, then render a
side-by-side GIF with examples/compare.py. Report the paths, measured
triangle counts, clip names, any visual differences and checks you skipped.
No concept generation, source changes or publishing are needed.
```

## Diffusion examples

These are **design references**, not inputs to the exporter. Start with a
reference sheet to decide proportions, colors and which parts need to move.
The species profile defines the actual geometry and motion in Python. You can
skip the image step entirely. The prompts below are shortened examples for
an image generator, not `flockn` commands.

### One shape, four palettes

![Green parrot: diffusion study on the left, CPU renders of the master and the game mesh beside it](docs/parrot.jpg)

*Left: a mirrored crop of the [diffusion palette study](docs/palettes-concept.jpg).
Center and right: CPU renders of the exported models. The game bird keeps a
moving lower jaw and separate toes. Individual cheek feathers become texture.*

**Reference sheet** · [See the original perched, portrait and flight views](docs/amazon-concept.jpg)

```text
Design one red-lored Amazon parrot for an illustrated adventure game.
Show a perched three-quarter view, a close-up of the hooked bill, and an
overhead glide. Keep the same compact body, red forehead, yellow cheeks,
blue flight feathers and short square tail in all three views. Show the
grip of the toes and both wing tips. Plain blue-gray background, no labels.
```

**Color study** · Use the first sheet as a reference if your tool supports it.

```text
Place four versions of this parrot on one branch at the same scale. Keep
the anatomy and lighting fixed. From left to right: leaf green with yellow
cheeks, scarlet with a cream face, teal with deep blue wings, and gold
with green shoulders. Leave space between the birds. Keep every tail in frame.
```

To try a different color scheme in code, start with `SWATCHES` in
[parrot.py](src/flockn/parrot.py) and the matching `PLUMES` and `TAILS` in
[pinions.py](src/flockn/pinions.py). Rebuild both versions so the baked color
matches the new master.

## How the game mesh works

1. **Build the moving parts together.** The [master builder](src/flockn/master.py)
   records each section's triangle range, material and joint. A folded wing and
   an extended wing are two poses of the same geometry.
2. **Rebuild around the joints.** The [parrot profile](src/flockn/retopo.py)
   constructs 76 closed parts rather than deleting triangles across the whole
   bird. A wing feather can still rotate without pulling its neighbour along.
3. **Transfer the surface.** The [baker](src/flockn/transfer.py) projects each
   part against its own source region, transfers skin weights, packs UVs and
   bakes base color and tangent-space normals. The exporter preserves the
   original bind matrices and [animation tracks](src/flockn/perform.py).

The result has **95.1% fewer triangles**, not 95.1% less animation work. The
rig still has 60 joints. The reconstruction profile knows the parrot's anatomy;
it cannot automatically retopologize an arbitrary imported model.

## Dragon studies

Both [Emberling](src/flockn/dragon) and the [Basalt Drake](src/flockn/animals/basalt_drake)
now build from code. By default each command writes a full-detail dragon
with Python alone. For the game meshes, install the optional UV packer
and use Node.js 22 for texture projection. No film assets are required.

```sh
flockn emberling -o out/young
flockn basalt-drake -o out/adult

python -m pip install ".[dragons]"
flockn emberling --detail both -o out/young-pair
flockn basalt-drake --detail both -o out/adult-pair
```

The pair contains `<Name>.glb` and `<Name>Game.glb`. Use `--detail game` to
keep only the game GLB. The bake uses a 1,024 px atlas for Emberling and
2,048 px for the Drake. UV packing may vary between builds. Leave room below
the root for the downstroke (over 2.13 m for the Drake).

Each strip reads left to right: **diffusion concept → full-detail model in
Godot → game mesh in Godot**. The two Godot views use matching poses and cameras.

### Emberling

![Emberling concept, full-detail Godot model and game mesh, with a close-up and a side view](docs/emberling.jpg)

The orange tail fin, swept horns and wing fingers still read in silhouette.
The smaller mesh keeps the blinking eyelids and articulated jaw, too.
[Full concept sheet](docs/emberling-concept.jpg) · [Flight comparison](docs/emberling-flight.jpg)

```text
Create a three-view design sheet for a curious young dragon with four
sturdy legs and two separate bat wings. Use ocean-teal scales, a cream
belly, amber eyes, ivory horns and orange sails stretched between four
fingers per wing. Echo the wing color in a leaf-shaped tail fin. Show the
whole animal, a face close-up and an unobstructed side profile. No text.
```

### Basalt Drake

![Basalt Drake concept, full-detail Godot model and game mesh showing the brow, scales and long wing profile](docs/basalt-drake.jpg)

On the adult, keep the spines, thumb hooks and wing tips as geometry.
Bake the smaller scale relief into the normal map. Compare the neck in the
close-up, then look at the wing edges from above.
[Full concept sheet](docs/basalt-drake-concept.jpg) · [Flight comparison](docs/basalt-drake-flight.jpg)

```text
Make a natural-history plate of a mature, low-slung dragon with four legs
and a separate pair of wings. Give it a long narrow snout, heavy brow,
worn basalt scales, swept horns and rust-brown wing membranes. Show a
strict side view, a three-quarter head study and a level glide from above.
Use soft daylight and a neutral backdrop. Keep the entire wingspan visible.
```

| Study | Master → game triangles | Reduction | Rig retained | Godot pose samples |
| --- | ---: | ---: | --- | ---: |
| Emberling | 43,762 → 8,792 | 79.9% | 42 joints · 4 clips | 304 |
| Basalt Drake | 148,774 → 16,084 | 89.2% | 45 joints · 4 clips | 430 |

Together the two meshes went from 192,536 to 24,876 triangles, an **87.1%**
reduction. Both passed glTF validation without errors or warnings. The game
and master silhouettes overlapped by more than 98% in each of five tested
whole-body views per dragon, measured as intersection over union. That's a
check on the outline, not a measure of texture fidelity.

### Prompt for a new creature profile

```text
Use FlockN as a code reference to design a new creature: a small fruit bat.
This is a new profile, not an existing export option. Start with a side
view and a top-down glide. Identify the joints, wing membrane attachments
and silhouette features that must survive at game distance. Propose a
triangle budget and two test poses before implementing the profile.

Keep the bird commands working. Build a master and a separate game mesh,
then compare them with the same camera, poses and lighting. Check that the
wing membrane stays attached through a full stroke. Report actual counts,
rig and clip differences, validation results and any untested assumptions.
```

## First Flame

[![A Godot frame from First Flame: the Basalt Drake breathes fire across a canyon](docs/first-flame.jpg)](docs/first-flame.mp4)

**[Watch or download First Flame](docs/first-flame.mp4)** · 32 seconds · MP4 · stereo

The short uses the full-detail dragons in Godot. Python-generated motion was
baked into the GLBs; the scene adds camera work, fire and original sound effects.
The [AI-generated canyon backdrop](docs/valley-concept.jpg) is part of the film,
not a texture on either creature. If your repository viewer doesn't play video,
open `docs/first-flame.mp4` locally.

## Verify a build

From the repository root, use a fresh output folder. The Python tests reopen
the files, compare rigs and animation tracks, sample 237 key times per color,
check baked maps and weights, and inspect the shorebird pivots.

```sh
python -m pip install -e ".[test]"
python -m unittest discover -s tests -v
flockn all --detail both --maps -o check
```

To rebuild all ten non-bird experiments and verify all twenty GLBs, use
`python -m pip install ".[test,dragons]"` and `python tests/studies.py -o studies-out`.
The script runs one solver at a time and compares joint names, inverse binds,
weights and every keyed pose. Use a new directory. On a POSIX shell you can
also pass `studies-out/*/*.glb` to the validator below.

Optional external checks (POSIX shell). The command below checks all ten bird GLBs.
The Godot 4.8 playback test takes **only the four game parrots** and samples
948 poses across them.

```sh
npm install --no-save --ignore-scripts gltf-validator@2.0.0-dev.3.10
node tests/validate.cjs check/*.glb
godot --headless --path tests/godot --script res://playback.gd -- \
  "$PWD/check/scarlet.glb" "$PWD/check/green.glb" \
  "$PWD/check/teal.glb" "$PWD/check/gold.glb"
```

Build a source distribution and wheel with `python -m pip install build`
followed by `python -m build`.

## License and credit

FlockN is an independent project based on Jordan Newman's procedural modeling
work in [BlockN](https://github.com/newjordan/BlockN). It has no BlockN runtime
dependency. See [LICENSE](LICENSE) for the original MIT terms and [NOTICE](NOTICE)
for attribution.
