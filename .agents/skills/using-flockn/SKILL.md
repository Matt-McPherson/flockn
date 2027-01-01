---
name: using-flockn
description: Build and check procedural animal GLBs with FlockN. Use for birds, wolves, dogs, horses, spiders, gorillas, Tideglass, dragons, master versus game mesh comparisons, texture baking or a new creature profile.
---

# Using FlockN

## Choose the deliverable

Work from the supplied FlockN checkout. Read its README and `pyproject.toml` and confirm the available targets with `python -m flockn --help`. Use an isolated Python 3.11+ environment on a little-endian machine. Install from the checkout with `python -m pip install .` or use `python -m pip install -e ".[test]"` for development. Check `node --version` for Node.js 22 when baking or rendering previews. No npm packages are needed for those steps.

Use a new output directory for each run. Replace the sample paths below if they exist. Do not use `--force` without explicit permission to replace files.

| Request | Example command |
| --- | --- |
| Animated game parrot | `python -m flockn parrot --color green -o out/bird` |
| Full-detail parrot, no Node.js | `python -m flockn parrot --color green --detail master -o out/full` |
| Matching pair with separate map files | `python -m flockn parrot --color green --detail both --maps -o out/pair` |
| Four pairs and both shorebirds | `python -m flockn all --detail both --maps -o out/set` |
| Pivoted shorebird | `python -m flockn gull -o out/coast` or `python -m flockn pelican -o out/coast` |
| Wolf, dog or horse pair | `python -m flockn wolf -o out/flint` (or `dog`, `horse` separately) |
| Jumping spider pair | `python -m flockn spider -o out/coppercap` |
| Knuckle-walker pair | `python -m flockn silverback -o out/basalt` or `python -m flockn thunderback -o out/cairn` |
| Swimming pair | `python -m flockn tideglass -o out/tide` or `python -m flockn tideglass-compact -o out/compact` |
| Dragon master | `python -m flockn emberling -o out/young` or `python -m flockn basalt-drake -o out/adult` |
| Dragon pair | Install `python -m pip install ".[dragons]"` and Node.js 22, then `python -m flockn emberling --detail both -o out/flight` |

`all` covers birds only. For parrots choose `green`, `scarlet` (default), `teal`, `gold` or `all`. Use `--atlas 1024` instead of the default 512 only for a requested larger parrot bake. Never supply map options to a master-only export. Report missing dependencies rather than substituting a master for the requested game mesh.

Animal experiments other than dragons always write both levels. Use a separate directory per command: `clips.json` belongs to one animal. For the wolf, dog, horse, spider, knuckle-walkers, Tideglass or a dragon pair, run `python tests/studies.py --check wolf out/flint` with the matching target and folder. Compare the joint list, inverse binds, evaluated animation keys and triangle counts. Look up travel speeds in `clips.json` (metres/second) and the experiment table in the README; the moving actor is external. For dragons compare `<Name>.glb` to `<Name>Game.glb`. The profiled game meshes are not a general-purpose reducer.

## Check the actual export

1. Reopen the requested files. For a parrot pair, use the following Python check from the checkout, adjusting the path and color. Run without `-O` so assertions execute.

   ```python
   from pathlib import Path
   import numpy as np
   from flockn.gltf_io import Model

   folder = Path("out/pair")
   master = Model(folder / "green_master.glb", load_textures=False)
   game = Model(folder / "green.glb", load_textures=False)
   assert (master.faces, game.faces) == (61164, 3000)
   assert game.doc["asset"]["extras"]["sourceSha256"] == master.sha
   assert master.bones == game.bones and len(game.bones) == 60
   assert np.array_equal(master.ib, game.ib)
   a, b = master.clips(), game.clips()
   assert a.keys() == b.keys() == {"Perch", "Launch", "Fly", "Glide", "Land"}
   assert all(np.array_equal(a[k], b[k]) for k in a)
   print(master.faces, game.faces, len(game.bones), list(b))
   ```

2. For `--maps`, check `<color>_albedo.png`, `<color>_normal.png` and `<color>_parts.json`. The game GLB embeds the maps. For a visual comparison, run `python examples/compare.py out/pair/green_master.glb out/pair/green.glb out/pair/review.gif`. Use `python examples/preview.py out/set out/set/lineup.jpg` only with all four game colors. Label these CPU previews, not engine captures.
3. For shorebirds, inspect the `body`, `head`, `left` and `right` nodes in a glTF viewer. Do not use the skinned parrot reader. Expect pivots, not flight clips. For a changed generator, run `python -m unittest discover -s tests -v`. Follow the README for optional glTF validation and Godot playback; distinguish those checks from the unit tests.
4. Return the file paths, measured geometry and motion, checks run, and any missing verification. For engine integration, use metres, +Y up, −Z forward. Move the actor externally. Loop `Perch`, `Fly` and `Glide`; play `Launch` and `Land` once.

## Keep texture memory bounded

For topology checks, build `trimesh.Trimesh(q["p"], q["f"])` from each untextured primitive in `game.prims` before splitting. For general GLBs, load with `trimesh.load_scene(path, skip_materials=True)`. Avoid combining and splitting textured scenes: some library versions copy every map into every part.

For appearance checks, use `Model(path)` and share the read-only `tex` and `normal_tex` arrays. Copy only the map being edited. Release unused models and parts between batches. On a texture budget error, reduce the set of live maps rather than retrying the same job. Limit total job memory separately for large or concurrent builds.

## Extend only when requested

Treat a new species or an unsupported budget as development work, not a hidden CLI flag. Use a drawing or optional diffusion sheet as a visual brief, never as a direct mesh input. Agree on proportions, joint motion, target views, clips and budget. Do not call an image service just to export a bird.

- For palette work, inspect `SWATCHES` in `src/flockn/parrot.py`, `PLUMES` and `TAILS` in `pinions.py`, and `COLORS` in `cli.py`. Check code and tests that assume four colors. Rebuild both levels and compare the rig, not just the thumbnail.
- For new anatomy, first prove one silhouette and its moving pivots. Use `master.py` and `perform.py` as examples of named surface regions, skinning and in-place motion. Define a separate species profile rather than feeding an unrelated GLB to `retopo.py`.
- Build the cheaper shapes around the moving joints, then use `transfer.py` as a reference for mapping detail back to each region. Compare corresponding poses at the same camera scale, check contact points and deformation, and report measured trade-offs. Preserve existing commands, tests, attribution and license notices.
