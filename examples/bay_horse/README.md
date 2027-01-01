# Bay horse

Two skinned GLBs of one bay warmblood with a narrow blaze, dark points and
a wind-swept mane. The muzzle, recessed nostrils and eye sockets belong to
one closed head surface. The mane is built from layered strips; their edges
are most visible from behind on the game mesh.

![Godot head comparison, master above and game below](tiers.jpg)

## Rebuild from source

Run at the repository root, in a Python 3.11 virtual environment. Install the
checkout, not an unrelated package of the same name. Use a new output directory.

```sh
python -m pip install ".[test]"
flockn horse -o out/bay
python src/flockn/animals/bay_horse/verify.py out/bay
```

The [generator](../../src/flockn/animals/bay_horse) runs offline.
`contract.py` defines the landmarks in millimetres.
`model/` generates the anatomy and face, `groom.py` makes the mane and tail,
and `motion.py` solves the limbs and animates the facial controls. `build.py`
replays each placement file, bakes the materials and writes the animated GLBs.
The adjacent JSON files record the sections, placement, rig, counts and checksums.
No reference artwork, editor installation or external meshes are needed.

| File | Triangles | Vertices | Joints |
| --- | ---: | ---: | ---: |
| BayHorseGame.glb | 41,956 | 25,922 | 56 |
| BayHorseMaster.glb | 239,446 | 133,790 | 56 |

Play **Idle**, **Walk**, **Trot**, **Canter** or **Gallop** on either model.
Loop in place. The models use metres, +Y up and −Z forward. For planted
hooves, move the actor along −Z at the speed in `clips.json` (respectively
0, 1.297, 2.945, 4.314 and 7.2 m/s at normal playback).

The optional full check requires Node.js 22 for the eyelid visibility test.
It samples both blinks, checks muzzle motion and tests the exported surface
across material and UV splits. These are sampled checks, not collision guarantees.

```sh
python src/flockn/animals/bay_horse/verify.py out/bay --full
```

![Game mesh in Godot at 45 degree intervals](turnaround.jpg)

FlockN is based on [BlockN](https://github.com/newjordan/BlockN) by
[Jordan Newman](https://github.com/newjordan). See [LICENSE](../../LICENSE)
and [NOTICE](../../NOTICE).
