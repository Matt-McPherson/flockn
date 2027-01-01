"""Flint — erect pinnae, fore and hind paws. All coordinates in mm."""

import dog

from flockn import anatomy as a

from . import ears, paws


def parts(game):
    """Yield name, material, triangles (position | unit normal | sRGB)."""
    ear = ears.pinna(game)
    yield "earR", "coat", ear
    yield "earL", "coat", a.mirror(ear)
    yield from paws.parts(game)


def bones():
    return {"ear" + side: ("head", dog.EAR * [sign, 1, 1]) for side, sign in dog.SIDES}


def weights(name, p):
    if name.startswith("ear"):
        # Seat the root fully; delay the inner margin, where it meets the crown.
        lift = p[:, 1] + 0.32 * (abs(p[:, 0]) - 84)
        w = a.smooth(910, 967, lift)
        return {"head": 1 - w, name: w}
    return {name.split("_")[0]: 1.0}
