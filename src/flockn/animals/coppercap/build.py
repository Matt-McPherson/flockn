"""Coppercap: a jumping spider with eight articulated chains."""

import fit
import pigment
import rig
from body import model as body
from legs import model as legs
from motion import model as motion

from flockn.animals.pair import Profile, output_dir

if __name__ == "__main__":
    Profile(
        "Coppercap",
        rig,
        (fit, body, legs),
        (motion,),
        dict(skin=0.72, hair=0.57, eye=0.13, metal=0.26, pattern=0.74, matte=0.64, glint=0.18),
        {"glint": [0.7, 0.79, 0.9]},
        {"skin": 48.0},
        pigment.maps,
        pattern=body.texture,
        travel="Scuttle",
    ).build(output_dir())
