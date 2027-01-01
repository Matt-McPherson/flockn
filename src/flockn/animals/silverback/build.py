"""The Basalt silverback. Landmarks in millimetres."""

import coat
import fit
import motion
import pigment
import rig
from arms import model as arms
from legs import model as legs
from torso import model as torso

from flockn.animals.pair import knuckle_walker, output_dir

if __name__ == "__main__":
    knuckle_walker("Basalt", 0.001, rig, (fit, torso, arms, legs), motion, coat, pigment).build(
        output_dir()
    )
