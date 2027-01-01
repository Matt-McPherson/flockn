"""Cairn, a giant knuckle-walker with landmarks in centimetres."""

import coat
import motion
import pigment
import rig
from arms import model as arms
from face import model as face
from legs import model as legs
from torso import model as torso

from flockn.animals.pair import knuckle_walker, output_dir

if __name__ == "__main__":
    knuckle_walker("Cairn", 0.01, rig, (face, torso, arms, legs), motion, coat, pigment).build(
        output_dir()
    )
