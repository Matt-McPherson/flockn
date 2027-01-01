"""Surface anatomy under the dense pelt. All displacements in millimetres."""

import numpy as np
from dog import uv

from flockn.anatomy import smooth as sm

from .cage import normals
from .pelage import bell as g
from .pelage import nape


def shoulder(x, u, v):
    # The hackles break over the leading edge of the scapular spine. Three
    # irregular shingled folds follow the ruff, not rings around the neck.
    side = sm(50, 126, x)
    ruff = np.zeros_like(x)
    for edge, slope, depth, offset in (
        (139, -0.39, 4.3, 144),
        (156, -0.31, 5.4, 133),
        (174, -0.13, 3.6, 116),
    ):
        f = u - edge - slope * (v - 132) + 0.004 * (v - 132) ** 2 + 0.024 * (x - 130)
        ruff += depth * (g(f, 9) - 0.76 * g(f - 8, 5.3)) * g(v - offset, 41)
    # Jugular hollow, sloping shoulder blade and its adjacent muscle groups.
    blade = u - 177 + 0.74 * (v - 150)
    d = ruff - 4.1 * g(u - 148 - 0.31 * (v - 172), 10) * g(v - 169, 22)
    d += (6.2 * g(blade, 14) + 3.2 * g(blade - 17, 17) - 2.8 * g(blade + 13, 7)) * g(v - 144, 38)
    d += 6.2 * g(u - 161, 16) * g(v - 178, 19)
    d -= 3.5 * g(u - 163 - 0.34 * (v - 188), 9) * g(v - 197, 15)
    # Medial & long heads of the triceps taper toward the elbow. Negative
    # space at the axillary pocket separates humerus and moving sternum.
    tri = u - 190 - 0.21 * (v - 204)
    d += (5.8 * g(tri, 15) - 2.6 * g(tri - 18, 9)) * g(v - 200, 30)
    d -= 3.4 * g(u - 220 + 0.23 * (v - 207), 10) * g(v - 199, 28)
    pocket = u - 218 + 0.20 * (v - 233) + 0.008 * (v - 233) ** 2
    d += (2.4 * g(pocket + 5, 4.8) - 2.6 * g(pocket - 2, 3.6)) * g(v - 231, 18) * g(x - 95, 39)
    # Brisket split and the hollow between each paired pectoral and shoulder.
    split = x - 56 + 0.77 * (v - 207)
    chest = (
        (4.3 * g(x - 28, 28) - 3.1 * g(x, 12) - 4.4 * g(split, 13))
        * g(u - 146, 30)
        * g(v - 203, 36)
    )
    chest += (4.4 * g(x, 39) - 2.7 * g(x - 56, 15)) * g(u - 118, 23) * g(v - 172, 29)
    return d * side + chest


def trunk(x, u, v):
    back = g(v - 92, 18) * g(u - 292, 123)
    # Shallow vertebral channel flanked by long back muscles. Suggest only
    # the rhythm of ribs under the deep winter coat; the flank rises behind.
    d = (3.2 * g(x - 41, 32) - 1.8 * g(x, 17)) * back
    ribs = g(v - 169, 37) * sm(70, 126, x)
    d += 3.4 * g(u - 259, 37) * ribs
    for i, pos in enumerate((232, 246, 260, 273, 285)):
        f = u - pos - 0.27 * (v - 170) + 0.006 * (v - 170) ** 2
        d += (1.5 - 0.13 * i) * (g(f, 7) - 0.44 * g(f - 7, 6)) * ribs
    d -= 4.3 * g(u - 318 + 0.65 * (v - 162), 20) * g(v - 165, 28) * sm(53, 110, x)
    d += 3.2 * g(v - 201 + 0.39 * (u - 288), 17) * g(u - 301, 39) * sm(42, 95, x)
    d -= 2.3 * g(x, 20) * g(v - 238, 17) * g(u - 253, 52)
    return d


def haunch(x, u, v):
    # Iliac wing, gluteal shelf, then a fan of tension toward the stifle.
    d = 6.1 * g(u - 387 + 0.63 * (v - 142), 28) * g(v - 136, 23)
    d -= 4.2 * g(u - 353 - 0.67 * (v - 156), 13) * g(v - 158, 24)
    d += 3.6 * g(u - 360 + 0.44 * (v - 183), 13) * g(v - 184, 25)
    quad = u - 375 + 0.21 * (v - 196)
    d += (5.8 * g(quad, 15) - 3.8 * g(quad - 14 - 0.19 * (v - 208), 8)) * g(v - 201, 31)
    d += 5.1 * g(u - 411 - 0.18 * (v - 202), 16) * g(v - 202, 34)
    d += (3.8 * g(u - 439, 11) - 2.8 * g(u - 430, 8)) * g(v - 216, 33)
    # Paired hams and a soft depression just below the tail socket.
    tuck = g(u - 445, 14) * g(v - 196, 22)
    hams = (4.3 * g(x - 54, 27) - 3.2 * g(x, 19)) * tuck
    hams -= 2.5 * g(v - 178 - 0.003 * x * x, 6) * g(u - 448, 9) * g(x, 45)
    return d * sm(52, 125, x) + hams


def foreleg(x, u, v):
    # Olecranon, ulnar ridge and radial extensors down the wrist.
    d = 2.8 * g(u - 198, 10) * g(v - 245, 10) * g(x - 116, 19)
    d -= 1.4 * g(v - 251 + 0.27 * (u - 200), 5) * g(u - 209, 11) * g(x - 98, 22)
    long = u - 179 + 0.017 * (v - 289)
    d += (
        (2.7 * g(long, 7) - 1.55 * g(long - 9, 4.3) + 1.8 * g(long - 15, 6))
        * g(v - 287, 45)
        * g(x - 111, 18)
    )
    d += 1.35 * g(x - 77, 18) * g(v - 278, 36) * g(u - 164, 11)
    d -= 1.58 * g(x - 68, 14) * g(v - 310, 27) * g(u - 202, 7)
    # Carpal eminences, tension fold and two dorsal pastern tendons.
    d += 2.2 * g(x - 106, 11) * g(u - 184, 8) * g(v - 335, 7)
    d += 2.6 * g(x - 41, 9) * g(u - 189, 8) * g(v - 341, 6)
    d += 1.6 * g(v - 319, 8) * g(x - 97, 11) * g(u - 170, 7)
    d -= 1.1 * g(v - 348 - 0.24 * (u - 182), 4) * g(u - 178, 13)
    d += 1.05 * g(v - 359, 11) * g(u - 166, 8) * (g(x - 68, 5) + g(x - 81, 6))
    return d


def hindleg(x, u, v):
    d = 4.7 * g(u - 365, 10) * g(x - 81, 23) * g(v - 233, 10)
    d += 3.6 * g(u - 381, 12) * g(v - 240, 9) * g(x - 138, 16)
    # Tibialis anterior beside the shin; heavy calf dissolves into an
    # Achilles cord set well behind the gaskin, above the calcaneal point.
    shin = u - 404 - 0.91 * (v - 267)
    d += (3.25 * g(shin, 9) - 2.2 * g(shin - 11, 6)) * g(v - 269, 31) * g(x - 132, 22)
    d += 3.9 * g(u - 423 - 0.41 * (v - 253), 15) * g(v - 254, 26) * g(x - 139, 19)
    cord = u - 451 - 0.67 * (v - 287) - 0.006 * (v - 287) ** 2
    d += (2.65 * g(cord, 5.7) - 2.1 * g(cord + 9.9, 5)) * g(v - 290, 21)
    d += 4.05 * g(v - 307, 6.9) * g(u - 468, 6.8) * g(x - 85, 17)
    d += 3.24 * g(v - 318, 7) * g(u - 448, 7) * g(x - 114, 13)
    d += 2.14 * g(v - 317, 7) * g(u - 449, 9) * g(x - 54, 12)
    d -= 1.9 * g(v - 317 + 0.39 * (u - 436), 4.7) * g(u - 437, 9)
    d += (1.3 * g(u - 452, 4.7) - 0.97 * g(u - 459, 4.2)) * g(v - 343, 23) * g(x - 114, 11)
    return d


def sculpt(p, patches):
    sx, u, v = uv(p)
    x = abs(sx)
    d = shoulder(x, u, v) + trunk(x, u, v) + haunch(x, u, v) + foreleg(x, u, v) + hindleg(x, u, v)
    # A smooth continuous carpal pad with a rounded, overhanging lower edge.
    pad = ((x - 72) / 11.4) ** 2 + ((v - 343) / 4.65) ** 2
    bump = np.exp(-1.04 * pad**1.58) * sm(191, 197, u) * sm(214, 206, u)
    free = sm(0.01, 13, nape(u, v)) * sm(368.99, 360, v)
    # Translate the olecranon as a unit. Normal inflation would collapse
    # the very narrow fold between elbow and body wall under gait.
    elbow = g(u - 216, 9) * g(v - 239, 11) * g(x - 76, 26)
    d *= 1 - sm(123, 79, x) * sm(206, 228, v) * sm(263, 241, v) * sm(187, 209, u) * sm(243, 224, u)
    offset = (
        normals(p, patches) * d[:, None]
        + np.outer(bump, [0, -3.1, 8.8])
        + np.outer(elbow, [0, -0.6, 3.2])
    )
    p = p + free[:, None] * offset
    return p, normals(p, patches), sm(0.21, 0.68, bump)
