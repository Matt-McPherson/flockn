"""Subcutaneous anatomy and sparse, directionally sculpted skin tension lines."""

import numpy as np
from dog import PINK, SKIN, uv

from flockn import anatomy as a

from .cage import normals


def g(t, radius):
    return np.exp(-np.square(t / radius))


def upper(x, u, v, game):
    # Brachiocephalic strap sweeping down from neck, shallow jugular hollow,
    # sloping scapular spine and the two muscles on either side of it.
    shoulder = a.smooth(16, 37, x)
    strap = u - 118 - 0.34 * (v - 152)
    blade = u - 157 + 0.89 * (v - 186)
    d = (0.97 * g(strap, 8) - 0.76 * g(strap + 10, 6)) * g(v - 172, 32)
    d += (1.6 * g(blade, 11) + 1.45 * g(blade + 14, 15) - 0.68 * g(blade - 14, 9)) * g(v - 188, 26)
    d += 2.25 * g(u - 137, 15) * g(v - 214, 16)
    d -= 1.24 * g(u - 138 - 0.26 * (v - 219), 7) * g(v - 232, 16)
    # Triceps descending to the olecranon. Broad caudal pocket where the
    # moving elbow glides against the thorax, ending in two short folds.
    d += 2.12 * g(u - 159 + 0.19 * (v - 228), 13) * g(v - 228, 29)
    d -= 1.38 * g(u - 179 + 0.28 * (v - 220), 10) * g(v - 218, 27)
    pocket = u - 174 + 0.58 * (v - 245) + 0.009 * (v - 245) ** 2
    crease = g(v - 247, 13) * g(x - 43, 14)
    d += (
        1.15 * g(pocket + 4.3, 3.8) - 1.35 * g(pocket, 2.45) + 0.55 * g(pocket - 4.5, 2.7)
    ) * crease
    if not game:
        d -= 0.49 * g(pocket - 6.5 + 0.16 * (v - 245), 1.5) * crease
    d *= shoulder
    dark = g(pocket, 3.8) * crease
    # Medial pectorals. The midline is a groove rather than an edge.
    chest = g(u - 116, 22) * g(v - 233, 34)
    gap = x - 23.4 + 0.29 * (v - 226)
    d += (1.73 * g(x - 12, 11) - 1.32 * g(x, 4.3) - 1.12 * g(gap, 5.7)) * chest
    d -= 0.91 * g(gap, 3.3) * g(u - 125, 11) * g(v - 245, 18)
    dark += g(gap, 5) * g(u - 125, 13) * g(v - 247, 18)
    # Draped nuchal skin. Vary spacing, tension, and the extent of each
    # crease; avoid perfectly parallel cylindrical bands around the throat.
    t = 0.59 * (u - 149) + 0.81 * (v - 132) - 0.0029 * x * x
    t += 0.28 * np.sin(0.22 * u + 0.12 * x) + 0.22 * np.sin(0.32 * v - 0.17 * x)
    folds = [(4.6, 0.36, 18), (9, 0.53, 27), (14.5, 0.60, 25), (20.4, 0.48, 23), (26.7, 0.33, 15)]
    for i, (where, scale, length) in enumerate(folds):
        p = t - where + 0.34 * np.cos(0.24 * x + i * 2.1)
        spread = 1.75 if game else 1.02 + 0.07 * i
        amp = scale * g(u - 153 - i * 3, length) * a.smooth(177, 151, v)
        d += amp * (0.64 * g(p - 2.45, 2.1) - g(p, spread))
        dark += 1.4 * amp * g(p, 1.4)
    d += 0.48 * g(x, 8) * g(u - 108, 22) * g(v - 176, 28)
    return d, dark


def trunk(x, u, v):
    # Longissimus either side of the spine, costal arches filtered by a
    # layer of soft tissue, and a slight hollow behind the last rib.
    back = g(v - 159, 13) * g(u - 264, 100)
    d = (0.92 * g(x - 12, 11) - 0.60 * g(x, 5.8)) * back
    lateral = a.smooth(19, 39, x)
    ribs = g(v - 211, 25) * lateral
    d += 1.35 * g(u - 216, 41) * ribs
    for i, where in enumerate([193, 207, 220, 232, 243]):
        t = u - where - 0.23 * (v - 210) + 0.006 * (v - 210) ** 2
        d += (0.51 * g(t, 6.1) - 0.29 * g(t - 6, 5.3)) * ribs
    d -= 1.18 * g(u - 274 + 0.73 * (v - 204), 20) * g(v - 198, 16) * lateral
    d += 0.78 * g(v - 221 + 0.33 * (u - 267), 9) * g(u - 270, 33) * lateral
    d -= 0.75 * g(x, 6) * g(u - 223, 60) * g(v - 266, 18)
    return d


def haunch(x, u, v):
    # Croup, iliac wing and tensor fasciae latae drawing into the flank.
    hip = a.smooth(16, 40, x)
    d = 2.2 * g(v - 188, 17) * g(u - 348 + 0.48 * (v - 186), 22)
    d -= 1.36 * g(v - 199, 14) * g(u - 317 - 0.68 * (v - 196), 11)
    d += 1.22 * g(v - 211, 23) * g(u - 333 - 0.48 * (v - 210), 9)
    # Sweep of the quadriceps and hamstrings. Keep the caudal crease soft.
    quad = u - 355 - 0.14 * (v - 236)
    d += 1.95 * g(quad, 14) * g(v - 239, 28)
    d -= 1.20 * g(quad - 14 - 0.24 * (v - 234), 7.8) * g(v - 237, 25)
    d += 1.75 * g(u - 382 - 0.18 * (v - 236), 11.8) * g(v - 234, 29)
    d -= 1.03 * g(u - 393 + 0.10 * (v - 241), 6) * g(v - 244, 22)
    d *= hip
    # Inner thigh and medial line below the tail.
    tuck = g(u - 399, 12) * g(v - 226, 18)
    d += (0.94 * g(x - 22, 12) - 1.7 * g(x, 5.5)) * tuck
    d -= 0.70 * g(v - 202 - 0.017 * x * x, 2.7) * g(u - 398, 8) * g(x, 16)
    dark = g(x, 6.3) * tuck
    return d, dark


def foreleg(x, u, v):
    # Point of the elbow, paired long extensors and the ulnar ridge.
    elbow = g(u - 168, 5.1) * g(v - 273, 7) * g(x - 37, 12)
    d = 1.98 * elbow + 0.96 * g(u - 157, 6) * g(v - 275, 6.5) * g(x - 53, 6)
    d -= 0.48 * g(v - 280 + 0.25 * (u - 160), 3.3) * g(u - 164, 7) * g(x - 47, 8)
    long = u - 148 - 0.078 * (v - 313)
    side = g(x - 50, 8)
    d += (
        (1.13 * g(long, 5.4) - 0.72 * g(long - 6, 3.1) + 0.72 * g(long - 11, 4.4))
        * g(v - 311, 39)
        * side
    )
    d += 0.55 * g(x - 38, 6) * g(v - 306, 27) * g(u - 138, 7)
    d -= 0.43 * g(x - 36, 4.1) * g(v - 342, 29) * g(u - 165, 5)
    # Small bony landmarks of the carpus and tendons on the pastern.
    d += 0.98 * g(x - 47, 5) * g(u - 151, 5) * g(v - 373, 5.1)
    d += 1.34 * g(x - 27, 4.4) * g(u - 155, 6) * g(v - 377, 5)
    d += 0.63 * g(v - 351, 6) * g(x - 43, 7) * g(u - 146, 6)
    d -= 0.44 * g(v - 383 - 0.20 * (u - 151), 2.9) * g(u - 148, 7)
    d += 0.37 * g(v - 397, 12) * g(u - 143, 6) * (g(x - 35, 2.1) + g(x - 40, 2.5))
    return d, elbow


def hindleg(x, u, v):
    # Patella and lateral condyle, tibial ridge, calf and Achilles cord.
    d = 1.88 * g(u - 345, 6.7) * g(x - 39, 10) * g(v - 272, 7)
    d += 1.06 * g(u - 359, 7) * g(v - 275, 6.2) * g(x - 55, 6)
    shin = u - 379 - 0.89 * (v - 300)
    d += (1.04 * g(shin, 6) - 0.67 * g(shin - 7, 3.7)) * g(v - 301, 24) * g(x - 54, 7.5)
    d += 1.36 * g(u - 390 - 0.50 * (v - 289), 10) * g(v - 292, 19) * g(x - 55, 9)
    cord = u - 408 - 0.83 * (v - 315) - 0.0045 * (v - 315) ** 2
    d += (1.05 * g(cord, 3.9) - 0.85 * g(cord + 6.3, 2.7)) * g(v - 319, 18)
    d += 1.75 * g(v - 341, 5.6) * g(u - 433, 4.1) * g(x - 40, 8)
    d += 1.09 * g(v - 348, 5.4) * g(u - 418, 4.6) * g(x - 50, 6)
    d += 0.93 * g(v - 346, 6) * g(u - 420, 5.5) * g(x - 29, 6)
    d -= 0.67 * g(v - 342 + 0.23 * (u - 408), 3.4) * g(u - 409, 6)
    d += (0.49 * g(u - 422, 2.9) - 0.36 * g(u - 427, 2.6)) * g(v - 375, 26) * g(x - 48, 6)
    return d


def sculpt(p, patches, game):
    orig = normals(p, patches)
    s, u, v = uv(p)
    x = np.abs(s)
    free = a.smooth(132, 137, v) * a.smooth(406, 401, v)
    d, fold = upper(x, u, v, game)
    d += trunk(x, u, v)
    hip, cleft = haunch(x, u, v)
    d += hip
    d += hindleg(x, u, v)
    arm, elbow = foreleg(x, u, v)
    d += arm
    # Wrist pad grown out of the same continuous shell. Posterior and distal
    # movement gives it a rounded end that hangs below the fold.
    pad = np.square((x - 36.2) / 4.45) + np.square((v - 381.2) / 4.95)
    bump = np.exp(-1.22 * pad**1.65) * a.smooth(157, 162, u) * a.smooth(174, 167, u)
    offset = orig * d[:, None] + np.outer(bump, [0, -2.04, 4.71])
    vertex = p + free[:, None] * offset
    # Unpatterned ground color. Sun-exposed back cooler than the thin, warm
    # skin on the underside. Spots, bib, and pore scale are applied downstream.
    dorsal = a.smooth(241, 158, v)
    inner = a.smooth(50, 11, x) * a.smooth(200, 272, v)
    warmth = a.smooth(185, 275, v) * a.smooth(339, 261, v)
    value = (
        1.7 * np.sin(0.063 * u + 0.081 * v)
        + 1.2 * np.sin(0.105 * x - 0.100 * v + 0.022 * u)
        + 0.71 * np.sin(0.185 * u - 0.083 * v)
    )
    value += 0.79 * d - 10.2 * fold - 11 * cleft - 5 * elbow
    delta = (
        value[:, None]
        + np.outer(dorsal, [-6, -2, 2])
        + np.outer(inner, [8, 1, -1])
        + np.outer(warmth, [4, 1, 0])
    )
    color = SKIN + a.smooth(132, 146, v)[:, None] * delta / 255
    color = a.mix(color, a.rgb("694b43"), a.smooth(0.5, 0.85, bump))
    color = a.mix(color, PINK, a.smooth(388, 405.8, v))
    return vertex, normals(vertex, patches), color
