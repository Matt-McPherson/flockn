"""Rhinarium, recurved nostril wings and dark funnels."""

import dog
import numpy as np
from trimesh.remesh import subdivide_loop

from flockn import anatomy as a


def nose(game):
    # Reproject Pip's contour loops onto a broad wolf planum. First 3 vertices
    # follow the lateral cleft as it sweeps up the side of the muzzle.
    opening = [
        (9.03, 24.2, 97.9),
        (9.47, 20.6, 100.0),
        (8.4, 17.9, 101.25),
        (7.3, 16.7, 101.15),
        (6.84, 16.28, 100.0),
        (6.55, 15.95, 98.95),
        (5.4, 15.75, 98.5),
        (4.35, 15.61, 98.93),
        (3.55, 15.73, 99.6),
        (3.18, 16, 100.5),
        (3.38, 16.38, 101.5),
        (4.3, 16.89, 102.25),
        (5.72, 17.5, 102.89),
        (7.2, 18.3, 102.68),
        (8.52, 19.4, 101.95),
        (9.6, 22.4, 100.28),
    ]
    shoulder = [
        (9.38, 24.8, 97.6),
        (10.25, 20.9, 98.2),
        (9.68, 17.9, 98.55),
        (8.87, 16.62, 97.94),
        (7.8, 15.95, 97),
        (6.64, 15.36, 96.3),
        (5.31, 15.06, 96.34),
        (3.5, 14.95, 96.7),
        (1.93, 14.64, 97.7),
        (1.1, 14.85, 99.45),
        (1.02, 15.78, 101.9),
        (1.22, 16.79, 104.03),
        (4.41, 17.99, 104.6),
        (6.67, 19, 104.37),
        (8.96, 20.16, 103.06),
        (10.2, 23.48, 100.74),
    ]
    border = [
        (8.88, 26.5, 97.7),
        (9.84, 23.7, 96.8),
        (9.15, 22.2, 96.2),
        (8.36, 21.1, 95.35),
        (7.18, 19.95, 94.9),
        (5.24, 18.5, 94.6),
        (2.92, 17.75, 94.35),
        (0, 17.62, 94.28),
        (0, 14.43, 97.09),
        (0, 14.4, 99.59),
        (0, 15.78, 102.35),
        (0, 18.2, 106.4),
        (3.53, 19.25, 106.5),
        (6.38, 20.37, 105.63),
        (8.75, 21.66, 104.22),
        (9.85, 24.8, 101.64),
    ]

    def layer(pts):
        x, u, v = np.asarray(pts).T
        return dog.at(16.0 + (u - 14.45) * 1.21, 97.6 + (v - 94.28) * 1.21, 3.03 * x)

    arc, mid, end = map(layer, [opening, shoulder, border])
    throat = dog.at(22.2, 104.1, 15.27)
    # Round the well and angle its axis inwards so that the naris has a
    # dark floor even from the oblique, beneath and profile views.
    axis = a.unit([0.63, -0.23, -1.0])
    side = a.unit(np.cross(axis, [0.0, 1.0, 0.0]))
    high = np.cross(side, axis)
    # An asymmetric sampling allows the lower edge of the alar fold to
    # carry around almost to the outermost point of the nostril.
    t = np.deg2rad([-5, 8, 21, 32, 46, 69, 92, 115, 143, 175, 207, 234, 260, 285, 310, 335])[
        :, None
    ]
    circle = np.cos(t) * side + np.sin(t) * high
    well = 1.83 * circle + 0.61 * axis + throat
    funnel = 0.51 * arc + 0.49 * (throat + 5.5 * circle + 1.4 * axis)
    rings = [
        (well, "060406"),
        (funnel, "090709"),
        (0.92 * arc + 0.08 * throat, "100c0e"),
        (arc, "181415"),
        (0.7 * arc + 0.3 * mid, "221d1e"),
        (mid, "2d282a"),
        (end, "3c3637"),
    ]
    n = 16
    v = []
    c = []
    f = []
    for pts, tone in rings:
        if v:
            f.extend(a.bridge(len(v) - n, len(v), n))
        v.extend(pts)
        c.extend([a.rgb(tone)] * n)
    m = len(v)
    v.extend([throat, dog.at(32.6, 104.9, 0.0)])
    c.extend([a.rgb("060406"), a.rgb("302829")])
    for j in range(n):
        k = (j + 1) % n
        f.append((m, k, j))
        if j < 7 or j >= 11:
            f.append((m - n + j, m - n + k, m + 1))
    # Subdivide the closed, mirrored cage across the central nasal plane,
    # preserving the warm underside and the very dark recesses.
    cage = a.pair(a.surface(v, f, c))
    v, idx, inv = np.unique(
        cage[:, :, :3].reshape(-1, 3), return_index=True, return_inverse=True, axis=0
    )
    c = cage[:, :, 6:].reshape(-1, 3)[idx]
    it = 1 if game else 2
    c, _ = subdivide_loop(c, inv.reshape(-1, 3), iterations=it)
    v, f = subdivide_loop(v, inv.reshape(-1, 3), iterations=it)
    x, u, h = dog.uv(v)
    philtrum = np.exp(-((x / 1.75) ** 2)) * a.smooth(104.6, 107.0, h)
    v[:, 2] += 1.65 * philtrum
    # Soft heart at the philtrum; swept, raised lateral lower plane.
    v[:, 1] += a.smooth(104, 111, h) * (
        4.2 * a.smooth(9, 29, abs(x)) - 3.45 * np.exp(-((x / 7.2) ** 2))
    )
    v[:, 0] *= 1.0 - 0.088 * a.smooth(105, 111, h)
    v[:, 1] += 1.12 * np.exp(-((x / 12.0) ** 2)) * a.smooth(102, 98, h)
    c = a.mix(c, a.rgb("100c0e"), philtrum)
    return a.surface(v, f, c)
