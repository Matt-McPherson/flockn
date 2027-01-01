"""An independently seated, closed brush along the caudal chain."""

import numpy as np
from dog import TAIL, at
from scipy.interpolate import CubicSpline, PchipInterpolator

from flockn import anatomy as a

from .pelage import brush_color


def surface(game):
    count, steps = (24, 46) if game else (48, 100)
    path = np.vstack([at(411, 126), TAIL, at(490.6, 348)])
    axis = CubicSpline([-0.35, *range(len(TAIL)), 7.68], path, axis=0)
    radius = PchipInterpolator(
        [-0.35, -0.25, 0, 0.6, 1.2, 2, 3, 4, 5, 5.75, 6.25, 6.72, 7, 7.4, 7.68],
        [0, 19, 28, 37, 41, 45, 50, 55, 59, 60, 57, 48, 38, 16, 0],
    )
    t = np.linspace(-0.35, 7.68, steps + 1)
    s = t[1:-1, None]
    side = np.array([1.0, 0.0, 0.0])
    up = a.unit(np.cross(axis(s, 1), side))
    x, z = a.ring(count).T
    angle = np.arctan2(x, z)
    # Triangular section near the black ridge becomes a softer, slightly
    # flattened fan at the tip; coherent channels rather than straight fluting.
    warp = angle + 0.06 * np.sin(2.5 * s + 0.2) + 0.08 * np.sin(1.8 * s + 4 * angle)
    dr = (
        0.020 * np.sin(5 * warp - 0.6 * s)
        + 0.022 * np.cos(8 * warp + 0.8 * s)
        + 0.014 * np.cos(11 * warp - 0.5 * s)
        + 0.009 * np.sin(14 * warp + 0.2 * s)
    )
    r = radius(s) * (1 + dr + 0.026 * np.cos(3 * angle) * a.smooth(6, 2, s))
    width = 1 + 0.047 * a.smooth(3, 6, s)
    body = axis(s) + (r * x * width)[:, :, None] * side + (r * z)[:, :, None] * up
    pts = np.vstack([body.reshape(-1, 3), path[[0, -1]]])
    f = []
    for k in range(steps - 2):
        f.extend(a.bridge(k * count, (k + 1) * count, count))
    last = (steps - 2) * count
    for i in range(count):
        j = (i + 1) % count
        f.extend([(j, i, len(pts) - 2), (i + last, j + last, len(pts) - 1)])
    st = np.r_[np.repeat(s.ravel(), count), t[[0, -1]]]
    return a.surface(pts, f, brush_color(pts, st, np.r_[np.tile(z, len(s)), 0.0, 0.0]))


def weights(p):
    # Inverse longitudinal parameter along the joint chain, not world height.
    best, s = np.full(len(p), np.inf), np.zeros(len(p))
    for i, (start, end) in enumerate(zip(TAIL, TAIL[1:])):
        d = end - start
        f = np.clip((p - start) @ d / (d @ d), 0, 2 if i == len(TAIL) - 2 else 1)
        distance = np.sum((p - start - f[:, None] * d) ** 2, axis=1)
        closer = distance < best
        best[closer] = distance[closer]
        s[closer] = i + f[closer]
    left = a.smooth(0, 1, s)
    out = {"hips": 1 - left}
    for i in range(len(TAIL)):
        right = a.smooth(i + 0.22, i + 1.78, s) if i + 1 < len(TAIL) else np.zeros_like(left)
        out["tail" + str(i)] = left - right
        left = right
    return out
