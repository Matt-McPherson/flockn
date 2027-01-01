"""Pip's pinnae: an uninterrupted skin from the canal, around the rolled
margins and through the auricular pocket, back to the muscle under the skull.
Coordinates in this file are millimetres relative to the right ear socket.
"""

import dog
import numpy as np
from scipy.interpolate import CubicSpline

from flockn import anatomy as a

# The inclined section plane follows the splay; u is across, v is up the ear,
# w is posterior.  Each ring has 24 corresponding landmarks, *not* four
# independent shells. Read each station in four lines from the medial outline:
#   folded medial helix and the leading edge of the ear
#   antihelix, bowl and the long raised ridge on its lateral side
#   cutaneous pouch with a recurved lip and the lateral edge of the blade
#   back of the pouch, fleshy root and arch of the blade.
# The posterior depth of the medial and lateral lips differs on purpose:
# the ear listens a little out to the side, not straight forwards.
SECTIONS = {
    -12: [
        (-15, 0),
        (-14, -3),
        (-13, -5),
        (-11, -6),
        (-9, -7),
        (-7, -7.5),
        (-5, -7.7),
        (-4, -7.7),
        (-3, -7.5),
        (-2, -7.3),
        (-1, -7),
        (0, -6.6),
        (1, -6),
        (2, -5.3),
        (3, -4.3),
        (4, -3),
        (4.5, -1),
        (4.2, 1.8),
        (3, 4),
        (1, 5.6),
        (-3, 6.8),
        (-7, 7),
        (-11, 6),
        (-14, 4),
    ],
    -6: [
        (-20, 0),
        (-18.5, -5),
        (-17, -7),
        (-14, -9),
        (-11, -10),
        (-8, -10.5),
        (-6, -10.2),
        (-4, -10),
        (-2, -9.5),
        (0, -9),
        (2, -8),
        (3.5, -7),
        (5, -6),
        (6, -5),
        (7, -3.8),
        (8, -2),
        (8.8, 1),
        (8, 5),
        (6, 8),
        (3, 10.5),
        (-1, 12),
        (-8, 12),
        (-14, 10),
        (-18, 6),
    ],
    0: [
        (-22, 0),
        (-19, -8),
        (-17, -10),
        (-14, -11),
        (-11, -11),
        (-8, -10.8),
        (-6, -10),
        (-4, -9),
        (-2, -8),
        (0, -7),
        (2.5, -6),
        (4, -5.3),
        (6, -4),
        (7, -3),
        (8, -2),
        (9.5, 0),
        (10.8, 4),
        (10.1, 8),
        (8, 12),
        (5, 15),
        (0, 17),
        (-8, 16),
        (-15, 12),
        (-20, 6),
    ],
    4: [
        (-22, 0),
        (-19, -9),
        (-17, -11),
        (-14, -12),
        (-10, -11.5),
        (-7, -11),
        (-5, -10.2),
        (-3, -9),
        (-1, -6),
        (1, -3.4),
        (3, -3),
        (5, -3.2),
        (7, -3.1),
        (8, -2.5),
        (9, -1),
        (10.5, 2),
        (12.3, 6),
        (11.7, 10),
        (10, 13),
        (6, 17),
        (1, 19.3),
        (-8, 18),
        (-16, 13),
        (-21, 6),
    ],
    7: [
        (-22, 0),
        (-19, -9),
        (-17, -11),
        (-14, -11.6),
        (-10, -11.4),
        (-7, -10.7),
        (-4, -10),
        (-2, -7),
        (-0.7, 2.5),
        (1.2, 4),
        (3, 0.4),
        (5, -2.1),
        (7, -3),
        (8.5, -2.6),
        (10, -1.3),
        (12, 2),
        (13.8, 7),
        (13, 11),
        (11, 14),
        (7, 17.6),
        (1, 20.3),
        (-8, 19),
        (-16, 13),
        (-21, 6),
    ],
    10: [
        (-22, 0),
        (-19, -9.5),
        (-17, -10),
        (-14, -11.8),
        (-10, -10.5),
        (-6.5, -7),
        (-4.5, -4),
        (-3, 5),
        (-1, 11.8),
        (1.6, 10.6),
        (3.6, 3.8),
        (5, -0.5),
        (7, -0.3),
        (8.8, -0.1),
        (10.5, -1.5),
        (13, 0.5),
        (15, 7),
        (14, 12),
        (12, 14.7),
        (7, 18),
        (1, 20.6),
        (-8, 19),
        (-16, 13),
        (-21, 6),
    ],
    14: [
        (-21.4, 0),
        (-19, -9.9),
        (-16.8, -9.4),
        (-13, -12.3),
        (-10.4, -9),
        (-8, 1.4),
        (-5, 6.9),
        (-2, 10),
        (1, 12.6),
        (3.2, 10.7),
        (5, 2.2),
        (6.6, 1.2),
        (8.5, 3.6),
        (10.4, 2.7),
        (12, -0.2),
        (14, 0.6),
        (16.5, 6.5),
        (15.7, 12),
        (13, 15),
        (8.5, 18),
        (1.5, 20.4),
        (-8, 18.9),
        (-16, 12),
        (-20.5, 5.5),
    ],
    18: [
        (-20.5, 0),
        (-18.8, -9.4),
        (-16.6, -8.8),
        (-14.2, -11.7),
        (-11.8, -8.1),
        (-9, 1),
        (-5, 6),
        (-2, 8.5),
        (1.5, 10.8),
        (4, 9),
        (6.2, 3),
        (7.9, 2.4),
        (9.8, 4.5),
        (11.7, 6.5),
        (13.9, 2.4),
        (16, 3.1),
        (18, 7),
        (17, 12),
        (14, 15),
        (9, 17.4),
        (1.5, 20),
        (-8, 18.2),
        (-16, 11),
        (-19.5, 5),
    ],
    22: [
        (-19.8, 0),
        (-18.2, -8.4),
        (-16.7, -8),
        (-15, -10.6),
        (-13.1, -7.8),
        (-9.5, 0.7),
        (-6, 5),
        (-2, 8.9),
        (2, 10.4),
        (4.7, 8),
        (7, 4),
        (8.7, 3.1),
        (10.4, 4),
        (10.8, 8.3),
        (14.2, 9.1),
        (17.3, 5.5),
        (18.8, 7.7),
        (17.9, 12),
        (14, 15.5),
        (9, 17.1),
        (2, 19.5),
        (-8, 17.7),
        (-16, 10),
        (-19, 4.5),
    ],
    26: [
        (-19.5, -0.5),
        (-18.2, -7.2),
        (-17, -7.6),
        (-15.8, -9),
        (-14.1, -7.4),
        (-10, 0.8),
        (-6, 5),
        (-2, 8.4),
        (2.5, 10),
        (5.5, 8),
        (7.8, 4.6),
        (9.4, 3.9),
        (11, 4.9),
        (10.7, 10),
        (14.3, 11.8),
        (17.2, 7),
        (18.6, 8.4),
        (17.6, 12),
        (14, 15),
        (9, 16.7),
        (2, 18.9),
        (-8, 17),
        (-15.8, 9),
        (-18.5, 4),
    ],
    31: [
        (-19.3, -1),
        (-18.6, -6.7),
        (-17.7, -7.8),
        (-16.6, -7.9),
        (-14.9, -6.2),
        (-10, 1.8),
        (-6, 6.4),
        (-2, 10),
        (3, 10.6),
        (6.7, 8.7),
        (9, 5.6),
        (11, 5),
        (12.6, 5.8),
        (12.8, 9.1),
        (14.6, 9.7),
        (16.2, 7.9),
        (17.6, 9.2),
        (16.6, 12),
        (14, 14.3),
        (9.5, 16.2),
        (2, 18.2),
        (-8, 16),
        (-15, 8),
        (-18, 3),
    ],
    36: [
        (-19.3, -1),
        (-18.8, -5.9),
        (-18, -6.9),
        (-17.2, -6.7),
        (-15.8, -4.8),
        (-10.8, 3.4),
        (-6.5, 8),
        (-2.3, 11.5),
        (3.4, 12),
        (8, 10),
        (10.5, 7.6),
        (12.2, 6.4),
        (13.4, 6.1),
        (14.2, 6.5),
        (14.9, 7.3),
        (15.6, 8.4),
        (15.9, 9.5),
        (15.1, 11.7),
        (13.4, 14),
        (9, 16),
        (2, 17.5),
        (-8, 15),
        (-15, 8),
        (-18, 3),
    ],
    45: [
        (-18.3, -1.5),
        (-18.25, -4.2),
        (-17.8, -5),
        (-17, -5),
        (-15.8, -3.6),
        (-11.2, 4.2),
        (-7.1, 8.9),
        (-2.3, 12),
        (3, 12.7),
        (7.6, 11.5),
        (10.8, 9.6),
        (12.8, 7.7),
        (14, 6.2),
        (14.8, 6),
        (15.3, 6.2),
        (15.8, 7),
        (15.9, 8.4),
        (15, 11.6),
        (13, 13.5),
        (9.5, 15.6),
        (2, 16.2),
        (-8, 13.4),
        (-14.8, 7),
        (-17.3, 2.8),
    ],
    56: [
        (-15.5, 0),
        (-15.6, -1.7),
        (-15.2, -2.5),
        (-14.5, -2.4),
        (-13.6, -1.5),
        (-10, 5),
        (-6.6, 8.7),
        (-2.3, 11),
        (2.5, 11.4),
        (6.9, 10.8),
        (10, 9.2),
        (11.8, 7.7),
        (12.7, 6.1),
        (13.3, 5.7),
        (13.9, 5.7),
        (14.4, 6.1),
        (14.6, 7.4),
        (13.9, 9.7),
        (12, 11.8),
        (8.5, 13.6),
        (2, 14.4),
        (-7, 12),
        (-12.4, 6.7),
        (-14.7, 3),
    ],
    68: [
        (-10.7, 2.5),
        (-10.9, 1.2),
        (-10.7, 0.6),
        (-10, 0.5),
        (-9.3, 1.2),
        (-7.2, 5),
        (-4.6, 7.7),
        (-1.6, 9),
        (2, 9.5),
        (5.4, 9),
        (7.4, 8),
        (8.6, 6.6),
        (9.5, 5.6),
        (10, 5.3),
        (10.6, 5.35),
        (11.1, 5.8),
        (11.25, 6.8),
        (10.6, 8.5),
        (9, 10.1),
        (6.4, 11.4),
        (1.6, 12.1),
        (-4.3, 10.9),
        (-8.1, 7.7),
        (-9.7, 5),
    ],
    76: [
        (-6.4, 4.7),
        (-6.55, 3.7),
        (-6.3, 3.1),
        (-5.8, 3),
        (-5.2, 3.5),
        (-4, 5.5),
        (-2.65, 6.9),
        (-0.8, 7.8),
        (1.4, 8),
        (3.4, 7.7),
        (4.8, 7),
        (5.8, 6.2),
        (6.4, 5.45),
        (6.9, 5.3),
        (7.3, 5.4),
        (7.7, 5.8),
        (7.75, 6.6),
        (7.3, 7.9),
        (6.2, 9.1),
        (4.2, 10),
        (1, 10.5),
        (-2, 10),
        (-4.5, 8.2),
        (-5.8, 6.4),
    ],
    80: [
        (-3.23, 6.4),
        (-3.23, 5.86),
        (-3, 5.4),
        (-2.56, 5.21),
        (-2.06, 5.25),
        (-1.45, 5.46),
        (-0.7, 5.84),
        (0.05, 6.25),
        (0.9, 6.43),
        (1.85, 6.35),
        (2.6, 6.15),
        (3.25, 5.98),
        (3.7, 5.96),
        (4, 6),
        (4.3, 6.13),
        (4.55, 6.4),
        (4.6, 6.9),
        (4.3, 7.8),
        (3.6, 8.6),
        (2.5, 9),
        (0.9, 9.2),
        (-0.75, 8.9),
        (-2, 8),
        (-2.65, 7.1),
    ],
    81.5: [
        (-1.04, 7),
        (-0.97, 6.68),
        (-0.86, 6.48),
        (-0.68, 6.36),
        (-0.52, 6.29),
        (-0.21, 6.22),
        (0.14, 6.2),
        (0.52, 6.2),
        (0.93, 6.22),
        (1.39, 6.25),
        (1.76, 6.29),
        (2.08, 6.35),
        (2.31, 6.43),
        (2.45, 6.5),
        (2.61, 6.63),
        (2.7, 6.8),
        (2.76, 7.1),
        (2.63, 7.56),
        (2.28, 7.92),
        (1.72, 8.16),
        (0.9, 8.28),
        (0.05, 8.14),
        (-0.63, 7.78),
        (-0.94, 7.4),
    ],
}

_SIN = 0.436
_COS = np.sqrt(1 - _SIN**2)
_ROOT = (-6.0, -16.0, -1.5)
_TIP = (0.83, 82.0, 7.25)


def _sections(v):
    # Poles are true terminal points, not center fans on a concave slice.
    # Angular spacing makes their neighbourhoods round rather than pointed.
    grid = np.r_[_ROOT[1], list(SECTIONS), _TIP[1]]
    data = np.array([[_ROOT[::2]] * 24, *SECTIONS.values(), [_TIP[::2]] * 24])

    def angle(x):
        return np.arcsin(2 * (x - grid[0]) / (grid[-1] - grid[0]) - 1)

    return CubicSpline(angle(grid), data, bc_type="natural")(angle(v))


def _sample(rings, s):
    # Centripetal Catmull-Rom around each section keeps the pocket lips round.
    before, after = np.roll(rings, 1, 1), np.roll(rings, -1, 1)
    a0 = rings - before
    a1 = after - rings
    h0 = np.sqrt(np.linalg.norm(a0, axis=-1, keepdims=True))
    h1 = np.sqrt(np.linalg.norm(a1, axis=-1, keepdims=True))
    d = (a0 * (h1 / h0) + a1 * (h0 / h1)) / (h0 + h1)
    k = s.astype(int)
    t = (s - k)[None, :, None]
    return (
        rings[:, k] * ((1 - t) ** 2 * (1 + 2 * t))
        + after[:, k] * (t * t * (3 - 2 * t))
        + h1[:, k] * t * (1 - t) * ((1 - t) * d[:, k] - t * np.roll(d, -1, 1)[:, k])
    )


def _g(x):
    return np.exp(-x * x)


def _cartilage(s, v):
    # Arched antihelix with a little curled lobe over the meatus.
    arch = _g((s - 6.1) / 1.42) * _g((v - 16.4 + 0.52 * (s - 6.6) ** 2) / 2.7)
    lobe = _g((s - 6.63) / 0.82) * _g((v - 15.65) / 2.35)
    roll = _g((s - 7.55) / 1.65) * _g((v - 20.1 + 0.72 * (s - 7.55) ** 2) / 1.75)
    ledge = _g((s - 7.34) / 2.05) * _g((v - 30.1 + 0.83 * (s - 7.34) ** 2) / 3.65)
    return arch, lobe, roll, ledge


def _sculpt(s, v, u, w):
    arch, lobe, roll, ledge = _cartilage(s, v)
    w = w - 5.2 * arch - 2.35 * lobe - 2.05 * roll - 1.45 * ledge
    u = u + 0.99 * lobe
    # Medial margin curls inwards before turning into the concha.
    tuck = _g((v - 22) / 14.25) * a.smooth(6, 14, v)
    u += tuck * (2.45 * _g((s - 3.85) / 0.72) - 0.95 * _g((s - 4.83) / 0.62))
    # Round the lower end of the pocket and push out the tragal knob.
    w -= 1.5 * _g((s - 11.96) / 1.1) * _g((v - 7.45) / 3.5)
    w -= 1.65 * _g((s - 13.05) / 0.76) * _g((v - 16.8) / 2.85)
    u -= 1.05 * _g((s - 12.14) / 0.99) * _g((v - 21) / 4.55)
    # Narrow buttress running from the base into the outer wall.
    line = 10.25 - 0.045 * (v - 20) + 0.008 * np.maximum(12 - v, 0) ** 2
    w -= 1.2 * _g((s - line) / 0.59) * _g((v - 23) / 19)
    # Fold the heel back into the skull along the back of the ear.
    heel = _g((v + 7.2) / 7.2) * _g((s - 18) / 4.2)
    u -= 2.2 * heel
    w -= 2.55 * heel
    # Soft tension folds around the origin of the auricular muscle.
    t = v - 17 - 0.13 * u - 0.012 * u * u
    pinch = _g((t + 4.9) / 1.3) + 0.62 * _g(t / 1.22) + 0.32 * _g((t - 5.4) / 1.3)
    w -= 0.52 * pinch * _g((s - 20.95) / 2.25)
    return u, v, w


def _color(s, v, u, w):
    # Rosy concha, paler outer roll and a deeper, warm grey-brown binding.
    arch, lobe, roll, ledge = _cartilage(s, v)
    back = a.grad(v, -10, "836a65", 8, "886c66", 24, "a2766d", 55, "bd8e83", 82, "956253")
    pink = a.grad(
        v, 2, "b87d6b", 11, "ba7766", 17, "ce8574", 35, "e7a692", 52, "eab6a8", 80, "c98976"
    )
    tint = a.smooth(4, 17, v)
    edge = a.smooth(2.65, 4.65, s) * a.smooth(14.5, 11.82, s)
    c = a.mix(back, pink, edge * tint)
    c = a.mix(c, a.rgb("915d50"), 0.7 * _g((s - 2.2) / 1.4) * tint)
    recess = _g((v - 11.1) / 4) * _g((s - 7.92) / 1.55)
    c = a.mix(c, a.rgb("8d4b40"), recess)
    c = a.mix(c, a.rgb("f0b5a5"), 0.31 * arch + 0.35 * lobe + 0.26 * roll + 0.22 * ledge)
    # A brighter band of cartilage leads the eye around Henry's pocket.
    roll = _g((v - 12) / 13.4) * _g((s - 12.5) / 4.5)
    roll += 0.38 * _g((s - 10.35) / 0.73) * _g((v - 27) / 14)
    c = a.mix(c, a.rgb("ebb19b"), 0.84 * roll)
    c = a.mix(c, a.rgb("b77660"), _g((v - 25.5) / 6.6) * _g((s - 13.6) / 1.1))
    c = a.mix(c, a.rgb("ecae9e"), 0.46 * _g((s - 5) / 1.9) * _g((v - 44) / 27))
    # Subsurface blush crossing the thin blade and a trace of colour along
    # the small crease at the root. The common skin baker supplies the grain.
    blush = np.sin(0.48 * u + 0.11 * v + np.sin(0.21 * w + 0.23 * v))
    blush += 0.68 * np.sin(0.29 * u - 0.38 * v + np.sin(0.37 * u))
    c += (tint * blush)[:, :, None] * np.array([0.007, 0.010, 0.009])
    c = a.mix(c, a.rgb("eba88d"), 0.54 * _g((s - 11) / 1.95) * _g((v - 6.6) / 5.2))
    c = a.mix(c, a.rgb("744c43"), 0.42 * _g((s - 2.05) / 0.55) * _g((v - 18) / 8))
    c = a.mix(c, a.rgb("a65e50"), 0.38 * _g((s - 4.68) / 0.42) * _g((v - 24) / 15))
    c = a.mix(c, a.rgb("a86a5b"), 0.25 * _g((s - 14.9) / 2.2) * _g((v - 48) / 22))
    return c


def _stitch(r, c):
    # Pick the shallower fold of the two possible diagonals in each quad.
    # This matters around the transition from the roll to the pouch.
    m, n = r.shape[:2]
    xyz = np.vstack((r.reshape(-1, 3), _ROOT, _TIP))
    colors = np.vstack((c.reshape(-1, 3), c[0].mean(0), c[-1].mean(0)))
    sections = np.arange(m - 1)[:, None, None, None] * n
    q = sections + np.array(a.bridge(0, n, n)).reshape(1, n, 2, 3)
    q = q.reshape(-1, 2, 3)[:, :, ::-1].copy()
    alt = q.copy()
    alt[:, 0, 0] = q[:, 1, 0]
    alt[:, 1, 2] = q[:, 0, 1]

    def quality(pair):
        p, b, d = np.moveaxis(xyz[pair], 2, 0)
        normal = np.cross(b - p, d - p)
        edges = ((p - b) ** 2 + (b - d) ** 2 + (d - p) ** 2).sum(axis=-1)
        area = np.linalg.norm(normal, axis=-1)
        first, second = a.unit(normal).transpose(1, 0, 2)
        return (first * second).sum(axis=-1) + 0.6 * (area / edges).min(axis=-1)

    swap = quality(alt) > quality(q)
    q[swap] = alt[swap]
    i = np.arange(n)
    j = (i + 1) % n
    start = np.stack((0 * i + m * n, i, j), axis=-1)
    end = np.stack((0 * i + m * n + 1, j + (m - 1) * n, i + (m - 1) * n), axis=-1)
    faces = np.vstack((q.reshape(-1, 3), start, end))
    u, v, w = xyz.T
    # A shallow sweep back at the tip; move the whole cartilage thickness.
    w = w + (1.62 - 0.72 * np.tanh(u / 6)) * _g((v - 69) / 17)
    world = dog.EAR + np.column_stack((_COS * u + _SIN * v, -_SIN * u + _COS * v, w))
    # Soften the insertion where it emerges from the skull. The mapping is
    # monotone through the socket; the base stays deeply anchored inside it.
    delta = world - dog.at(92, 88)
    d = (np.linalg.norm(delta / [37, 34, 44], axis=-1) - 1) * 38
    blend = 0.58 * _g(d / 5.7) * a.smooth(11, -2, v)
    world -= a.unit(delta / [37**2, 34**2, 44**2]) * (d * blend)[:, None]
    return a.surface(world, faces, colors)


def _pinna(game):
    v = np.array(
        [
            -15,
            -12,
            -7,
            -3,
            0,
            3,
            5,
            7,
            9,
            11,
            13,
            15,
            16.5,
            18,
            20,
            22.5,
            25,
            28,
            31,
            33.4,
            36,
            40.5,
            46,
            52,
            58,
            64,
            69,
            74,
            77.5,
            80,
            81.42,
        ]
    )
    seg = np.array([2, 1, 1, 1, 2, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 1])
    if not game:
        v = np.interp(np.linspace(0, len(v) - 1, 77), np.arange(len(v)), v)
        seg = np.array([5, 2, 2, 3, 5, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 2, 3, 3, 4, 5, 5, 4, 3, 3])
    s = np.interp(np.arange(seg.sum()), np.r_[0, seg.cumsum()], np.arange(25))
    p = _sample(_sections(v), s)
    s, v = np.broadcast_arrays(s, v[:, None])
    u, v, w = _sculpt(s, v, p[:, :, 0], p[:, :, 1])
    c = _color(s, v, u, w)
    return _stitch(np.stack((u, v, w), axis=-1), c)


def parts(game):
    pinna = _pinna(game)
    yield "earR", "skin", pinna
    yield "earL", "skin", a.mirror(pinna)


def bones():
    return {"ear" + side: ("head", dog.EAR * [sign, 1, 1]) for side, sign in dog.SIDES}


def weights(name, p):
    q = p * [1 if name == "earR" else -1, 1, 1] - dog.EAR
    d = np.linalg.norm((p - dog.at(92, 88)) / [37, 34, 44], axis=-1)
    # The main gradient runs up the scapha. Slow this down near the skull
    # so the inserted heel stays seated even when the cartilage turns.
    ear = a.smooth(-4, 22, _SIN * q[:, 0] + _COS * q[:, 1])
    ear *= 0.17 + 0.83 * a.smooth(1, 1.41, d)
    return {"head": 1 - ear, name: ear}
