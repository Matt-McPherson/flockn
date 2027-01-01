"""Corneas, eyelid margin, orbit and palpebral motion.

Lid vertices travel on small circles centred on the transverse orbital
axis. A short stencil of rotating bones preserves curvature in linear
blend skinning, even at the extreme of the downward stroke.
"""

from functools import lru_cache

import dog
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from flockn import anatomy as a

from . import skull

C = dog.at(72.25, 78.12, 18.84)
R = 10.0
H = np.array([0.0, 1.0, 0.0])


def frame(deg):
    t = np.deg2rad(deg)
    return np.array([np.cos(t), 0.0, np.sin(t)]), np.array([np.sin(t), 0.0, -np.cos(t)])


U, D = frame(35.0)


def globe(game):
    """Polar sections centred on the dog's line of sight, not on the socket."""
    n = 32 if game else 96
    x, y = a.ring(n).T
    u, d = frame(27.5)
    # Slight lift in the gaze; no painted reflections on the glossy surface.
    d = a.unit(d + 0.025 * H)
    arc = x[:, None] * u + y[:, None] * np.cross(u, d)
    rings = [
        0.0,
        13.0,
        16.5,
        17.5,
        22.0,
        28.0,
        34.0,
        37.0,
        39.0,
        40.0,
        42.0,
        44.0,
        49.0,
        55.0,
        68.0,
        85.0,
        118.0,
        150.0,
        180.0,
    ]
    if not game:
        rings = np.unique(np.r_[rings, np.linspace(0, 60, 31), np.linspace(60, 180, 15)])
    v, norm, col, f = [], [], [], []
    rng = np.random.default_rng(dog.SEED)
    rays = rng.normal(0, 0.15, (n, 1))
    for t in rings:
        d0 = np.sin(np.deg2rad(t)) * arc + np.cos(np.deg2rad(t)) * d
        rgb = a.grad(
            t,
            0,
            "0f0c12",
            16.5,
            "0b080d",
            17.5,
            "221107",
            22,
            "44210e",
            28,
            "633116",
            34,
            "743c1a",
            37,
            "542c14",
            39,
            "392017",
            40,
            "20161a",
            42,
            "21171a",
            44,
            "3b2721",
            49,
            "705045",
            55,
            "472823",
            85,
            "442423",
        )
        c = rgb * (0.85 - 0.39 * y[:, None] + 0.075 * x[:, None])
        if 17 < t < 39:
            c *= 1 + rays + rng.normal(0, 0.105, (n, 1))
        if t == 0 or t == 180:
            v.append(C + R * d0[0])
            norm.append(d0[0])
            col.append(rgb)
        else:
            if len(v) > 1:
                f.extend(a.bridge(len(v) - n, len(v), n))
            v.extend(C + R * d0)
            norm.extend(d0)
            col.extend(c)
    for j in range(n):
        k = (j + 1) % n
        f.extend([(0, 1 + k, 1 + j), (len(v) - 1 - n + j, len(v) - 1 - n + k, len(v) - 1)])
    return a.surface(v, f, np.clip(col, 0.0, 1.0), norm)


def count(game):
    return 40 if game else 88


def lid_point(x, r, latitude):
    th = np.deg2rad(latitude)
    yz = np.sqrt(r * r - x * x)
    return C + x[:, None] * U + (yz * np.sin(th))[:, None] * H + (yz * np.cos(th))[:, None] * D


@lru_cache(None)
def layers(game):
    n = count(game)
    x, y = a.ring(n).T.copy()
    y[[0, n // 2]] = 0.0
    upper = a.smooth(-0.3, 0.3, y)
    inner = a.smooth(-0.81, -1.0, x)
    # The line of contact during a blink dips below the open pupil.
    closed = 2.4 * x - 2.8 - 11.8 * y * y
    arch = y * np.abs(y) ** 0.15 * (1 + 0.33 * x * x - 0.20 * x * a.smooth(0, 0.8, y))
    travel = np.where(y > 0, 34.4 + 11.8 * y * y, 25.8 - 11.8 * y * y) * arch
    mat = []
    pos = []
    col = []
    angles = []
    # Cross-section from tarsal surface, through wet edge, to skin fold.
    # Radius, transverse mm, margin spread in degrees, angular mobility,
    # upper and lower pigmentation. The two margins share a contact row.
    profile = [
        (8.8, 6.68, 0.0, 0.58, "301a18", "341e1c"),
        (9.72, 7.26, 0.0, 0.89, "311a18", "572d28"),
        (10.19, 7.44, 0.0, 0.993, "391c1c", "764336"),
        (10.50, 7.54, 0.0, 1.0, "2d1717", "603730"),
        (10.76, 7.70, 0.65, 1.0, "241416", "452424"),
        (11.03, 7.91, 2.1, 0.961, "39201e", "58322a"),
        (11.21, 8.21, 4.7, 0.873, "50302a", "775046"),
        (11.26, 8.48, 7.0, 0.799, "674039", "896053"),
        (11.08, 8.79, 9.8, 0.694, "60413c", "845e53"),
        (10.97, 8.98, 11.4, 0.605, "4a2c28", "725047"),
        (11.14, 9.17, 12.9, 0.542, "684139", "75544a"),
    ]
    for j, (radius, width, spread, mob, top, btm) in enumerate(profile):
        # A pointed medial canthus; the tear lake has a warmer tint.
        tone = a.mix(a.rgb(btm), a.rgb(top), upper)
        tone = a.mix(tone, a.rgb("754238") if j < 4 else a.rgb("50302a"), inner * 0.9)
        r = radius + 0.08 * y * a.smooth(4, 8, j)
        # Linear skinning follows the chord, not the arc. Restore the lost
        # polar radius at the contact row so the two margins meet in depth
        # as well as latitude. Adjacent rows share the correction gradually.
        xx = (width - 0.22) * x
        step = ANGLES[1] - ANGLES[0]
        loss = np.cos(np.deg2rad(step / 2)) / np.cos(np.deg2rad((-mob * travel) % step - step / 2))
        r = np.sqrt(xx**2 + (r**2 - xx**2) / loss ** (2 * np.exp(-(((j - 3) / 1.6) ** 2))))
        pos.append(lid_point(xx, r, closed + travel + spread * y))
        col.append(tone)
        angles.append(-mob * travel)
        mat.append("film" if j < 3 else "skin")

    # Round up from the mobile fold to brow and tear trough, then become
    # tangent to the cranial surface. The last row is the exact cut edge.
    boundary = skull.rim(n)
    p, c = skull.sample(boundary)
    q, _ = skull.sample(skull.SOCKET + (boundary - skull.SOCKET) * 0.81)
    start = pos[-1]
    tang = (x[:, None] * U + y[:, None] * H) * 3.6 + D * (-1.0 - 2.0 * x[:, None])
    tang += (1.10 * upper + 0.75 * inner)[:, None] * D
    # A raised light-catching medial brow, shallow furrow below the eye,
    # folded canthi and two smaller creases along the lower lid.
    brow = np.exp(-(((x + 0.47) / 0.46) ** 2)) * upper
    outer = a.smooth(0.64, 0.99, x)
    under = a.smooth(-0.25, -0.78, y)
    c0 = a.mix(a.rgb("725147"), a.rgb("936f64"), upper * 0.89)
    for t in np.linspace(0, 1, 17 if game else 42)[1:]:
        z = (
            (1 - t) ** 3 * start
            + 3 * t * (1 - t) ** 2 * (start + tang)
            + 3 * (1 - t) * t * t * q
            + t**3 * p
        )

        def bell(mid, scale):
            return np.exp(-(((t - mid) / scale) ** 2))

        weight = a.smooth(0.0, 0.23, t) * a.smooth(1.0, 0.62, t)
        fold = (0.19 * bell(0.097, 0.056) - 0.086 * bell(0.17, 0.043)) * upper
        fold += (
            0.21 * bell(0.18, 0.077)
            - 0.105 * bell(0.265, 0.041)
            + 0.10 * bell(0.32, 0.045)
            - 0.075 * bell(0.39, 0.044)
        ) * under
        fold += (
            1.45 * brow * bell(0.36, 0.2)
            + 0.32 * under * bell(0.11, 0.23)
            - 0.32 * under * bell(0.52, 0.14)
        ) * weight
        fold -= (0.86 * outer + 0.32 * inner) * bell(0.16, 0.17) * a.smooth(0.0, 0.18, t)
        fold *= a.smooth(0.0, 0.055, t) * a.smooth(1.0, 0.82, t)
        z += fold[:, None] * (D + 0.39 * x[:, None] * U + 0.55 * y[:, None] * H)
        # Tone drops into the tear furrow and lightens over the brow ridge.
        tone = a.mix(c0, c, a.smooth(0.17, 1.0, t))
        tone = a.mix(
            tone, a.rgb("45312d"), (0.19 * under + 0.31 * inner + 0.35 * outer) * bell(0.2, 0.24)
        )
        tone = a.mix(tone, a.rgb("af8c7a"), 0.59 * brow * bell(0.36, 0.2))
        pos.append(z)
        col.append(a.mix(tone, c, a.smooth(0.8, 1.0, t)))
        angles.append(
            -0.542 * travel * (1.0 - a.smooth(-0.2, 0.6, t)) / (1.0 - a.smooth(-0.2, 0.6, 0.0))
        )
        mat.append("skin")
    # Concave socket closes the back of the cut, inside the skull.
    pos.append(C + 1.3 * D + np.zeros((1, 3)))
    col.append(a.rgb("301617")[None, :])
    angles.append(np.zeros(1))
    return np.vstack(pos), np.vstack(col), np.concatenate(angles), mat


def lids(game):
    pos, col, _, mat = layers(game)
    n = count(game)
    f = []
    for j in range(len(mat) - 1):
        f.extend(a.bridge(n * j, n * (j + 1), n))
    f.extend((len(pos) - 1, (j + 1) % n, j) for j in range(n))
    soup = a.surface(pos, f, col)
    cut = mat.count("film") * n * 2
    return soup[cut:-n], a.join((soup[:cut], soup[-n:]))


# For a given blink angle, blend the two adjacent pivot rotations. We
# interpolate their sines so the polar angle reaches exactly the target.
ANGLES = np.arange(-54.0, 37.0, 18.0)
NAMES = ("lidUpperA", "lidUpperB", "lidUpperC", "head", "lidLowerA", "lidLowerB")


def bones():
    return {
        name + k: ("head", C * [s, 1, 1]) for k, s in dog.SIDES for name in NAMES if name != "head"
    }


def expression(blink):
    result = {}
    for k, s in dog.SIDES:
        for name, theta in zip(NAMES, ANGLES):
            if name == "head":
                continue
            axis = U * [1, 1, s]
            r = Rotation.from_rotvec(axis * theta * np.clip(blink, 0.0, 1.0), degrees=True)
            result[name + k] = r.as_euler("xyz", degrees=True)
    return result, {}


@lru_cache(None)
def targets():
    pos, _, ang, _ = zip(layers(True), layers(False))
    return cKDTree(np.vstack(pos)), np.concatenate(ang)


def weights(side, p):
    tree, theta = targets()
    angle = theta[tree.query(p * ([1.0, 1.0, 1.0] if side == "R" else [-1.0, 1.0, 1.0]))[1]]
    lo = np.minimum(np.maximum(0, np.searchsorted(ANGLES, angle) - 1), len(ANGLES) - 2)
    dl = np.sin(np.deg2rad(angle - ANGLES[lo]))
    dh = np.sin(np.deg2rad(ANGLES[lo + 1] - angle))
    high = dl / (dl + dh)
    return {
        name + (side if name != "head" else ""): np.where(
            lo == j, 1 - high, np.where(lo + 1 == j, high, 0.0)
        )
        for j, name in enumerate(NAMES)
    }
