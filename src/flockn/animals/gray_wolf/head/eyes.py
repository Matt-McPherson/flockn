"""Orbital rim, cornea, tarsal fold and blink. Polar skinning adapted
from Pip: narrow rotation stencils let the wet edges roll over the eye
without cutting through, and share a contact line when fully shut.
"""

from functools import lru_cache

import dog
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from flockn import anatomy as a

from . import skull

C = dog.at(70.0, 75.2, 47.5)
R = 14.0
H = np.array([0.0, 1.0, 0.0])


def frame(deg):
    t = np.deg2rad(deg)
    return np.array([np.cos(t), 0.0, np.sin(t)]), np.array([np.sin(t), 0.0, -np.cos(t)])


U, D = frame(32.0)


def globe(game):
    """Polar amber iris bands and fine radial striae around line of sight."""
    n = 28 if game else 84
    x, y = a.ring(n).T
    u, d = frame(20.0)
    d = a.unit(d + 0.049 * H)
    arc = x[:, None] * u + y[:, None] * np.cross(u, d)
    rings = [
        0.0,
        10.0,
        12.0,
        13.5,
        18.0,
        24.0,
        30.0,
        35.0,
        38.0,
        40.0,
        43.0,
        46.0,
        50.0,
        65.0,
        85.0,
        116.0,
        151.0,
        180.0,
    ]
    if not game:
        rings = np.unique(np.r_[rings, np.linspace(0, 60, 25), np.linspace(60, 180, 13)])
    p, norm, col, faces = [], [], [], []
    rng = np.random.default_rng(dog.SEED)
    rays = rng.normal(0, 0.138, (n, 1))
    for t in rings:
        d0 = np.sin(np.deg2rad(t)) * arc + np.cos(np.deg2rad(t)) * d
        rgb = a.grad(
            t,
            0,
            "0c090e",
            12,
            "09070a",
            13.5,
            "40210f",
            18,
            "844715",
            24,
            "ad6b28",
            30,
            "d18e3d",
            35,
            "b87827",
            38,
            "854419",
            40,
            "452517",
            43,
            "1e1216",
            46,
            "1a1111",
            50,
            "30211e",
            65,
            "55362c",
            85,
            "432522",
        )
        c = rgb * (0.90 - 0.34 * y[:, None] + 0.09 * x[:, None])
        if 12 < t < 40:
            c *= 1 + rays + rng.normal(0, 0.09, (n, 1))
        if t == 0 or t == 180:
            p.append(C + R * d0[0])
            norm.append(d0[0])
            col.append(rgb)
        else:
            if len(p) > 1:
                faces.extend(a.bridge(len(p) - n, len(p), n))
            p.extend(C + R * d0)
            norm.extend(d0)
            col.extend(c)
    for j in range(n):
        k = (j + 1) % n
        faces.extend([(0, 1 + k, 1 + j), (len(p) - 1 - n + j, len(p) - 1 - n + k, len(p) - 1)])
    return a.surface(p, faces, np.clip(col, 0.0, 1.0), norm)


def count(game):
    return 36 if game else 80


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
    inner = a.smooth(-0.68, -0.99, x)
    closed = 16.0 * x - 3.0 - 12.0 * y * y
    arch = y * np.abs(y) ** 0.50 * (1 + 0.47 * x * x - 0.31 * x * a.smooth(0, 0.72, y))
    travel = np.where(y > 0, 33.0 + 12.0 * y * y, 29.0 - 12.0 * y * y) * arch
    # Feather the final arc tangent into the lateral corner. The open shape
    # stays unchanged; this avoids twisting the inner edge at full contact.
    ease = 40.0 * (1.0 - x) * np.exp(-(((1.0 - x) / 0.18) ** 2))
    closed += ease
    travel -= ease
    pos = []
    col = []
    angles = []
    # Surface radius, half-span, margin (degrees), angular mobility,
    # upper/lower pigmentation from the conjunctiva out to the lateral fold.
    profile = [
        (12.5, 10.7, 0.0, 0.56, "211414", "2e1917"),
        (13.76, 11.36, 0.0, 0.89, "251818", "50302b"),
        (14.33, 11.75, 0.0, 0.992, "2d1b1b", "59322c"),
        (14.78, 11.91, 0.0, 1.0, "1d1214", "291b1c"),
        (15.18, 12.14, 0.88, 1.0, "140f11", "1a1112"),
        (15.48, 12.57, 2.5, 0.952, "191113", "191315"),
        (15.81, 12.99, 5.7, 0.865, "20171a", "251b1c"),
        (15.87, 13.39, 8.3, 0.783, "302120", "41332e"),
        (15.66, 13.70, 11.8, 0.68, "3f2e25", "4e3e39"),
        (15.63, 13.98, 14.5, 0.56, "48372f", "544740"),
    ]
    for j, (radius, width, spread, mob, top, btm) in enumerate(profile):
        tone = a.mix(a.rgb(btm), a.rgb(top), upper)
        tone = a.mix(tone, a.rgb("502e27") if j < 3 else a.rgb("24191a"), inner * 0.92)
        r = radius + 0.10 * y * a.smooth(4, 8, j)
        # Compensate chord loss so mating edges travel to the same point.
        xx = width * x
        step = ANGLES[1] - ANGLES[0]
        loss = np.cos(np.deg2rad(step / 2)) / np.cos(np.deg2rad((-mob * travel) % step - step / 2))
        r = np.sqrt(xx**2 + (r**2 - xx**2) / loss ** (2 * np.exp(-(((j - 3) / 1.6) ** 2))))
        pos.append(lid_point(xx, r, closed + travel + spread * y))
        col.append(tone)
        angles.append(-mob * travel)
    # Hermite shoulders blend into the exact cut. Shape a projecting medial
    # brow, a fine shadow crease under the lid and a narrow black outer point.
    boundary = skull.rim(n)
    p, c = skull.sample(boundary)
    q, _ = skull.sample(skull.SOCKET + (boundary - skull.SOCKET) * 0.84)
    start = pos[-1]
    tangent = (x[:, None] * U + y[:, None] * H) * 5.5 + D * (-2.0 - 2.0 * x[:, None])
    tangent += (4.4 * upper + 1.08 * inner)[:, None] * D
    brow = np.exp(-(((x + 0.54) / 0.51) ** 2)) * upper
    outer = a.smooth(0.5, 0.99, x)
    under = a.smooth(-0.25, -0.78, y)
    c0 = a.mix(a.rgb("89705a"), a.rgb("a48160"), upper)
    for t in np.linspace(0, 1, 13 if game else 35)[1:]:
        z = (
            (1 - t) ** 3 * start
            + 3 * t * (1 - t) ** 2 * (start + tangent)
            + 3 * (1 - t) * t * t * q
            + t**3 * p
        )

        def bell(mid, scale):
            return np.exp(-(((t - mid) / scale) ** 2))

        fold = (0.47 * bell(0.094, 0.061) - 0.27 * bell(0.17, 0.055)) * upper
        fold += (0.46 * bell(0.17, 0.094) - 0.25 * bell(0.25, 0.048)) * under
        fold += (
            (
                5.46 * brow * bell(0.38, 0.24)
                + 2.6 * upper * bell(0.56, 0.28)
                - 1.13 * under * bell(0.47, 0.23)
            )
            * a.smooth(0.0, 0.22, t)
            * a.smooth(1.0, 0.68, t)
        )
        fold -= (1.48 * outer + 0.88 * inner) * bell(0.25, 0.21) * a.smooth(0.0, 0.19, t)
        z += (fold * a.smooth(0.0, 0.072, t) * a.smooth(1.0, 0.82, t))[:, None] * (
            D + 0.31 * x[:, None] * U + 0.38 * y[:, None] * H
        )
        tone = a.mix(c0, c, a.smooth(0.13, 0.87, t))
        tone = a.mix(tone, a.rgb("e5d1b3"), (0.88 * brow + 0.18 * upper) * bell(0.42, 0.3))
        tone = a.mix(tone, a.rgb("392923"), (0.25 * under + 0.74 * inner) * bell(0.13, 0.37))
        tone = a.mix(tone, a.rgb("302527"), outer * bell(0.27, 0.46))
        tone = a.mix(tone, a.rgb("d9c3ad"), 0.88 * under * bell(0.34, 0.22))
        tone = a.mix(tone, a.rgb("b3a597"), 0.41 * outer * bell(0.39, 0.26) * under)
        pos.append(z)
        col.append(a.mix(tone, c, a.smooth(0.71, 1.0, t)))
        angles.append(
            -0.56 * travel * (1.0 - a.smooth(-0.2, 0.6, t)) / (1.0 - a.smooth(-0.2, 0.6, 0.0))
        )
    # Cap the inner socket behind the visible globe.
    pos.append(C + 1.8 * D + np.zeros((1, 3)))
    col.append(a.rgb("241617")[None, :])
    angles.append(np.zeros(1))
    return np.vstack(pos), np.vstack(col), np.concatenate(angles)


def lids(game):
    pos, col, _ = layers(game)
    n = count(game)
    f = []
    for j in range((len(pos) - 1) // n - 1):
        f.extend(a.bridge(n * j, n * (j + 1), n))
    f.extend((len(pos) - 1, (j + 1) % n, j) for j in range(n))
    soup = a.surface(pos, f, col)
    return soup[18 * n : -n], soup[6 * n : 18 * n], a.join((soup[: 6 * n], soup[-n:]))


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
            rot = Rotation.from_rotvec(axis * theta * np.clip(blink, 0.0, 1.0), degrees=True)
            result[name + k] = rot.as_euler("xyz", degrees=True)
    return result, {}


@lru_cache(None)
def targets():
    pos, _, ang = zip(layers(True), layers(False))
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
