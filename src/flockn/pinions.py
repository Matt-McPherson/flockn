"""Build the parrot's wing in its extended, neutral bind pose.

Local coordinates are span, dorsal, trailing in mm. Every quill starts at
its bone, including the shorter coverts. No second 'closed wing' mesh.
"""

from math import atan2, degrees, sin

import numpy as np

from .anatomy import BROAD, PINION, SHORT, feather, join, loft, mirror, unit
from .seabirds import GULL_KEEL, PIVOTS


def ramp(*stops):
    return tuple(x for pair in zip(np.linspace(0, 1, len(stops)), stops) for x in pair)


BLUE = ramp("142548", "203d76", "275495", "182f60")
BAR = ramp("81121c", "c22b1b", "ed3a21", "ad1a14")
PLUMES = {
    "green": ("143812", "347121", "509422", "7abb33", "abd447", BAR),
    "scarlet": (
        "4f0c1e",
        "85142b",
        "a91f30",
        "d23237",
        "fc5034",
        ramp("b5371a", "e79418", "ffd340"),
    ),
    "teal": ("082e4d", "13527a", "1a6390", "2280a8", "41aec1", ramp("063e49", "047778", "15a498")),
    "gold": ("294410", "547813", "749719", "90b724", "b8d535", BAR),
}
TAILS = {
    "green": ramp("224615", "4c841a", "6b9d16", "c1d932"),
    "scarlet": (0, "60112a", 0.62, "ad1c22", 0.81, "d52b13", 0.93, "ffae14", 1.0, "ffd245"),
    "gold": ramp("375011", "6e8e18", "90b422", "d3e84c"),
    "teal": ramp("064357", "136877", "0c9d98", "5edcca"),
}


def rx(d):
    a = np.deg2rad(d)
    c = np.cos(a)
    s = np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def ry(d):
    return rx(d)[[2, 0, 1]][:, [2, 0, 1]]


def rz(d):
    return rx(d)[[1, 2, 0]][:, [1, 2, 0]]


# Fit the wing station to the gull keel, resized to the Amazon's chest.
girth = max(r[2] for r in GULL_KEEL)
H = np.array([round(0.81 * girth), round(1000 * PIVOTS["gull"]["body"][1]) - 1, 0.0])
E = np.array([80.0, 6.0, 31.0])
W = np.array([163.0, 8.0, -33.0])
O = np.zeros(3)
TILT = rx(53)
FLIP = np.diag([-1.0, 1.0, 1.0])
TAIL = np.array([0.0, 116.0, 75.0])
SIDES = [("L", -1), ("R", 1)]


def wing(skin):
    base, dark, mid, light, lemon, bar = PLUMES[skin]
    # The shoulder folds along the back; the forearm returns to the breast.
    # Each remex has a small additional fan angle relative to its carrier.
    geom = {}
    joints = {}
    controls = {}

    def section(name, parent, p, mesh, delta=0.0):
        s = mesh.copy()
        s[:, :, :3] = s[:, :, :3] @ TILT.T + H
        s[:, :, 3:6] = s[:, :, 3:6] @ TILT.T
        for side, sign in SIDES:
            bone = name + "_" + side
            geom[bone] = s if sign > 0 else mirror(s)
            joints[bone] = (
                parent + "_" + side if parent else "body",
                (H + TILT @ p) * [sign, 1, 1],
            )
            controls[bone] = (name, sign, delta)

    def pad(p, q, r):
        return loft(
            [
                (*(p + (q - p) * t), a * r, b * r, k)
                for t, a, b, k in [
                    (-0.31, 0.17, 0.24, dark),
                    (-0.16, 0.83, 0.97, mid),
                    (0.21, 1, 1.34, light),
                    (0.64, 0.94, 1.51, mid),
                    (0.99, 0.75, 1.22, mid),
                    (1.16, 0.43, 0.67, dark),
                    (1.24, 0.16, 0.28, base),
                ]
            ],
            14,
            "x",
        )

    def mantle():
        # Dress the upper arm in the folded frame. In flight these short
        # feathers stay on the shoulder rather than following the wrist.
        r = TILT @ rz(-83) @ ry(-82)
        layers = [pad(O, E, 27)]
        for row in range(3):
            for j in range(7 - row):
                q = 2 * j / (6 - row) - 1
                x0 = 18 - 17 * q * q
                y0 = 27 + row * 17 - 19 * q * q
                z0 = 42 * q - 14 - 5 * row
                start = np.array([x0 - 7, y0 - 6, z0])
                end = np.array(
                    [
                        29 - 18 * q * q - row * 2,
                        y0 - 82 + row * 11 + 3 * sin(j * 4),
                        z0 + 58 + q * 14,
                    ]
                )
                layers.append(
                    feather(
                        r.T @ start,
                        r.T @ end,
                        r.T @ [0, 1, 1],
                        14.0,
                        5.0,
                        r.T @ [13.0, 0.0, 0.0],
                        ramp(dark, mid, light),
                        8,
                        BROAD,
                    )
                )
        return join(layers)

    section("arm", None, O, mantle())
    section("elbow", "arm", E, pad(E, W, 21))
    section("wrist", "elbow", W, pad(W, W + [62, 0, 2], 16))
    # Inner flags run from the shoulder across the elbow, then the hand
    # feathers sweep outward in a rounded fan. Tuples = tip and folded angle.
    tips = [
        (-7, 132, 62),
        (16, 148, 67),
        (40, 155, 72),
        (66, 164, 76),
        (91, 169, 86),
        (117, 166, 96),
        (143, 166, 104),
        (169, 165, 109),
        (196, 159, 113),
        (229, 156, 115),
        (263, 150, 111),
        (297, 143, 108),
        (330, 132, 105),
        (361, 113, 102),
        (391, 88, 99),
        (416, 58, 96),
        (433, 23, 94),
        (439, -13, 92),
        (417, -48, 89),
    ]
    for i, (x, z, fold) in enumerate(tips):
        if i < 4:
            parent = "arm"
            p = E * (0.12 + 0.23 * i)
            track = 82
        elif i < 9:
            parent = "elbow"
            p = E + (W - E) * ((i - 3) / 6)
            track = -28
        else:
            parent = "wrist"
            p = W + np.array([(i - 8) * 4.0, 0.0, 0.0])
            track = 95
        # Camber and split blue tips. The primaries rotate around a shared
        # wrist but overlap progressively instead of collapsing like rubber.
        tip = np.array([x, -14.0 + 0.58 * i - 0.13 * max(0, i - 6) ** 2, z])
        d = tip - p
        span = unit([d[2], 0, -d[0]])
        delta = fold - degrees(atan2(d[2], d[0])) - track
        ink = BLUE if i % 3 else ramp("132345", "163467", "214e86", "1b355c")
        bits = [feather(p, tip, span, 23.5, 4.2, [0, 3, 1.0], ink, 8, PINION)]
        for j, (reach, height, radius) in enumerate(
            [(0.72, 12, 20), (0.585, 21, 20.5), (0.41, 27, 19), (0.26, 30, 18)]
        ):
            if i > 16 - j:
                continue
            length = reach + 0.023 * sin(i * 2.2 + j * 1.7) - 0.10 * max(0, (i - 11) / 6)
            hue = [
                bar if 6 <= i <= 12 else ramp(base, dark, mid),
                ramp(base, dark, mid, mid),
                ramp(dark, mid, light, light),
                ramp(mid, light, lemon),
            ][j]
            root = p + np.array([0, 1 + 2 * j, 0]) - d * 0.087
            end = p + d * length + np.array([0, height * (1 - 0.019 * i), 0])
            arc = np.array([0, 6.0 + j * 1.8, 1])
            bits.append(
                feather(root, end, span, radius, 5.3, arc, hue, 8, BROAD if j < 3 else SHORT)
            )
        # Subdued lining on the underside.
        if i < 16:
            bits.append(
                feather(
                    p - 0.08 * d,
                    p + 0.43 * d + [0, -13, 0],
                    span,
                    21,
                    6,
                    [0, -9, 0],
                    ramp(base, dark, mid),
                    6,
                    BROAD,
                )
            )
        section(f"quill{i:02d}", parent, p, join(bits), delta)
    return geom, joints, controls


def tail(skin):
    # Split rectrices into three small fans for steering.
    group = {}
    pivots = {"tail": ("body", TAIL)}
    for i in range(-5, 6):
        j = abs(i)
        name = "tail" if j < 2 else "fan_" + ("R" if i > 0 else "L")
        if j >= 2:
            pivots[name] = ("tail", TAIL + [np.sign(i) * 11, 0, 0])
        a = TAIL + [i * 5, 3.0 - 2 * j, -25]
        b = np.array([i * 10.0, -105.0 + j * j * 1.4, 217.0 - 1.9 * j * j])
        group.setdefault(name, []).append(
            feather(a, b, [1, 0, 0], 14.8, 4.8, [0, 5, 5], TAILS[skin], 8, PINION)
        )
    return {k: join(v) for k, v in group.items()}, pivots
