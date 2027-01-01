"""Fit the cranial proportions. One continuous facial mask and shaped lids."""

import numpy as np
import trimesh
from face import model as base
from scipy.interpolate import PchipInterpolator

from flockn.anatomy import loft, rgb, shell, surface, tube


def ell(c, r, col, sub=2, exp=1):
    m = trimesh.creation.icosphere(subdivisions=sub)
    v = np.sign(m.vertices) * abs(m.vertices) ** exp
    return surface(v * np.array(r) + c, m.faces, col)


def weights(name, p):
    if name == "face_throat":
        a = np.clip((966 - p[:, 1]) / 21, 0, 1)
        return {"jaw": a, "head": 1 - a}
    return base.weights(name, p)


def mask(game):
    # Y, half width, depth of front, depth of rear. Dense samples over the central face.
    rows = np.array(
        [
            [947, 87, 620, 483],
            [955, 104, 641, 467],
            [968, 109, 645, 454],
            [1000, 114, 632, 440],
            [1038, 120, 605, 431],
            [1082, 144, 582, 430],
            [1106, 149, 581, 431],
            [1144, 153, 595, 430],
            [1178, 140, 569, 426],
            [1204, 100, 525, 425],
            [1214, 43, 478, 422],
        ]
    )
    y = np.linspace(947, 1214, 53 if game else 114)[:, None]
    w, f, b = PchipInterpolator(rows[:, 0], rows[:, 1:])(y[:, 0]).T
    w, f, b = w[:, None], f[:, None], b[:, None]
    a = np.linspace(-np.pi, np.pi, 91 if game else 181)[:-1]
    a -= 0.52 * np.sin(a)
    x = w * np.sin(a)
    X = abs(x)
    front = np.maximum(0, np.cos(a))
    Y = y + np.zeros_like(x)

    def G(x0, y0, u, v):
        return np.exp(-(((X - x0) / u) ** 2) - ((Y - y0) / v) ** 2)

    z = (b + f) / 2 + (f - b) * np.cos(a) * 0.5
    # Hollow sockets, heaped orbital arch, corrugator, bag and cheek plane.
    q = (
        34 * G(53, 1141 + 0.14 * X, 68, 23)
        - 18 * G(65, 1104, 40, 17)
        + 11 * G(68, 1080, 44, 16)
        + 16 * G(96, 1045, 33, 49)
    )
    q += 6 * G(0, 1128, 27, 33) - 4 * G(0, 1148, 4, 29) + 4 * np.cos(x * 0.42) * G(0, 1144, 28, 25)
    q += 35 * G(0, 1065, 29, 39) + 52 * G(0, 1034, 56, 30) + 46 * G(46, 1034, 31, 28)
    q -= 21 * G(32, 1031 + 0.38 * (X - 32), 19, 10) + 9 * G(0, 1012, 6, 19)
    q += 10 * G(38, 992, 47, 20) - 6 * G(0, 993, 6, 16) + 4 * G(45, 962, 50, 9)
    q += 2.3 * np.cos((Y - 1090 - 0.004 * (X - 51) ** 2) * 0.68) * G(
        72, 1078, 60, 19
    ) + 1.15 * np.cos((Y + 0.17 * X) * 0.74) * G(0, 1091, 27, 18)
    q -= 5 * G(80 + 0.36 * (1010 - Y), 1009, 7, 34)
    z += q * front**0.58
    Y -= front**0.7 * np.exp(-(((Y - 947) / 39) ** 2)) * (X / 110) ** 2 * 12
    sh = (
        1
        - 0.72 * G(65, 1105, 48, 22)
        - 0.89 * G(32, 1031 + 0.38 * (X - 32), 19, 10)
        - 0.21 * G(0, 1148, 5, 28)
        - 0.22 * G(0, 990, 5, 18)
        + 0.16 * G(48, 1149, 90, 16)
        - 0.20 * G(46, 956, 67, 10)
    )
    col = rgb("423936") * np.clip(sh, 0.08, 1.2)[:, :, None]
    return shell(np.stack((x, Y, -z), axis=-1)[:, ::-1], col[:, ::-1])


def parts(game=False):
    for name, mat, T in base.parts(game):
        if name.startswith(("face_skull", "face_ear", "face_cheek", "face_jaw_beard")):
            if "cheek" in name:
                T[:, :, 2] -= 23
                T[:, :, 1] -= 10
            if "beard" in name:
                T[:, :, 2] -= 47
                T[:, :, 1] -= 6
            if "skull" in name:
                T[:, :, 6:9] *= np.array([0.99, 0.95, 0.92])
                T[:, :, 2] -= 18
            yield name, mat, T
    yield "face_mask", "skin", mask(game)
    sub = 2 if game else 3
    for s, side in [(1, "R"), (-1, "L")]:
        suf = "_" + side
        # Recessed eyes and skin cuffs with amber limbal rings.
        for label, mat, c, r, col in [
            ("socket", "matte", (63, 1104, -561), (36, 15, 13), "1b1514"),
            ("eye", "eye", (63, 1104, -567), (23, 12, 13), "231915"),
            ("iris", "eye", (62, 1104, -578), (10, 10, 3), "87542e"),
            ("pupil", "eye", (62, 1104, -580.4), (6.8, 7, 2), "0c0a09"),
            ("glint", "glint", (62 + s * 3.7, 1107, -582), (1.9, 1.6, 1.25), "eddcca"),
        ]:
            yield (
                "face_" + label + suf,
                mat,
                ell([c[0] * s, *c[1:]], r, col, sub if label in ["socket", "eye"] else 2),
            )
        for sign in (-1, 1):
            rows = []
            for u in np.linspace(-1, 1, 17):
                arc = 1 - u * u
                rows.append(
                    (
                        [
                            s * (63 + 32 * u),
                            1104 + sign * (3 + 8 * arc) + 2 * u,
                            -561 - 15 * arc + 7 * u,
                        ],
                        3 + 3 * arc,
                        5 + 3 * arc,
                        "413634" if sign > 0 else "392f2e",
                    )
                )
            yield "face_lid" + str(sign) + suf, "skin", tube(rows, [0, 0, 1], N=8)
        # Canines at either edge of the arcade.
        yield (
            "face_ivory" + suf,
            "nail",
            loft(
                [
                    (s * 63, 901, -576, 2, 3, "b59d76"),
                    (s * 64, 918, -584, 9, 10, "dfc99f"),
                    (s * 64, 949, -586, 14, 14, "b29c7a"),
                    (s * 64, 961, -583, 14, 14, "90745c"),
                ],
                N=14,
            ),
        )
        for i in range(3):
            yield (
                "face_tooth" + str(i) + suf,
                "nail",
                ell(
                    [s * (8 + 16 * i), 946, -601 + i * 3],
                    [8.2, 13, 8.5],
                    "c8b693",
                    1 if game else 2,
                    0.65,
                ),
            )
    # A skinned black wedge closes the space between the jaw and the muzzle.
    yield (
        "face_throat",
        "matte",
        loft([(0, y, -514, 97, 64, "1c1010") for y in np.linspace(936, 974, 9)], N=26),
    )
    yield "face_jaw_chin", "skin", ell([0, 911, -552], [108, 39, 82], "3a302d", sub, 0.75)
    yield "face_jaw_tongue", "skin", ell([0, 943, -582], [58, 11, 43], "804844", sub)
    rows = [
        ([108 * u, 944 - 11 * u * u, -633 + 64 * u * u], 11 - 5 * u * u, 11 - 4 * u * u, "302623")
        for u in np.linspace(-1, 1, 27)
    ]
    yield "face_jaw_lip", "skin", tube(rows, [0, 0, 1], N=12)
