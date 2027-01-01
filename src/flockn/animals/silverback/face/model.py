"""Draft Basalt head. Coordinates mm, facing -Z; generated deterministically."""

import numpy as np
import trimesh

from flockn.anatomy import loft, surface, tube


def parts(game=False):
    sub = 2 if game else 3

    def ell(name, mat, c, r, color):
        m = trimesh.creation.icosphere(subdivisions=sub, radius=1)
        v = m.vertices * np.array(r) + c
        return ("face_" + name, mat, surface(v, m.faces, color))

    def line(name, mat, points, width, color):
        rows = [
            (p, width * (0.5 if i in (0, len(points) - 1) else 1), width * 0.72, color)
            for i, p in enumerate(points)
        ]
        return ("face_" + name, mat, tube(rows, [0, 0, 1], N=8 if game else 12))

    yield (
        "face_skull",
        "fur",
        loft(
            [
                (0, 900, -412, 70, 60, "302727"),
                (0, 940, -402, 143, 105, "302727"),
                (0, 1040, -395, 185, 143, "302727"),
                (0, 1140, -390, 182, 143, "302727"),
                (0, 1240, -369, 155, 120, "392b28"),
                (0, 1310, -355, 99, 78, "44302a"),
                (0, 1337, -350, 8, 8, "44302a"),
            ],
            N=24 if game else 48,
        ),
    )
    yield ell("mask", "skin", (0, 1075, -505), (143, 130, 86), "483d39")
    yield ell("mouth_back", "matte", (0, 964, -566), (101, 30, 75), "1e1515")
    yield ell("upper_muzzle", "skin", (0, 1006, -588), (112, 67, 73), "51423e")
    yield ell("nose_bridge", "skin", (0, 1049, -597), (65, 56, 58), "51443f")
    for s, side in [(1, "R"), (-1, "L")]:
        yield ell("cheek_" + side, "fur", (s * 153, 1040, -456), (56, 116, 100), "302727")
        yield ell("ear_" + side, "skin", (s * 184, 1126, -385), (36, 56, 31), "423430")
        yield ell("ear_inner_" + side, "matte", (s * 192, 1126, -413), (22, 35, 10), "241c1b")
        yield ell("eye_socket_" + side, "matte", (s * 63, 1105, -574), (42, 27, 17), "201817")
        yield ell("eye_" + side, "eye", (s * 63, 1105, -585), (23, 15, 13), "9a5524")
        yield ell("pupil_" + side, "matte", (s * 63, 1105, -597), (8, 10, 4), "160e0b")
        yield ell("glint_" + side, "glint", (s * 57, 1110, -601), (3, 3, 2), "e8ccb0")
        yield line(
            "brow_" + side,
            "skin",
            [
                (s * 8, 1141, -582),
                (s * 48, 1147, -586),
                (s * 94, 1146, -572),
                (s * 140, 1128, -539),
            ],
            22,
            "483a36",
        )
        yield ell("nose_wing_" + side, "skin", (s * 43, 1034, -632), (38, 30, 34), "51413b")
        yield ell("nostril_" + side, "matte", (s * 38, 1025, -661), (21, 12, 5), "1b1413")
        for i in range(3):
            yield line(
                "fold_%s_%d" % (side, i),
                "skin",
                [
                    (s * 96, 1080 - i * 9, -565),
                    (s * 122, 1071 - i * 9, -550),
                    (s * 137, 1060 - i * 9, -529),
                ],
                2,
                "302321",
            )
    yield ell("jaw_chin", "skin", (0, 933, -552), (110, 47, 87), "493b37")
    yield ell("jaw_beard", "fur", (0, 905, -497), (119, 48, 95), "302727")
    yield line(
        "jaw_lip",
        "skin",
        [(-103, 966, -608), (-55, 970, -633), (0, 970, -640), (55, 970, -633), (103, 966, -608)],
        8,
        "2b201e",
    )
    yield ell("jaw_tongue", "skin", (0, 967, -587), (58, 9, 38), "81504a")


def weights(name, p):
    return {"jaw" if name.startswith("face_jaw_") else "head": 1.0}
