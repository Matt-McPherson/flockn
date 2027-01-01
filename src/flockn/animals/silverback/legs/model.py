"""Basalt hind limbs, bind coordinates in millimetres."""

import numpy as np
import trimesh
from scipy.interpolate import PchipInterpolator

from flockn.anatomy import loft, mirror, rgb, smooth, surface


def curved(rows, n, samples):
    a = np.array([r[:5] for r in rows], float)
    y = np.linspace(a[0, 1], a[-1, 1], samples)
    v = np.column_stack([PchipInterpolator(a[:, 1], a[:, i])(y) for i in (0, 1, 2, 3, 4)])
    colors = np.array([rgb(r[5]) for r in rows])
    c = np.column_stack([np.interp(y, a[:, 1], colors[:, i]) for i in range(3)])
    return loft([(*row, col) for row, col in zip(v, c)], N=n)


def parts(game=False):
    n = 16 if game else 32
    # Sections ascending; overlapping knee and ankle for deformation.
    for side in ("R", "L"):

        def out(name, mat, t):
            return ("legs_" + side + "_" + name, mat, t if side == "R" else mirror(t))

        thigh = curved(
            [
                (269, 355, 150, 106, 110, "403735"),
                (262, 410, 142, 127, 130, "544b49"),
                (232, 490, 208, 153, 150, "817977"),
                (198, 570, 280, 161, 160, "a09995"),
                (172, 650, 350, 158, 158, "a09995"),
                (165, 724, 373, 119, 115, "918987"),
                (165, 770, 380, 20, 20, "918987"),
            ],
            n,
            24 if game else 48,
        )
        yield out("thigh", "fur", thigh)
        calf = curved(
            [
                (239, 60, 425, 68, 73, "302727"),
                (244, 135, 401, 79, 85, "302727"),
                (251, 230, 312, 99, 99, "342c2b"),
                (264, 325, 210, 109, 112, "403735"),
                (269, 402, 140, 111, 115, "544b49"),
                (268, 448, 125, 75, 77, "544b49"),
            ],
            n,
            24 if game else 48,
        )
        yield out("calf", "fur", calf)

        def ell(name, mat, center, radii, color, sub=None):
            mesh = trimesh.creation.icosphere(
                subdivisions=(2 if game else 3) if sub is None else sub
            )
            v = mesh.vertices * np.array(radii) + np.array(center)
            return out(name, mat, surface(v, mesh.faces, color))

        yield ell("foot", "skin", (235, 34, 363), (94, 34, 148), "483d39")
        yield ell("arch", "skin", (238, 55, 408), (76, 53, 98), "483d39")
        # Five separated but overlapping digits, big toe lies medially.
        for i, (x, z, w, l) in enumerate(
            [
                (155, 244, 30, 65),
                (194, 230, 25, 62),
                (232, 225, 24, 59),
                (270, 231, 23, 55),
                (306, 242, 21, 48),
            ]
        ):
            yield ell("toe%d" % i, "skin", (x, 23, z), (w, 23, l), "483d39", 1 if game else 2)
            yield ell(
                "nail%d" % i,
                "nail",
                (x, 34, z - l * 0.70),
                (w * 0.68, 5, l * 0.23),
                "292322",
                1 if game else 2,
            )


def weights(name, p):
    s = "R" if "_R_" in name else "L"
    p = np.asarray(p)
    if "thigh" in name:
        t = smooth(390, 490, p[:, 1])
        return {"hip" + s: t, "knee" + s: 1 - t}
    if "calf" in name:
        t = smooth(130, 260, p[:, 1])
        return {"knee" + s: t, "ankle" + s: 1 - t}
    return {"ankle" + s: np.ones(len(p))}
