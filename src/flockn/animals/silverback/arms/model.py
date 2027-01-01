"""Basalt arms, bind-space millimetres."""

import numpy as np
import trimesh
from scipy.interpolate import PchipInterpolator

from flockn.anatomy import loft, mirror, surface


def ball(center, radii, color, sub):
    m = trimesh.creation.icosphere(subdivisions=sub, radius=1)
    return surface(m.vertices * np.asarray(radii) + center, m.faces, color)


def limb(game):
    # Smooth, shape-preserving interpolation of anatomical sections.
    rows = np.array(
        [
            (135, 474, -330, 87, 87),
            (190, 474, -323, 108, 104),
            (300, 475, -270, 143, 140),
            (425, 477, -193, 153, 151),
            (550, 475, -105, 134, 132),
            (620, 475, -72, 120, 120),
            (700, 447, -89, 148, 147),
            (800, 405, -115, 162, 160),
            (900, 350, -145, 170, 167),
            (962, 307, -157, 161, 160),
            (1015, 300, -155, 125, 125),
            (1050, 300, -155, 65, 65),
        ],
        float,
    )
    ys = np.linspace(135, 1050, 32 if game else 64)
    q = PchipInterpolator(rows[:, 0], rows[:, 1:], axis=0)(ys)
    stations = [(x, y, z, w, d, "372c2b") for y, (x, z, w, d) in zip(ys, q)]
    tri = loft(stations, N=20 if game else 32)
    # Modulate circumference to suggest deltoid and flexor ridges without seams.
    p = tri[:, :, :3]
    y = p[:, :, 1]
    center = PchipInterpolator(rows[:, 0], rows[:, 1:3], axis=0)(y)
    dx = p[:, :, 0] - center[:, :, 0]
    dz = p[:, :, 2] - center[:, :, 1]
    angle = np.arctan2(dz, dx)
    relief = (
        0.075 * np.exp(-(((y - 890) / 115) ** 2)) * np.cos(angle - 0.45) ** 2
        + 0.065 * np.exp(-(((y - 385) / 155) ** 2)) * np.cos(2 * angle + 0.7) ** 2
    )
    p[:, :, 0] += dx * relief
    p[:, :, 2] += dz * relief
    # Merge for smooth normals after sculpting, preserve indexed topology.
    v = p.reshape(-1, 3)
    mesh = trimesh.Trimesh(vertices=v, faces=np.arange(len(v)).reshape(-1, 3), process=True)
    return surface(mesh.vertices, mesh.faces, "372c2b")


def parts(game=False):
    sub = 2 if game else 3
    small = 1 if game else 2
    for side in ("R", "L"):

        def out(name, mat, tri):
            return ("arms_" + side + "_" + name, mat, tri if side == "R" else mirror(tri))

        yield out("pelt", "fur", limb(game))
        yield out("palm", "skin", ball([470, 83, -383], [112, 82, 104], "483d39", sub))
        for i, dx in enumerate([-78, -27, 26, 78]):
            x = 470 + dx
            # Broad proximal knuckle transitioning into the tucked, weight-bearing digit.
            yield out("finger%d" % i, "skin", ball([x, 46, -432], [33, 46, 59], "483d39", sub))
            yield out("pad%d" % i, "skin", ball([x, 70, -452], [32, 31, 40], "514440", small))
            yield out("curl%d" % i, "skin", ball([x, 25, -450], [31, 25, 43], "443935", small))
            # Small transverse impressed-looking creases on front of pads.
            for j in range(2):
                yield out(
                    "crease%d_%d" % (i, j),
                    "matte",
                    ball([x, 48 + j * 15, -487], [20, 1.7, 2.3], "302825", small),
                )
        yield out("thumb", "skin", ball([370, 80, -397], [42, 49, 48], "483d39", small))
        yield out("thumb_tip", "skin", ball([369, 48, -431], [34, 33, 37], "514440", small))


def weights(name, p):
    side = name.split("_")[1]
    if not name.endswith("pelt"):
        return {"wrist" + side: 1.0}
    y = p[:, 1]
    shoulder = np.clip((y - 540) / 180, 0, 1)
    wrist = 1 - np.clip((y - 145) / 130, 0, 1)
    return {
        "shoulder" + side: shoulder,
        "elbow" + side: 1 - shoulder - wrist,
        "wrist" + side: wrist,
    }
