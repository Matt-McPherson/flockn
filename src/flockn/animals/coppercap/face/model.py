"""Coppercap thorax, deterministic millimetre geometry in shared bind space."""

import numpy as np
import trimesh

from flockn.anatomy import rgb, surface, tube, unit

DARK = rgb("241d21")
COPPER = rgb("c95a20")
CREAM = rgb("ffe3bf")
TEAL = rgb("187f70")


def ellipsoid(center, radii, color, sub=3, power=1):
    m = trimesh.creation.icosphere(subdivisions=sub, radius=1)
    q = m.vertices
    v = np.sign(q) * abs(q) ** power * np.array(radii) + center
    return surface(v, m.faces, color)


def strands(rng, centers, scales, count, length, color):
    # Tapered triangular prisms, normal and winding computed by FlockN.
    verts = []
    faces = []
    for center, scale in zip(centers, scales):
        for _ in range(count):
            n = unit(rng.normal(size=(1, 3)))[0]
            p = np.array(center) + n * np.array(scale)
            direction = unit((n + np.array([0, -0.65, -0.25]))[None, :])[0]
            side = np.cross(direction, [0, 1, 0])
            if np.linalg.norm(side) < 0.01:
                side = np.cross(direction, [1, 0, 0])
            side = unit(side[None, :])[0] * rng.uniform(0.08, 0.18)
            other = unit(np.cross(direction, side)[None, :])[0] * 0.08
            k = len(verts)
            verts.extend(
                [
                    p + side,
                    p - side * 0.5 + other,
                    p - side * 0.5 - other,
                    p + direction * rng.uniform(length * 0.6, length),
                ]
            )
            faces.extend(
                [[k, k + 1, k + 3], [k + 1, k + 2, k + 3], [k + 2, k, k + 3], [k + 2, k + 1, k]]
            )
    return surface(np.array(verts), np.array(faces), color)


def cap_hair(rng, shell, count):
    # Area-weighted samples on the actual upper thorax triangles.
    t = shell[shell[:, :, 1].mean(axis=1) > 58]
    area = np.linalg.norm(np.cross(t[:, 1, :3] - t[:, 0, :3], t[:, 2, :3] - t[:, 0, :3]), axis=1)
    ids = rng.choice(len(t), count, p=area / area.sum())
    verts = []
    faces = []
    for tri in t[ids]:
        a, b = rng.random(2)
        if a + b > 1:
            a, b = 1 - a, 1 - b
        p = tri[0, :3] * (1 - a - b) + tri[1, :3] * a + tri[2, :3] * b
        n = unit((tri[0, 3:6] * (1 - a - b) + tri[1, 3:6] * a + tri[2, 3:6] * b)[None, :])[0]
        direction = unit((n * 0.5 + np.array([np.sign(p[0]) * 0.38, 0.15, -0.6]))[None, :])[0]
        side = unit(np.cross(direction, [0, 1, 0])[None, :])[0] * 0.10
        other = unit(np.cross(direction, side)[None, :])[0] * 0.06
        k = len(verts)
        verts.extend(
            [
                p + side,
                p - side * 0.5 + other,
                p - side * 0.5 - other,
                p + direction * rng.uniform(2.5, 5),
            ]
        )
        faces.extend(
            [[k, k + 1, k + 3], [k + 1, k + 2, k + 3], [k + 2, k, k + 3], [k + 2, k + 1, k]]
        )
    return surface(np.array(verts), np.array(faces), COPPER)


def parts(game=False):
    sub = 2 if game else 3
    rng = np.random.default_rng(99371)
    thorax = ellipsoid([0, 45, -20], [38, 29, 36], DARK, sub, 0.65)
    blend = np.clip((thorax[:, :, 1] - 54) / 12, 0, 1)[:, :, None]
    thorax[:, :, 6:9] = DARK * (1 - blend) + COPPER * blend
    yield "face_thorax", "skin", thorax
    yield "face_neck", "skin", ellipsoid([0, 44, 4], [30, 22, 19], DARK, sub)
    for s, side in [(-1, "L"), (1, "R")]:
        for i, (x, y, z, r) in enumerate(
            [(12, 48, -57, 10), (27, 51, -53, 5), (35, 53, -46, 2.8), (36, 54, -34, 2.1)]
        ):
            c = [s * x, y, z]
            yield (
                f"face_{side}_rim{i}",
                "metal",
                ellipsoid(c, [r * 1.12, r * 1.12, r * 0.58], TEAL, sub),
            )
            yield (
                f"face_{side}_eye{i}",
                "eye",
                ellipsoid([s * x, y, z - r * 0.32], [r, r, r * 0.67], rgb("080c0e"), sub),
            )
            yield (
                f"face_{side}_glint{i}",
                "glint",
                ellipsoid(
                    [s * x - r * 0.18, y + r * 0.25, z - r * 0.957],
                    [r * 0.2, r * 0.13, 0.15],
                    rgb("eefaff"),
                    2,
                ),
            )
        rows = []
        for x, y, z, w in [
            (3, 58, -56, 0.35),
            (9, 60, -56, 1.1),
            (17, 63, -55, 1.45),
            (25, 65, -52, 1.1),
            (32, 67, -47, 0.3),
        ]:
            rows.append(([s * x, y, z], w, w * 0.65, CREAM))
        yield f"face_{side}_brow", "skin", tube(rows, [0, 0, 1], N=8)
        yield (
            f"face_{side}_palp_bridge",
            "skin",
            ellipsoid([s * 19, 31, -56], [7, 7, 6], CREAM, sub),
        )
        yield (
            f"face_{side}_jaw",
            "metal",
            ellipsoid([s * 5.2, 29, -58], [5, 11, 5], rgb("0c9b71"), sub),
        )
        palp = ellipsoid([0, 0, 0], [8, 13, 7], CREAM, sub)
        angle = s * 0.20
        rot = np.array(
            [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]
        )
        palp[:, :, :3] = palp[:, :, :3] @ rot.T + [s * 20, 27, -61]
        palp[:, :, 3:6] = palp[:, :, 3:6] @ rot.T
        yield f"face_{side}_palp", "skin", palp
    yield (
        "face_palp_fur",
        "hair",
        strands(
            rng, [[-20, 27, -61], [20, 27, -61]], [[7, 11, 6]] * 2, 160 if game else 700, 5, CREAM
        ),
    )
    yield "face_cap_fur", "hair", cap_hair(rng, thorax, 600 if game else 3500)


def weights(name, p):
    return {"thorax": 1.0}
