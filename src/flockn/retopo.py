"""Reconstruct a game mesh from FlockN's high-detail parrot sections."""

import io

import numpy as np

from .gltf_io import Model, Rays, unit
from .transfer import Cages, Surface, ring

X, Y, Z = np.eye(3)


def split(model):
    """Read triangle offsets relative to each material's index stream."""
    meta = model.doc.get("extras", {})
    if meta.get("profile") != "flockn.parrot.v1":
        raise ValueError("Expected a FlockN parrot master, not a game mesh")
    parts = {}
    cursor = [0] * len(model.prims)
    for label, info in meta["sections"].items():
        m = info["material"]
        i = info["first"]
        count = info["triangles"]
        q = model.prims[m]
        if i != cursor[m] or count <= 0 or i + count > len(q["f"]):
            raise ValueError("Invalid master section: " + label)
        parts[label] = Surface(q, q["f"][i : i + count], m)
        cursor[m] += count
    if cursor != [len(q["f"]) for q in model.prims]:
        raise ValueError("Incomplete master sections")
    return parts


def mandible(c, s, lower):
    # Preserve the hook and the moving lower jaw as independent swept profiles.
    # The master ordered each station as a strip: (a,a+1,b+1), (a,b+1,b).
    n = 20 if lower else 30
    rows = [0, 2, 4, 7] if lower else [0, 1, 2, 4, 5, 7, 9, 11, 12]
    cols = [0, 4, 7, 10, 13, 16] if lower else [0, 4, 7, 10, 12, 15, 18, 20, 23, 26]
    if not lower:
        # Preserve each raised nostril as a low dome with its original dark recess baked in.
        base = s[840:]
        for k, sign in [("R", 1), ("L", -1)]:
            o = np.array([16 * sign, 349, -141.5])
            axis = unit([sign * 0.5, 0.71, -0.59])
            u = unit(np.cross(Y, axis))
            v = np.cross(axis, u)
            shell = base[base.tri[:, :, 0].mean(1) * sign > 0]
            rings = [ring(o + h * axis, u * r, v * r, 6) for r, h in [(14, -4), (8, 3.2)]]
            c.shell(
                "cere_" + k, shell, o - axis * 10, rings, o + axis * 4.2, o - axis * 2.0, (72, 60)
            )
        s = s[:840]
    data = s.tri
    shape = np.array([data[i * 2 * n + np.array(cols) * 2, 0] for i in rows])
    rail = shape.mean(1)
    tip = data[(rows[-1] * 2 * n + np.arange(n) * 2), 2].mean(0)
    bottom = rail[0] + 0.19 * (rail[0] - rail[1])
    centers = rail.copy()
    c.shell(
        "jaw" if lower else "bill",
        s,
        bottom,
        shape,
        tip,
        centers,
        (84, 80) if lower else (140, 160),
    )


def eyes(c, s):
    for a, sign in [("R", 1), ("L", -1)]:
        # One convex cornea per side; source iris and glints are projected, not redrawn.
        o = np.array([sign * 54.4, 346.0, -98.0])
        axis = unit([sign * 1.0, 0.17, -0.73])
        u = unit(np.cross(Y, axis))
        v = np.cross(axis, u)
        rows = [ring(o + h * axis, r * u, r * v, 11) for r, h in [(12.6, -1.0), (10.0, 3.65)]]
        eye = s[s.tri[:, :, 0].mean(1) * sign > 0]
        c.shell("iris_" + a, eye, o - axis * 6, rows, o + axis * 6.5, o, (128, 84))


def feet(c, d, k, sign):
    label = "leg_" + k
    src = d[label]
    # Stocking and shin share their parent bone, but not the split at the ankle.
    data = np.array(
        [(11, 4, 9, 10), (25, 8, 11, 11), (40, 11, 27, 27), (68, 18, 32, 35), (94, 25, 24, 26)]
    )
    origins = np.array([[38 * sign, y, z] for y, z, _, _ in data])
    shape = [ring(o, w * sign * X, -r * Z, 7) for o, (_, _, w, r) in zip(origins, data)]
    c.shell(label, src, [38 * sign, 5, 3], shape, [38 * sign, 110, 29], origins, (72, 72))
    name = "foot_" + k
    c.round(name, d[name], [38 * sign, 8, 2], 14 * X, -15 * Z, 9 * Y, 6, 2, (56, 40))
    for front in [True, False]:
        name = ("toes_" if front else "rear_") + k
        src = d[name]
        n = len(src.f) // 2
        for h, outer in enumerate([True, False]):
            sweep = (98 if outer else 88) if front else (75 if outer else 83)
            zdir = -1 if front else 1

            def point(angle, rad):
                f = np.clip((angle + 7) / (sweep + 7), 0, 1)
                t = f * f * (3 - 2 * f)
                theta = np.radians(angle)
                p = sign * (38 + (1 if outer else -1) * (4 + (5.7 if front else 8.0) * t))
                v = np.array([0, np.cos(theta), zdir * np.sin(theta)])
                return np.array([p, -24, 0]) + v * rad, v

            centers = []
            rings = []
            for angle, radius, dia in [
                (0, 31.3, 7.0),
                (0.27 * sweep, 31.3, 7.0),
                (0.55 * sweep, 31.0, 6.6),
                (0.83 * sweep, 30.5, 6.0),
                (sweep + 3, 30.5, 5.1),
                (sweep + 23, 32.0, 3.6),
            ]:
                o, v = point(angle, radius)
                centers.append(o)
                rings.append(ring(o, dia * X, dia * v, 4))
            c.shell(
                name + str(h),
                src[h * n : (h + 1) * n],
                point(-8, 31.0)[0],
                rings,
                point(sweep + 42, 24.0)[0],
                centers,
                (32, 72),
            )


def wings(c, d, k, sign, bones):
    # All flight feathers, including coverts on the same carrier, are wrapped
    # in one longitudinal low-volume cage per independently animated quill.
    side = X * sign
    top = np.array([0.0, 0.601815023, 0.79863551])
    trailing = np.cross(X, top)
    base = np.array([73 * sign, 215, 0])
    elbow = base + 80 * side + 6 * top + 31 * trailing
    wrist = base + 163 * side + 8 * top - 33 * trailing
    for name, p, q, r, n, m in [
        ("arm", base, elbow, 27, 8, 5),
        ("elbow", elbow, wrist, 21, 6, 3),
        ("wrist", wrist, wrist + 62 * side, 16, 6, 3),
    ]:
        key = name + "_" + k
        if name == "arm":
            c.round(
                key,
                d[key],
                p + 0.4 * (q - p) + top * 4,
                top * r * 1.25,
                trailing * r * 1.75,
                (q - p) * 1.03,
                n,
                m,
                (100, 80),
                0.64,
                1.05,
                hinge=(bones.index(key), 0.75, 0.30),
            )
        else:
            c.round(
                key,
                d[key],
                (p + q) * 0.5,
                top * r,
                trailing * r * 1.45,
                (q - p) * 0.79,
                n,
                m,
                (56, 48),
                hinge=(bones.index(key), 0.0, 0.3 if name == "wrist" else 0.2),
            )
    for i in range(19):
        key = f"quill{i:02d}_{k}"
        s = d[key]
        data = s.tri
        # Left-wing triangles were mirrored and had their winding reversed on export.
        if sign == -1:
            data = data[:, ::-1]
        a, b = data[0, 0], data[95, 2]
        axis = unit(b - a)
        lateral = unit(np.cross(top, axis))
        up = unit(np.cross(axis, lateral))
        # Local +up must face the dorsal side independent of left/right chirality.
        rise = 1.0 - 0.019 * i
        extras = max(0, min(4, 17 - i))
        centers = []
        rings = []
        for t, width in [(0.16, 21.0), (0.51, 26.0), (0.89, 16.2)]:
            o = a + (b - a) * t + 4 * t * (1 - t) * (3 * top + trailing)
            high = (
                (34 * rise if extras >= 3 else (22 if extras == 2 else 13) * rise)
                if extras
                else 4.0
            )
            if t > 0.3:
                high = 21 * rise if extras >= 2 else (14 * rise if extras else 5.0)
            if t > 0.8:
                high = 3.7
            low = 16.0 if i < 16 and t < 0.3 else (9.0 if i < 16 and t < 0.6 else 4.0)
            # Hold the primary edge even at the highest part of the coverts.
            centers.append(o + up * (high - low) * 0.16)
            rings.append([o + width * lateral, o + high * up, o - width * lateral, o - low * up])
        c.shell(key, s, a - (b - a) * 0.055, rings, b, centers, (52, 112 if i >= 8 else 100))


def tail(c, d):
    for name in ("fan_L", "tail", "fan_R"):
        for i in range(len(d[name].f) // 96):
            s = d[name][i * 96 : (i + 1) * 96]
            p = s.tri
            a, b = p[0, 0], p[-1, 2]
            normal = unit(np.cross(b - a, X))
            side = unit(np.cross(normal, b - a))
            rail = []
            rings = []
            for t in (0.215, 0.888):
                o = a + (b - a) * t + [0, 3.75, 3.75]
                rail.append(o)
                rings.append(ring(o, 15 * side, 4.8 * normal, 4))
            c.shell(name + str(i), s, a, rings, b, rail, (30, 110))


def profile(c, d, bones):
    c.round("body", d["body"], [0, 170, -11], 94 * X, -103 * Z, [0, 136, -56], 14, 9, (400, 256))
    c.round("neck", d["neck"], [0, 250, -34], 82 * X, -89 * Z, [0, 72, -19], 10, 5, (240, 120))
    c.round(
        "head", d["head"], [0, 320, -55], 79 * X, -82 * Z, 80 * Y, 16, 10, (576, 300), 0.75, 1.008
    )
    eyes(c, d["eyes"])
    mandible(c, d["beak"], False)
    mandible(c, d["jaw"], True)
    for k, sign in [("L", -1), ("R", 1)]:
        feet(c, d, k, sign)
        wings(c, d, k, sign, bones)
    tail(c, d)


def png(image):
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def retopologize(master_bytes, size=512):
    """Return an animated game GLB, its two PNG maps and per-chart stats."""
    if size not in (512, 1024):
        raise ValueError("Choose an atlas size of 512 or 1024")
    master = Model(master_bytes)
    parts = split(master)
    with Rays() as rays:
        c = Cages(rays)
        profile(c, parts, master.bones)
        geom, atlas, normals, stats = c.bake(res=size, pad=4 if size == 512 else 6, ss=2)
    color = png(atlas)
    normal = png(normals)
    return master.rebuild(geom, color, normal), color, normal, stats
