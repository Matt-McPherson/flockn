"""Canine feet for Flint. Continuous geometry from the cut at the pastern
out to each claw tip and the five load-bearing pads. Cage coordinates in mm,
ordered lateral, height, forward from ankle. Topology adapted from Pip.
"""

import dog
import numpy as np

from flockn import anatomy as a

from .cage import Cage


def mirror_half(half):
    v = np.asarray(half)
    return np.vstack((v, v[-2:0:-1] * [-1, 1, 1]))


def palm(c, game):
    # The instep crowns above each tendon, lower and further back on the two
    # flanks. From 12 vertices at the leg cut to 24 at the roots of the toes.
    top = mirror_half(
        [
            (0, 48, 49),
            (6, 51.5, 48),
            (12.3, 53, 46),
            (18.5, 51, 40),
            (23, 45, 32),
            (28.3, 46, 28),
            (33, 46, 24),
            (38, 44, 20),
            (42, 39, 16),
            (40, 43, 1),
            (32, 44, -16),
            (19, 44, -27),
            (0, 44, -32),
        ]
    )
    low = mirror_half(
        [
            (0, 16, 48),
            (6, 12, 47),
            (12, 11.5, 44),
            (18, 12, 40),
            (23, 15, 32),
            (28, 11, 28),
            (33, 9, 24),
            (39, 10, 19),
            (44, 13, 12),
            (43, 11, 0),
            (38, 9, -17),
            (25, 9, -27),
            (0, 10, -26),
        ]
    )
    split = np.array([0, 3, 5, 7, 9, 10, 12, 14, 15, 17, 19, 21, 24])
    theta = np.interp(np.arange(24), split, np.arange(13)) * np.pi / 6
    rim = np.column_stack((34 * np.sin(theta), theta * 0 + 67.5, 36 * np.cos(theta)))
    ankle = c.loop(rim[split[:-1]], dog.PINK)
    # A slight forward heel rake, with the extensor tendon bundle visible.
    met = 0.52 * rim + 0.48 * top
    met[:, 2] += 1.2 + 2 * np.cos(theta)
    tone = np.broadcast_to(a.rgb("d2c3ae"), top.shape).copy()
    tone[[0, 4, -4]] *= 0.95
    mid = c.loop(met, tone)
    for j, (k, stop) in enumerate(zip(split, split[1:])):
        p, q = ankle[j], ankle[(j + 1) % 12]
        m = (k + stop - 1) // 2
        for i in range(k, stop):
            face = [mid[i], mid[(i + 1) % 24]]
            if i <= m:
                face.append(q if i == m else p)
            if i >= m:
                face.append(p if i == m else q)
            c.patch(face)
    tone = np.broadcast_to(a.rgb("d9cab6"), top.shape).copy()
    tone[[0, 4, -4]] = a.rgb("b39f87")
    u = c.loop(top, tone)
    v = c.loop(low, a.rgb("a9957e"))
    c.belt(u, mid)
    h = np.array([(45, 24, 16), (44, 24, 0), (37, 24, -18), (22, 25, -29), (0, 25, -32)])
    heel = c.loop(np.vstack((h, h[-2::-1] * [-1, 1, 1])), a.rgb("cbb89e"))
    for row1, row2 in ((heel, u[8:17]), (v[8:17], heel)):
        for i in range(8):
            c.patch([row1[i], row1[i + 1], row2[i + 1], row2[i]])
    # The central pad forms a broad arrowhead, a rear notch between its
    # paired lobes, and a little cleft where it meets the interdigital fur.
    pad = mirror_half(
        [
            (0, 5.4, 40),
            (6, 5.3, 39),
            (11, 5.5, 35),
            (15, 5.8, 28),
            (19, 6, 20),
            (24, 5.8, 14),
            (29, 5.5, 8),
            (32, 5.2, 1),
            (33, 5, -7),
            (31, 5, -15),
            (26, 5, -21),
            (16, 5.4, -22),
            (0, 6.6, -11),
        ]
    )
    prev = v
    border = [(1.09, 3, "8c785e", "coat"), (1, 0, "514037", "coat")]
    if not game:
        border.insert(1, (1.033, 2.55, "695449", "coat"))
    for r, dy, col, mat in border + [(0.886, -4, "362e2a", "pad"), (0.61, -6.9, "292526", "pad")]:
        pts = pad.copy()
        pts[:, 0] *= r
        pts[:, 1] = np.maximum(0, pts[:, 1] + dy)
        pts[:, 2] = 7 + (pts[:, 2] - 7) * r
        inner = c.loop(pts, a.rgb(col))
        c.belt(inner, prev, mat)
        prev = inner
    c.cap(prev[::-1], [0, 0, 7], a.rgb("413c39"), "pad")
    seam = {8: heel[0], -8: heel[-1]}
    for i in (-4, 0, 4):
        seam[i] = c.vertex(0.5 * (top[i] + low[i]) + [0, 0, 1.55], a.rgb("695446"))
    for k in (-8, -4, 0, 4):
        yield [
            seam[k + 4],
            *(u[i] for i in range(k + 4, k - 1, -1)),
            seam[k],
            *(v[i] for i in range(k, k + 5)),
        ]


def web(c, index, root, row):
    # A curved, shaded seam deep between adjacent toes. Both sides of each
    # cleft are on the same surface, right down to the three shared vertices.
    inset = {}
    for axis, step in [(0, -1), (6, 1)]:
        if (axis == 0 and index == 3) or (axis == 6 and index == 0):
            continue
        for d in (-1, 0, 1):
            j = (axis + d) % 12
            p, q = np.array(c.v[root[j]]), np.array(c.v[row[j]])
            v = p + 0.28 * (q - p)
            v[0] = p[0] + step * (2 if d else 0.88)
            v[2] = p[2] + (1.65 if d else 0.62)
            inset[j] = c.vertex(v[:3], v[3:] * 0.87)
    for j in range(12):
        k = (j + 1) % 12
        u, v = inset.get(j, root[j]), inset.get(k, root[k])
        if j in inset or k in inset:
            c.patch(list(dict.fromkeys([root[j], root[k], v, u])))
        c.patch([u, v, row[k], row[j]])


def digit(c, index, root, game):
    outer = index in (0, 3)
    side = -1 if index < 2 else 1
    # The outer toe pair wraps around the metacarpal pad and has a shorter
    # middle phalanx; leave the central two digits nearly parallel at rest.
    fwd = (-19.5 if index == 0 else -22.0) if outer else 0

    def center(t):
        edge = 23 + 0.088 * (min(78, t) - 27)
        if outer:
            return side * (edge + 13.95 - 0.1 * max(0, t - 67))
        return side * (0.5 * edge + 0.027 * max(0, t - 78))

    # Station: distance forward, width radius, broadest height, roof and sole.
    # The last two rows trace back under the projecting hairs over the claw.
    stations = [
        (63 if outer else 57, 12.32, 26, 50.4, 9.5),
        (65, 12.63, 24, 52, 7.2),
        (70, 12.98, 22.5, 51, 7),
        (78, 13.36, 20, 45, 5.8),
        (86, 13.44, 18.5, 39, 5.6),
        (92, 13.21, 17.8, 35, 5.9),
        (96, 11.8, 17.8, 32, 6.4),
        (98.8, 8.3, 18.8, 28.5, 9.5),
        (98.1, 5.18, 18.6, 25, 12),
    ]
    # Match the lower toe border to eighteen landmarks along the oval pad.
    angles = np.array(
        [
            -0.65,
            -0.34,
            0,
            0.34,
            0.65,
            1.04,
            1.5,
            1.96,
            2.35,
            2.62,
            2.88,
            np.pi,
            2 * np.pi - 2.88,
            2 * np.pi - 2.62,
            2 * np.pi - 2.35,
            2 * np.pi - 1.96,
            2 * np.pi - 1.5,
            2 * np.pi - 1.04,
        ]
    )
    pad_ids = (
        [(2, i) for i in range(7, 12)]
        + [(i, 11) for i in range(3, 8)]
        + [(7, i) for i in range(10, 6, -1)]
        + [(i, 7) for i in range(6, 2, -1)]
    )
    oval = {}
    for key, phi in zip(pad_ids, angles):
        t = 79.7 - 17.5 * np.cos(phi) + fwd
        w = (10.6 if outer else 11.3) * np.sin(phi) * (1 - 0.057 * np.cos(phi))
        oval[key] = [center(t) + w, 5.5 + 0.88 * abs(np.sin(phi)) + 0.55 * np.cos(phi), t]
    rows = [root]
    for i, (t, w, y, roof, base) in enumerate(stations, 1):
        t += fwd
        if outer:
            roof -= np.interp(i, [1, 3, 7, 9], [5, 5.4, 1.3, 0.45])
            w *= 0.98
            y -= np.interp(i, [1, 3, 7, 9], [2.8, 2.15, 0.7, 0.45])
        color = a.rgb("dfcfba") if i < 8 else a.rgb("c1ae99" if i == 8 else "57483c")
        row = []
        for j, (x, h) in enumerate(a.ring(12)):
            if 2 < i < 7 and 7 < j < 11:
                row.append(None)
                continue
            t0 = t
            if i == 1 and not outer and side * x > 0.75:
                t0 -= 11
            if i >= 7:
                t0 -= (1.7, 1.55, 0.28)[i - 7] * h
            w0 = w * (1 + max(h, 0) ** 2 * (0.21 if i < 6 else 0.13 if i < 8 else 0))
            p = oval.get(
                (i, j), (center(t0) + w0 * x, y + (roof - y if h > 0 else y - base) * h, t0)
            )
            dim = 0.16 * max(0, -h) + (0.15 if i < 4 else 0.055) * x**4
            if outer and side * x > 0:
                dim *= 0.38
            tint = a.rgb("705c49") if (i, j) in oval else color * (1 - dim)
            row.append(c.vertex(p, tint))
        if i == 1:
            web(c, index, root, row)
        elif not game and i == 9:
            p = np.array([c.v[j][:3] for j in rows[-1]])
            q = np.array([c.v[j][:3] for j in row])
            cuff = 0.43 * p + 0.57 * q
            cuff[:, 2] += 0.91 + 0.54 * a.ring(12)[:, 1]
            lip = c.loop(cuff, a.rgb("aa937d"))
            c.belt(rows[-1], lip)
            c.belt(lip, row)
        else:
            c.belt(rows[-1], row, skip=range(7, 11) if 2 < i <= 7 else ())
        rows.append(row)

    prev = [rows[i][j] for i, j in pad_ids]
    lip = [] if game else [(0.968, 4.2, "5c4739", "coat"), (0.909, 3.4, "493b32", "pad")]
    for r, y, col, mat in lip + [(0.802, 1.17, "352b27", "pad"), (0.57, 0, "272427", "pad")]:
        pts = []
        for x, _, t in oval.values():
            tz = (79.7 + fwd) * (1 - r) + r * t
            pts.append([center(tz) + r * (x - center(t)), y, tz])
        inner = c.loop(pts, a.rgb(col))
        c.belt(prev, inner, mat)
        prev = inner
    c.cap(prev, [center(79.7 + fwd), 0, 79.7 + fwd], a.rgb("433d38"), "pad")

    # Matte black-brown keratin, a shallow lateral ridge, worn buff ends.
    # The section axes swing down around the quick. Central nails cant in,
    # outer nails rake slightly out, giving a characteristic offset stance.
    prev = rows[-1]
    base = [] if game else [(99.3, 18.55, 5.05, 6.26, 0.08, "342929")]
    profile = [
        (101.3, 18.22, 5.11, 6.16, 0.28, "2b2424"),
        (104.9, 16, 4.68, 5.53, 0.60, "342f2c"),
        (107.9, 12.35, 4.10, 4.78, 0.91, "403735"),
        (109.7, 8.05, 3.34, 3.78, 1.24, "544436"),
        (110.4, 3.70, 2.64, 2.86, 1.40, "6e5c4c"),
        (110.53, 1.48, 1.97, 1.96, 1.49, "88715c"),
    ]
    if game:
        profile.pop(-2)
    skew = side * (2.2 if outer else -3.8)
    lift = (0.03, 0.32, 0, 0.22)[index]
    for t, y, w, d, bend, col in base + profile:
        x, h = a.ring(12).T
        progress = (18.6 - y) / 17.6
        stria = np.cos(5 * np.arctan2(h, x) + 0.042 * t + 0.87 * index)
        x = x * (1 + 0.078 * h + 0.032 * stria)
        h = h + 0.11 * np.minimum(h, 0) ** 6
        t += fwd
        pts = np.column_stack(
            (
                center(t) + w * x + skew * progress,
                y + lift + 0.45 * outer * (progress - 1) + h * d * np.cos(bend),
                t + h * d * np.sin(bend),
            )
        )
        q = c.loop(pts, a.rgb(col) * (1 + 0.085 * h + 0.18 * stria)[:, None])
        c.belt(prev, q, "claw")
        prev = q
    c.cap(prev, [center(110.7 + fwd) + skew, 0.31 + lift, 110.7 + fwd], a.rgb("9b836b"), "claw")


def parts(game):
    cage = Cage()
    for i, root in enumerate(palm(cage, game)):
        digit(cage, i, root, game)
    for rear, name in [(False, "frontPaw"), (True, "rearPaw")]:
        for side, s in dog.SIDES:
            for mat, tri in cage.mesh(game, rear, s):
                yield f"{name}{side}_{mat}", mat, tri
