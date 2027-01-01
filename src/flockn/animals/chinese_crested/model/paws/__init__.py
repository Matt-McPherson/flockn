"""Pip's feet. One continuous open-at-the-ankle skin per foot, including claws and pads."""

import dog
import numpy as np

from flockn import anatomy as a


class Cage:
    """Indexed controls, in millimetres: lateral x, height y, distance forward t."""

    def __init__(self):
        self.v, self.f, self.m = [], [], []

    def vertex(self, p, color):
        i = len(self.v)
        self.v.append([*p, *color])
        return i

    def loop(self, p, color):
        return [self.vertex(q, c) for q, c in zip(p, np.broadcast_to(color, np.shape(p)))]

    def patch(self, idx, mat="skin"):
        self.f.append(idx)
        self.m.append(mat)

    def belt(self, u, v, mat="skin", skip=()):
        assert len(u) == len(v)
        for i in range(len(u)):
            if i not in skip:
                j = (i + 1) % len(u)
                self.patch([u[i], u[j], v[j], v[i]], mat)

    def cap(self, u, p, color, mat):
        v = self.vertex(p, color)
        for i in range(len(u)):
            self.patch([u[i - 1], u[i], v], mat)

    def mesh(self, game, rear, s):
        # Common cage. Round the game control points towards their subdivision
        # positions. The master also gets the edge and face points and new quads.
        v = np.array(self.v)
        f = np.fromiter((i for face in self.f for i in face), int)
        n = np.array(list(map(len, self.f)))
        end = n.cumsum()
        next_ = np.arange(len(f)) + 1
        next_[end - 1] -= n
        prev = np.argsort(next_)
        e, ei, count = np.unique(
            np.sort(np.column_stack((f, f[next_])), axis=1),
            axis=0,
            return_inverse=True,
            return_counts=True,
        )
        ei = ei.ravel()
        assert np.all(count <= 2)
        face = np.repeat(np.arange(len(n)), n)
        centroids = np.add.reduceat(v[f], end - n) / n[:, None]
        mid = v[e].mean(axis=1)
        facepts = centroids[face]
        navg = np.bincount(f, minlength=len(v))[:, None]
        disp = np.zeros_like(v)
        np.add.at(disp, f, facepts + 2 * mid[ei] - 3 * v[f])
        disp /= np.maximum(navg, 1) ** 2
        disp[np.unique(e[count == 1])] = 0
        mats = np.array(self.m)
        if game:
            points = v + disp * [0.73, 0.73, 0.73, 0.24, 0.24, 0.24]
            poly = self.f
            socket = np.arange(12)
        else:
            edges = mid / 2
            np.add.at(edges, ei, facepts / 4)
            points = np.vstack((v + disp, edges, centroids))
            ext = len(v) + ei
            poly = np.column_stack((f, ext, len(v) + len(e) + face, ext[prev]))
            mats = mats[face]
            socket = np.empty(24, dtype=int)
            socket[::2] = np.arange(12)
            # Boundary edge points get the true interpolating ankle, not the
            # polygon midpoints that an ordinary subdivision would give us.
            rim = {tuple(q): i + len(v) for i, q in enumerate(e) if count[i] == 1}
            socket[1::2] = [rim[tuple(sorted((i, (i + 1) % 12)))] for i in range(12)]
        x, y, t = points[:, :3].T
        y[y < 0.11] = 0
        # Bring the sides of the toes close together at rest, preserving
        # open clefts. Relax this pressure at the tips where the toes splay.
        for side in (-1, 0, 1):
            u = t + (5 if side else 0)
            pressure = a.smooth(16, 18, u) * (1 - a.smooth(21, 27, u))
            dx = x - side * (6.18 + 0.077 * (t - 11))
            x -= 0.39 * pressure * np.tanh(dx / 0.48) * np.exp(-((dx / 1.58) ** 2))
        o = dog.at(426, 406, s * 40) if rear else dog.at(150, 406, s * 37)
        fraction = 1 - a.smooth(13, 19 * dog.S, y)
        w = (0.96 + 0.05 * fraction) if rear else (1 + 0.056 * fraction)
        # Slight outward turning, and staggered digit lengths rather than a
        # straight rank of nails. Rear feet have the narrower, shorter print.
        turn = (0.056 if rear else 0.040) + 0.006 * s
        advance = (0.45 - 0.026 * x) * np.sin(-0.34 * x) * a.smooth(11, 26, t)
        xyz = np.column_stack(
            (
                o[0] + s * (x * w + np.maximum(0, t - 7) * turn * fraction),
                y,
                o[2] - (t + advance) * (0.942 if rear else 0.976),
            )
        )
        port = dog.port(game, rear, s)
        idx = (3 * len(port) // 4 + s * np.arange(len(port))) % len(port)
        xyz[socket] = port[idx]
        color = pigment(points, rear, s)
        color[socket] = dog.PINK
        # Split non-planar faces on their shorter diagonal. Smooth normals
        # across the material changes before separating the three materials.
        ntri = n == 3 if game else np.zeros(len(poly), dtype=bool)
        quads = np.array([q for q in poly if len(q) == 4]) if game else poly
        d = xyz[quads[:, :2]] - xyz[quads[:, 2:]]
        d2 = np.einsum("ijk,ijk->ij", d, d)
        flip = d2[:, 0] > d2[:, 1]
        quads[flip] = np.roll(quads[flip], -1, axis=1)
        tri = np.vstack((quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]))
        if game:
            tri = np.vstack((tri, [q for q in poly if len(q) == 3]))
        groups = np.concatenate((mats[~ntri], mats[~ntri], mats[ntri]))
        soup = a.surface(xyz, tri[:, ::-s], color)
        for mat in ("skin", "pad", "claw"):
            yield mat, soup[groups == mat]


def pigment(points, rear, s):
    # Warm mottled pastern skin, lighter over the extensor tendons. Keep a
    # soft transition to the shared pink ankle cut on all four legs.
    x, y, t = points[:, :3].T
    col = points[:, 3:]
    phase = s * 1.7 + 6.7 * rear
    cloud = (
        0.68 * np.sin(x * 0.72 + phase + 0.4 * y - 0.17 * t)
        + 0.51 * np.cos(0.7 * t - 0.4 * y - phase)
        + 0.47 * np.cos(1.58 * x - 1.2 * t + 0.67 * y)
        + 0.32 * np.sin(1.2 * x + 1.84 * t + 1.7 * y + phase)
    )
    fleck = np.cos(x * 3.1 + phase - t) * np.sin(t * 2.74 + x * 0.78 - y * 1.56)
    amount = a.smooth(7.5, 17, y) * (1 - a.smooth(10, 21, t)) * (1 - a.smooth(19.9, 21.2, y))
    slate = (0.09 + 0.76 * a.smooth(-0.08, 0.91, cloud + 0.32 * fleck)) * amount
    tint = a.mix(col, dog.SKIN, slate)
    # Lightly pebbled pigment variation on the darker pads; the common
    # material bake supplies actual pore detail to the pink skin.
    pebble = np.sin(x * 6.3 + y * 3.2) * np.sin(t * 7.1 - y * 2.1 + x * 3.1)
    grain = 0.082 * pebble * (1 - a.smooth(0.6, 2, y)) * (col[:, 0] < 0.67)
    mottling = (0.024 * cloud + 0.039 * fleck + grain) * (0.09 + 0.91 * a.smooth(0.05, 0.49, y))
    return np.clip(tint * (1 + mottling[:, None]), 0, 1)


def mirror_half(half):
    v = np.asarray(half)
    return np.vstack((v, v[-2:0:-1] * [-1, 1, 1]))


def palm(c, game):
    # Centre of instep, outward over the side digit to centre of heel; sole
    # mirrored across the midline. The first 16 arcs on each border serve as
    # actual root edges for the four toe branches.
    top = mirror_half(
        [
            (0, 13.75, 15.5),
            (1.5, 15.1, 15.2),
            (3.2, 15.75, 14.2),
            (4.9, 15, 12.35),
            (6.14, 12.1, 10.6),
            (7.45, 13.3, 9.1),
            (8.65, 13.1, 8.25),
            (9.95, 12.6, 6.9),
            (11.05, 10.75, 5.6),
            (10.35, 12.4, 0.2),
            (8.1, 13.55, -4.25),
            (4.9, 13.8, -7.35),
            (0, 13.9, -8.35),
        ]
    )
    low = mirror_half(
        [
            (0, 4.8, 15.35),
            (1.75, 3.65, 14.65),
            (3.05, 3.35, 13.45),
            (4.7, 3.8, 12.1),
            (6.14, 4.4, 10.65),
            (7.4, 3.15, 9.1),
            (8.6, 2.65, 7.95),
            (10.4, 2.95, 6.3),
            (11.4, 3.75, 3.55),
            (11.15, 3.35, -0.5),
            (10.35, 2.7, -4.7),
            (6.3, 2.4, -7.5),
            (0, 2.8, -6.4),
        ]
    )
    # Ring indices start at the front. Transition from 12 to 24 vertices with
    # tighter spacing over the toe roots than at the back of the heel.
    split = np.array([0, 3, 5, 7, 9, 10, 12, 14, 15, 17, 19, 21, 24])
    theta = np.interp(np.arange(24), split, np.arange(13)) * np.pi / 6
    rim = np.column_stack((8.65 * np.sin(theta), theta * 0 + 19 * dog.S, 9.35 * np.cos(theta)))
    ankle = c.loop(rim[split[:-1]], dog.PINK)
    mid = c.loop(0.50 * rim + 0.50 * top, a.rgb("d49e92"))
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
    tone = np.broadcast_to(a.rgb("dfa595"), top.shape).copy()
    tone[[0, 4, -4]] *= 0.84
    u = c.loop(top, tone)
    v = c.loop(low, a.rgb("c39081"))
    c.belt(u, mid)
    h = np.array(
        [(11.65, 6.9, 5.1), (11.45, 7.65, 0), (9.6, 7.8, -4.8), (5.85, 8, -7.55), (0, 8, -8.2)]
    )
    heel = c.loop(np.vstack((h, h[-2::-1] * [-1, 1, 1])), a.rgb("d69f90"))
    for row1, row2 in ((heel, u[8:17]), (v[8:17], heel)):
        for i in range(8):
            c.patch([row1[i], row1[i + 1], row2[i + 1], row2[i]])
    # Broad, notched, three-lobed central cushion. The raised ring between the
    # cushion and palm is part of the skin, not a decal or a floating lip.
    pad = mirror_half(
        [
            (0, 1.8, 11.6),
            (1.75, 1.78, 11.2),
            (3.2, 1.74, 10.27),
            (4.6, 1.69, 8.98),
            (5.85, 1.66, 6.95),
            (7.15, 1.63, 5.1),
            (8.25, 1.6, 3.3),
            (9.25, 1.57, 1.2),
            (9.65, 1.55, -0.85),
            (9.2, 1.55, -3.25),
            (7.53, 1.6, -5.0),
            (5.1, 1.72, -5.35),
            (0, 2.1, -2.4),
        ]
    )
    prev = v
    border = [(1.082, 0.88, "be8d7f", "skin"), (1, 0, "966357", "skin")]
    if not game:
        # Shallow sulcus around the central pad, extending between its lobes.
        border.insert(1, (1.023, 0.63, "aa7160", "skin"))
    for r, y0, col, mat in border + [
        (0.878, -1.22, "60433b", "pad"),
        (0.615, -1.94, "543b33", "pad"),
    ]:
        pts = pad.copy()
        pts[:, 0] *= r
        pts[:, 1] = np.maximum(0, pts[:, 1] + y0)
        pts[:, 2] = 2 + (pts[:, 2] - 2) * r
        inner = c.loop(pts, a.rgb(col))
        c.belt(inner, prev, mat)
        prev = inner
    c.cap(prev[::-1], [0, 0, 2], a.rgb("674b40"), "pad")
    seam = {8: heel[0], -8: heel[-1]}
    for i in (-4, 0, 4):
        seam[i] = c.vertex(0.5 * (top[i] + low[i]) + [0, 0, 0.55], a.rgb("a57062"))
    for k in (-8, -4, 0, 4):
        yield [
            seam[k + 4],
            *(u[i] for i in range(k + 4, k - 1, -1)),
            seam[k],
            *(v[i] for i in range(k, k + 5)),
        ]


def web(c, index, root, row):
    # An interdigit valley has a rounded floor. Split the two side faces of
    # each participating toe, tapering back to the root with a triangle at
    # either end. The left and right halves still share the same root seam.
    inset = {}
    for axis, step in [(0, -1), (6, 1)]:
        if (axis == 0 and index == 3) or (axis == 6 and index == 0):
            continue
        for d in (-1, 0, 1):
            j = (axis + d) % 12
            p, q = np.array(c.v[root[j]]), np.array(c.v[row[j]])
            v = p + 0.27 * (q - p)
            v[0] = p[0] + step * (0.63 if d else 0.35)
            v[2] = p[2] + (0.42 if d else 0.17)
            inset[j] = c.vertex(v[:3], v[3:] * 0.90)
    for j in range(12):
        k = (j + 1) % 12
        u, v = inset.get(j, root[j]), inset.get(k, root[k])
        if j in inset or k in inset:
            ids = [root[j], root[k], v, u]
            c.patch(list(dict.fromkeys(ids)))
        c.patch([u, v, row[k], row[j]])


def crease(c, index, n, u, v):
    """Taper a transverse skin pleat to zero at either side of the toe."""
    rings = [u[1:6]]
    scale = {3: 0.68, 4: 0.49, 7: 0.59}[n]
    for amount, height, tint in ((0.23, 0.112, 1.01), (0.39, -0.105, 0.925), (0.56, 0.081, 1.02)):
        arc = []
        for j, (x, h) in enumerate(a.ring(12)[1:6], 1):
            phase = 0.106 * np.sin(1.63 * index + 0.96 * j + n) - 0.074 * x * x
            weight = (amount + phase) if n != 4 else 0.85 - amount + phase
            p, q = np.array(c.v[u[j]]), np.array(c.v[v[j]])
            mid = a.mix(p, q, weight)
            fade = h * h * (0.83 + 0.24 * np.sin(j + index))
            bump = height * scale * fade
            mid[:3] += bump * np.array([x, h, 0.33 * h])
            mid[3:] *= 1 + (tint - 1) * fade
            arc.append(c.vertex(mid[:3], mid[3:]))
        rings.append(arc)
    if n == 4:
        rings[1:] = rings[:0:-1]
    rings.append(v[1:6])
    for k, (a0, b0) in enumerate(zip(rings, rings[1:])):
        for j in range(4):
            c.patch([a0[j], a0[j + 1], b0[j + 1], b0[j]])
        for j, axis, winding in [(0, 0, 1), (-1, 6, -1)]:
            face = [u[axis] if k <= 1 else v[axis], a0[j], b0[j]]
            if k == 1:
                face.append(v[axis])
            c.patch(face[::winding])
    c.belt(u, v, skip=range(11))
    c.patch([u[6], u[7], v[7], v[6]])


def digit(c, index, root, game):
    outer = index in (0, 3)
    side = -1 if index < 2 else 1
    # Rings run from web to ungual fold. The corner offsets of the bottom five
    # samples trace the sockets for the pads in a second (sole) direction.
    fwd = (-6.5 if index == 0 else -7.4) if outer else 0
    distal = (0.225, 0.08, -0.04, 0.16)[index]

    def center(t):
        if outer:
            return side * (9.96 + 0.108 * (min(23, t) - 15) - 0.075 * max(0, t - 23))
        return side * (3.56 + 0.016 * (t - 20) + 0.042 * max(0, t - 30))

    # station, width radius, widest height, roof, underside
    stations = [
        (19.4 if outer else 18.15, 3.12, 7.45, 13.85, 2.85),
        (20.4, 3.28, 6.7, 14.35, 2.15),
        (22.4, 3.35, 6.2, 13.38, 2),
        (25.1, 3.54, 5.38, 10.8, 1.64),
        (28.35, 3.74, 4.62, 10.11, 1.62),
        (30.15, 3.6, 4.38, 9.55, 1.67),
        (31.5, 3.02, 4.72, 8.61, 1.88),
        (32.29, 2.01, 5.18, 7.54, 2.86),
        (32.34, 1.4, 5.27, 6.99, 3.56),
    ]
    # Oval from the heel of a digital pad to its toe.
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
        t = 25.91 - 6.04 * np.cos(phi) + fwd
        w = (3.04 if outer else 3.22) * np.sin(phi) * (1 - 0.055 * np.cos(phi))
        oval[key] = [center(t) + w, 1.68 + 0.27 * abs(np.sin(phi)) + 0.19 * np.cos(phi), t]
    rows = [root]
    for i, (t, w, y, roof, base) in enumerate(stations, 1):
        t += fwd
        if outer:
            roof -= np.interp(i, [1, 3, 7, 9], [1.35, 1.4, 0.48, 0.25])
            w *= 0.944
            y -= np.interp(i, [1, 3, 7, 9], [0.78, 0.67, 0.25, 0.25])
        color = a.rgb("e4aa98") if i < 8 else a.rgb("dc9a85" if i == 8 else "925443")
        row = []
        for j, (x, h) in enumerate(a.ring(12)):
            if 2 < i < 7 and 7 < j < 11:
                row.append(None)
                continue
            t0 = t
            if i == 1 and not outer and side * x > 0.75:
                t0 -= 3.5
            if i >= 7:
                # Pitch the tip forward a little beneath the nail.
                t0 -= (0.43, 0.5, 0.1)[i - 7] * h
            if outer and i <= 3 and side * x < -0.75:
                w0 = w - 0.12
            else:
                w0 = w
            w0 *= 1 - max(h, 0) * (0.16 if i < 5 else 0.05 if i < 8 else 0)
            p = oval.get(
                (i, j), (center(t0) + w0 * x, y + (roof - y if h > 0 else y - base) * h, t0)
            )
            strength = 1 - 0.105 * max(0, -h) - (0.15 if i < 4 else 0.04) * x**4
            row.append(c.vertex(p, color * strength))
        if i == 1:
            web(c, index, root, row)
        elif not game and i in (3, 4, 7):
            crease(c, index, i, rows[-1], row)
        elif not game and i == 9:
            # A narrow everted fold where the nail emerges from the digit.
            p = np.array([c.v[j][:3] for j in rows[-1]])
            q = np.array([c.v[j][:3] for j in row])
            cuff = 0.41 * p + 0.59 * q
            cuff[:, 2] += 0.080 + 0.085 * a.ring(12)[:, 1]
            lip = c.loop(cuff, a.rgb("cc8a76"))
            c.belt(rows[-1], lip)
            c.belt(lip, row)
        else:
            c.belt(rows[-1], row, skip=range(7, 11) if 2 < i <= 7 else ())
        rows.append(row)
    prev = [rows[i][j] for i, j in pad_ids]
    lip = [] if game else [(0.968, 1.33, "ca907d", "skin"), (0.89, 1.12, "9a6759", "skin")]
    for r, y, col, mat in lip + [(0.815, 0.44, "67463b", "pad"), (0.53, 0, "533932", "pad")]:
        pts = []
        for x, _, t in oval.values():
            tz = (25.75 + fwd) * (1 - r) + r * t
            pts.append([center(tz) + r * (x - center(t)), y, tz])
        inner = c.loop(pts, a.rgb(col))
        c.belt(prev, inner, mat)
        prev = inner
    c.cap(prev, [center(25.75 + fwd), 0, 25.75 + fwd], a.rgb("64483d"), "pad")
    # Curved horn. Sections pivot towards the floor, so even the underside
    # and the rounded, worn tips carry volume.
    prev = rows[-1]
    base = [] if game else [(32.71, 5.26, 1.335, 1.6, 0.10, "a26752")]
    profile = [
        (33.07, 5.19, 1.34, 1.58, 0.22, "af7560"),
        (34.22, 4.62, 1.25, 1.45, 0.53, "bb876b"),
        (35.26, 3.45, 1.04, 1.19, 0.83, "c89677"),
        (35.91, 2.24, 0.83, 0.86, 1.16, "d1a482"),
        (36.22, 1.34, 0.62, 0.6, 1.25, "dbb38f"),
    ]
    for t, y, w, d, bend, col in base + profile:
        x, h = a.ring(12).T
        t += fwd
        # Subtle horn fluting on the sides and a flatter underside.
        stria = np.cos(5 * np.arctan2(h, x) + 0.15 * t + 0.8 * index)
        x = x * (1 + 0.045 * h + 0.018 * stria)
        h = h + 0.062 * np.minimum(h, 0) ** 6
        pts = np.column_stack(
            (center(t) + w * x, y - distal + h * d * np.cos(bend), t + h * d * np.sin(bend))
        )
        q = c.loop(pts, a.rgb(col) * (1 + 0.072 * h + 0.052 * stria)[:, None])
        c.belt(prev, q, "claw")
        prev = q
    c.cap(prev, [center(36.4 + fwd), 0.92 - distal, 36.4 + fwd], a.rgb("dabc9c"), "claw")


def parts(game):
    """Yield named FlockN triangle soups with rig-space positions, normals, sRGB."""
    cage = Cage()
    for i, root in enumerate(palm(cage, game)):
        digit(cage, i, root, game)
    for rear, name in [(False, "frontPaw"), (True, "rearPaw")]:
        for side, s in dog.SIDES:
            for mat, soup in cage.mesh(game, rear, s):
                yield f"{name}{side}_{mat}", mat, soup


def bones():
    return {}


def weights(name, p):
    return {name.split("_")[0]: 1.0}
