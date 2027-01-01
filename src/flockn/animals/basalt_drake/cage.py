"""Anatomical cages for the drakes. All dimensions are mm, including adult."""

import numpy as np
import trimesh
from source import adult, baby, sails

from flockn.anatomy import bridge, ring, smooth


def combine(pairs):
    ps = []
    fs = []
    offset = 0
    for p, f in pairs:
        ps.append(p)
        fs.append(f + offset)
        offset += len(p)
    return np.vstack(ps), np.vstack(fs)


def tube(loops):
    r = np.asarray(loops)
    m, n, _ = r.shape
    p = np.vstack((r.reshape(-1, 3), r[0].mean(0), r[-1].mean(0)))
    f = []
    for k in range(m - 1):
        f.extend(bridge(k * n, (k + 1) * n, n))
    for j in range(n):
        i = (j + 1) % n
        f.extend([(m * n, i, j), (m * n + 1, (m - 1) * n + j, (m - 1) * n + i)])
    mesh = trimesh.Trimesh(p, np.asarray(f), process=False)
    if mesh.volume < 0:
        mesh.invert()
    assert mesh.is_volume
    return p, np.asarray(mesh.faces)


def spine(big):
    # Add stations where the weights change fastest; the fine belly furrows and
    # overlapping raised flanks are projected, not additional layers of geometry.
    if big:
        d = adult.d
        ks = np.unique(
            np.r_[
                0,
                0.65,
                1.4,
                2.5,
                3.5,
                4.65,
                5.45,
                6.2,
                7,
                7.8,
                8.7,
                9.5,
                10.45,
                11.2,
                12,
                13,
                14,
                15,
                np.arange(16, 31),
                29.5,
                30.65,
                31,
            ]
        )
        angle = (np.pi / 2 - np.arange(16) * np.pi / 8)[None, :]
        k = ks[:, None]
        p, n, t = d.torso(k, angle)
        centre = d.shape(k)[..., :3]
        p = centre + (p - centre) * (
            1.012
            + 0.037 * smooth(0.14, 0.96, np.cos(angle))[..., None] * smooth(27, 18, k)[..., None]
        )
        return tube(p * 5.0)
    d = baby.d
    ks = np.r_[0, 1.35, 2.45, 3.65, 4.7, 5.85, 6.9, 7.7, 8.55, 9.75, 11, 12, np.arange(13, 29)]
    r = []
    a, b = ring(12).T
    for k in ks:
        o, u, v, w, h = d.station(k)
        w *= 1.022
        h *= 1.012
        r.append(
            o
            + np.outer(a * w, u)
            + np.outer(b * h * (1 + 0.031 * smooth(-0.43, -0.71, b) * smooth(26, 24, k)), v)
        )
    return tube(r)


def station_fit(loops, sides, expand=1.0):
    # Fit a local elliptical section rather than collapsing edges; approximate
    # keratin fluting by the periodic first harmonic and bake the remainder.
    r = np.asarray(loops)
    n = r.shape[1]
    uv = ring(n)
    data = np.einsum("ji,kjl->kil", uv, r) * (2 / n)
    return r.mean(1)[:, None, :] + expand * np.einsum("ji,kil->kjl", ring(sides), data)


def rows(soup, m, n):
    assert len(soup) == m * n * 2
    a = soup[: (m - 1) * n * 2 : 2, 0, :3].reshape(m - 1, n, 3)
    last = soup[(m - 2) * n * 2 + 1 : (m - 1) * n * 2 : 2, 2, :3]
    return np.concatenate([a, last[None, :, :]])


def spurs(big, key, tri):
    if not big:
        r = rows(tri, 5, 7)
        return tube(station_fit(r[[0, 2, 3, 4]], 4, 1.12))
    # Keep every tip, including the accessory pair above each cheek.
    sizes = {280: [10, 10], 392: [10, 10, 8], 504: [10, 8, 10, 8]}[len(tri)]
    if len(tri) == 392:
        # Optional spur can occur on either side. Detect by continuity.
        if len(np.unique(tri[140:252, :, :3].reshape(-1, 3), axis=0)) == 58:
            sizes = [10, 8, 10]
    out = []
    i = 0
    for n in sizes:
        r = rows(tri[i : i + 14 * n], 7, n)
        i += n * 14
        assert np.max(np.linalg.norm(r - r.mean(1)[:, None, :], axis=-1)) < 170
        base = station_fit(r[[1, 3]], 4, 1.09)
        # One distal point instead of a separate cap and final tiny loop.
        tip = r[-1].mean(0)
        p = np.vstack([base.reshape(8, 3), r[0].mean(0), tip])
        f = bridge(0, 4, 4)
        for j in range(4):
            f.extend([(8, (j + 1) % 4, j), (9, j + 4, (j + 1) % 4 + 4)])
        obj = trimesh.Trimesh(p, f, process=False)
        if obj.volume < 0:
            obj.invert()
        assert obj.is_volume
        out.append((p, np.asarray(obj.faces)))
    return combine(out)


def leaf(tri):
    parts = []
    for i, n in [(0, 10), (220, 10), (440, 6), (572, 6)]:
        r = rows(tri[i : i + 22 * n], 11, n)
        parts.append(tube(station_fit(r[[0, 1, 3, 4, 5, 7, 8, 9, 10]], 5 if n == 10 else 3, 1.09)))
    return combine(parts)


def membrane(s, stations, big):
    # Radial topology, one shared wrist, all four spar seams welded. Increase
    # chord sampling close to the scallop but keep dense vein ridges in normal map.
    v = []
    w = []
    f = []
    lookup = {}
    for i in range(4):
        prev = []
        for row, t in enumerate(stations):
            n = (
                0
                if row == 0
                else (3 if row <= 2 else (5 if big else 4) if t < 0.86 else (9 if big else 7))
            )
            now = []
            for u in np.linspace(0, 1, n + 1):
                key = (row, i + u if row else 0)
                if key not in lookup:
                    p, b, _ = s.section(i, t, u, 0.0)
                    lookup[key] = len(v)
                    v.append(p)
                    w.append(b)
                now.append((u, lookup[key]))
            if prev:
                a = b = 0
                while a + 1 < len(prev) or b + 1 < len(now):
                    x = prev[a][1]
                    y = now[b][1]
                    if (
                        b + 1 == len(now)
                        or a + 1 < len(prev)
                        and abs(prev[a + 1][0] - now[b][0]) < abs(now[b + 1][0] - prev[a][0])
                    ):
                        a += 1
                        z = prev[a][1]
                    else:
                        b += 1
                        z = now[b][1]
                    f.append([z, y, x])
            prev = now
    return np.array(v), np.array(f), np.array(w)


def wing(big):
    s = sails if big else baby.sails
    idx = (
        [0, 2, 4, 6, 8, 11, 13, 16, 19, 22, 25, 28, 30, 31, 32]
        if big
        else [0, 1, 2, 3, 5, 6, 8, 9, 10, 11, 12]
    )
    yield "sail", membrane(s, s.T[idx], big)

    def spar(part, count, sides, index):
        tri, p, w = part
        r = p[:-2].reshape(count, -1, 3)[index]
        b = w[:-2].reshape(count, -1, 8)[index, 0]
        p, f = tube(station_fit(r, sides, 1.025 if sides >= 6 else 1.063))
        return p, f, np.vstack([np.repeat(b, sides, axis=0), b[0], b[-1]])

    for i in range(4):
        yield f"ray{i}", spar(s.finger(i), len(s.T), 5 if big else 4, idx)
        if big:
            yield f"barb{i}", spar(s.barb(i), 9, 5, [0, 2, 5, 7, 8])
    yield "ray4", spar(s.trailing_tendon(), len(s.T), 5 if big else 4, idx)
    yield "arm", spar(s.bone(), len(s.T), 8 if big else 6, idx)
    yield "knuckles", spar(s.carpal(), 6, 6, [0, 2, 3, 5])
    yield "hook", spar(s.thumb(), 8, 6, [0, 1, 3, 4, 6, 7])


def assemble(big, raw):
    ret = [("core", *spine(big), ["core", "shields"])]
    weights = {}
    if not big:
        ret.append(("leaf", *leaf(raw["leaf"]), ["leaf"]))
    for k, v in raw.items():
        if k.startswith("spike_"):
            ret.append((k, *spurs(big, k, v), [k]))
    for key, (p, f, w) in wing(big):
        for sign, side in [(1, "R"), (-1, "L")]:
            name = f"wing{side}_{key}"
            ret.append(
                (name, p * np.array([sign, 1, 1]) * (5 if big else 1), f[:, ::sign].copy(), [name])
            )
            weights[name] = w
    return ret, weights


def influences(big, rig, k, p, weights):
    if k not in weights:
        return adult.skin(k, p / 5, rig, sails) if big else baby.skin(k, p, rig)
    side = k[4]
    labels = ["chest"] + [
        b + side for b in ["arm", "elbow", "wrist", "digit0", "digit1", "digit2", "digit3"]
    ]
    w = weights[k]
    slots = np.argsort(-w, axis=1, kind="stable")[:, :4]
    v = np.take_along_axis(w, slots, axis=1)
    j = np.array([list(rig).index(s) for s in labels])[slots]
    j[v == 0] = 0
    assert np.allclose(v.sum(1), 1.0) and v.min() >= 0
    return j, v
