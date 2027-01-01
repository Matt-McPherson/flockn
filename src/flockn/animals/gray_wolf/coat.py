"""Flint's winter coat. Two scales of groom: a combed undercoat baked onto
the skin, then a field of skinned tapered guard locks to break the silhouette.
All directions and pigment are evaluated in bind space, in millimetres.
"""

from functools import lru_cache

import dog
import numpy as np
from dermis import charts, field, place, relief
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, map_coordinates

from flockn.anatomy import mix, smooth, unit
from flockn.gltf_io import linear, srgb
from flockn.retopo import png
from flockn.transfer import uv_samples


def noise(p, k):
    return 1.83 * map_coordinates(field(k), p.T, mode="grid-wrap", order=1)


def comb(tag, p, n):
    x, u, v = dog.uv(p)
    side = np.tanh(x / 30)
    ax = abs(x)
    # Flow from the bridge towards the cheekbone, then fan down the neck.
    cape = smooth(176, 108, v)
    bib = smooth(192, 136, u) * smooth(87, 147, v)
    ruff = smooth(243, 164, u) * smooth(69, 112, u) * smooth(229, 150, v)
    leg = smooth(195, 258, v)
    haunch = smooth(332, 373, u) * smooth(292, 220, v)
    direction = np.c_[
        side * (0.14 + 0.27 * ruff), -0.97 + 0.95 * cape, 0.32 + 0.91 * cape + 0.48 * haunch
    ]
    direction = mix(direction, np.c_[0.43 * side, -np.ones(len(x)), 0.09 + side * 0], bib)
    direction = mix(direction, np.c_[side * 0.02, -np.ones(len(x)), 0.04 + 0.35 * haunch], leg)
    length = (59.0 + 22 * ruff + 14 * bib + 9 * cape - 12 * haunch) * (1 - 0.68 * leg)
    if tag == "skull" or tag.startswith(("mandible", "orbit", "ear")):
        eye = smooth(45, 69, u) * smooth(106, 76, v)
        tip = smooth(114, 73, u) * smooth(148, 117, v)
        cheek = smooth(53, 92, u) * smooth(58, 85, v)
        fan = np.c_[
            side * (0.19 + 0.83 * eye),
            -0.16 + 0.93 * eye - 0.88 * cheek + 0.39 * smooth(85, 57, v),
            0.88 + 0.18 * cheek,
        ]
        tip *= smooth(0, -22, (u - 125) * 0.824 + (v - 105) * 0.567)
        direction = mix(direction, fan, tip)
        length = (1 - tip) * length + tip * (8 + smooth(48, 95, u) * 30.0)
    if "ear" in tag.lower():
        direction = np.c_[
            side * (0.29 + 0.65 * smooth(0.3, -0.85, n[:, 2])), 1.0 + 0 * x, -0.26 + 0 * x
        ]
        length = 11 + 8 * smooth(15, 48, v)
    if "paw" in tag.lower():
        direction = np.c_[0.1 * side, -1 + 0 * x, -0.8 + 0 * x]
        length = 14 + 0 * x
    if "tail" in tag.lower() or "brush" in tag.lower():
        direction = np.c_[
            side * 0.15, -0.58 - 0.67 * smooth(130, 188, v), 0.82 - 0.76 * smooth(152, 304, v)
        ]
        length = 57 + 17 * smooth(168, 276, v)
    elif tag == "body":
        tail = smooth(430, 469, u) * smooth(85, 32, ax)
        direction = mix(
            direction, np.c_[side * 0.09, -0.97 + 0 * x, 0.48 - 0.45 * smooth(152, 304, v)], tail
        )
        length = length + (68 - length) * tail
    direction = unit(direction)
    along = direction - (direction * n).sum(1)[:, None] * n
    # Recover a finite tangent at whorls where the coat would stand on end.
    small = np.linalg.norm(along, axis=1) < 0.035
    along[small] = np.cross(n[small], np.eye(3)[np.argmin(abs(n[small]), axis=1)])
    return unit(along), length


def pigment(tag, p, n, c, density):
    t, L = comb(tag, p, n)
    b = np.cross(n, t)
    # Perturb the comb in coherent locks. Integrate high frequency noise along
    # that comb, so fibers cross texture chart borders in the same direction.
    t = unit(t + b * (0.12 * noise(p / 24, 1) + 0.055 * noise(p / 8, 2))[:, None])

    def stroke(width, steps, k):
        q = p / width
        acc = 0.0
        for j in range(-(steps // 2), steps // 2 + 1):
            acc += noise(q + t * (j * 0.91), k)
        return acc / np.sqrt(steps * 1.35)

    # Preserve the grain across the two atlases and through mip levels.
    width = 0.77 if density < 1.15 else 0.58
    if tag in ("skull", "mandible", "orbitL", "orbitR"):
        x, u, v = dog.uv(p)
        crossfade = smooth(-38, -7, (u - 125) * 0.824 + (v - 105) * 0.567)
        width = (width + (0.77 if density < 2.15 else 0.58) * crossfade - width * crossfade)[
            :, None
        ]
    streak = stroke(width, 11, 4)
    lock = stroke(width * 2.9, 7, 3)
    x, u, v = dog.uv(p)
    grain = noise(p / (width * 0.6), 5)
    mottled = noise(p / 21, 0)
    coarse = noise(p / 51, 7)
    intensity = 0.56 + 0.44 * smooth(5, 50, L)
    base = srgb(c) / 255.0
    pig = base.mean(1)
    chaos = (
        0.067 * streak + 0.041 * lock + 0.023 * grain + 0.021 * mottled + 0.014 * coarse
    ) * intensity
    # Cream, buff and peppered charcoal tips, stronger on the dorsal saddle.
    pepper = smooth(0.8, 0.28, pig) * (0.04 + 0.088 * smooth(192, 107, v))
    chaos += pepper * (smooth(0.65, 2.0, streak + 0.42 * lock) - 0.16)
    out = base + chaos[:, None] * np.array([1.0, 0.99, 0.94])
    return np.clip(out, 0.022, 0.98), intensity * (0.71 * streak + 0.72 * lock + 0.21 * grain)


def bake(parts, res, filename):
    """Pack an array of separate artists' meshes into one padded atlas."""
    islands = []
    names = []
    pad = 6
    for name, (m, *_) in parts.items():
        batch = charts(m)
        islands.extend(batch)
        names.extend([name] * len(batch))
    order = sorted(range(len(names)), key=lambda i: -islands[i][-1][1])
    islands = [islands[i] for i in order]
    names = [names[i] for i in order]
    factor, rects = place(islands, res, pad)
    atlas = np.zeros((res, res, 3), np.uint8)
    height = np.zeros((res, res), "f")
    geo = {k: [] for k in parts}
    points = {k: [] for k in parts}
    print(filename, "islands", len(names), "pixels/mm", round(factor, 2), flush=True)
    for name, (ids, f, ax, sgn, v, ext), (x, y, w, h) in zip(names, islands, rects):
        uv = v * factor + [pad, pad]
        for chunk in np.array_split(f, (len(f) + 639) // 640):
            xy, tri, weights = uv_samples(uv / [w - 1, h - 1], chunk, w, h)
            if len(xy):
                points[name].append((xy + [x, y], ids[tri], weights.astype("f")))
        # Only fallback-fill tiny polygons; don't scramble the pixel-centre
        # samples on close-packed edges with vertex colours from the other side.
        points[name].append(
            (
                np.rint(uv).astype(int) + [x, y],
                np.repeat(ids[:, None], 3, axis=1),
                np.tile([1.0, 0.0, 0.0], (len(ids), 1)),
            )
        )
        geo[name].append((ids, f, ax, sgn, (uv + [x + 0.5, y + 0.5]) / res))
    for name in parts:
        m, mat, p, n, c, j, w = parts[name]
        xyz = np.c_[p, n, c]
        data = points.pop(name)
        data.sort(key=lambda a: 0 if (a[1][0, 0] == a[1][0, 1]) else 1)
        ij, faces, bary = map(np.concatenate, zip(*data))
        del data
        for sl in np.array_split(np.arange(len(ij)), 1 + len(ij) // 97000):
            x, y = ij[sl].T
            pts, norm, shade = np.split(
                np.einsum("ni,nij->nj", bary[sl], xyz[faces[sl]]), 3, axis=1
            )
            rgb, height[y, x] = pigment(name, pts, unit(norm), shade, factor)
            atlas[y, x] = np.rint(rgb * 255).astype("u1")
    for x, y, w, h in rects:
        tile = atlas[y : y + h, x : x + w]
        mask = tile[:, :, 0] == 0
        assert not mask.all()
        near = tuple(distance_transform_edt(mask, return_distances=False, return_indices=True))
        tile[:] = tile[near]
        z = height[y : y + h, x : x + w]
        z[:] = z[near]
    atlas[atlas[:, :, 0] == 0] = [142, 130, 120]
    albedo = Image.fromarray(atlas)
    return geo, (png(albedo), png(Image.fromarray(relief(height))))


@lru_cache(None)
def locks():
    # Sixteen cutout tiles. Draw the guard hairs at 3x resolution, with light
    # and dark tips, a solid root and open spaces between the leading ends.
    rng = np.random.default_rng(dog.SEED)
    sz = 3
    board = Image.new("RGBA", (512, 1024))
    for j in range(16):
        w, h = 128 * sz, 256 * sz
        tile = Image.new("RGBA", (w, h), (201, 201, 201, 0))
        d = ImageDraw.Draw(tile)
        bend = rng.uniform(-0.12, 0.12)
        flick = rng.uniform(-0.11, 0.11)
        for strand in range(78):
            a = rng.uniform(-0.41, 0.41)
            end = 0.972 - 0.45 * abs(a) - rng.uniform(0, 0.3)
            sweep = rng.uniform(-0.135, 0.135)
            amp = rng.uniform(0.006, 0.033)
            phase = rng.uniform(0, 6)
            dark = rng.uniform(0.62, 1.12)
            tip = rng.uniform(0.51, 1.21)
            if strand % 5 == 0:
                tip = 1.2
            weight = rng.uniform(1.1, 2.54) * (1.0 if j < 10 else 0.72)
            prev = None
            for y in np.linspace(rng.uniform(0.006, 0.29), end, 24):
                t = y / end
                x = (
                    0.5
                    + a * (1.0 - t * 0.38)
                    + bend * t
                    + flick * t * t
                    + sweep * t * t
                    + amp * np.sin(6 * t + phase)
                )
                cur = (round(np.clip(x, 0.02, 0.98) * w), round(h * (0.013 + y)))
                if prev:
                    z = int(np.clip((dark + (tip - dark) * smooth(0.52, 0.93, t)) * 207, 65, 255))
                    d.line(
                        [prev, cur],
                        fill=(z, z, z, 255),
                        width=max(1, round(weight * sz * (1 - t**3.5))),
                    )
                prev = cur
        board.paste(
            tile.resize((128, 256), Image.Resampling.LANCZOS), (128 * (j % 4), 256 * (j // 4))
        )
    rgba = np.array(board)
    mask = rgba[:, :, 3] < 50
    rgba[mask, :3] = 199
    return png(Image.fromarray(rgba))


def cards(tag, item, game, seed, nreg):
    m, mat, p, n, c, j, w = item
    if mat != "coat":
        return
    rng = np.random.default_rng(dog.SEED + seed)
    f = m.faces.view(np.ndarray)
    center = p[f].mean(1)
    x, u, v = dog.uv(center)
    t, L = comb(tag, center, unit(n[f].mean(1)))
    density = m.area_faces / np.maximum(L, 23.0) ** 1.52
    density *= smooth(8, 29, L) * smooth(12, 55, center[:, 1])
    if tag == "skull":
        density *= (smooth(75, 92, u) + 0.16 * smooth(68, 44, v)) * 2.5
    if tag == "body":
        density *= 1 + 0.65 * smooth(215, 136, u) - 0.38 * smooth(194, 278, v)
    if "ear" in tag.lower():
        density = m.area_faces / 124.0
    if "paw" in tag.lower():
        density = m.area_faces / 136.0 * smooth(11, 34, center[:, 1])
    if tag == "tail":
        density *= 2.2
    if all(k not in tag.lower() for k in ("ear", "paw", "body", "tail", "brush", "skull")):
        return
    count = int(np.round(density.sum() * (0.77 if game else 2.21)))
    if count < 1:
        return
    ii = rng.choice(len(f), count, p=density / density.sum())
    idx = f[ii]
    bary = rng.exponential(size=(count, 3))
    bary /= bary.sum(1, keepdims=True)

    def sample(arr):
        return np.einsum("ni,nij->nj", bary, arr[idx])

    root = sample(p)
    normal = unit(sample(n))
    tone = sample(c)
    go, length = comb(tag, root, normal)
    x, u, v = dog.uv(root)
    if tag == "body" or tag == "skull":
        length *= (
            0.70 - 0.13 * smooth(193, 134, u) + 0.14 * smooth(142, 99, u) * smooth(50, 110, abs(x))
        )
    length *= rng.uniform(0.59, 1.13, count)
    width = length * rng.uniform(0.18, 0.365, count)
    orient = unit(np.cross(go, normal))
    go = unit(go + orient * (0.12 * rng.normal(size=count))[:, None])
    orient = unit(np.cross(go, normal))
    roll = rng.normal(size=count) * 0.10
    orient = unit(orient + normal * roll[:, None])
    lift = rng.uniform(0.13, 0.34, count)
    end = go + normal * lift[:, None]
    wave = rng.normal(0, 0.066, count)
    col = srgb(tone).astype(float) / 255.0
    col += rng.normal(0, 0.029, count)[:, None]
    # Anchor the whole lock to its root triangle, matching skin interpolation.
    inf = np.zeros((count, nreg))
    ids = np.arange(count)
    np.add.at(inf, (ids[:, None, None], j[idx].astype(int)), w[idx] * bary[:, :, None])
    joint = np.argsort(-inf, axis=1, kind="stable")[:, :4]
    wt = np.take_along_axis(inf, joint, axis=1)
    wt /= wt.sum(1, keepdims=True)
    joint[wt == 0] = 0
    tile = rng.integers(0, 16, count)
    bits = []
    rows = 2 if game else 3
    for t in np.linspace(0, 1, rows):
        base = (
            root
            + (
                end * t
                - normal * (0.032 + 0.085 * t * t)
                + orient * (wave * np.sin(t * np.pi))[:, None]
            )
            * length[:, None]
        )
        rgb = linear(255 * np.clip(col * (1.15 + 0.074 * t), 0.02, 1))
        for k in [0, 1]:
            q = base + (k - 0.5) * orient * width[:, None] * (1.0 - 0.59 * t)
            # The last hairs of a low hock should never extend below the pads.
            q[:, 1] = np.maximum(q[:, 1], root[:, 1] * 0.46)
            uv = 0.25 * np.c_[tile % 4 + 0.012 + 0.976 * k, tile // 4 + 0.008 + 0.984 * t]
            bits.append(
                np.c_[
                    q * 0.001, unit(normal + t * 0.1 * go), rgb, uv, joint, wt, np.zeros((count, 4))
                ]
            )
    tri = np.vstack([np.array([[0, 1, 3], [0, 3, 2]]) + 2 * i for i in range(rows - 1)])
    faces = (tri[None, :, :] + (ids * 2 * rows)[:, None, None]).reshape(-1, 3)
    return "guards", "fur_" + tag, np.stack(bits, axis=1).reshape(-1, 23), faces
