"""Project film model color, keratin, embedded normal maps and modeled scutes onto each cage."""

import argparse
import json
import struct
import time
from pathlib import Path

import numpy as np
import trimesh
from assembly import geometry
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from source import NAMES, adult, baby, read
from unwrap import unwrap

from flockn.binary import pack_glb
from flockn.gltf_io import Model, Rays, frame, mix, sample, srgb, unit
from flockn.retopo import png
from flockn.transfer import uv_samples


def source_data(m, sections, src):
    ids = []
    tr = []
    f = []
    for k in src:
        i, l, r = sections[k]
        q = m.prims[i]
        faces = q["f"][l:r]
        ids.extend([i] * len(faces))
        tr.append(q["p"][faces])
        f.append(faces)
    return np.array(ids), np.vstack(tr), np.vstack(f)


def detail(m, sections, k, q, cast, big, uvsamples):
    ids, tri, ind = source_data(m, sections, q["src"])
    pix, g, bary = uvsamples
    p = mix(q["p"][g], bary)
    n = unit(mix(q["n"][g], bary))
    t = mix(q["t"][g], bary)
    # Limit ray travel to the local thickness of each region; projected scales
    # sit above the fitted surface. Keep the far side of the skull out of the cast.
    if k == "core":
        mod = adult if big else baby
        scale = 5.0 if big else 1.0
        d = mod.d
        stations = np.linspace(0, len(d.TABLE) - 1, 500)
        values = d.shape(stations)
        r = scale * values[cKDTree(values[:, :3]).query(p / scale)[1], 3]
        dist = 0.25 * r + 0.02
    elif k.endswith("_sail"):
        dist = 310.0 if big else 35.0
    elif k.endswith("_leg"):
        dist = 74.0 if big else 13.0
    elif k in ("head_cranium", "jaw_mandible"):
        dist = 52.0
    elif k in ("head_skull", "jaw_chin"):
        dist = 12.0
    elif k.startswith("eye"):
        dist = 5.0
    else:
        dist = np.maximum(0.06, 0.145 * np.ptp(q["p"], axis=0).min())
    dist = np.broadcast_to(dist, (len(p),))
    i, w, depth = cast.cast(tri, p + n * dist[:, None], -n)
    hit = (i >= 0) & (depth <= dist * 2.25)
    # Retry from below for ridges higher than the local margin, then use
    # closest-point interpolation on the base body for residual edge misses.
    if not hit.all():
        missed = np.where(~hit)[0]
        ix, wx, dx = cast.cast(tri, p[missed] - n[missed] * dist[missed, None], n[missed])
        ok = (ix >= 0) & (dx < dist[missed] * 2.25)
        ii = missed[ok]
        i[ii] = ix[ok]
        w[ii] = wx[ok]
        hit[ii] = True
    if not hit.all():
        nn = np.where(~hit)[0]
        surf = tri[: sections[k][2] - sections[k][1]]
        cand = cKDTree(surf.mean(1)).query(p[nn], k=min(8, len(surf)))[1]
        ts = surf[cand].reshape(-1, 3, 3)
        targets = np.repeat(p[nn], cand.shape[1], axis=0)
        pts = trimesh.triangles.closest_point(ts, targets)
        error = np.linalg.norm(pts - targets, axis=1).reshape(cand.shape)
        best = error.argmin(1) + np.arange(len(cand)) * cand.shape[1]
        i[nn] = cand.ravel()[best]
        w[nn] = trimesh.triangles.points_to_barycentric(ts[best], pts[best])
    albedo = np.zeros_like(p)
    normal = np.zeros_like(p)
    for mat in np.unique(ids[i]):
        mask = ids[i] == mat
        src = m.prims[mat]
        fc = ind[i[mask]]
        b = w[mask]
        mdef = m.doc["materials"][mat]
        c = mix(src["c"][fc], b)
        normal_high = unit(mix(src["n"][fc], b))
        if src["tex"] is not None:
            uv = mix(src["uv"][fc], b)
            if big and mat in (0, 4):
                # Reserve a few texels across the smallest scale rims at gameplay distances.
                uv *= 0.69 if mat == 4 or k == "core" else 0.49
            c *= sample(src["tex"], uv)
        if src["normal_tex"] is not None:
            axes = frame(normal_high, mix(src["t"][fc], b))
            nm = sample(src["normal_tex"], uv)
            nm[:, :2] *= mdef["normalTexture"].get("scale", 1.0)
            normal_high = unit(sum(ax * nm[:, j : j + 1] for j, ax in enumerate(axes)))
        if mat != q["mat"]:
            fac = lambda m: np.array(m["pbrMetallicRoughness"].get("baseColorFactor", [1] * 4)[:3])
            c *= fac(mdef) / fac(m.doc["materials"][q["mat"]])
        albedo[mask] = c
        normal[mask] = normal_high
    axes = frame(n, t)
    local = np.column_stack([(normal * e).sum(1) for e in axes])
    strength = 0.94 if big else 0.78
    if k.startswith("eye"):
        strength = 0.83
    local[:, 2] = np.maximum(0.22, local[:, 2])
    local = unit(strength * local + [0, 0, 1.0 - strength])
    return np.column_stack((albedo, local)), int(hit.sum())


def paint(m, s, parts, big, res, ss):
    # Accumulate the subsamples in linear light. Shared UV boundaries may have
    # more than one contributor. Dilate baked colors only after resolving.
    dim = res * ss
    acc = np.zeros((res * res, 7), dtype="f")
    stats = {}
    begin = time.time()
    with Rays() as cast:
        for k, q in parts.items():
            start = 0
            count = 0
            hits = 0
            uv = (q["uv"] * dim - 0.5) / (dim - 1)
            # Bounded allocation for big skinny flight membrane triangles.
            work = np.cumsum(np.prod(np.ptp(uv[q["f"]], axis=1) * dim + 3, axis=1))
            while start < len(work):
                stop = min(np.searchsorted(work, work[start] + 470000) + 1, len(work))
                faces = q["f"][start:stop]
                start = stop
                samples = uv_samples(uv, faces, dim, dim)
                xy = samples[0]
                if not len(xy):
                    continue
                data, good = detail(m, s, k, q, cast, big, samples)
                assert np.isfinite(data).all(), k
                x, y = xy.T // ss
                np.add.at(acc, y * res + x, np.c_[data, np.ones(len(data))])
                count += len(data)
                hits += good
            assert count > 0, k
            stats[k] = dict(
                samples=count,
                rayHits=hits,
                coverage=round(hits / count, 5),
                triangles=len(q["f"]),
                vertices=len(q["p"]),
            )
    valid = acc[:, 6] > 0
    acc[valid, :6] /= acc[valid, 6:]
    color = srgb(acc[:, :3]).reshape(res, res, 3)
    normal = (
        np.clip(np.round(127.5 * (unit(acc[:, 3:6]) + 1)), 0, 255).astype("u1").reshape(res, res, 3)
    )
    mask = ~valid.reshape(res, res)
    dist, ix = distance_transform_edt(mask, return_indices=True)
    fill = mask & (dist < max(6, res / 175))
    coord = tuple(ix[:, fill])
    color[fill] = color[coord]
    normal[fill] = normal[coord]
    normal[mask & ~fill] = [128, 128, 255]
    print(
        "coverage",
        round(
            sum(row["rayHits"] for row in stats.values())
            / sum(row["samples"] for row in stats.values()),
            5,
        ),
        "seconds",
        round(time.time() - begin, 2),
        "worst",
        [(k, stats[k]["coverage"]) for k in sorted(stats, key=lambda k: stats[k]["coverage"])[:5]],
        flush=True,
    )
    return png(Image.fromarray(color)), png(Image.fromarray(normal)), stats


def build(big, dest):
    res, ss = (2048 if big else 1024), 2
    name = NAMES[big]
    m, s, r = read(big, dest / (name + ".glb"))
    q = geometry(big, m, s, r, dest / (name + "-plan.json"))
    print(name, sum(len(v["f"]) for v in q.values()), flush=True)
    unwrap(q, big, res)
    color, normal, stats = paint(m, s, q, big, res, ss)
    grouped = []
    for i in range(len(m.prims)):
        chunk = []
        offset = 0
        for k, v in q.items():
            if v["mat"] != i:
                continue
            stats[k].update(firstVertex=offset, mat=i)
            chunk.append([v["p"], v["n"], v["uv"], v["j"], v["w"], v["f"] + offset, v["t"]])
            offset += len(v["p"])
        grouped.append(tuple(map(np.concatenate, zip(*chunk))))
    raw = m.rebuild(grouped, color, normal)
    length = struct.unpack_from("<I", raw, 12)[0]
    d = json.loads(raw[20 : 20 + length])
    buf = raw[28 + length :]
    d["asset"]["generator"] = "FlockN / dragon retopology"
    d["images"][0]["name"] = "Projected hide, keratin and iris"
    d["meshes"][0]["name"] = name + "Game"
    blob = pack_glb(d, buf)
    rebuilt = Model(blob, load_textures=False)
    assert (
        m.bones == rebuilt.bones
        and np.array_equal(m.ib, rebuilt.ib)
        and m.doc["nodes"] == rebuilt.doc["nodes"]
    )
    for c1, c2 in zip(m.doc["animations"], rebuilt.doc["animations"], strict=True):
        assert c1["name"] == c2["name"] and c1["channels"] == c2["channels"]
        for a, b in zip(c1["samplers"], c2["samplers"], strict=True):
            for value in ["input", "output"]:
                assert np.array_equal(m.access(a[value]), rebuilt.access(b[value]))
    report = dict(
        name=name,
        sha256=rebuilt.sha,
        master=m.sha,
        vertices=rebuilt.vertices,
        triangles=rebuilt.faces,
        sourceTriangles=m.faces,
        sourceVertices=m.vertices,
        joints=len(m.bones),
        atlas=res,
        ss=ss,
        bytes=len(blob),
        sections=stats,
    )
    (dest / (name + "Game.json")).write_text(json.dumps(report, indent=2))
    print("bytes", len(blob), "hash", rebuilt.sha, flush=True)
    (dest / (name + "Game.glb")).write_bytes(blob)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=NAMES)
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    build(NAMES.index(args.name), args.o)
