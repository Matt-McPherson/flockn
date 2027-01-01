"""Inspect generated triangles, skinning and internal sheet intersections."""

import contract
import numpy as np
from scipy.spatial import cKDTree

from flockn import anatomy as a
from model import equine, form, portrait


def crossing(t, u):
    v0 = u[:, 0]
    e1 = u[:, 1] - v0
    e2 = u[:, 2] - v0
    normal = np.cross(e1, e2)
    d = t - v0[:, None, :]
    phi = (d * normal[:, None, :]).sum(-1)
    signed = np.roll(phi, 1, axis=1)
    i, j = np.nonzero(phi * signed < -1.0e-14)
    q = d[i, j] + (d[i, j - 1] - d[i, j]) * (phi[i, j] / (phi[i, j] - signed[i, j]))[:, None]
    x = (np.cross(q, e2[i]) * normal[i]).sum(-1)
    y = (np.cross(e1[i], q) * normal[i]).sum(-1)
    area = (normal[i] * normal[i]).sum(-1)
    out = np.zeros(len(t), bool)
    out[i[(x > 0) & (y > 0) & (x + y < area)]] = True
    return out


def intersections(tri):
    t = tri[:, :, :3]
    centres = t.mean(1)
    lo = t.min(1)
    hi = t.max(1)
    radius = np.linalg.norm(t - centres[:, None, :], axis=2).max(1)
    groups = []
    intersections = []
    for k in np.unique(np.floor(np.log2(radius))):
        i = np.where(np.floor(np.log2(radius)) == k)[0]
        tree = cKDTree(centres[i])
        groups.append((i, tree, radius[i].max()))
        for j, other, r in groups:
            hits = tree.sparse_distance_matrix(other, r + radius[i].max(), output_type="coo_matrix")
            f = i[hits.row]
            g = j[hits.col]
            ok = (
                ((f < g) if i is j else (f != g))
                & (lo[f] <= hi[g]).all(1)
                & (lo[g] <= hi[f]).all(1)
            )
            f = f[ok]
            g = g[ok]
            ok = ~(t[f, :, None, :] == t[g, None, :, :]).all(-1).any((1, 2))
            f = f[ok]
            g = g[ok]
            ok = crossing(t[f], t[g]) | crossing(t[g], t[f])
            intersections.extend(zip(f[ok], g[ok]))
    return np.array(intersections, dtype=int).reshape(-1, 2)


def audit(game, deep=True):
    total = 0
    bb = []
    count = 0
    names = set()
    bones = {**contract.base(), **equine.facial()}
    for name, mat, tri in equine.parts(game):
        assert name not in names and mat in ("coat", "eye", "velvet", "dark", "hoof", "globe")
        names.add(name)
        p, n, c = np.split(tri, 3, axis=-1)
        if name == "body":
            _, u, _ = form.uv(p.reshape(-1, 3))
            pts = p.reshape(-1, 3)
            assert np.any(
                (abs(u - 322.6) < 0.5) & np.isclose(pts[:, 1], 1640) & (abs(pts[:, 0]) < 1)
            )
        if "Hoof" in name:
            assert p[:, :, 1].min() == 0
        assert np.isfinite(tri).all() and c.min() >= 0 and c.max() <= 1
        assert np.allclose(np.linalg.norm(n, axis=-1), 1)
        mesh = a.trimesh.Trimesh(p.reshape(-1, 3), np.arange(3 * len(tri)).reshape(-1, 3))
        bb.append(mesh.bounds)
        w = equine.weights(name, p.reshape(-1, 3))
        assert not (set(w) - set(bones))
        weights = np.stack([np.broadcast_to(v, len(p) * 3) for v in w.values()])
        assert weights.min() >= 0 and np.allclose(weights.sum(0), 1.0)
        assert (weights > 0).sum(0).max() <= 4
        indices = np.linspace(len(p) * 3 - 1, 0, 37, dtype=int)
        probe = equine.weights(name, p.reshape(-1, 3)[indices])
        for k, row in zip(w, weights):
            assert np.allclose(probe[k], row[indices])
        assert mesh.is_winding_consistent and mesh.area_faces.min() > 1.0e-9
        if name.startswith("eye"):
            shell = np.concatenate(portrait.optic(game))
            joined = a.trimesh.Trimesh(
                shell[:, :, :3].reshape(-1, 3), np.arange(3 * len(shell)).reshape(-1, 3)
            )
            assert joined.is_volume and joined.is_watertight
            if deep:
                assert not len(intersections(shell))
        elif not name.startswith(("lid", "lower", "nostril", "globe")):
            assert mesh.is_volume
        folded = ((mesh.face_normals[:, None, :] * n).sum(-1).mean(-1) < 0).sum()
        assert folded == 0
        total += len(tri)
        print(
            f"{name:12s} {len(p):6d} tris, min mm² {mesh.area_faces.min():8.3g} max bones {(weights > 0).sum(0).max()}, folded avg {folded}",
            end="",
        )
        if deep and not name.endswith("L"):
            pairs = intersections(tri)
            count += len(pairs)
            print(f", crossing {len(pairs)}")
            if len(pairs):
                print(np.array(form.uv(p[pairs[:3]].mean(axis=(1, 2)))).T.round(2))
        else:
            print()
    assert not count
    bounds = np.stack([np.min(bb, axis=(0, 1)), np.max(bb, axis=(0, 1))])
    assert bounds[0, 1] == 0
    print("game" if game else "master", total, "crossings", count, "bounds mm", bounds.round(2))


if __name__ == "__main__":
    import sys

    for game in [True, False]:
        audit(game, "--quick" not in sys.argv)
