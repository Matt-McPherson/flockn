"""Register eye groups and brow strips against the final thorax."""

import numpy as np
from face import model as artist
from rig import SEED
from scipy.spatial.transform import Rotation

from flockn.anatomy import tube, unit

weights = artist.weights


def brow(shell, side, game):
    # Locate each socket on the final tessellation by intersecting parallel rays.
    a, b, c = shell[:, :, :3].transpose(1, 0, 2)
    b = b - a
    c = c - a
    det = b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0]
    det[abs(det) < 1e-10] = np.inf
    x = np.linspace(2.0, 30.0, 19)
    u = (x - 2) / 28
    y = 59.4 + 4.8 * u + 1.6 * np.sin(np.pi * u)
    centers = []
    for X, Y in zip(side * x, y):
        d = X - a[:, 0]
        e = Y - a[:, 1]
        t = (d * c[:, 1] - e * c[:, 0]) / det
        v = (b[:, 0] * e - b[:, 1] * d) / det
        ok = (t >= -1e-6) & (v >= -1e-6) & (v + t <= 1.000001) & np.isfinite(det)
        z = (a[:, 2] + t * b[:, 2] + v * c[:, 2])[ok].min()
        centers.append([X, Y, z])
    centers = np.array(centers)
    centers[:, 2] -= 0.45
    radius = 0.38 + 1.36 * np.sin(u * np.pi) ** 0.71
    rows = [(p, r, 1.15 * r, artist.CREAM) for p, r in zip(centers, radius)]
    shape = tube(rows, [0, 0, 1], N=8 if game else 12)
    rng = np.random.default_rng(SEED + 21)
    n = 230 if game else 1300
    f = rng.uniform(0, 1, n)
    w = np.interp(f, u, radius)
    p = np.stack([np.interp(f, u, l) for l in centers.T], 1)
    theta = rng.uniform(-1.3, 1.3, n)
    p[:, 1] += w * np.sin(theta) * 0.86
    p[:, 2] -= w * np.cos(theta) * 0.75
    d = np.column_stack(
        [
            side * rng.uniform(1.4, 3, n),
            rng.uniform(0.3, 1.4, n) + 0.6 * np.sin(theta),
            rng.uniform(-2.3, -1.4, n),
        ]
    )
    normal = unit(np.column_stack([side * f, 0.45 * np.sin(theta), -np.ones(n)]))
    across = unit(np.cross(d, normal)) * 0.105
    pts = np.stack([p - across, p + across, p + d], axis=1)
    col = artist.CREAM * rng.uniform(0.76, 1, (n, 1))
    return shape, np.concatenate(
        (
            pts,
            np.broadcast_to(normal[:, None, :], pts.shape),
            np.broadcast_to(col[:, None, :], pts.shape),
        ),
        axis=2,
    )


def parts(game=False):
    for name, mat, T in artist.parts(game):
        if name == "face_thorax":
            shell = T
        s = -1 if "_L_" in name else 1
        if name.endswith("_brow"):
            T, fur = brow(shell, s, game)
            yield name + "_tufts", "hair", fur
        if name[-1].isdigit():
            i = int(name[-1])
            center = np.array([(12, 48, -57), (27, 51, -53), (35, 53, -46), (36, 54, -34)])[i] * [
                s,
                1,
                1,
            ]
            target = np.array(
                [(11.6, 49.5, -55.4), (27.5, 52, -50.8), (34.6, 55, -41.7), (37.4, 56, -27)]
            )[i] * [s, 1, 1]
            R = Rotation.from_euler("y", -s * [5, 34, 61, 82][i], degrees=True).as_matrix()
            T[:, :, :3] = (T[:, :, :3] - center) @ R.T + target
            T[:, :, 3:6] = T[:, :, 3:6] @ R.T
            if "_rim" in name:
                T[:, :, 6:9] *= [1.05, 0.84, 1.09]
        if "_palp" in name:
            T[:, :, 1] -= 1.95
        if name.endswith("_jaw"):
            T[:, :, 1] -= 1.15
            T[:, :, 6:9] *= (0.82 + 0.17 * np.sin(T[:, :, 0] * 2 + T[:, :, 1] * 0.4))[:, :, None]
        if mat == "hair":
            rng = np.random.default_rng(SEED + 991)
            T[:, :, 6:9] *= rng.uniform(0.65, 1.14, (len(T), 1, 1))
        yield name, mat, T
