"""Seamless hide: lithic osteoderms, fine pebbled grain, branching translucent veins."""

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from flockn.anatomy import smooth, unit


def paint(web=False, size=1024):
    rng = np.random.default_rng(1871 + int(web))
    y, x = np.mgrid[0:size, 0:size] / size

    def noise(s):
        v = gaussian_filter(rng.normal(size=x.shape), s, mode="wrap")
        return v / v.std()

    cloud = noise(39)
    bark = noise(11)
    moss = noise(4)
    leather = noise(1.6)
    grain = noise(0.56)

    def cells(nx, ny, warp):
        u = (x + warp * (0.68 * cloud + 0.36 * moss + 0.064 * leather) + 0.0015 * bark) * nx
        v = (y + warp * (0.81 * bark + 0.14 * moss + 0.055 * leather) + 0.001 * cloud) * ny
        cy, cx = np.mgrid[0:ny, 0:nx]
        pts = np.column_stack([(cx + 0.5 * (cy % 2)).ravel(), cy.ravel()])
        pts += rng.uniform(-0.42, 0.42, pts.shape)
        keep = rng.random(len(pts)) > 0.13
        pts = pts[keep] % [nx, ny]
        dist, ix = cKDTree(pts, boxsize=[nx, ny]).query(
            np.column_stack([u.ravel() % nx, v.ravel() % ny]), k=2
        )
        value = rng.normal(size=len(pts))[ix[:, 0]].reshape(x.shape)
        return dist[:, 0].reshape(x.shape), (dist[:, 1] - dist[:, 0]).reshape(x.shape), value

    if web:
        # Finely wrinkled collagen, mostly transparent middle, capillaries partially worn away.
        r, d, c = cells(11, 14, 0.007)
        r2, d2, c2 = cells(27, 34, 0.003)
        vein = np.exp(-((d / 0.025) ** 2)) * smooth(-1.4, 1.0, bark + 0.25 * moss) + 0.65 * np.exp(
            -((d2 / 0.052) ** 2)
        ) * smooth(0.07, 1.4, cloud - 0.14 * bark)
        fibres = noise((1.4, 16)) + 0.4 * noise((1.5, 6))
        h = (
            cloud * 2.2
            + bark * 1.24
            + moss * 0.92
            + leather * 0.42
            + grain * 0.31
            + vein * 2.5
            + fibres * 0.57
        )
        shade = (
            212
            + cloud * 11
            + bark * 8
            + moss * 7
            + leather * 4
            + grain * 5
            - 74 * vein
            + fibres * 4
            + c * 2
        )
        color = np.stack([shade + 8, shade + 2 * bark, shade - 4 + 5 * cloud], axis=2)
    else:
        r, d, c = cells(22, 28, 0.002)
        r2, d2, c2 = cells(55, 62, 0.0012)
        f = smooth(-0.52, 0.97, cloud + 0.35 * bark)

        def pebble(r, d, c):
            seam = 1.0 - smooth(0.012, 0.154, d)
            ridge = np.exp(-(((d - 0.145) / 0.069) ** 2))
            h = (1.0 - seam) * (1.27 - 0.59 * r + 0.12 * c) + 0.071 * ridge
            tint = 211.0 - 86 * seam + ridge * 21.0 - r * 14 + c * 12
            return h, tint

        h1, c1 = pebble(r, d, c)
        h2, c2 = pebble(r2, d2, c2)
        h = gaussian_filter(h1 * (1 - f) * 4.55 + h2 * f * 2.5, 1.05, mode="wrap")
        h += 0.19 * grain + 0.42 * leather + 0.56 * moss + 0.83 * bark + cloud * 1.8
        shade = c1 * (1 - f) + c2 * f + cloud * 10 + bark * 9 + moss * 6 + leather * 5 + grain * 6
        color = np.stack(
            [shade + 2.5 * bark, shade + 3 * cloud, shade - 4 * bark - 3 * cloud], axis=2
        )

    def slope(axis):
        return (np.roll(h, 1, axis) - np.roll(h, -1, axis)) * 0.5

    normals = unit(np.stack([slope(1), slope(0), np.ones_like(h)], axis=2))
    for data in [color, 127.5 * (1 + normals)]:
        yield Image.fromarray(np.clip(data, 0, 255).round().astype("u1"))


def maps():
    from flockn.retopo import png

    for web in (False, True):
        for image in paint(web):
            yield png(image)
