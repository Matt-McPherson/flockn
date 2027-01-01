"""Seeded 48mm velvet grain. Periodic fiber variation and tangent-space relief."""

from functools import lru_cache

import numpy as np
from PIL import Image
from rig import SEED
from scipy.ndimage import gaussian_filter, map_coordinates

from flockn.anatomy import unit
from flockn.retopo import png


@lru_cache(None)
def maps(material):
    r = np.random.default_rng(SEED)
    N = 1024
    y, x = np.indices((N, N))
    a = 2 * np.pi / N

    def noise(sigma):
        n = gaussian_filter(r.normal(size=x.shape), sigma, mode="wrap")
        return n / n.std()

    w = x + 5 * np.sin(a * 8 * y + np.sin(5 * a * x)) + 3 * np.cos(3 * x * a + 4 * y * a)
    h = (
        0.79 * map_coordinates(noise([9, 0.8]), [y, w], order=1, mode="grid-wrap")
        + 0.23 * noise(2)
        + 0.18 * noise(9)
        + 0.13 * noise(0.7)
    )
    if material == "skin":
        h = 0.68 * noise(3) + 0.28 * noise(0.77) + 0.27 * noise(19)
    v = np.clip(207 + 24 * h, 96, 255)
    col = Image.fromarray(np.stack([v, v, v], axis=-1).astype("u1"))
    dx, dy = [np.roll(h, 1, k) - np.roll(h, -1, k) for k in (1, 0)]
    n = unit(np.stack([dx, dy, np.full_like(dx, 1.8)], axis=-1))
    return png(col), png(Image.fromarray(np.rint((1 + n) * 127.5).astype("u1")))
