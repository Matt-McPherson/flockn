"""Rest-space chromatophore and fin maps. Seeded, shared by both meshes."""

from functools import lru_cache

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, maximum_filter
from tide import SEED, TAU

from flockn.anatomy import mix, rgb, smooth, unit
from flockn.retopo import png


def colored(im):
    return png(Image.fromarray(np.rint(np.clip(im, 0, 1) * 255).astype("u1")))


@lru_cache(None)
def maps(kind):
    rng = np.random.default_rng(SEED)
    h, w = {"dorsal": (1024, 1536), "veil": (256, 1024), "skin": (512, 512)}[kind]
    y, x = np.mgrid[:h, :w].astype("f")
    x = (x + 0.5) / w
    y = (y + 0.5) / h

    def noise(s, t=None):
        z = gaussian_filter(rng.standard_normal((h, w), dtype="f"), (s, t or s), mode="wrap")
        return z / z.std()

    def flecks(f, r):
        m = rng.random((h, w)) < f
        return smooth(
            0.16,
            0.68,
            gaussian_filter(maximum_filter(m.astype("f"), r, mode="wrap"), 0.55, mode="wrap"),
        )

    grit = noise(0.48)
    marble = 0.7 * noise(2.4) + 0.22 * noise(6) + 0.33 * grit
    if kind == "dorsal":
        a = x * TAU - np.pi / 2
        alt = np.sin(a)
        lateral = np.cos(a)
        base = mix(rgb("111833"), rgb("303862"), 0.48 + 0.16 * marble + 0.12 * noise(17))
        # Interrupted copper waves, each displaced on both large and small scales.
        flow = noise(19) * 0.08 + noise(4) * 0.033 + marble * 0.024
        phase = (
            7.95 * y
            + 0.39 * lateral**2
            + 0.15 * np.sin(a * 7 + 13 * y)
            + 0.072 * np.sin(a * 12 - 41 * y)
            + flow
        )
        d = abs((phase + 0.5) % 1 - 0.5)
        bands = (
            smooth(0.185, 0.117, d - 0.034 * noise(13))
            * smooth(0.01, 0.45, alt)
            * smooth(0.04, 0.16, y)
        )
        oxide = mix(rgb("9f3e17"), rgb("f58f3b"), 0.48 + 0.28 * marble + 0.15 * noise(9))
        ore = mix(
            oxide,
            rgb("ffe2a1"),
            smooth(0.69, 0.96, 0.82 - d * 1.8 + 0.21 * marble + 0.12 * noise(7)),
        )
        base = mix(base, ore, bands)
        belly = mix(
            rgb("b57156"), rgb("ffddc7"), 0.85 * abs(alt) + 0.09 * noise(12) + 0.084 * marble
        )
        base = mix(belly, base, smooth(-0.52, 0.05, alt + 0.043 * marble))
        for i in range(66):
            u = rng.uniform(0.277, 0.722)
            v = rng.uniform(0.112, 0.87)
            r = rng.uniform(0.003, 0.011)
            du = (x - u) * 1.58
            dv = y - v
            dist = np.hypot(du, dv + 0.27 * du) / r + 0.035 * marble
            base = mix(base, rgb("649bc3"), smooth(1.48, 0.9, dist))
            base = mix(base, rgb("fff0c0") if i % 3 else rgb("8bf7ff"), smooth(1.12, 0.92, dist))
            base = mix(base, rgb("182341"), smooth(0.83, 0.52, dist))
        base = mix(base, rgb("e09c68"), flecks(0.007, 3) * 0.82)
        base = mix(base, rgb("c4e6ff"), flecks(0.008, 2) * 0.89)
        base += grit[..., None] * 0.046
    elif kind == "skin":
        base = np.repeat((0.59 + 0.052 * marble)[..., None], 3, -1)
        base = mix(base, np.array([1.0, 0.77, 0.54]), flecks(0.006, 4) * 0.94)
        base = mix(base, np.array([0.96, 0.98, 1.0]), flecks(0.017, 2))
    else:
        fibers = 0.75 * noise(17, 0.62) + 0.42 * noise(48, 0.39) + 0.31 * marble
        base = mix(rgb("1b3552"), rgb("74cdeb"), 0.19 + 0.42 * y + 0.12 * fibers)
        base = mix(base, rgb("97ffff"), smooth(0.79, 1, y) * 0.65)
    relief = 0.45 * grit + 0.38 * marble
    dx, dy = (np.roll(relief, 1, i) - np.roll(relief, -1, i) for i in (1, 0))
    return colored(base), colored(0.5 + 0.5 * unit(np.stack((dx, dy, np.ones_like(dx) * 3.8), -1)))
