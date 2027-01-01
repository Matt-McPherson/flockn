"""Continuous alar cartilage and nasal vestibule. Dimensions in mm."""

import numpy as np
from scipy.interpolate import CubicSpline, LinearNDInterpolator
from scipy.spatial import Delaunay

from flockn import anatomy as a

# Twelve meridians around the opening, counterclockwise from the cheek.
# Each knot is horizontal, vertical, depth in the local nasal frame. The
# medial fold doubles back on itself before turning under the leading edge.
WALL = [
    [
        [16, 0, -16],
        [15, 15, -22],
        [11, 25, -27],
        [3, 30, -31],
        [-6, 27, -31],
        [-12, 17, -27],
        [-16, 5, -24],
        [-20, -6, -21],
        [-18, -15, -17],
        [-10, -21, -14],
        [1, -19, -13],
        [11, -12, -13],
    ],
    [
        [18, 0, -1],
        [16, 16, -6],
        [11, 26, -12],
        [3, 32, -17],
        [-4, 29, -16],
        [-5, 17, -11],
        [-12, 4, -9],
        [-17, -11, -9],
        [-18, -21, -6],
        [-12, -27, -4],
        [-1, -24, -3],
        [12, -15, -2],
    ],
    [
        [20, 0, 6],
        [18, 16, 1],
        [12, 27, -5],
        [2, 33, -10],
        [-5, 28, -7],
        [0.5, 17, 3],
        [-8, 3, 6],
        [-14, -12, 2],
        [-17, -24, 0],
        [-12, -32, 1],
        [0, -28, 2],
        [14, -17, 5],
    ],
    [
        [24, 0, 10],
        [21, 17, 5],
        [14, 30, -2],
        [2, 36, -7],
        [-7, 28, -2],
        [-4, 16, 12],
        [-13, 2, 15],
        [-18, -13, 8],
        [-20, -26, 3],
        [-12, -36, 2],
        [2, -32, 5],
        [18, -19, 10],
    ],
    [
        [29, 0, 7],
        [25, 19, 2],
        [16, 34, -7],
        [2, 41, -11],
        [-13, 32, -2],
        [-15, 16, 13],
        [-23, 2, 10],
        [-24, -14, 3],
        [-24, -28, 1],
        [-12, -40, 3],
        [6, -36, 6],
        [23, -21, 9],
    ],
    [
        [34, 0, -2],
        [29, 22, -9],
        [18, 39, -17],
        [1, 47, -20],
        [-18, 38, -15],
        [-24, 21, -6],
        [-29, 2, -3],
        [-30, -16, -2],
        [-27, -32, -2],
        [-12, -44, 0],
        [9, -40, 0],
        [28, -24, 0],
    ],
]


def loft(game):
    count = 36 if game else 60
    u = np.arange(count) * 12 / count
    ca = np.cos(u * np.pi / 6)
    sa = np.sin(u * np.pi / 6)

    # The well recedes under the roof; the lower return is a shallow ramp.
    def ellipse(x, y, h, v, d):
        return np.column_stack([x + h * ca, y + v * sa, d - 0.32 * v * sa])

    floor = ellipse(-2, 10, 7, 10, -43)
    inner = ellipse(-2, 7, 13, 19, -36)
    knots = np.array(WALL)
    wall = CubicSpline(
        np.arange(13), np.concatenate((knots, knots[:, :1]), axis=1), axis=1, bc_type="periodic"
    )(u)
    outer = ellipse(-2, 0, 41, 53, 0)
    return np.concatenate([[floor, inner], wall, [outer]])


def sculpt(game, q, c, tt, aa, origin, A, B, M):
    """Replace a rectangular part of each cheek grid, preserving its edges."""
    m, n = q.shape[:2]
    points = q.reshape(-1, 3)
    colors = c.reshape(-1, 3)
    vertices = [points, q[0].mean(0)[None, :], q[-1].mean(0)[None, :]]
    tones = [colors, c[0].mean(0)[None, :], c[-1].mean(0)[None, :]]
    # Same loft and poles as anatomy.shell, except for the two windows.
    rows = np.arange(m - 1)[:, None]
    cols = np.arange(n)[None, :]
    ti, tj = np.searchsorted(tt, [114, 150])
    ai, aj = np.searchsorted(aa, [0.17, 1.65])
    opening = (
        (rows >= ti)
        & (rows < tj)
        & (((cols >= ai) & (cols < aj)) | ((cols >= n - aj) & (cols < n - ai)))
    )
    faces = np.array([a.bridge(i * n, (i + 1) * n, n) for i in range(m - 1)]).reshape(
        m - 1, n, 2, 3
    )
    poles = [
        [(m * n, (j + 1) % n, j), (m * n + 1, (m - 1) * n + j, (m - 1) * n + (j + 1) % n)]
        for j in range(n)
    ]
    cells = [faces[~opening].reshape(-1, 3), np.array(poles).reshape(-1, 3)]
    # Invert a small strip of the existing skin to interpolate depth, colour
    # and chart coordinates at the transition, not at the free edge.
    t, th = np.meshgrid(np.arange(ti, tj + 1), np.arange(ai, aj + 1), indexing="ij")
    t = t.ravel()
    th = th.ravel()
    chart = np.column_stack([86 * aa[th], -3.82 * tt[t]])
    basis = np.array([A, B, M])
    xyz = loft(game)
    N = xyz.shape[1]
    for side in (1, -1):
        idx = t * n + (th * side) % n
        mirror = np.array([side, 1, 1])
        local = (points[idx] * mirror - origin) @ basis.T
        sample = LinearNDInterpolator(
            local[:, :2], np.column_stack([local[:, 2], chart, colors[idx]])
        )
        border = sample(xyz[-1, :, :2])
        xyz[-1, :, 2] = border[:, 0]
        assert np.isfinite(border).all()
        # Round the lip in section as well as along its perimeter.
        stations = np.arange(len(xyz))
        u = stations if game else np.linspace(0, stations[-1], 2 * stations[-1] + 1)
        # Match the outward slope of the cheek. Unconstrained cubic ends
        # tend to throw up a second artificial rim on the nasal bridge.
        slope = xyz[-1] - xyz[-2]
        slope[:, 2] = 2 * (xyz[-1, :, 2] - sample(xyz[-1, :, :2] - 0.5 * slope[:, :2])[:, 0])
        path = CubicSpline(stations, xyz, axis=0, bc_type=("not-a-knot", (1, slope)))(u)
        # Light-catching floor below the dark overhang. The colour returns
        # into the muzzle well before the outside of the patch.
        ramp = a.smooth(5, -30, path[..., 1])
        pigment = a.grad(
            u[:, None] + ramp * 0.85,
            0,
            "0b0708",
            1,
            "100b0c",
            2,
            "191213",
            3,
            "332927",
            4,
            "544943",
            5,
            "655951",
            6,
            "5c514b",
            7,
            "50453e",
            8,
            "493e3a",
        )
        blend = a.smooth(5.1, 8, u)
        shade = a.mix(pigment, border[None, :, 3:], blend[:, None])
        start = sum(map(len, vertices))
        foot = start + (len(u) - 1) * N
        vertices.extend(
            [
                (origin + path.reshape(-1, 3) @ basis) * mirror,
                (origin + xyz[0].mean(0) @ basis)[None, :] * mirror,
            ]
        )
        tones.extend([shade.reshape(-1, 3), pigment[0, :1]])
        fan = [(foot + N, start + (j + 1) % N, start + j) for j in range(N)]
        cells.append(np.array(fan)[:, ::side])
        cells.append(
            np.array([a.bridge(i, i + N, N) for i in range(start, foot, N)]).reshape(-1, 3)[
                :, ::side
            ]
        )
        # Triangulate the annulus in the original chart. Both sides reference
        # shared indices, including on the inhaling pose.
        outside = np.hypot((local[:, 0] + 2) / 41, local[:, 1] / 53) > (1.10 if game else 1.05)
        lookup = np.r_[idx[outside], foot + np.arange(N)]
        links = lookup[Delaunay(np.vstack((chart[outside], border[:, 1:3]))).simplices]
        cells.append(links[(links < foot).any(1), ::-side])
    return a.surface(np.vstack(vertices), np.vstack(cells), np.vstack(tones))
