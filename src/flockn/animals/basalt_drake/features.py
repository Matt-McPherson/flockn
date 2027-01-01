"""Section retopology for Emberling (1739) and Basalt Drake (1871).

Input: ordered BlockN master bakes, bind millimetres, +Y up / -Z forward.
The master's section landmarks are *measurements*, not mesh connectivity.
Kit produces new welded, independently poseable solids with projection groups.

"""

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from flockn.anatomy import bridge, ring, unit

X, Y, Z = np.eye(3)


def stations(master, count, width, start=0):
    """Read construction rails, independent of flips in mirrored parts.

    On each master bridge the *middle* corner of successive triangles
    alternates between the next point on the near and the far ring.
    """
    end = start + 2 * width * (count - 1)
    pairs = master[start:end, 1, :3].astype(float).reshape(count - 1, width, 2, 3)
    assert np.array_equal(pairs[1:, :, 0], pairs[:-1, :, 1])
    rows = np.concatenate([pairs[:, :, 0], pairs[-1:, :, 1]])
    return np.roll(rows, 1, axis=1)


def along(rails, steps):
    return PchipInterpolator(np.arange(len(rails)), rails)(steps)


def contour(rails, n):
    """Preserve asymmetric silhouette and creases around a closed boundary."""
    width = rails.shape[1]
    nodes = np.concatenate((rails, rails[:, :1]), axis=1)
    fit = CubicSpline(np.arange(width + 1), nodes, axis=1, bc_type="periodic")
    return fit(np.arange(n) * width / n)


def ellipse(rails, n, widen=1.0, roll=0.0):
    """Recover transported local axes by fitting the fundamental harmonic.

    Drop high frequency tendon/fluting noise. Rebuild on a new stencil with
    a small radial correction to compensate angular chord loss.
    """
    k = rails.shape[1]
    center = rails.mean(axis=1, keepdims=True)
    axes = (ring(k).T * (2.0 / k)) @ (rails - center)
    ca, sa = np.cos(roll), np.sin(roll)
    uv = ring(n) @ [[ca, sa], [-sa, ca]]
    return center + (uv @ axes) * np.broadcast_to(widen, (len(rails),))[:, None, None]


def loft(loops, base=None, tip=None, *, closed=False, strip=False):
    """Independent solid from annular sections; no coincident tip vertices.

    For a cambered fin or lid zip the thickness instead of capping across
    a concavity. On twisted quads prefer a shorter diagonal.
    """
    loops = np.asarray(loops, dtype=float)
    m, n, _ = loops.shape
    v = loops.reshape(-1, 3)
    panels = [bridge(i * n, ((i + 1) % m) * n, n) for i in range(m if closed else m - 1)]
    f = np.asarray(panels, dtype=np.int32).reshape(-1, 2, 3)
    if len(f):
        a, b, c = f[:, 0].T
        d = f[:, 1, 2]
        alt = np.sum((v[b] - v[d]) ** 2, axis=1) < np.sum((v[a] - v[c]) ** 2, axis=1)
        f[alt] = np.c_[a, b, d, b, c, d][alt].reshape(-1, 2, 3)
    f = f.reshape(-1, 3)
    if not closed:
        if strip:
            assert n % 2 == 0
            j = np.arange(n // 2 - 1)
            cap = np.c_[j, n - 1 - j, n - 2 - j, j, n - 2 - j, j + 1].reshape(-1, 3)
            f = np.vstack((f, cap, cap[:, ::-1] + (m - 1) * n))
        else:
            base = loops[0].mean(0) if base is None else base
            tip = loops[-1].mean(0) if tip is None else tip
            v = np.vstack((v, base, tip))
            j = np.arange(n)
            cap = np.c_[j, (j + 1) % n, np.full(n, m * n)]
            f = np.vstack((f, cap[:, ::-1], cap + [(m - 1) * n, (m - 1) * n, 1]))
    a, b, c = (v - v.mean(0))[f].transpose(1, 0, 2)
    if np.sum(a * np.cross(b - a, c - a)) < 0:
        f = f[:, ::-1]
    return v, f.astype(np.int32, copy=False)


def mirror(solid):
    v, f = solid
    return v * [-1, 1, 1], f[:, ::-1]


class Kit:
    def __init__(self, big, raw):
        self.big, self.raw, self.blocks = big, raw, []

    def add(self, name, solids, *detail, pair=False):
        if pair:
            solids = [*solids, *map(mirror, solids)]
        vv, ff = [], []
        offset = 0
        for v, f in solids:
            vv.append(v)
            ff.append(f + offset)
            offset += len(v)
        self.blocks.append((name, np.vstack(vv), np.vstack(ff), [name, *detail]))

    def rails(self, name, count, width, start=0):
        return stations(self.raw[name], count, width, start)

    def legs(self, hind):
        # Fit through shoulder cap, flexor, elbow/knee, hock and paw, with
        # extra stations bracketing each transition of the authored weights.
        key = "rear" if hind else "fore"
        if self.big:
            rails = self.rails(key + "R_leg", 40, 24)
            bend = (
                [0, 1, 2, 3, 4, 4.6, 5.3, 6, 7, 8, 9, 10, 11, 12, 13]
                if hind
                else [0, 1, 2, 3, 4, 5, 5.7, 6.4, 7.25, 8, 9, 10, 11, 12, 13]
            )
            leg = ellipse(along(rails, np.array(bend) * 3), 10, 1.029)
        else:
            rails = self.rails(key + "R_leg", 21, 16)
            bend = (
                [0, 1, 2, 3, 4, 5, 5.8, 6.55, 7.25, 8, 9, 10]
                if hind
                else [0, 1, 2, 3, 4, 5, 5.8, 6.35, 7, 8, 9, 10]
            )
            leg = ellipse(along(rails, np.array(bend) * 2), 8, 1.032)
            # Retain the volume of the jade pauldrons and wrist scales in
            # the cage silhouette while projecting individual scale relief.
            amount = np.interp(
                bend, [0, 1, 2, 3, 4, 6, 7.5, 9, 10], [0, 5.2, 5.7, 4.5, 0, 0, 2.7, 1.3, 0]
            )
            radial = unit(leg - leg.mean(axis=1, keepdims=True))
            fade = np.clip((ring(8)[:, 0] + 0.2) * 1.1, 0, 1)
            leg += radial * (amount[:, None] * fade)[:, :, None]
        paw = self.raw[key + "R_paws"]
        width = 18 if self.big else 16
        pads = stations(paw, 6, width)
        foot_steps = [0, 1.2, 2.35, 3.65, 5] if self.big else [0, 1.1, 2.65, 5]
        heel = ellipse(along(pads, foot_steps), 10 if self.big else 8, 1.03)
        feet, hooks = [loft(heel)], []
        # Each toe is its own rolled pad, with a single pole on the hooked
        # claw. Skip the tiny dorsal toe scales, leaving them for projection.
        for i in range(4 if self.big else 3):
            if self.big:
                start = 216 + i * (360 + 4 * 56)
                toe = stations(paw, 15, 12, start)
                foot = ellipse(along(toe, [0, 2.2, 5.6, 8.7, 14]), 6, 1.075)
                nail = self.rails(key + "R_claws", 7, 10, i * 140)
                curve = ellipse(along(nail, [0, 1.4, 3, 4.45]), 5, 1.065, np.pi / 10)
            else:
                toe = stations(paw, 6, 12, 192 + i * 144)
                foot = ellipse(along(toe, [0, 1.4, 3.1, 5]), 6, 1.06, np.pi / 6)
                nail = self.rails(key + "R_claws", 6, 10, i * 120)
                curve = ellipse(along(nail, [0, 1.55, 3.2]), 5, 1.08)
            foot[:, :, 1] = foot[:, :, 1].clip(0)
            feet.append(loft(foot))
            hooks.append(loft(curve, tip=nail[-1].mean(0)))
        for lr in "RL":
            prefix = key + lr + "_"

            def side(meshes):
                return meshes if lr == "R" else list(map(mirror, meshes))

            self.add(prefix + "leg", side([loft(leg)]), prefix + "scales")
            self.add(prefix + "paws", side(feet))
            self.add(prefix + "claws", side(hooks))

    def eyes(self):
        # Both lens and collar use the same aperture, but the iris itself
        # belongs in the albedo. Use true spherical rings instead, limiting
        # chord error at intermediate gaze/lid angles.
        n = 16
        u, v = ring(n).T
        if self.big:
            q = np.array([170.5, 1675, -2235])
            axis = unit([1, 0.035, -0.42])
            radius, inset = 45.75, 38.75
            x = 30.5 * u
            y = (19.1 - 2.65 * v) * v - 0.224 * x
            border = contour(self.rails("head_orbit", 9, 28)[[0, 1, 3, 4, 6, 7, 8]], n)
            self.add("head_orbit", [loft(border, closed=True)], pair=True)
            suffix = "_amber"
        else:
            q = np.array([54, 28, -79]) * 1.115 + [0, 311, -221]
            axis = unit([0.70, 0.12, -0.76])
            radius, inset = 40 * 1.115, 31.1 * 1.115
            x = 25.5 * u * 1.115
            y = (-2.8 * u + np.where(v >= 0, 18.7 * v, -12.95 * (-v).clip(0) ** 0.78)) * 1.115
            border = contour(self.rails("head_socket", 8, 24)[[0, 1, 2, 5, 6, 7]], n)
            self.add("head_socket", [loft(border, closed=True)], "head_freckles", pair=True)
            suffix = "_cap"
        U = unit(np.cross(Y, axis))
        V = np.cross(axis, U)
        origin = q - inset * axis
        plane = np.outer(x, U) + np.outer(y, V)
        optical = []
        for r in (0.36, 0.70, 1.02):
            z = np.sqrt(radius**2 - (x * x + y * y) * r**2)
            optical.append(origin + plane * r + np.outer(z, axis))
        optical.append(q + 0.91 * plane - (33.5 if self.big else 13 * 1.115) * axis)
        lens = loft(optical, base=origin + radius * axis)
        self.add("eye_R" + suffix, [lens])
        self.add("eye_L" + suffix, [mirror(lens)])
        if not self.big:
            # Concentric rotating shell. Equal-angle distribution even at
            # the canthi; curved end strips avoid slicing across the cornea.
            lid = []
            for alpha in np.linspace(-0.73, 0.73, 9):
                x = 41.12 * np.sin(alpha)
                t = np.linspace(0.54, 1.68, 6) - 0.065 * x / 26
                radii = np.r_[40.85, [41.12] * 5, [39.35] * 6]
                t = np.r_[t, t[::-1]]
                z = np.sqrt(radii**2 - x * x)
                edge = x * U + np.outer(z * np.cos(t), axis) + np.outer(z * np.sin(t), V)
                lid.append(origin + 1.115 * edge)
            moving = loft(lid, strip=True)
            self.add("lidR", [moving])
            self.add("lidL", [mirror(moving)])

    def emberling(self):
        # Matched upper/lower abscissas maintain the lip seam at shut pose.
        steps = [0, 1, 2.4, 3.75, 5, 6, 7.4, 9, 10.15, 11, 12.4, 13.6, 15, 16.4, 18]
        skin = along(self.rails("head_skull", 19, 20), steps)
        chin = along(self.rails("jaw_chin", 19, 16), steps)
        crown = [0, 1, 2, 3.7, 5.3, 7, 8.7, 10.3, 12, 13, 14, 15, 17, 19]
        lower = [0, 1, 2.75, 5, 7.25, 9, 10, 11, 13, 15]
        skull = along(skin.swapaxes(0, 1), crown).swapaxes(0, 1)
        jaw = along(chin.swapaxes(0, 1), lower).swapaxes(0, 1)
        self.add("head_skull", [loft(skull)], "head_freckles", "head_plates")
        self.add("jaw_chin", [loft(jaw)])
        tongue = self.rails("jaw_tongue", 6, 10)
        self.add("jaw_tongue", [loft(ellipse(tongue[[0, 1, 3, 4, 5]], 8))])
        fang = self.rails("jaw_fangs", 4, 7)
        self.add("jaw_fangs", [loft(ellipse(fang[:-1], 5, 1.06), tip=fang[-1].mean(0))], pair=True)
        brow = self.rails("head_brow", 7, 8)
        self.add(
            "head_brow", [loft(brow[:-1, [0, 2, 3, 4, 5, 6]], tip=brow[-1].mean(0))], pair=True
        )
        nose = self.rails("head_nose", 6, 12)
        self.add(
            "head_nose", [loft(contour(nose[[0, 1, 2, 4]], 8), tip=nose[-1].mean(0))], pair=True
        )
        horn = self.rails("horn_ridged", 21, 10)
        arched = ellipse(horn[[0, 1, 3, 7, 10, 13, 16, 17, 18, 19]], 8, 1.02)
        self.add("horn_ridged", [loft(arched, tip=horn[-1].mean(0))], pair=True)
        crest = []
        for start, height in [(0, 5), (60, 4)]:
            rail = self.rails("head_crest", height, 6, start)
            crest.append(loft(ellipse(rail[:-1], 5), tip=rail[-1].mean(0)))
        self.add("head_crest", crest, pair=True)
        badges = []
        for i in range(3):
            rail = self.rails("head_crown", 4, 7, i * 56)
            badges.append(loft(ellipse(rail[1:3], 6), rail[0].mean(0), rail[-1].mean(0)))
        self.add("head_crown", badges)
        # Four curved rays, three scallops. Keep a real thickness across
        # the trailing edge, including the trough between each pair of tips.
        sail = self.rails("head_fin", 5, 26)
        deck = along(sail, [0, 1.2, 2.25, 4])[:, [*range(0, 13, 2), *range(13, 26, 2)]]
        self.add("head_fin", [loft(deck, strip=True)], pair=True)
        rays = []
        for i in range(4):
            rail = self.rails("head_ear", 5, 6, i * 60)
            rays.append(loft(ellipse(rail[:4], 5 if i == 0 else 4, 1.1), tip=rail[-1].mean(0)))
        self.add("head_ear", rays, pair=True)

    def basalt(self):
        hull = self.rails("head_cranium", 63, 32)
        chin = self.rails("jaw_mandible", 52, 26)

        # More transverse rings around nose and orbit; independent vaulted
        # palate rails and outer lip loops run the length of both bite lines.
        def sample(rails, p, section):
            z = rails[:, 0, 2]
            fit = PchipInterpolator(z, rails)((np.array(p) - 570) * 5)
            profile = along(fit.swapaxes(0, 1), section).swapaxes(0, 1)
            # Fade the inner arch at the pinched ends. Otherwise the cap
            # fan folds back on itself between the lip and the palate.
            for end in [profile[0], profile[-1]]:
                end[-5:, 1] = 0.85 * end[0, 1] + 0.15 * end[-5:, 1]
            return profile

        p = [
            37.8,
            38.65,
            40.5,
            43,
            46,
            50,
            54,
            58,
            65,
            77,
            89,
            98,
            106,
            114,
            119,
            124,
            129.5,
            135,
            142,
            151,
            162,
            174,
            185,
            195,
            203,
            209,
        ]
        crown = [0, 2, 4, 5.8, 7.25, 9, 11, 13, 14.75, 16.2, 18, 20, 22, 23, 25, 27, 29, 31]
        self.add(
            "head_cranium",
            [loft(sample(hull, p, crown))],
            "head_plates",
            "head_malar",
            "head_maxilla",
        )
        p = [
            44.5,
            45.3,
            47.5,
            50,
            53.5,
            57,
            63,
            70,
            78,
            89,
            98,
            106,
            114,
            119,
            124,
            130,
            137,
            145,
            155,
            166,
            172,
            177.5,
            184,
        ]
        lower = [0, 1.3, 3, 4.5, 6.25, 8, 9.75, 11.5, 13, 14.7, 16, 17, 19, 21, 23, 25]
        self.add("jaw_mandible", [loft(sample(chin, p, lower))], "jaw_labial", "jaw_shields")
        tongue = self.rails("jaw_tongue", 15, 14)
        self.add("jaw_tongue", [loft(contour(tongue[[0, 2, 4, 5, 7, 8, 9, 10, 11, 12, 14]], 10))])
        valve = self.rails("head_valve", 8, 19)
        self.add(
            "head_valve",
            [loft(contour(valve[[0, 2, 3, 5, 6]], 12), tip=valve[-1].mean(0))],
            pair=True,
        )
        brow = self.rails("head_canthus", 15, 10)
        # Two superciliary plates occlude the upper iris. Route the ledge
        # through their low corners so the aperture survives a baked brow.
        fore = self.rails("head_plates", 3, 8, 20 * 48)
        aft = self.rails("head_plates", 3, 8, 21 * 48)
        brow = along(brow, [0, 2, 4, 5, 5.75, 6.35, 7, 7.75, 9, 11, 13, 14])
        brow[3:8, 9] = [fore[1, 2], fore[1, 1], aft[1, 3], aft[1, 2], aft[1, 1]]
        brow = brow[:, [0, 2, 4, 5, 6, 8, 9]]
        self.add("head_canthus", [loft(brow)], "head_plates", pair=True)
        # Raised median crest and ventral keel. Retain thorn ends with the
        # original chip asymmetry; other, flatter scutes transfer to the hull.
        for key, count in [("head_keels", 10), ("jaw_genial", 6)]:
            plates = []
            for i in range(count):
                rail = self.rails(key, 3, 8, i * 48)
                top = self.raw[key][i * 48 + 33 : i * 48 + 48 : 2, :, :3].reshape(-1, 3)
                pts, repeats = np.unique(top, axis=0, return_counts=True)
                peak = pts[repeats.argmax()]
                plates.append(loft([0.33 * rail[1] + 0.67 * rail[2]], rail[0].mean(0), peak))
            self.add(key, plates)
        for side in "RL":
            key = "horn_" + side
            shaft = self.rails(key, 71, 16)
            # Keep measured left/right asymmetry instead of duplicating.
            spline = ellipse(
                shaft[[0, 3, 6, 9, 12, 16, 24, 32, 40, 48, 52, 56, 60, 64, 67, 69]], 10, 1.01
            )
            self.add(key, [loft(spline, tip=shaft[-1].mean(0))], "head_collar")
        for key, count in [("horn_genal", 2), ("jaw_horn", 3)]:
            hooks = []
            for i in range(count):
                rail = self.rails(key, 14, 9, i * 252)
                hooks.append(loft(ellipse(rail[[0, 3, 6, 9, 11]], 6, 1.05), tip=rail[-1].mean(0)))
            self.add(key, hooks, pair=True)
        # Preserve all 82 teeth, including the individually staggered small
        # ones. Give outward canines extra sections to retain the hooked lip.
        for key, count, long in [("horn_upper_fangs", 21, (2, 4, 8)), ("jaw_fangs", 20, (4,))]:
            teeth = []
            start = 0
            for i in range(count):
                n = 9 if i in long else 6
                rail = self.rails(key, 6, n, start)
                tip = rail[-1].mean(0)
                if i in long:
                    teeth.append(loft(ellipse(rail[:4], 6, 1.03), tip=tip))
                else:
                    # Tightest pair: leave a visible slit between incisors.
                    width = 0.94 if i < 2 and key.startswith("horn") else 1.09
                    teeth.append(loft(ellipse(along(rail, [1.2]), 5, width), rail[0].mean(0), tip))
                start += 12 * n
            assert start * 2 == len(self.raw[key])
            self.add(key, teeth, pair=True)


def parts(big, raw):
    """Bake-ready records: key, bind vertices (mm), triangles, projection keys."""
    kit = Kit(big, raw)
    if big:
        kit.basalt()
    else:
        kit.emberling()
    kit.eyes()
    kit.legs(False)
    kit.legs(True)
    return kit.blocks
