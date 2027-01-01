"""Bay warmblood sections, facial pivots and skin weights. See contract.py for the rig."""

import numpy as np
from contract import SIDES

from flockn import anatomy as a
from model import form, portrait


def hoof(game, front):
    """Sloping wall, rolled toe, heel bulbs and bearing rim."""
    x, q = a.ring(16 if game else 38).T
    u, x0 = (282, 146) if front else (600, 154)
    rows = [
        (7, 540, 3, 10, 37, "3b2d24"),
        (4, 545, 4, 16.9, 60, "49372e"),
        (3, 547, 4.3, 18, 64, "876c4e"),
        (2.5, 548, 4.1, 18.4, 65, "77624f"),
        (2.2, 549, 4, 18.3, 65, "544639"),
        (1.3, 554, 3, 18.9, 66.5, "483d34"),
        (-1, 560, 2, 19.7, 69, "473e37"),
        (-2.9, 565, 0.7, 21, 71, "53493f"),
        (-3.3, 567, 0.2, 21.3, 71, "594d42"),
        (-3.35, 568, 0, 21, 70, "392e27"),
        (-2.7, 568, 0, 17.4, 60, "342a22"),
        (-2, 565, 0, 15.5, 54, "624f3e"),
        (0, 562, 0, 8, 32, "49392a"),
    ]
    if game:
        rows = [rows[i] for i in [0, 1, 2, 4, 6, 8, 9, 10, 12]]
    rr = []
    cc = []
    for dz, v, slope, d, r, tone in rows:
        narrow = 1 - 0.125 * q - 0.09 * form.bump((q - 0.92) / 0.21)
        width = 1 if front else 0.96
        heel = form.bump((1 - q) / 0.062)
        X = x0 + r * x * narrow * width
        U = (
            u
            + dz
            + q * d
            - heel * 2.5
            + 0.86 * form.bump((v - 547) / 8) * form.bump((q + 0.9) / 0.5)
        )
        V = v + q * slope
        rr.append(form.xyz(X, U, V))
        cc.append(
            a.rgb(tone)
            * (
                1
                + 0.085 * np.sin(x * 14)
                + 0.062 * np.cos(q * 16)
                + 0.047 * np.cos(q * 25 + x * 3)
                - 0.2 * heel
            )[:, None]
        )
    return a.shell(rr, cc)


def parts(game=False):
    yield "body", "coat", form.body(game)
    for name, front in [("frontHoof", True), ("rearHoof", False)]:
        tri = hoof(game, front)
        yield name + "R", "hoof", tri
        yield name + "L", "hoof", a.mirror(tri)
    yield from portrait.parts(game)


def facial():
    d = {}
    for side, s in SIDES:
        for name, base in [
            ("ear", portrait.EAR),
            ("eye", portrait.EYE),
            ("lid", portrait.EYE),
            ("lower", portrait.EYE),
            ("nostril", portrait.NOSE),
        ]:
            d[name + side] = ("head", base * np.array([s, 1, 1]))
    return d


def expression(blink, breath):
    """Local Euler degrees, translation deltas mm. Arguments 0..1."""
    r = {}
    tr = {}
    for side, s in SIDES:
        for name, angle in [("lid", -0.565), ("lower", 0.365)]:
            axis = portrait.H * np.array([1, s, s])
            amt = angle * blink
            # Fixed XYZ (parent-space x then y then z) from Rodrigues.
            x, y, z = axis * np.sin(amt * 0.5)
            w = np.cos(amt * 0.5)
            r[name + side] = np.rad2deg(
                [
                    np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
                    np.arcsin(2 * (w * y - z * x)),
                    np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
                ]
            )
        tr["nostril" + side] = np.array([5.5 * s, 2.8, 4.0]) * breath
    return r, tr


def weights(name, p):
    p = np.asarray(p)
    smooth = a.smooth
    if name.startswith("globe"):
        return {"eye" + name[-1]: 1.0}
    if "Hoof" in name or name.startswith("eye"):
        return {name: 1.0}
    if name.startswith("ear"):
        w = smooth(-23, 20, p[:, 1] - portrait.EAR[1])
        return {name: w, "head": 1 - w}
    if name.startswith(("lid", "lower", "lash")):
        side = name[-1]
        s = 1 if side == "R" else -1
        q = p * [s, 1, 1] - portrait.EYE
        h, v, z = q @ portrait.H, q @ portrait.V, q @ portrait.N
        up = -1 if name.startswith("lower") else 1
        t = np.clip(h / portrait.WIDTH, -1, 1)
        if name.startswith("lash"):
            # Follow the roots, not the fanning tips, around the cornea.
            for _ in range(5):
                reach = z - portrait._lid_edge(t, 1)[1] + 0.56
                t = np.clip((h - reach * (0.21 + 0.40 * t)) / portrait.WIDTH, -1, 1)
            blend = 1.0
        else:
            # Recover the station from the expanding meridians on the lid.
            # This also works for arbitrary vertex subsets during baking.
            inner = np.abs(np.arctan2(v, z) - portrait._lid_arc(t, up)[0]) < 1.0e-5
            lo = np.maximum(0, (abs(h) - portrait.WIDTH) / 5)
            hi = np.ones_like(h)
            for _ in range(16):
                f = (lo + hi) * 0.5
                u = np.clip(h / (portrait.WIDTH + 5 * f), -1, 1)
                y = portrait._lid_edge(u, up)[0]
                outside = up * (v - y - f * (portrait._lid_seat(u, up) - y)) > 0
                lo = np.where(outside, f, lo)
                hi = np.where(outside, hi, f)
            f = np.where(inner, 0, lo)
            t = np.clip(h / (portrait.WIDTH + 5 * f), -1, 1)
            blend = smooth(0.84, 0.08, f)
        # Invert the angular part of the two-bone linear blend so the rims
        # close on one shallow arc. The second exported blink peaks between
        # two samples: .97827 on both. Allow for that missing travel while
        # retaining the original body/face curves and a soft corner taper.
        theta, seam = portrait._lid_arc(t, up)
        travel = up * (theta - seam) + (0.016 if up > 0 else 0.010) * np.sqrt(
            np.maximum(0, 1 - t * t)
        )
        w = (
            blend
            * np.sin(travel)
            / (np.sin(travel) + np.sin((0.565 if up > 0 else 0.365) - travel))
        )
        return {("lid" if up > 0 else "lower") + side: w, "head": 1 - w}
    if name == "head" or name.startswith(("nostril", "whisker")):
        out = {}
        remain = np.ones(len(p))
        for side, s in SIDES:
            q = p * [s, 1, 1] - portrait.NOSE
            h, v, n = q @ portrait.A, q @ portrait.B, q @ portrait.M
            w = (
                smooth(-12, 9, h + v * 0.14)
                * smooth(50, 23, np.hypot(h, v * 0.5))
                * smooth(-50, -13, n)
            )
            remain -= w
            out["nostril" + side] = w
        out["head"] = remain
        return out
    x, u, v = form.uv(p)
    right = p[:, 0] >= 0
    fore = u < 460
    # Head to crest; neck root falls diagonally down the thoracic inlet.
    head = 1 - smooth(134, 185, u + 0.13 * (v - 70))
    crest = 1 - smooth(181, 262, u + 0.28 * (v - 110))
    neck = 1 - smooth(228, 332, u + 0.42 * (v - 148))
    front = 1 - smooth(321, 443, u + 0.25 * (v - 229))
    hind = smooth(448, 547, u)
    # Smoothly free the leg from axilla and groin on its own side.
    out = {}
    limb = np.zeros(len(p))
    for side, s in SIDES:
        own = right if s == 1 else ~right
        # The lateral shoulder slides over the capsule; very little rotation
        # propagates into the sternum. Lengthen transition on inner thigh.
        chest = smooth(195, 337, v) * smooth(409, 247, u) * smooth(164, 228, u)
        rear = smooth(183, 352, v) * smooth(429, 611, u)
        f = own * fore * (chest * smooth(0, 161, x))
        h = own * (u >= 429) * (rear * smooth(0, 171, x))
        lower = smooth(317, 381, v) * smooth(0, 64, x) * smooth(395, 326, u)
        f = f * (1 - lower) + own * fore * lower
        lower = smooth(286, 369, v) * smooth(478, 563, u)
        h = h * (1 - lower) + own * (~fore) * lower
        limb += f + h
        knee_span = 18 + 17 * smooth(287, 310, u)
        front_span = 18 + 10 * smooth(298, 316, u)
        rear_span = 19 + 12 * smooth(617, 634, u)
        ham = smooth(561, 628, u)
        for z, names, vals in [
            (
                f,
                ["shoulder", "elbow", "knee", "frontFet", "frontHoof"],
                [
                    (273, 362),
                    (430 - knee_span, 430 + knee_span),
                    (513 - front_span, 513 + front_span),
                    (529, 547),
                ],
            ),
            (
                h,
                ["thigh", "stifle", "hock", "rearFet", "rearHoof"],
                [
                    (268 - 35 * ham, 364 + 24 * ham),
                    (381, 433),
                    (513 - rear_span, 513 + rear_span),
                    (529, 547),
                ],
            ),
        ]:
            for key, (start, end) in zip(names, vals):
                w = smooth(start, end, v)
                out[key + side] = z * (1 - w)
                z = z * w
            out[names[-1] + side] = z
    base = 1 - limb
    for key, w in [
        ("head", head),
        ("crest", crest),
        ("neck", neck),
        ("chest", front),
        ("back", 1 - hind),
    ]:
        out[key] = base * w
        base = base * (1 - w)
    out["hips"] = base
    return out
