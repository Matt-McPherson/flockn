"""Procedural bay gait solver, in-place with exact stance speeds. World mm, Y up, -Z travel."""

from math import acos, atan2, cos, hypot, pi, radians, sin, sqrt, tau

import numpy as np
from contract import FORE, FRONT, HIND, REAR, SIDES
from scipy.spatial.transform import Rotation

FPS = 60
# keys, stride mm, stance fraction, contact phases HL/HR/FL/FR, lift, fold (carpus/tarsus), vertical motion
GAITS = {
    "Walk": (68, 1470.0, 0.614, (0.0, 0.50, 0.25, 0.75), 124, 44, 24, 17),
    "Trot": (44, 2160.0, 0.422, (0.0, 0.50, 0.50, 0.00), 192, 68, 38, 45),
    "Canter": (42, 3020.0, 0.300, (0.0, 0.235, 0.235, 0.47), 253, 81, 44, 58),
    "Gallop": (34, 4080.0, 0.207, (0.0, 0.139, 0.374, 0.513), 309, 94, 53, 76),
}
FRAMES = {"Idle": 300, **{k: v[0] for k, v in GAITS.items()}}


def speed(k):
    return GAITS[k][1] * 0.001 * FPS / FRAMES[k] if k in GAITS else 0.0


def ease(t):
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def rot(a):
    return np.array([cos(a), sin(a)])


def vec(a, l):
    return np.array([-l * cos(a), l * sin(a)])


def dirs(d):
    return np.arctan2(d[:, 1], -d[:, 0])


def lengths(d):
    return np.linalg.norm(d, axis=-1)


def phase(k, t, rear, side):
    if k == "Idle":
        return 0.0, 0.0, 0.0
    _, L, d, h, *_ = GAITS[k]
    u = (t - h[(0 if rear else 2) + int(side == "R")]) % 1
    return u, d, max(0, (u - d) / (1.0 - d))


def stance(k, t, rear, side):
    return phase(k, t, rear, side)[2] == 0


def axis_motion(k, t):
    if k == "Idle":
        return 0.0, 5 * sin(2 * tau * t), 0.0
    _, _, d, h, _, _, _, amp = GAITS[k]
    if k in ["Walk", "Trot"]:
        a = 2 * tau * (t - d * 0.51)
        return -amp * cos(a), -amp * cos(a - 2 * tau * h[2]), sin(a - 0.83)
    a = tau * (t - 0.47 * d)
    b = tau * (h[2] + h[3]) * 0.5
    return (
        -amp * cos(a - tau * h[1] * 0.5) - 0.15 * amp * cos(2 * a),
        -amp * cos(a - b) - 0.15 * amp * cos(2 * (a - b)),
        sin(a - b),
    )


def target(k, t, rear, side):
    if k == "Idle":
        return np.zeros(2), 0, 0, 0
    _, L, d, h, height, frontFold, hindFold, A = GAITS[k]
    u, _, q = phase(k, t, rear, side)
    # During stance z grows at exactly the actor's travel speed. In flight,
    # initiate recovery earlier under the belly than at the front of the stride.
    fast = k in ["Canter", "Gallop"]
    asym = (0.012 if rear else 0.005) if fast else (-0.016 if rear else 0.045) * A / 82
    x = q + (0.8 * asym + (0.092 if fast else 0.113) * cos(q * pi)) * sin(q * pi)
    z = L * (u - d * 0.5 - ease(x)) + (-48 if rear else -124)
    a = sin(pi * q)
    b = sin(pi * q**0.83)
    y = height * a**1.32 * (1 + 0.22 * cos(pi * q)) * (0.85 if rear else 1.0)
    flex = (hindFold if rear else frontFold) * b**1.55
    # Tip toes down during recovery. Rotate the fetlock before reaching for ground.
    toe = -(0.55 if rear else 0.51) * flex * (1.15 + 0.81 * cos(pi * q))
    pas = -25.821 + (0.75 if rear else 0.69) * flex * (1.1 + 0.76 * cos(pi * q))
    pas += max(-12, min(32, z * 0.064)) * (1.0 - a) + max(-22, min(23, z * 0.040)) * a
    return np.array([y, z]), radians(flex), radians(toe), radians(pas)


def leg(k, t, rear, side, bob):
    path = REAR if rear else FRONT
    rest = np.array(path)[:, 1:]
    seg = np.diff(rest, axis=0)
    a = dirs(seg)
    l = lengths(seg)
    offset, flex, toe, pas = target(k, t, rear, side)
    if k == "Idle":
        pas = a[3]
    foot = rest[-1] + offset
    fet = foot - vec(pas, l[3])
    heel = offset[1]
    # Slide the scapula over the ribcage; the hindquarters have much less travel.
    orig = rest[0] + [bob, heel * (0.095 if rear else 0.212)]
    bend = (a[2] - a[1]) + (-1.0 if rear else 1.0) * flex

    # Where extension is demanded, straighten the hock before shifting the pivot.
    def link(b):
        return sqrt(l[1] ** 2 + l[2] ** 2 + 2 * l[1] * l[2] * cos(b))

    delta = fet - orig
    span = hypot(*delta)
    if rear and k != "Idle":
        r = np.clip(
            ((max(0.0, span + 25 - l[0])) ** 2 - l[1] ** 2 - l[2] ** 2) / (2 * l[1] * l[2]), -1, 1
        )
        lim = acos(min(0.96, r))
        bend = 0.5 * (bend - lim + hypot(bend + lim, 0.14))
    length = link(bend)
    excess = span + 9 - l[0] - length
    correction = 0.5 * (excess + hypot(excess, 26.0)) if k != "Idle" else max(0, excess)
    orig += correction * delta / span
    delta = fet - orig
    span = hypot(*delta)
    x = atan2(delta[1], -delta[0])
    angle = acos(np.clip((span**2 + l[0] ** 2 - length**2) / (2 * span * l[0]), -1, 1))
    hip = x + (-angle if rear else angle)
    elbow = orig + vec(hip, l[0])
    s = fet - elbow
    arm = atan2(s[1], -s[0]) - atan2(l[2] * sin(bend), l[1] + l[2] * cos(bend))
    knee = elbow + vec(arm, l[1])
    pts = np.stack((orig, elbow, knee, fet, foot))
    glob = np.r_[a - dirs(np.diff(pts, axis=0)), toe]
    assert np.max(abs(lengths(np.diff(pts, axis=0)) - l)) < 0.0001
    return pts, np.degrees(np.diff(glob, prepend=0)), correction


def face_motion(rig, face, k, t, m, moves):
    u = tau * t
    still = k == "Idle"
    windows = [(0.24, 0.023), (0.805, 0.019)] if still else []
    blink = max([ease(1 - abs(t - p) / width) for p, width in windows] + [0.0])
    breath = (0.5 - 0.5 * cos((2 if still else 1) * u + 0.18)) * (0.52 if still else 0.95)
    if hasattr(face, "expression"):
        ro, sh = face.expression(blink, breath)
        m.update(ro)
        moves.update(sh)
    for side, s in SIDES:
        look = sin(u + 0.2) * 0.86 - 0.14 * sin(2 * u)
        if "eye" + side in rig:
            m["eye" + side] = (1.2 * cos(2 * u), 4.8 * look, s * (2.3 * sin(2 * u + 0.41) - 0.8))
        k1 = "ear" + side
        if k1 in rig:
            twitch = (0.5 + 0.5 * cos(u - s * 1.58)) ** 16 if still else 0.1 * sin(2 * u - s * 0.37)
            m[k1] = (
                -3 + 2.6 * sin(2 * u + s * 0.4) + 15 * twitch,
                -s * (6 + 23 * twitch),
                -s * (3 + 9 * twitch),
            )


def gesture(rig, face, hair, k, t):
    m = {}
    moves = {}
    a, b, swing = axis_motion(k, t)
    u = tau * t
    moves["hips"] = np.array([0.0, a, 0.0])
    moves["back"] = np.array([0.0, 0.5 * (b - a), 0.0])
    moves["chest"] = moves["back"].copy()
    for rear, order, bob in [(False, FORE, b), (True, HIND, a)]:
        for side, _ in SIDES:
            pts, angles, _ = leg(k, t, rear, side, bob)
            shifts = pts[0] - rig[order[0] + side][1][1:] - [bob, 0]
            moves[order[0] + side] = np.r_[0.0, shifts]
            for bone, val in zip(order, angles):
                m[bone + side] = (val, 0.0, 0.0)
    if k == "Idle":
        look = sin(u) * 0.68 + 0.32 * sin(2 * u + 0.32)
        m["neck"] = (-1.3 + 1.5 * sin(u * 2 - 0.27), 3.8 * look, 0.8 * sin(u))
        m["crest"] = (1.4 * cos(2 * u), 4.5 * look, -1.5 * sin(u + 0.35))
        m["head"] = (-1.8 + 2.2 * sin(2 * u + 0.86), 7.5 * look, 2.5 * sin(u - 0.7))
    else:
        intensity = {"Walk": 1, "Trot": 0.45, "Canter": 1.25, "Gallop": 1.5}[k]
        reach = {"Walk": 4.0, "Trot": 1.0, "Canter": 7.0, "Gallop": 13.0}[k]
        m["neck"] = (-reach + 0.9 * intensity * swing, 1.1 * sin(u), 0.4 * cos(u))
        m["crest"] = (0.35 * reach + 3.1 * intensity * swing, 0.82 * sin(u - 0.35), 0.0)
        m["head"] = (reach - 0.8 + 2 * intensity * cos(u + 0.3), -0.4 * sin(u), 1.0 * cos(u))
    face_motion(rig, face, k, t, m, moves)
    hair.swing(k, t, m, moves)
    return m, moves


def animate(rig, face, hair):
    result = {}
    bind = np.array([(p - (rig[parent][1] if parent else 0)) for parent, p in rig.values()])
    for clip, frames in FRAMES.items():
        rots = []
        offsets = []
        for i in range(frames):
            m, move = gesture(rig, face, hair, clip, i / frames)
            assert not set(m).difference(rig) and not set(move).difference(rig)
            q = Rotation.from_euler(
                "xyz", [m.get(k, [0, 0, 0]) for k in rig], degrees=True
            ).as_quat()
            if rots:
                q[(q * rots[-1]).sum(1) < 0] *= -1
            rots.append(q)
            offsets.append((bind + np.array([move.get(k, [0, 0, 0]) for k in rig])) * 0.001)
        result[clip] = np.array(rots + rots[:1]), np.array(offsets + offsets[:1])
    return result


if __name__ == "__main__":
    from PIL import Image, ImageDraw

    im = Image.new("RGB", (1440, 1100), "#f4efea")
    dr = ImageDraw.Draw(im)
    for row, (k, N) in enumerate(FRAMES.items()):
        dr.text((10, row * 220), k, fill="#64371c")
        seq = []
        for f in range(N):
            a, b, _ = axis_motion(k, f / N)
            current = []
            for rear in [True, False]:
                for side in ["L", "R"]:
                    pts, q, c = leg(k, f / N, rear, side, a if rear else b)
                    current.append([c, *q])
                    if f in [round(N * i / 6) for i in range(6)]:
                        x = round(6 * f / N) * 240 + 122
                        y = 218 + row * 220
                        l = [(x + v[1] * 0.078, y - v[0] * 0.125) for v in pts]
                        color = "#ac754f" if side == "L" else "#48201a"
                        dr.line(l, fill=color, width=4)
                        dr.ellipse(
                            (l[-1][0] - 4, l[-1][1] - 2, l[-1][0] + 4, l[-1][1] + 3),
                            fill="#168899" if stance(k, f / N, rear, side) else color,
                        )
            seq.append(current)
        v = np.array(seq)
        print(k, "v=", round(speed(k), 2), "max correction, angular range, max change")
        for i in [0, 2]:
            print(
                v[:, i].min(0).round(2),
                v[:, i].max(0).round(2),
                np.abs(np.diff(v[:, i], axis=0)).max(0).round(2),
            )
    with open("ik.png", "xb") as f:
        im.save(f, format="PNG")
