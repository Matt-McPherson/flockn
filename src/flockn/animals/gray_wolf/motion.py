"""Canine IK. Paw path in world YZ, degrees in local bind frames, -Z travel."""

from math import acos, cos, degrees, hypot, pi, radians, sin, tau

import dog
import numpy as np
from scipy.spatial.transform import Rotation

FPS = 60
# Frames, stride (mm), duty, hind L/R and fore L/R touch, toe lift, bob.
GAIT = {
    "Walk": (56, 945, 0.598, (0.0, 0.50, 0.205, 0.705), 64.0, 11.0),
    "Trot": (36, 1332, 0.412, (0.0, 0.50, 0.51, 0.01), 105.0, 24.0),
}
FRAMES = {"Idle": 300, "Listen": 210, "Howl": 300, **{k: v[0] for k, v in GAIT.items()}}


def speed(clip):
    return 0.001 * FPS * GAIT[clip][1] / FRAMES[clip] if clip in GAIT else 0.0


def ease(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def pulse(t, a, b, c, d):
    return ease((t - a) / (b - a)) * ease((d - t) / (d - c))


def period(clip, t, rear, side):
    if clip not in GAIT:
        return 0.0, 1.0, 0.0
    _, _, duty, touch, *_ = GAIT[clip]
    u = (t - touch[(0 if rear else 2) + int(side == "R")]) % 1
    return u, duty, max(0.0, (u - duty) / (1 - duty))


def howl(t):
    return pulse(t, 0.068, 0.29, 0.747, 0.947) * (
        1 - 0.043 * sin(tau * 3 * t) * pulse(t, 0.24, 0.39, 0.61, 0.82)
    )


def posture(clip, t):
    u = tau * t
    if clip in GAIT:
        _, _, d, phase, _, amp = GAIT[clip]
        a = 2.0 * (u - pi * d)
        b = a - 2 * tau * phase[2]
        return -19.0 - amp * cos(a), -26.0 - amp * cos(b), 0.0, 0.0
    if clip == "Howl":
        return -3.0 * howl(t), 9 * howl(t) + 2 * sin(3 * u), 0.0, 0.0
    return 0.0, 3.6 * sin(2 * u), 0.0, 0.0


def step(clip, t, rear, side):
    path = dog.REAR if rear else dog.FRONT
    if clip not in GAIT:
        return 0.0, 0.0, 0.0, degrees(dirs((path[3] - path[2])[1:]))
    _, stride, _, _, high, _ = GAIT[clip]
    u, d, q = period(clip, t, rear, side)
    swing = sin(pi * q)
    flex = sin(pi * q**0.8)
    reach = stride * (u - 0.5 * d - ease(q + 0.113 * cos(pi * q) * swing))
    lev = high * swing**1.45 * (1 + 0.14 * cos(pi * q))
    pitch = -(18 if rear else 25) * flex**1.7 * (1.0 + 0.72 * cos(pi * q))
    lev = max(lev, -125 * sin(radians(pitch)) + 11 * swing)
    pas = -12 + reach * 0.065 - 18 * flex if rear else -12 + reach * 0.112 + 44 * flex**1.43
    return lev, reach - (116 if rear else 4), pitch, pas


def rot(x):
    return np.array([[cos(x), -sin(x)], [sin(x), cos(x)]])


def vec(angle, r):
    return r * np.array([-cos(angle), sin(angle)])


def dirs(v):
    return np.arctan2(v[..., 1], -v[..., 0])


def solve(clip, t, rear, side):
    hips, chest, spine, thorax = posture(clip, t)
    ax = dog.AXIS
    # World pivots for the thorax follow the spine during the bow.
    path = np.array(dog.REAR if rear else dog.FRONT)[:, 1:]
    bones = np.diff(path, axis=0)
    rest = dirs(bones)
    lengths = np.linalg.norm(bones, axis=1)
    y, z, toe, pas = step(clip, t, rear, side)
    foot = path[3] + [y, z]
    joint = foot - vec(radians(pas), lengths[2])
    angle = radians(0 if rear else spine + thorax)
    org = (
        path[0] + [hips, 0]
        if rear
        else ax["back"][1:]
        + [0.5 * (hips + chest), 0]
        + rot(radians(spine)) @ (ax["chest"][1:] - ax["back"][1:] + [0.5 * (chest - hips), 0])
        + rot(angle) @ (path[0] - ax["chest"][1:])
    )
    move = np.array([0.0, 0.0])
    if clip in GAIT:
        move[1] = (z + (116 if rear else 4)) * (0.054 if rear else 0.205)
    # Glide over the ribs when necessary, keep the elbow/knee flexed.
    a = joint - org - move
    length = np.linalg.norm(a)
    soft = 14 if clip in GAIT else 0.001
    extra = length - (lengths[0] + lengths[1] - 4.0)
    move += a / length * 0.5 * (extra + hypot(extra, soft))
    base = org + move
    d = joint - base
    length = np.linalg.norm(d)
    spread = acos(
        np.clip(
            (length**2 + lengths[0] ** 2 - lengths[1] ** 2) / (2 * length * lengths[0]), -1.0, 1.0
        )
    )
    first = dirs(d) + (-spread if rear else spread)
    elbow = base + vec(first, lengths[0])
    pts = np.array([base, elbow, joint, foot])
    assert np.allclose(np.linalg.norm(np.diff(pts, axis=0), axis=1), lengths)
    glob = np.r_[rest - dirs(np.diff(pts, axis=0)), radians(toe)]
    return np.degrees(np.diff(glob, prepend=angle)), rot(-angle) @ move, pts


def sleeve(clip, t, side, pts, angles):
    # Skin-only upper arm control glides over the trunk. The IK chain still
    # controls the carpus, but the chest doesn't have to follow a rigid humerus.
    a, b, spine, chest = posture(clip, t)
    elbow = dog.FRONT[1][1:]
    delta = pts[1] - elbow - [b, 0]
    if clip not in GAIT:
        return angles[0], delta
    return angles[0] * 0.27, delta * np.array([0.13, 0.20])


def blink_at(clip, i):
    centers = {"Idle": [67, 223], "Listen": [29, 155], "Howl": [42, 261]}.get(clip, [])
    short = max((ease((i - c + 5) / 4.5) * ease((c + 7 - i) / 6.0) for c in centers), default=0.0)
    return max(short, pulse(i, 61, 76, 221, 246) if clip == "Howl" else 0.0)


def gesture(clip, i, rig, face, ears):
    t = i / FRAMES[clip]
    u = tau * t
    m = {}
    shift = {}
    walk = clip in GAIT
    a, b, spine, chest = posture(clip, t)
    shift["hips"] = [0, a, 0]
    shift["back"] = shift["chest"] = [0, (b - a) * 0.5, 0]
    m["back"] = (spine, 0, 0)
    m["chest"] = (chest, 0, 0)
    for rear, names in [(False, dog.FORE), (True, dog.HIND)]:
        for side, s in dog.SIDES:
            angles, delta, pts = solve(clip, t, rear, side)
            shift[names[0] + side] = np.r_[0, delta]
            for name, ang in zip(names, angles):
                m[name + side] = (ang, 0.0, 0.0)
            if not rear:
                ang, travel = sleeve(clip, t, side, pts, angles)
                m["sleeve" + side] = (ang, 0.0, 0.0)
                shift["sleeve" + side] = np.r_[0, travel]
            else:
                delta = pts[1] - dog.REAR[1][1:] - [a, 0]
                m["ham" + side] = (0.37 * angles[0], 0.0, 0.0)
                shift["ham" + side] = np.r_[0, delta * [0.24, 0.38]]
    alert = (
        pulse(t, 0.074, 0.208, 0.445, 0.59) - 0.72 * pulse(t, 0.486, 0.622, 0.745, 0.95)
        if clip == "Listen"
        else 0.0
    )
    lift = howl(t) if clip == "Howl" else 0.0
    if walk:
        pace = 1.0 if clip == "Walk" else 1.4
        m["neck"] = (-12 * pace + 2.2 * sin(2 * u), 1.6 * sin(u), -0.6 * sin(u))
        m["head"] = (9 * pace - 1.65 * sin(2 * u - 0.7), -1.2 * sin(u), 0.85 * cos(u))
    elif clip == "Howl":
        breath = pulse(t, 0.125, 0.247, 0.718, 0.881)
        m["neck"] = (28 * lift - 3 * pulse(t, 0.02, 0.06, 0.09, 0.15), 1.5 * lift, 0.0)
        m["head"] = (32 * lift + 2 * breath, 1.2 * lift, -1.5 * lift)
        m["jaw"] = (-21 * breath * (1 + 0.067 * sin(4 * u) + 0.027 * cos(9 * u)), 0.0, 0.0)
    else:
        look = 0.65 * sin(u) + 0.3 * sin(2 * u)
        m["neck"] = (1.6 * sin(2 * u), 4 * look + 9 * alert, 1.2 * sin(u) + 2 * alert)
        m["head"] = (
            1.7 * sin(2 * u + 0.37) + 4 * abs(alert),
            5.4 * look + 14 * alert,
            1.8 * sin(u - 0.24) - 10 * alert,
        )
    r, delta = face.expression(blink_at(clip, i))
    m.update(r)
    shift.update(delta)
    for side, s in dog.SIDES:
        flick = (
            pulse(t, 0.50 + s * 0.19, 0.54 + s * 0.19, 0.55 + s * 0.19, 0.61 + s * 0.19)
            if not walk
            else 0.0
        )
        perk = sin(2 * u + 0.64 * s) if walk else 0.32 * sin(3 * u + s)
        m["ear" + side] = (
            1.0 + 9 * flick + 1.6 * perk + 17 * lift - 5 * abs(alert),
            -s * (8 * flick + 2 * perk) + 12 * alert,
            -s * (1 + 8 * flick + perk + 8 * lift - 3 * s * alert),
        )
        if "tip" + side in rig:
            m["tip" + side] = (4 * perk + 7 * flick, 0, -s * 3 * perk)
    freq = 1 if walk or clip == "Howl" else 2
    wag = {
        "Idle": 0.48,
        "Listen": 0.53 + 0.25 * abs(alert),
        "Howl": 0.35,
        "Walk": 0.7,
        "Trot": 0.51,
    }[clip]
    for j in range(8):
        w = freq * u - j * 0.43
        gain = 1 if j else 2.6
        trail = {"Walk": 30.0, "Trot": 38.0}.get(clip, 2.0 + 6.0 * abs(alert) + 4.0 * lift)
        drag = [0.65, 0.34, 0.14, 0.02, -0.04, -0.07, -0.08, -0.08][j]
        m[f"tail{j}"] = (
            -drag * trail + gain * (0.81 if walk else 0.48) * cos(2 * w + 0.3),
            gain * 1.6 * wag * sin(w),
            gain * 2.5 * wag * sin(w - 0.85),
        )
    return m, shift


def animate(rig, face, ears):
    result = {}
    bind = np.array([p - (rig[parent][1] if parent else 0) for parent, p in rig.values()])
    for clip, frames in FRAMES.items():
        r = []
        sh = []
        for i in range(frames):
            m, move = gesture(clip, i, rig, face, ears)
            assert not (set(m) | set(move)) - set(rig), (set(m) | set(move)) - set(rig)
            q = Rotation.from_euler(
                "xyz", [m.get(k, [0, 0, 0]) for k in rig], degrees=True
            ).as_quat()
            if r:
                q[(q * r[-1]).sum(1) < 0] *= -1
            r.append(q)
            sh.append((bind + np.array([move.get(k, [0, 0, 0]) for k in rig])) * 0.001)
        result[clip] = np.array(r + r[:1]), np.array(sh + sh[:1])
    return result
