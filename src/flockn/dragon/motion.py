"""In-place performance for Emberling. All joints are built in bind space."""

from math import cos, pi, sin, tau

import numpy as np
from scipy.spatial.transform import Rotation

from . import body as d
from . import face

FPS = 30
CLIPS = {"Curious": 120, "Chirp": 60, "Fly": 30, "Glide": 90}
RAILS = [13, 15, 17, 19, 21, 23, 25, 27]


def portrait(p):
    return face.HEAD + (p - face.HEAD) * 1.115


def eyelid():
    # The eye is a section of a sphere; rotate a fitted, rolled lid just outside it.
    origin = face.SOCKET - 31.1 * face.OPTIC
    rows = []
    colors = []
    for x in np.linspace(-27.4, 27.4, 21):
        points = []
        pigment = []
        rim = [
            (0.54, 40.45, "11292e"),
            (0.552, 41.0, "132e33"),
            (0.595, 41.15, "1f4e4b"),
            (0.70, 41.0, "2b6763"),
            (0.84, 41.0, "30706b"),
            (0.98, 41.0, "2c6862"),
            (1.12, 41.0, "235856"),
            (1.26, 41.0, "194044"),
            (1.40, 41.0, "194044"),
            (1.54, 41.0, "194044"),
            (1.68, 41.0, "194044"),
        ]
        for t, r, c in rim + [(angle, 39.35, "152f35") for angle, _, _ in reversed(rim)]:
            angle = t - 0.065 * x / 26
            points.append(
                origin
                + x * face.U
                + np.sqrt(r * r - x * x) * (face.OPTIC * cos(angle) + face.V * sin(angle))
            )
            pigment.append(d.col(c))
        rows.append(points)
        colors.append(pigment)
    # Bridge the thin rims across the thickness, not across the curved center.
    faces = []
    n = len(points)
    from flockn.anatomy import bridge

    for i in range(len(rows) - 1):
        faces.extend(bridge(i * n, (i + 1) * n, n))
    for offset in [0, (len(rows) - 1) * n]:
        for i in range(len(rim) - 1):
            a, b, c, e = i, i + 1, n - 2 - i, n - 1 - i
            faces.extend(
                [(offset + a, offset + b, offset + c), (offset + a, offset + c, offset + e)]
                if offset
                else [(c, b, a), (e, c, a)]
            )
    lid = face.skin(portrait(np.vstack(rows)), faces, np.vstack(colors))
    # Hard crease at the ends of the thin shell so the buried cap cannot soften the lid.
    caps = lid[(len(rows) - 1) * n * 2 :]
    a, b, c = caps[:, :, :3].transpose(1, 0, 2)
    caps[:, :, 3:6] = d.unit(np.cross(b - a, c - a))[:, None, :]
    return lid


def bones():
    b = {}

    def add(name, parent, o):
        b[name] = (parent, np.array(o, float))

    add("root", None, [0, 0, 0])
    add("hips", "root", d.TABLE[13, :3])
    add("chest", "hips", d.TABLE[9, :3])
    add("throat", "chest", d.TABLE[6, :3])
    add("neck", "throat", d.TABLE[4, :3])
    add("head", "neck", face.HEAD)
    add("jaw", "head", portrait(face.JAW))
    prev = "hips"
    for i, k in enumerate(RAILS[1:]):
        key = f"tail{i}"
        add(key, prev, d.TABLE[k, :3])
        prev = key
    for side, s in d.SIDE:

        def put(name, parent, o, side=side, s=s):
            add(name + side, parent, np.array(o) * [s, 1, 1])

        put("lid", "head", portrait(face.SOCKET - 31.1 * face.OPTIC))
        for fore, upper, elbow, paw in [
            ("fore", [71, 172, -125], [93, 91, -82], [98, 31, -134]),
            ("rear", [71, 158, 130], [84, 82, 145], [87, 31, 192]),
        ]:
            put(fore, "chest" if fore == "fore" else "hips", upper)
            put(fore + "B", fore + side, elbow)
            put(fore + "Paw", fore + "B" + side, paw)
        put("arm", "chest", d.SHOULDER)
        put("elbow", "arm" + side, d.ELBOW)
        put("wrist", "elbow" + side, d.WRIST)
        for i in range(4):
            put(f"digit{i}", "wrist" + side, d.WRIST)
    return b


def gesture(clip, u):
    t = tau * u
    air = clip in ("Fly", "Glide")
    fly = clip == "Fly"
    sing = clip == "Chirp"
    flutter = sin(2 * t)
    still = not air
    breath = sin(2 * t) * 0.88 + 0.12 * sin(t)
    # No foot drift while watching the viewer. The short chirp is two syllables.
    chirp = sin(pi * u) ** 2 * (0.35 + 0.65 * max(0, cos(2 * t + 0.35)) ** 2) if sing else 0
    m = {}
    move = {}
    if still:
        look = 1.0 - cos(t)
        m["throat"] = (2 * breath + 7 * chirp, 2 * sin(t), 0)
        m["neck"] = (1.4 * breath + 4 * chirp, 3.0 * sin(t), 1.4 * look)
        m["head"] = (
            4 - 2 * breath + 5 * chirp + 1.5 * look,
            9.8 * sin(t) + 2.2 * flutter,
            6.8 * look - 5 * chirp,
        )
        m["jaw"] = (-17 * chirp - 0.8 * look, 0, 0)
        move["chest"] = [0, 2.9 * breath, 0]
    else:
        m["throat"] = (-19, 0, 0)
        m["neck"] = (-12, 0, 0)
        m["head"] = (31 + 2 * sin(2 * t), 5 * sin(t), -4 * sin(t))
        m["jaw"] = (-1, 0, 0)
        move["hips"] = [0, 52 + (-18 * cos(2 * t) if fly else 8 * sin(t)), 0]
        m["hips"] = (2.4 * flutter if fly else 0, 0, 4 * sin(t))
    for i, k in enumerate(RAILS[1:]):
        x = (
            ((-11 if i == 0 else 2.5) + 1.7 * sin(t * 2 - 0.54 * i))
            if air
            else 1.05 * sin(t - 0.61 * i)
        )
        m["tail" + str(i)] = (
            x,
            (2.0 if air else 0.0) + (2.4 + i * 0.28) * sin(t - 0.64 * i),
            2.1 * sin(t - 0.2 * i),
        )
    for side, s in d.SIDE:
        blink = {"Curious": (43, 103), "Chirp": (25,), "Fly": (), "Glide": (56,)}[clip]
        amount = max(
            [
                0.0,
                *[
                    np.interp(u * CLIPS[clip] - f, [-3, -1, 0, 1, 4], [0, 0.79, 1, 0.94, 0])
                    for f in blink
                ],
            ]
        )
        m["lid" + side] = Rotation.from_rotvec(face.U * [1, 1, s] * 0.955 * amount).as_euler(
            "xyz", degrees=True
        )
        if still:
            # Translate the shoulder anchor in parent space to keep the paws planted.
            move["fore" + side] = [0, -2.9 * breath, 0]
            stretch = chirp * 7 + 1.35 * breath
            m["arm" + side] = (0, s * (-23 + stretch * 0.4), s * (2 + stretch))
            m["elbow" + side] = (0, -s * (10 + 0.3 * stretch), s * stretch * 0.14)
            m["wrist" + side] = (-0.4 * stretch, s * (-6 + stretch * 0.3), s * (-4 + 0.1 * stretch))
        else:
            beat = sin(2 * t) if fly else 0.062 * sin(t)
            lag = sin(2 * t - 0.67) if fly else 0.075 * sin(t - 0.5)
            # Roll around the body axis to flap, pitch around the span to feather.
            # A little lag puts the wrist behind the shoulder on reversals.
            pitch = cos(2 * t - 0.32) if fly else 0.08 * cos(t)
            m["arm" + side] = (-2 * pitch, s * (-3 + 2 * beat), s * (25 * beat))
            m["elbow" + side] = (-1.5 * pitch, -s * 2 * lag, s * (-3 + 6 * lag))
            m["wrist" + side] = (6 * pitch, s * (3 + 2 * beat), s * (2 + 9 * (lag - beat)))
            for i in range(4):
                m[f"digit{i}" + side] = (
                    (i - 1.5) * 1.5 * pitch,
                    s * (i - 2) * lag,
                    s * (1.7 - 0.45 * i) * lag,
                )
            # Sweep front elbows back, tuck the paws under the sternum, stream rear toes aft.
            m["fore" + side] = (-39 + 2 * beat, 0, s * 9)
            m["foreB" + side] = (14, 0, 0)
            m["forePaw" + side] = (-27 - 3 * lag, 0, 0)
            m["rear" + side] = (-43 + 3 * beat, 0, s * 7)
            m["rearB" + side] = (-15, 0, 0)
            m["rearPaw" + side] = (-31 - 3 * lag, 0, 0)
    return m, move


def animate(rig):
    actions = {}
    for clip, frames in CLIPS.items():
        rots = []
        offsets = []
        for i in range(frames):
            m, move = gesture(clip, i / frames)
            q = Rotation.from_euler(
                "xyz", [m.get(k, [0, 0, 0]) for k in rig], degrees=True
            ).as_quat()
            if rots:
                q[(q * rots[-1]).sum(1) < 0] *= -1
            rots.append(q)
            offsets.append(
                [
                    (o - (rig[parent][1] if parent else 0.0) + move.get(k, 0.0)) * 0.001
                    for k, (parent, o) in rig.items()
                ]
            )
        actions[clip] = np.array(rots + rots[:1]), np.array(offsets + offsets[:1])
    return actions
