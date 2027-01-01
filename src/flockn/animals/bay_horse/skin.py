"""Test the final exported GLB, including the full-size material chart seams."""

import json

import numpy as np
import trimesh
from model import portrait as g
from model.audit import intersections

from flockn.gltf_io import Model, deform


def check(folder, tier):
    m = Model(folder / ("BayHorse" + tier + ".glb"), load_textures=False)
    info = json.loads((folder / ("BayHorse" + tier + ".json")).read_text())
    assert m.sha == info["sha256"]
    q = m.prims[[v["name"] for v in m.doc["materials"]].index("Bay face and nasal velvet")]
    f = q["f"]
    assert len(f) == info["sections"]["head"]["faces"]
    t = q["t"]
    uv = q["uv"][f]
    area = np.linalg.det(uv[:, 1:] - uv[:, :1])
    assert (t[f[:, 0], 3] * area > 0).all() and (np.abs((t[:, :3] * q["n"]).sum(1)) < 1e-5).all()
    assert (t[f, 3] == t[f[:, :1], 3]).all()
    pos, first, rev = np.unique(q["p"], axis=0, return_inverse=True, return_index=True)
    for key in ("n", "j", "w"):
        assert np.array_equal(q[key][first][rev], q[key]), key
    faces = rev[f]
    mesh = trimesh.Trimesh(pos, faces, process=False)
    assert mesh.is_watertight and mesh.is_volume and mesh.euler_number == 2 and mesh.body_count == 1
    print(
        tier,
        m.sha,
        "one closed head; identical weights and normals on",
        len(rev) - len(pos),
        "chart duplicates",
    )
    head = m.bones.index("head")
    nose = [m.bones.index("nostril" + s) for s in "RL"]
    assert set(q["j"][q["w"] > 0]) == {head, *nose}
    selected = ((pos - g.P) @ g.T > 105 * g.S)[faces].any(1)
    visible = faces[selected]
    fn = mesh.face_normals[selected]
    # Test actual skinned GLB poses. The gallop drives a larger excursion
    # than the idle. Remove only the rigid head motion before comparing.
    distances = []
    clips = m.clips()
    samples = 0
    for clip, keys in clips.items():
        for i, pose in enumerate(keys):
            tf = np.linalg.inv(pose[head]) @ pose
            shift = tf[nose, :3, 3]
            assert np.allclose(shift[0], shift[1] * [-1, 1, 1], atol=0.001)
            assert np.allclose(tf[nose, :3, :3], np.eye(3), atol=1e-6)
            samples += 1
            if clip != "Gallop" or i not in (0, 8, 16, 25):
                continue
            p = deform(q, tf)[0][first]
            a, b, c = p[visible].transpose(1, 0, 2)
            assert (np.einsum("ij,ij->i", np.cross(b - a, c - a), fn) > 0).all()
            pairs = intersections(p[visible])
            assert not len(pairs), (tier, clip, i, len(pairs))
            distances.append(np.ptp(p[visible, 0]))
            print(clip, i, "width %.2f mm; no muzzle flips or crossings" % distances[-1])
    assert (
        distances[0] < distances[1] < distances[2]
        and distances[0] < distances[3] < distances[2]
        and distances[2] - distances[0] > 7
    )
    print("Bilateral nostril controls checked at", samples, "poses")
