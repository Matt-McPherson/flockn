import hashlib
import json

import cage as body
import features
import numpy as np
import trimesh
from source import NAMES, adult, baby


def geometry(big, m, sections, raw, save=None):
    assembled, weights = body.assemble(big, raw)
    assembled.extend(features.parts(big, raw))
    assert len({p[0] for p in assembled}) == len(assembled)
    assert {s for *_, sources in assembled for s in sources} == set(sections)
    module = adult if big else baby
    rig = module.motion.bones()
    assert m.bones == list(rig)
    metadata = {
        "name": NAMES[big] + "Game",
        "seed": module.d.SEED,
        "unit_m": 0.001,
        "source": m.sha,
        "rig": m.bones,
    }
    out = {}
    plan = []
    for idx, (name, p, f, src) in enumerate(assembled):
        p = np.asarray(p, float)
        f = np.asarray(f, int)
        mat = sections[name][0]
        mesh = trimesh.Trimesh(p, f, process=False)
        assert (
            mesh.is_winding_consistent and mesh.area_faces.min() > 1e-7 and np.isfinite(p).all()
        ), name
        assert name.endswith("_sail") or mesh.is_volume, name
        j, w = body.influences(big, rig, name, p, weights)
        assert np.isfinite(w).all() and np.allclose(w.sum(1), 1) and w.min() >= 0
        sha = hashlib.sha256(
            b"".join(np.ascontiguousarray(a).tobytes() for a in [p, f, j, w])
        ).hexdigest()
        params = dict(name=name, material=mat, source=src, digest=sha, triangles=len(f))
        pivot = mesh.bounds.mean(0)
        plan.append(dict(parameters=params, position=pivot.tolist(), bounds=mesh.bounds.tolist()))
        out[name] = dict(p=p, n=np.array(mesh.vertex_normals), j=j, w=w, f=f, src=src, mat=mat)
    if save:
        save.write_text(json.dumps(dict(metadata=metadata, blocks=plan), indent=2))
    return out
