import numpy as np
import xatlas

from flockn.transfer import tangents


def density(k, big):
    if k.startswith("eye"):
        return 9.5 if big else 3.15
    if big and k.startswith(("head_cranium", "jaw_mandible")):
        return 4.9
    if k.startswith(("head", "jaw", "horn_", "lid")):
        return 2.9 if big else 1.58
    if k.endswith("_sail"):
        return 0.78 if big else 0.93
    if k.startswith("wing"):
        return 0.70 if big else 0.95
    if k.startswith("spike"):
        return 0.9
    if k == "core":
        return 1.5 if big else 1.29
    if k.endswith(("paws", "claws")):
        return 1.28
    return 1.38 if big else 1.14


def unwrap(parts, big, res):
    a = xatlas.Atlas()
    pack = xatlas.PackOptions()
    chart = xatlas.ChartOptions()
    pack.padding = max(3, res // 350)
    pack.resolution = res
    pack.bilinear = True
    for k, q in parts.items():
        p = q["p"]
        f = q["f"]
        mapped = np.arange(len(p))
        if big and k == "core":
            # Unwrap the neck separately so it can receive more pixels at a
            # fixed total texture budget. Rejoin the normals across this cut.
            labels = np.where(np.arange(len(f)) < 8 * 32, 0, 1)
            labels[-32::2] = 0
            labels[(np.arange(len(f)) >= 19 * 32) & (np.arange(len(f)) < len(f) - 32)] = 2
            labels[-31::2] = 2
            pair, ix = np.unique(
                np.stack((np.repeat(labels, 3), f.ravel()), axis=1), axis=0, return_inverse=True
            )
            mapped = pair[:, 1]
            f = ix.reshape(-1, 3)
            p = (
                p[mapped] * np.array([2.9, 1.05, 0.64])[pair[:, 0], None]
                + np.array([0.0, 0.0, 24000.0]) * pair[:, 0, None]
            )
        q["mapped"] = mapped
        a.add_mesh((p * density(k, big)).astype("f"), f.astype("u4"))
    a.generate(chart, pack)
    print("unwrap", res, a.width, a.height, a.atlas_count, a.chart_count, a.utilization, flush=True)
    assert a.atlas_count == 1
    for idx, (k, q) in enumerate(parts.items()):
        indices, f, uv = a[idx]
        uv = uv.astype(float)
        f = f.astype(int)
        indices = q.pop("mapped")[indices]
        assert np.array_equal(indices[f], q["f"])
        # Protect chart borders when mipping. Convert pixel centres exactly, even on the last row.
        uv = (uv * (res - 6) + 3) / res
        pa, pb, pc = uv[f].transpose(1, 0, 2)
        xx = pb - pa
        yy = pc - pa
        det = xx[:, 0] * yy[:, 1] - xx[:, 1] * yy[:, 0]
        assert abs(det).min() > 1e-14, (k, np.where(abs(det) < 1e-14))
        for key in ["p", "n", "j", "w"]:
            q[key] = q[key][indices]
        q["f"] = f
        q["uv"] = uv
        q["t"] = tangents(q["p"], q["n"], uv, f)
    print("split vertices", sum(len(q["p"]) for q in parts.values()), flush=True)
    return parts
