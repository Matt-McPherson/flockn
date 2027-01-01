"""Orthographic CPU ray-cast comparisons from the saved GLBs; not engine screenshots."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from flockn.gltf_io import Model, Rays, deform, frame, mix, sample, srgb, unit

PLATES = {
    "perch": ("Perch", 0, (-0.84, 0.13, -0.54), (0, 150, 0), 570),
    "glide": ("Glide", 0, (0, 1, -0.48), (0, 160, 0), 1120),
    "profile": ("Perch", 0, (-1.0, 0.1, 0), (0, 150, 0), 555),
    "portrait": ("Perch", 0, (-0.74, 0.13, -0.66), (0, 310, -68), 260),
    "grip": ("Perch", 0, (-0.40, -0.42, -0.82), (0, -7, 0), 195),
    "release": ("Launch", 6, (-0.40, -0.42, -0.82), (0, -7, 0), 195),
    "spread": ("Fly", 2, (-0.48, 0.32, -0.81), (0, 270, 0), 940),
    "flap": ("Fly", 7, (0.32, 0.38, -0.83), (0, 140, 0), 1040),
    "bank": ("Fly", 0, (-0.37, 0.68, -0.85), (0, 190, 0), 1070),
    "landing": ("Land", 12, (-0.53, 0.21, -0.82), (0, 185, 0), 950),
    "back": ("Perch", 0, (0.46, 0.27, 0.84), (0, 145, 0), 620),
    "overhead": ("Glide", 0, (0, 1, 0), (0, 160, 0), 1120),
    "belly": ("Glide", 0, (0, -1, -0.26), (0, 160, 0), 1120),
}


def render(cast, model, pose, camera, center, width, w, h, shade):
    eye = unit(camera)
    up = [0.0, 1.0, 0.0] if abs(eye[1]) < 0.999 else [0.0, 0.0, 1.0]
    right = unit(np.cross(up, eye))
    up = unit(np.cross(eye, right))
    y, x = np.mgrid[:h, :w]
    x = (x.ravel() + 0.5 - w / 2) / w
    y = (h / 2 - y.ravel() - 0.5) / w
    origin = np.array(center) + width * (x[:, None] * right + y[:, None] * up) + eye * 1800
    triangles = []
    ns = []
    ends = [0]
    for q in model.prims:
        p, n = deform(q, pose)
        triangles.append(p[q["f"]])
        ns.append(n)
        ends.append(ends[-1] + len(q["f"]))
    tri = np.concatenate(triangles)
    f, bary, dist = cast.cast(tri, origin, np.broadcast_to(-eye, origin.shape))
    mask = f >= 0
    point = origin[mask] - dist[mask, None] * eye
    hit = f[mask]
    b = bary[mask]
    norm = np.zeros_like(point)
    color = np.zeros_like(point)
    rough = np.zeros((len(point), 1))
    for i, q in enumerate(model.prims):
        take = (hit >= ends[i]) & (hit < ends[i + 1])
        p = q["f"][hit[take] - ends[i]]
        norm[take] = unit(mix(ns[i][p], b[take]))
        rgb = mix(q["c"][p], b[take])
        rough[take] = q["rough"]
        if q["tex"] is not None:
            rgb *= sample(q["tex"], mix(q["uv"][p], b[take]))
        if q["normal_tex"] is not None:
            r = np.einsum("ij,ijkl->ikl", q["w"], pose[q["j"], :3, :3])
            t = np.c_[unit(np.einsum("ijk,ik->ij", r, q["t"][:, :3])), q["t"][:, 3]]
            detail = sample(q["normal_tex"], mix(q["uv"][p], b[take]))
            axes = frame(norm[take], mix(t[p], b[take]))
            norm[take] = unit(sum(a * detail[:, j, None] for j, a in enumerate(axes)))
        color[take] = rgb
    # Identical linear lights and material response for all exported assets.
    mid = unit(0.65 * right + 0.97 * up + 0.89 * eye)
    rim = unit(-0.74 * right + 0.66 * up - 0.9 * eye)
    light = np.maximum(norm @ mid, 0.0)[:, None]
    if shade:
        occ, _, _ = cast.cast(
            tri, point + eye * 0.38 + mid * 0.14, np.broadcast_to(mid, point.shape)
        )
        light[occ >= 0] *= 0.21
    illum = (
        0.48
        + 0.09 * (norm @ up)[:, None]
        + 0.79 * light
        + 0.41 * np.maximum(norm @ rim, 0.0)[:, None]
    )
    spec = np.maximum(norm @ unit(eye + mid), 0.0)[:, None] ** (11 + 125 * (1 - rough))
    rgb = color * illum + spec * 0.10 * (1.0 - rough) ** 2
    rad = np.exp(-6 * (x * x + y * y))[:, None]
    image = np.array([0.006, 0.016, 0.030]) + rad * [0.049, 0.087, 0.105]
    image[mask] = rgb
    return Image.fromarray(srgb(image.reshape(h, w, 3))), mask.reshape(h, w), color


def main():
    parser = argparse.ArgumentParser(
        description="Render a lineup of exported parrots with matching lights."
    )
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    width, height = 360, 448
    sheet = Image.new("RGB", (4 * width + 12, height), "#0c1c26")
    with Rays() as rays:
        for i, skin in enumerate(["green", "scarlet", "teal", "gold"]):
            bird = Model(args.directory / f"{skin}.glb")
            clip, f, eye, target, _ = PLATES["perch"]
            image, _, _ = render(
                rays, bird, bird.clips()[clip][f], eye, target, 452, width * 2, height * 2, True
            )
            sheet.paste(
                image.resize((width, height), Image.Resampling.LANCZOS), (i * (width + 4), 0)
            )
    sheet.save(args.output, quality=94, subsampling=0)


if __name__ == "__main__":
    main()
