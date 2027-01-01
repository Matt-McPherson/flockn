"""Render a matched, looping master/game comparison from two FlockN parrot GLBs."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from preview import render

from flockn.gltf_io import Model, Rays


def timeline():
    # Shorten the idle and slow the wingbeats for inspection. Use actual keys.
    for key in range(0, 120, 5):
        yield "Perch", key, 0.0
    for key in range(0, 21, 2):
        yield "Launch", key, min(1.0, key / 10)
    for _ in range(3):
        for key in range(1, 10, 2):
            yield "Fly", key, 1.0
    for key in range(1, 21, 2):
        yield "Land", key, min(1.0, (21 - key) / 9)


def compare(master, game):
    a, b = master.clips(), game.clips()
    if game.doc["asset"].get("extras", {}).get("sourceSha256") != master.sha:
        raise ValueError("Use a master and game parrot from the same build and color.")
    if master.bones != game.bones or not np.array_equal(master.ib, game.ib):
        raise ValueError("The two skeletons do not match.")
    if a.keys() != b.keys() or not all(np.array_equal(v, b[k]) for k, v in a.items()):
        raise ValueError("The animation tracks do not match.")

    width, height = 460, 400
    font = ImageFont.load_default(size=21)
    frames = []
    with Rays() as rays:
        for clip, key, spread in timeline():
            canvas = Image.new("RGB", (2 * width + 4, height + 46), "#0b1822")
            draw = ImageDraw.Draw(canvas)
            for col, model in enumerate((master, game)):
                x = col * (width + 4)
                label, color = ("GAME", "#ffcc86") if col else ("MASTER", "#dcf0ff")
                draw.text(
                    (x + width // 2, 23),
                    f"{label}   /   {model.faces:,} triangles",
                    font=font,
                    anchor="mm",
                    fill=color,
                )
                image, _, _ = render(
                    rays,
                    model,
                    a[clip][key],
                    (-0.57, 0.44, -0.78),
                    (0, 160 + 45 * spread, 0),
                    535 + 495 * spread,
                    width,
                    height,
                    True,
                )
                canvas.paste(image, (x, 46))
            frames.append(canvas)
    # A common palette keeps the backdrop and feather colors stable across frames.
    samples = Image.new("RGB", (232, 112 * len(frames)))
    for i, frame in enumerate(frames):
        samples.paste(frame.resize((232, 112)), (0, 112 * i))
    palette = samples.quantize(colors=256)
    return [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in frames]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("master", type=Path)
    parser.add_argument("game", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new GIF output path.")
    frames = compare(Model(args.master), Model(args.game))
    with args.output.open("xb") as out:
        frames[0].save(out, "GIF", save_all=True, append_images=frames[1:], duration=80, loop=0)


if __name__ == "__main__":
    main()
