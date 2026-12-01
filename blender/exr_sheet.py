r"""Planche de contrôle d'un EXR multicouche Blender (multi-parties) : une vignette par view layer.

Chaque calque Combined (RGBA prémultiplié, linéaire) est posé sur un gris 18 % et converti en sRGB ;
sous chaque vignette, l'alpha seul. Imprime la couverture d'alpha par calque.

Usage : .venv\Scripts\python.exe blender\exr_sheet.py FICHIER.exr [--out planche.png]
"""

import argparse
from pathlib import Path

import numpy as np
import OpenEXR
from PIL import Image, ImageDraw


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def combined_layers(path):
    out = {}
    for part in OpenEXR.File(str(path)).parts:
        for name, ch in part.channels.items():
            if name.endswith(".Combined"):
                out[name[: -len(".Combined")]] = ch.pixels.astype(np.float32)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exr")
    ap.add_argument("--out")
    a = ap.parse_args()
    layers = combined_layers(a.exr)
    tiles = []
    for name, rgba in layers.items():
        al = rgba[..., 3:4]
        top = srgb(rgba[..., :3] + (1 - al) * 0.18)
        bot = np.repeat(al, 3, 2)
        tile = Image.fromarray((np.concatenate([top, bot], 0) * 255).astype(np.uint8))
        ImageDraw.Draw(tile).text((8, 8), name, fill=(255, 255, 0))
        tiles.append(tile)
        print(f"{name:10s} alpha > 0.01 : {(al > 0.01).mean() * 100:5.1f} %   max RGB {rgba[..., :3].max():.2f}")
    w, h = tiles[0].size
    sheet = Image.new("RGB", (w * len(tiles), h))
    for k, t in enumerate(tiles):
        sheet.paste(t, (k * w, 0))
    scale = min(1.0, 2400 / sheet.width)
    sheet = sheet.resize((round(sheet.width * scale), round(sheet.height * scale)), Image.LANCZOS)
    out = a.out or str(Path(a.exr).with_suffix("")) + "_sheet.png"
    sheet.save(out)
    print("planche ->", out)


if __name__ == "__main__":
    main()
