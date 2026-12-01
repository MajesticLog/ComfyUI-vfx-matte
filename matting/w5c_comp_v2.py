r"""Comp W5C v2 « plaque par défaut » : la plaque partout, le généré seulement là où c'est justifié.

Pixels générés :
  - alpha des FX (Alpha Gen) : tentacules, ruissellement, gerbes, anneau d'écume, reflets, bateau en vol ;
  - ZONE D'EAU (masque fixe doux, ellipse au pied des tentacules) : eau générée étalonnée ;
  - ZONE BATEAU (masque fixe à la place du vrai bateau) : plaque jusqu'à BOAT_KEEP, puis fondu vers le
    rendu jusqu'à BOAT_GONE (le vrai bateau est projeté par les tentacules).
Protections :
  - CARGOS (bande horizontale fixe pleine largeur) : la brume (alpha faible) y est retirée, les éléments opaques qui passent devant
    (tentacules, bateau) sont gardés : alpha' = alpha * smoothstep(CARGO_LO, CARGO_HI, alpha) dans la zone ;
  - BATEAU avant BOAT_KEEP : alpha retiré sur le vrai bateau (il reste natif).

Calcul : final = G * étalonné + (1 - G) * (fx + (1 - alpha') * plaque),
         fx = clip(étalonné - (1 - alpha') * plaque, 0, alpha'),   G = max(zone eau, zone bateau(t)).

Sorties (data/composed/W5C_v2/) : fx/ (RGBA EXR), masks/ (EXR R = zone eau, G = zone bateau, B = cargos),
preview/ + preview.mp4 + compare.mp4. L'aperçu sert à juger ; le comp final se fait dans Nuke.

Usage : .venv\Scripts\python.exe matting\w5c_comp_v2.py [--frames 1,54,80] [--matte png|mp4]
"""

import argparse
import subprocess
import sys
from pathlib import Path

import av
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w5c_layers as L  # noqa: E402  (fonctions communes : couleurs, courbe, EXR)

OUT = L.ROOT / "data" / "composed" / "W5C_v2"
MATTE_PNG = Path(r"D:\ComfyUI\output\MATTE\W5C_alphagen_png")
H, W = 1920, 1088

# Géométrie relevée sur la plaque (img 1) et l'emprise du matte — voir CARNET
CARGO_BAND = (985, 1100)   # bande horizontale pleine largeur : superstructures des cargos -> ligne de flottaison
CARGO_FEATHER = 35         # fondu vertical (pas de bord vertical : les boîtes v1 découpaient les embruns)
CARGO_LO, CARGO_HI = 0.60, 0.85
WATER_ELLIPSE = (430, 1225, 340, 115)   # centre x, y, rayons x, y
WATER_FEATHER = 45
BOAT_BOX = (402, 1092, 645, 1258)
BOAT_FEATHER = 14
BOAT_KEEP, BOAT_GONE = 44, 50


def soft_box(x0, y0, x1, y1, f):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dx = np.maximum(np.maximum(x0 - xx, xx - x1), 0)
    dy = np.maximum(np.maximum(y0 - yy, yy - y1), 0)
    return np.clip(1 - np.hypot(dx, dy) / f, 0, 1)


def soft_ellipse(cx, cy, rx, ry, f):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.hypot((xx - cx) / rx, (yy - cy) / ry)          # 1 sur le bord
    d = (r - 1) * min(rx, ry)                               # distance approx. au bord, en px
    return np.clip(0.5 - d / (2 * f), 0, 1)                 # fondu de 2f centré sur le bord


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def load_mattes(kind):
    if kind == "png":
        files = sorted(MATTE_PNG.glob("matte_*.png"))
        assert len(files) == L.N, f"{len(files)} PNG trouvés dans {MATTE_PNG}"
        out = []
        for f in files:
            fr = next(av.open(str(f)).decode(video=0))
            out.append(fr.to_ndarray(format="gray16le").astype(np.float32) / 65535)
        return out
    return L.load_mattes()


def boat_weight(i):
    """0 = vrai bateau (plaque), 1 = zone rendue (bateau parti)."""
    return float(np.clip((i - BOAT_KEEP) / (BOAT_GONE - BOAT_KEEP), 0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames")
    ap.add_argument("--matte", choices=["png", "mp4"], default="png")
    args = ap.parse_args()
    todo = [int(x) for x in args.frames.split(",")] if args.frames else list(range(1, L.N + 1))
    for d in ("fx", "masks", "preview"):
        (OUT / d).mkdir(parents=True, exist_ok=True)

    mattes = load_mattes(args.matte)
    lut_in, lut_out, n = L.fit_lut(mattes)
    print(f"matte : {args.matte} | courbe : {n} pixels appariés")

    cargo = soft_box(-10 ** 6, CARGO_BAND[0], 10 ** 6, CARGO_BAND[1], CARGO_FEATHER)
    water = soft_ellipse(*WATER_ELLIPSE, WATER_FEATHER)
    boat = soft_box(*BOAT_BOX, BOAT_FEATHER)
    Image.fromarray((np.stack([water, boat, cargo], -1) * 255).astype(np.uint8)).save(OUT / "masks" / "masks_rgb.png")

    for i in todo:
        a = L.clean_alpha(mattes[i - 1])
        a = a * (1 - cargo * (1 - smoothstep(CARGO_LO, CARGO_HI, a)))   # brume retirée sur les cargos
        bw = boat_weight(i)
        a = a * (1 - boat * (1 - bw))                                     # vrai bateau protégé avant le lancer
        G = np.maximum(water, boat * bw)[..., None]
        g, p = L.load_rgb(str(L.GEN).format(i)), L.load_rgb(str(L.PLATE).format(i))
        gg = L.apply_lut(g, (lut_in, lut_out))
        A = a[..., None]
        fx = np.minimum(np.clip(gg - (1 - A) * p, 0, None), A)
        final = G * gg + (1 - G) * (fx + (1 - A) * p)
        L.write_exr(OUT / "fx" / f"fx.{i:04d}.exr", np.concatenate([fx, A], 2), "RGBA")
        L.write_exr(OUT / "masks" / f"masks.{i:04d}.exr", np.stack([water, boat * bw, cargo], -1), "RGB")
        Image.fromarray(L.to8(final)).save(OUT / "preview" / f"prev.{i:04d}.png")
        Image.fromarray(np.concatenate([L.to8(g), L.to8(p), L.to8(final)], 1)).save(OUT / "preview" / f"cmp.{i:04d}.png")
        print(f"img {i:3d} ok")

    if len(todo) == L.N:
        for name, pat in (("preview.mp4", "prev.%04d.png"), ("compare.mp4", "cmp.%04d.png")):
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-framerate", "24",
                            "-start_number", "1", "-i", str(OUT / "preview" / pat), "-c:v", "libx264",
                            "-crf", "16", "-pix_fmt", "yuv420p", str(OUT / name)], check=True)
    print("ok ->", OUT)


if __name__ == "__main__":
    main()
