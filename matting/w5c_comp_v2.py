r"""Comp W5C v2 « plaque par défaut » : la plaque partout, le généré seulement là où c'est justifié.

Pixels générés :
  - alpha des FX (Alpha Gen) : tentacules, ruissellement, gerbes, anneau d'écume, reflets, bateau en vol ;
  - ZONE D'EAU (masque fixe doux, ellipse au pied des tentacules) : eau générée étalonnée ;
  - ZONE BATEAU (masque fixe à la place du vrai bateau) : plaque jusqu'à BOAT_KEEP, puis fondu vers le
    rendu jusqu'à BOAT_GONE (le vrai bateau est projeté par les tentacules).
Nettoyage :
  - PLANCHER STATIQUE (ciel + bande du fond, hors zone d'eau) : ce qui ne bouge pas dans le matte (brume du
    fond, panache immobile, liseré du haut) est retiré comme une couche de voile, alpha' = (alpha - f)/(1 - f),
    f = minimum glissant sur ±12 images, lissé ; sans toucher aux planchers élevés (éléments opaques immobiles).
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
from config import COMFY_OUTPUT  # noqa: E402

OUT = L.ROOT / "data" / "composed" / "W5C_v2"
MATTE_PNG = COMFY_OUTPUT / "MATTE" / "W5C_alphagen_png"
H, W = 1920, 1088

# Géométrie relevée sur la plaque (img 1) et l'emprise du matte 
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


STATIC_WIN = 12            # demi-fenêtre temporelle (images) du « plancher statique »
STATIC_DS = 4              # sous-échantillonnage pour le calcul (le plancher est basse fréquence)
STATIC_LO, STATIC_HI = 0.45, 0.65   # au-delà, le plancher est un élément opaque immobile : on n'y touche pas
STATIC_Y0, STATIC_Y1 = 1150, 1200   # zone traitée : ciel + bande du fond (fondu entre Y0 et Y1)


def box_blur(x, r):
    """Moyenne sur une fenêtre (2r+1)², bords répliqués (cumuls séparables)."""
    for ax in (0, 1):
        pad = [(0, 0), (0, 0)]; pad[ax] = (r + 1, r)
        c = np.cumsum(np.pad(x, pad, mode="edge"), axis=ax)
        x = (np.take(c, range(2 * r + 1, c.shape[ax]), axis=ax) - np.take(c, range(0, c.shape[ax] - 2 * r - 1), axis=ax)) / (2 * r + 1)
    return x.astype(np.float32)


def static_floor(mattes):
    """Plancher statique de l'alpha : minimum glissant sur ±STATIC_WIN images, à basse résolution, lissé.
    Ce qui ne bouge pas (brume du fond, panache immobile, liseré du haut) ; les gerbes et tentacules, qui
    bougent, n'y contribuent pas."""
    h, w = H // STATIC_DS, W // STATIC_DS
    small = np.stack([m.reshape(h, STATIC_DS, w, STATIC_DS).mean(axis=(1, 3)) for m in mattes])
    floors = []
    for t in range(len(small)):
        f = small[max(0, t - STATIC_WIN): t + STATIC_WIN + 1].min(axis=0)
        f = box_blur(f, 3)
        floors.append(np.asarray(Image.fromarray(f).resize((W, H), Image.BILINEAR), dtype=np.float32))
    return floors


def remove_static(a, floor, zone):
    """Retire le plancher comme une couche de voile : alpha_objet = (alpha - f) / (1 - f)."""
    f = floor * (1 - smoothstep(STATIC_LO, STATIC_HI, floor)) * zone
    return np.clip((a - f) / np.maximum(1 - f, 1e-3), 0, 1)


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

    floors = static_floor(mattes)
    sky = (1 - smoothstep(STATIC_Y0, STATIC_Y1, np.arange(H, dtype=np.float32)))[:, None] * (1 - water)

    for i in todo:
        a = L.clean_alpha(mattes[i - 1])
        a = remove_static(a, floors[i - 1], sky)                         # brume du fond / panache immobile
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
