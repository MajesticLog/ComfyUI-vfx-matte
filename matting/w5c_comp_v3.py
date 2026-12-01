r"""Comp W5C v3 : v2 « plaque par défaut » + trois changements demandés par Zoé (CARNET, 01/12) :

1. BATEAU : celui de LTX du début à la fin (plus de protection du vrai bateau, qui faisait un rectangle
   autour des premières gerbes). Le vrai bateau est masqué par une ellipse fixe très douce (rendu dessous).
2. ZONE D'EAU tirée du matte Alpha Gen (animée) au lieu de l'ellipse fixe :
   sous l'horizon, smoothstep(WM_LO, WM_HI, alpha) (on ignore le léger voile qu'Alpha Gen met sur toute la mer),
   dilaté (~WM_DILATE px), fortement adouci (~WM_BLUR px), lissé sur ±WM_TIME images
   -> l'eau générée suit l'effet, transition douce vers l'eau native au pied des tentacules.
3. ÉTALONNAGE DES ÉLÉMENTS : la courbe commune écrase les sombres (< 40/255 -> 0) et noircit les tentacules.
   Sur les pixels opaques (alpha > ELEM_A0..A1), on n'applique que ELEM_STRENGTH de la courbe ;
   les embruns transparents gardent la courbe complète (cohérence avec le fond).

4. SANS BORD HORIZONTAL (retour : « coupures rectangulaires autour des bateaux du fond ») :
   protection des cargos par un poids gaussien vertical (σ = CARGO_SIGMA) au lieu d'une bande à seuil ;
   plancher statique sur toute l'image ; début de la zone d'eau en fondu long.
Le reste (plancher statique, dé-mélange, sorties) est celui de v2.

Usage : .venv\Scripts\python.exe matting\w5c_comp_v3.py [--frames 1,40,80]
"""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w5c_comp_v2 as V  # noqa: E402
import w5c_layers as L   # noqa: E402

OUT = L.ROOT / "data" / "composed" / "W5C_v3"
H, W = V.H, V.W

BOAT_ELLIPSE = (523, 1175, 150, 100)   # vrai bateau de la plaque (boîte v2 : 402-645 x 1092-1258)
BOAT_FEATHER = 40
WM_LO, WM_HI = 0.15, 0.50              # alpha retenu pour la zone d'eau
WM_Y0, WM_Y1 = 1090, 1180              # début de la zone d'eau : fondu long (un fondu court faisait une ligne)
WM_DILATE = 3                          # en pixels basse résolution (x STATIC_DS = 12 px)
WM_BLUR = 6                            # rayon de boîte basse résolution, appliqué 2 fois (~ 50 px)
WM_TIME = 3
ELEM_STRENGTH = 0.5
ELEM_A0, ELEM_A1 = 0.5, 0.95
# Protection des cargos SANS bord : poids gaussien vertical (la bande à seuil de v2 faisait des rectangles)
CARGO_Y, CARGO_SIGMA = 1045, 60
CARGO_LO, CARGO_HI = 0.35, 0.90
# 5. PORTE DE DIFFÉRENCE (retour : « brouillard partout » dans le matte). Mesure (CARNET) : 70-90 % du voile faible
#    d'Alpha Gen est là où le rendu étalonné ≈ plaque (±8/255) ; un vrai embrun change le pixel. On ne garde un
#    alpha faible que là où le rendu diffère de la plaque ; les éléments opaques ne sont pas touchés.
GATE_D0, GATE_D1 = 4, 12     # écart rendu/plaque (sRGB /255, max des canaux, lissé) : 0 -> 1
GATE_BLUR = 3                # rayon de boîte, 2 passes (ignore le grain)
GATE_A0, GATE_A1 = 0.3, 0.6  # au-delà, alpha conservé tel quel (tentacules, bateau)


def diff_gate(a, full, p):
    d = np.abs(L.lin_to_srgb(full) - L.lin_to_srgb(p)).max(2).astype(np.float32) * 255
    d = V.box_blur(V.box_blur(d, GATE_BLUR), GATE_BLUR)
    o = V.smoothstep(GATE_A0, GATE_A1, a)
    return a * (o + (1 - o) * V.smoothstep(GATE_D0, GATE_D1, d))


def max_filter(x, r):
    out = x.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            out = np.maximum(out, np.roll(np.roll(x, dy, 0), dx, 1))
    return out


def water_masks(mattes):
    ds = V.STATIC_DS
    h, w = H // ds, W // ds
    rows = np.arange(h, dtype=np.float32) * ds
    below = V.smoothstep(WM_Y0, WM_Y1, rows)[:, None]
    small = []
    for m in mattes:
        s = V.smoothstep(WM_LO, WM_HI, m.reshape(h, ds, w, ds).mean(axis=(1, 3))) * below
        s = max_filter(s, WM_DILATE)
        s = V.box_blur(V.box_blur(s, WM_BLUR), WM_BLUR)
        small.append(np.clip(s * 1.5, 0, 1))   # le flou dilue le cœur : on le remonte
    small = np.stack(small)
    out = []
    for t in range(len(small)):
        s = small[max(0, t - WM_TIME): t + WM_TIME + 1].mean(axis=0)
        out.append(np.asarray(Image.fromarray(s.astype(np.float32)).resize((W, H), Image.BILINEAR), dtype=np.float32))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames")
    ap.add_argument("--no-gate", action="store_true", help="sans la porte de différence (comp v3 d'origine)")
    args = ap.parse_args()
    todo = [int(x) for x in args.frames.split(",")] if args.frames else list(range(1, L.N + 1))
    for d in ("fx", "masks", "preview"):
        (OUT / d).mkdir(parents=True, exist_ok=True)

    mattes = V.load_mattes("png")
    lut = L.fit_lut(mattes)[:2]
    floors = V.static_floor(mattes)
    wmasks = water_masks(mattes)
    yy = np.arange(H, dtype=np.float32)
    cargo = np.repeat(np.exp(-0.5 * ((yy - CARGO_Y) / CARGO_SIGMA) ** 2)[:, None], W, 1)
    boat = V.soft_ellipse(*BOAT_ELLIPSE, BOAT_FEATHER)
    sky = np.ones((H, 1), np.float32)   # plancher statique sur toute l'image (plus de limite horizontale)

    for i in todo:
        a = L.clean_alpha(mattes[i - 1])
        a = V.remove_static(a, floors[i - 1], sky)
        a = a * (1 - cargo * (1 - V.smoothstep(CARGO_LO, CARGO_HI, a)))
        G = np.maximum(wmasks[i - 1], boat)[..., None]
        g, p = L.load_rgb(str(L.GEN).format(i)), L.load_rgb(str(L.PLATE).format(i))
        full = L.apply_lut(g, lut)
        if not args.no_gate:
            a = diff_gate(a, full, p)
        k = 1 - (1 - ELEM_STRENGTH) * V.smoothstep(ELEM_A0, ELEM_A1, a)[..., None]
        gg = g + k * (full - g)                       # courbe complète sur le fond, atténuée sur les éléments
        A = a[..., None]
        fx = np.minimum(np.clip(gg - (1 - A) * p, 0, None), A)
        final = G * gg + (1 - G) * (fx + (1 - A) * p)   # zones générées : rendu étalonné ; ailleurs : FX sur plaque
        L.write_exr(OUT / "fx" / f"fx.{i:04d}.exr", np.concatenate([fx, A], 2), "RGBA")
        L.write_exr(OUT / "masks" / f"masks.{i:04d}.exr", np.stack([wmasks[i - 1], boat, cargo], -1), "RGB")
        Image.fromarray(L.to8(final)).save(OUT / "preview" / f"prev.{i:04d}.png")
        Image.fromarray(np.concatenate([L.to8(g), L.to8(p), L.to8(final)], 1)).save(OUT / "preview" / f"cmp.{i:04d}.png")
        print(f"img {i:3d} ok  (zone d'eau : {wmasks[i-1].mean()*100:.1f} % de l'image)")

    if len(todo) == L.N:
        for name, pat in (("preview.mp4", "prev.%04d.png"), ("compare.mp4", "cmp.%04d.png")):
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-framerate", "24",
                            "-start_number", "1", "-i", str(OUT / "preview" / pat), "-c:v", "libx264",
                            "-crf", "16", "-pix_fmt", "yuv420p", str(OUT / name)], check=True)
    print("ok ->", OUT)


if __name__ == "__main__":
    main()
