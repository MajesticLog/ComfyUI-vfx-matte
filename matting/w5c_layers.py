r"""Couches de compositing pour le plan W5C, à partir du matte Alpha Gen.

Étapes :
1. alpha nettoyé : rampe 0 -> 1 sur les TOP_RAMP lignes du haut (liseré d'Alpha Gen), rien d'autre ;
2. étalonnage rendu LTX -> plaque : une courbe monotone par canal (linéaire), commune à tout le plan,
   par appariement des quantiles sur les pixels où le matte est nul (ciel, cargos et eau).
   (Une matrice 3x3 ajustée sur le ciel seul a été essayée : mal contrainte dans les sombres) ;
3. dé-mélange : fx_premult = rendu_étalonné - (1 - alpha) * plaque  (borné à [0, alpha]).
   En « over » sur la plaque, on retrouve exactement le rendu étalonné dans la zone de l'élément ;
4. sorties pour Nuke, en EXR half linéaire (sRGB -> linéaire) :
     fx/fx.####.exr       RGBA prémultiplié (A = alpha nettoyé)
     graded/graded.####.exr  rendu LTX étalonné (RGB)
   + grade_lut.csv (courbe, linéaire) + aperçus sRGB (preview.mp4 : plaque+FX au-dessus de LINE,
   rendu étalonné en dessous ; compare.mp4 : rendu brut | plaque | aperçu).
   L'aperçu sert à juger, ce n'est pas le comp final (fait dans Nuke).

Usage :
    .venv\Scripts\python.exe matting\w5c_layers.py [--frames 1,40,80] [--no-video]
"""

import argparse
import csv
import subprocess
from pathlib import Path

import av
import numpy as np
import OpenEXR
from PIL import Image

from config import COMFY  # noqa: E402  (chemins locaux, config.local.toml)

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "W5C_1088x1920_bateau" / "seed1212_{:05d}_.png"
PLATE = COMFY / "input" / "water_ref_1088x1920" / "plate24" / "p_{:04d}.png"
MATTE = ROOT / "data" / "eval" / "alphagen_v1" / "matte.mp4"
OUT = ROOT / "data" / "composed" / "W5C"

N = 121
LINE = 1110        # ligne sous les cargos (NOTES COMFY-VFX) : plaque au-dessus, rendu en dessous
FEATHER = 25       # fondu de la ligne, en pixels (aperçu uniquement)
TOP_RAMP = 16      # lignes du haut ramenées progressivement à 0 (liseré)
ALPHA_ZERO = 0.004 # « matte nul »
BLOCK = 16         # taille des blocs pour éroder la zone de matte nul


# --- couleurs -----------------------------------------------------------------
def srgb_to_lin(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def load_rgb(path):
    return srgb_to_lin(np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255)


def load_mattes():
    frames = [f.to_ndarray(format="gray").astype(np.float32) / 255
              for f in av.open(str(MATTE)).decode(video=0)]
    assert len(frames) == N, len(frames)
    return frames


# --- 1. alpha -----------------------------------------------------------------
def clean_alpha(a):
    a = a.copy()
    ramp = np.linspace(0, 1, TOP_RAMP, dtype=np.float32)[:, None]
    a[:TOP_RAMP] *= ramp
    return np.clip(a, 0, 1)


# --- 2. étalonnage ------------------------------------------------------------
def fit_zone(a, below_line=False):
    """Pixels utilisables : matte nul dans un voisinage (blocs érodés), hors liseré ;
    au-dessus de LINE seulement, sauf si below_line."""
    h, w = a.shape
    hb, wb = h // BLOCK, w // BLOCK
    blk = a[:hb * BLOCK, :wb * BLOCK].reshape(hb, BLOCK, wb, BLOCK).max(axis=(1, 3)) < ALPHA_ZERO
    er = blk.copy()  # érosion d'un bloc dans les 4 directions
    er[1:] &= blk[:-1]; er[:-1] &= blk[1:]; er[:, 1:] &= blk[:, :-1]; er[:, :-1] &= blk[:, 1:]
    m = np.zeros_like(a, dtype=bool)
    m[:hb * BLOCK, :wb * BLOCK] = np.repeat(np.repeat(er, BLOCK, 0), BLOCK, 1)
    if not below_line:
        m[LINE:] = False
    m[:TOP_RAMP * 2] = False
    return m


NQ = 512           # nombre de quantiles de la courbe d'étalonnage


def fit_lut(mattes, step=4):
    """Courbe monotone par canal (rendu -> plaque), commune à tout le plan : appariement des quantiles
    des pixels où le matte est nul (ciel, cargos ET eau, toute hauteur), une image sur `step`.
    Contrairement à la matrice ajustée sur le ciel seul, elle couvre aussi les tons sombres."""
    gs, ps = [], []
    for i in range(1, N + 1, step):
        a = clean_alpha(mattes[i - 1])
        z = fit_zone(a, below_line=True)
        gs.append(load_rgb(str(GEN).format(i))[z])
        ps.append(load_rgb(str(PLATE).format(i))[z])
    g, p = np.concatenate(gs), np.concatenate(ps)
    q = np.linspace(0, 1, NQ)
    lut_in = np.quantile(g, q, axis=0)    # (NQ, 3)
    lut_out = np.quantile(p, q, axis=0)
    # bornes : 0 -> 0 et prolongement linéaire au-delà du max (éviter d'écraser les extrêmes)
    k = NQ // 20  # pente des 5 % les plus clairs, pour prolonger au-delà du max
    slope = (lut_out[-1] - lut_out[-1 - k]) / np.maximum(lut_in[-1] - lut_in[-1 - k], 1e-6)
    lut_in = np.vstack([np.zeros(3), lut_in, lut_in[-1] + 1])
    lut_out = np.vstack([np.zeros(3), lut_out, lut_out[-1] + slope])
    return lut_in, lut_out, len(g)


def apply_lut(g, lut):
    lut_in, lut_out = lut
    return np.stack([np.interp(g[..., c], lut_in[:, c], lut_out[:, c]) for c in range(3)], axis=-1
                    ).astype(np.float32)


# --- 4. sorties ---------------------------------------------------------------
def write_exr(path, arr, channels):
    header = {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}
    OpenEXR.File(header, {channels: arr.astype(np.float16)}).write(str(path))


def to8(x):
    return (lin_to_srgb(x) * 255 + 0.5).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", help="liste d'images (1-based) à traiter, défaut : toutes")
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()
    todo = [int(x) for x in args.frames.split(",")] if args.frames else list(range(1, N + 1))

    for d in ("fx", "graded", "preview"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    mattes = load_mattes()

    # Passage 1 : courbe d'étalonnage commune à tout le plan
    lut = fit_lut(mattes)
    print(f"courbe : {lut[2]} pixels appariés")
    with open(OUT / "grade_lut.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["in_R", "in_G", "in_B", "out_R", "out_G", "out_B"])
        for a_, b_ in zip(*lut[:2]):
            w.writerow([f"{v:.6f}" for v in (*a_, *b_)])

    # Passage 2 : couches
    ramp = np.clip((np.arange(1920, dtype=np.float32) - (LINE - FEATHER)) / (2 * FEATHER), 0, 1)[:, None, None]
    for i in todo:
        a = clean_alpha(mattes[i - 1])
        g, p = load_rgb(str(GEN).format(i)), load_rgb(str(PLATE).format(i))
        gg = apply_lut(g, lut[:2])
        A = a[..., None]
        fx = np.clip(gg - (1 - A) * p, 0, None)
        fx = np.minimum(fx, A)  # couleur prémultipliée <= alpha (valeurs affichables)
        write_exr(OUT / "fx" / f"fx.{i:04d}.exr", np.concatenate([fx, A], axis=2), "RGBA")
        write_exr(OUT / "graded" / f"graded.{i:04d}.exr", gg, "RGB")
        over = fx + (1 - A) * p                     # plaque + FX
        prev = over * (1 - ramp) + gg * ramp        # rendu étalonné sous la ligne
        Image.fromarray(np.concatenate([to8(g), to8(p), to8(prev)], axis=1)).save(OUT / "preview" / f"cmp.{i:04d}.png")
        Image.fromarray(to8(prev)).save(OUT / "preview" / f"prev.{i:04d}.png")
        z = fit_zone(a)  # contrôle : ciel/cargos alignés, écart moyen à la plaque avant / après
        print(f"img {i:3d}  écart ciel+cargos (sRGB 0-255) : brut {np.abs(to8(g)[z].astype(int) - to8(p)[z]).mean():5.2f}"
              f"  étalonné {np.abs(to8(gg)[z].astype(int) - to8(p)[z]).mean():5.2f}")

    if not args.no_video and len(todo) == N:
        for name, pat in (("preview.mp4", "prev.%04d.png"), ("compare.mp4", "cmp.%04d.png")):
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-framerate", "24",
                            "-start_number", "1", "-i", str(OUT / "preview" / pat), "-c:v", "libx264",
                            "-crf", "16", "-pix_fmt", "yuv420p", str(OUT / name)], check=True)
    print("ok ->", OUT)


if __name__ == "__main__":
    main()
