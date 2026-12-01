r"""Couches de la RÉFÉRENCE W5C (ce qu'on a donné au LoRA LTX Water) : matte des tentacules + silhouette du bateau.

Reproduit, en lecture seule, les recettes de COMFY-VFX :
  - tools/water_ref_sol.py --v2 (ref_sol2) : matte SAM mattes_v2 (T6 s19) + clé des troncs, morceaux qui ne
    touchent pas la mer retirés, mis à l'échelle 1088x1920, flou W/576 ;
  - tools/boat_fate.py C : bateau découpé sur la plaque img 52 (masque output/boat/p0052_boat_00001_.png),
    catapulté en vrille de l'img 54 à 74 ; vrai bateau effacé dès l'img 54.
scipy.ndimage est remplacé par des équivalents numpy (connexité en croix, comme ndimage par défaut).

Contrôle : la référence recomposée à partir de ces couches est comparée aux images `controle` (= ref_bateau_C).

Sorties : data/composed/W5C_ref/tent/t_####.png, boat/b_####.png (8 bits), recompose_stats.txt

Usage : .venv\Scripts\python.exe matting\w5c_ref_layers.py
"""

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from config import COMFY  # chemins locaux, config.local.toml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "composed" / "W5C_ref"
W, H = 1088, 1920
BASE = COMFY / "input" / "water_ref_1088x1920"
PLATE = str(BASE / "plate24" / "p_{:04d}.png")
R = str(COMFY / "output" / "tentacles" / "nuit" / "T6_720_8st_promptMer_bateau_seeds" / "seed19" / "frame_{:05d}_.png")
M = str(COMFY / "output" / "tentacles" / "mattes_v2" / "s19_tentacles_{:05d}_.png")
BOAT_MASK = str(COMFY / "output" / "boat" / "p0052_boat_00001_.png")
CONTROL = str(ROOT / "W5C_1088x1920_bateau" / "seed1212_controle_{:05d}_.png")
SEA_Y = 700
SH = round(1920 * W / 1080 / 2) * 2
TOP = (SH - H) // 2
KEY, START = 52, 54


# --- morphologie binaire (croix 3x3, comme scipy.ndimage par défaut) ---------------------------
def _shifts(x, fill):
    p = np.pad(x, 1, constant_values=fill)
    return p[1:-1, 1:-1], p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]


def dilate(x, n=1):
    for _ in range(n):
        x = np.logical_or.reduce(_shifts(x, False))
    return x


def erode(x, n=1):
    for _ in range(n):
        x = np.logical_and.reduce(_shifts(x, False))
    return x


def reconstruct(seed, mask):
    """Composantes connexes de `mask` qui touchent `seed` (reconstruction géodésique)."""
    cur = seed & mask
    while True:
        nxt = dilate(cur) & mask
        if (nxt == cur).all():
            return cur
        cur = nxt


# --- tentacules (water_ref_sol.py --v2) ---------------------------------------------------------
def trunk_key(src):
    a = np.asarray(Image.open(R.format(src)).convert("RGB")).astype(int)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    key = ((r - g > 6) & (r - b > 0)) | ((r + g + b) / 3 < 45)
    box = np.zeros_like(key)
    box[380:812, 60:430] = True
    key &= box
    cols = key[600:700].any(axis=0)
    key[700:745] &= cols[None, :]
    key = dilate(erode(key, 1), 1)          # ouverture
    key = erode(dilate(key, 3), 3)          # fermeture
    return key


def tent_matte_720(src):
    m = np.asarray(Image.open(M.format(src)).convert("L"))
    m = np.maximum(m, (trunk_key(src) * 255).astype(np.uint8))
    bin_ = m > 127
    rows = np.zeros_like(bin_)
    rows[SEA_Y - 1:] = True                 # bbox.stop >= SEA_Y  <=>  un pixel en ligne >= SEA_Y - 1
    keep = dilate(reconstruct(bin_ & rows, bin_), 3)
    return Image.fromarray(np.where(keep, m, 0).astype(np.uint8))


def fit(im, resample):
    return im.resize((W, SH), resample).crop((0, TOP, W, TOP + H))


def tent_ref(i):
    src = min(80, round((i - 1) / 24 * 15)) + 1
    m = fit(tent_matte_720(src), Image.BILINEAR).filter(ImageFilter.GaussianBlur(W / 576))
    return np.asarray(m, dtype=np.float32) / 255, src


# --- bateau (boat_fate.py, variante C) -----------------------------------------------------------
def boat_cutout():
    m = Image.open(BOAT_MASK).convert("L")
    box = m.getbbox()
    box = (box[0] - 6, box[1] - 6, box[2] + 6, box[3] + 6)
    rgba = Image.open(PLATE.format(KEY)).convert("RGB").crop(box)
    rgba.putalpha(m.filter(ImageFilter.GaussianBlur(1.2)).crop(box))
    return rgba, box, m


def pose_c(f):
    if f < START or f > 74:
        return None
    u = (f - START) / 18
    return 760 * u, -1150 * u + 350 * u * u, 600 * u, 1 + 0.7 * u


def boat_layer(i, boat, box, m):
    """Alpha du bateau dans la référence + RGBA collé (pour le contrôle)."""
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    if i < START:                          # vrai bateau, en place (masque de l'img 52)
        native = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        native.putalpha(m)
        return np.asarray(m, dtype=np.float32) / 255, None
    p = pose_c(i)
    if not p:
        return np.zeros((H, W), np.float32), None
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    dx, dy, ang, sc = p
    b = boat.resize((round(boat.width * sc), round(boat.height * sc)), Image.LANCZOS) if sc != 1 else boat
    b = b.rotate(ang, resample=Image.BICUBIC, expand=True)
    x, y = round(cx + dx - b.width / 2), round(cy + dy - b.height / 2)
    canvas.paste(b, (x, y), b)
    return np.asarray(canvas.getchannel("A"), dtype=np.float32) / 255, (b, (x, y))


def sea_patch(f, m, box):
    plate = Image.open(PLATE.format(f)).convert("RGB")
    dx = box[2] - box[0] + 30
    src = plate.crop((box[0] + dx, box[1], box[2] + dx, box[3]))
    big = m.filter(ImageFilter.MaxFilter(15)).filter(ImageFilter.GaussianBlur(6)).crop(box)
    return src, big


def main():
    (OUT / "tent").mkdir(parents=True, exist_ok=True)
    (OUT / "boat").mkdir(parents=True, exist_ok=True)
    boat, box, m = boat_cutout()
    errs = []
    for i in range(1, 122):
        t, src = tent_ref(i)
        bα, pasted = boat_layer(i, boat, box, m)
        Image.fromarray((t * 255).round().astype(np.uint8)).save(OUT / "tent" / f"t_{i:04d}.png")
        Image.fromarray((bα * 255).round().astype(np.uint8)).save(OUT / "boat" / f"b_{i:04d}.png")
        # contrôle : recomposer la référence comme ref_sol2 + boat_fate C
        plate = np.asarray(Image.open(PLATE.format(i)).convert("RGB"), dtype=np.float32)
        rend = np.asarray(fit(Image.open(R.format(src)).convert("RGB"), Image.LANCZOS), dtype=np.float32)
        ref = Image.fromarray((plate * (1 - t[..., None]) + rend * t[..., None]).round().astype(np.uint8))
        if i >= START:
            s, big = sea_patch(i, m, box)
            ref.paste(s, box[:2], big)
        if pasted:
            ref.paste(pasted[0], pasted[1], pasted[0])
        c = np.asarray(Image.open(CONTROL.format(i)).convert("RGB")).astype(int)
        d = np.abs(np.asarray(ref).astype(int) - c).max(2)
        errs.append((i, d.mean(), (d > 2).mean() * 100))
    with open(OUT / "recompose_stats.txt", "w", encoding="utf-8") as f:
        for e in errs:
            f.write("img %3d  écart moyen %.3f  pixels > 2/255 : %.3f %%\n" % e)
    e = np.array([x[1:] for x in errs])
    print(f"référence recomposée vs controle : écart moyen max {e[:, 0].max():.3f}, pixels > 2/255 max {e[:, 1].max():.3f} %")
    print("ok ->", OUT)


if __name__ == "__main__":
    main()
