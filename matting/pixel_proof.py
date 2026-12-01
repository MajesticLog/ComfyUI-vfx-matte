r"""Preuve « hybride » : part des pixels du plan final IDENTIQUES AU BIT PRÈS à la plaque d'origine.

Même méthode que COMFY-VFX/tools/preuve_hybride.py (on compare l'image finale à la plaque,
on ne se fie pas au masque), avec en plus la séparation au-dessus / en dessous de la ligne de comp
et le lien avec l'alpha (pixels où alpha = 0 au-dessus de la ligne).

Sorties : <sortie>.mp4  [plan | pixels générés teintés en magenta + %]  et  <sortie>_stats.csv

Usage :
    .venv\Scripts\python.exe matting\pixel_proof.py [--comp DOSSIER] [--out PREFIXE] [--matte png|mp4]
    défaut : comp v1 (data/composed/W5C/preview), matte mp4
"""

import argparse
import csv
import subprocess
import tempfile
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config import COMFY  # noqa: E402  (chemins locaux, config.local.toml)

ROOT = Path(__file__).resolve().parents[1]
COMP = ROOT / "data" / "composed" / "W5C" / "preview" / "prev.{:04d}.png"
PLATE = COMFY / "input" / "water_ref_1088x1920" / "plate24" / "p_{:04d}.png"
MATTE = ROOT / "data" / "eval" / "alphagen_v1" / "matte.mp4"
OUT = ROOT / "data" / "composed" / "W5C" / "preuve_pixels"
N, LINE, FEATHER = 121, 1110, 25   # identiques à w5c_layers.py


def main():
    global COMP, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--comp", help="dossier contenant prev.####.png")
    ap.add_argument("--out", help="préfixe de sortie (sans extension)")
    ap.add_argument("--matte", choices=["png", "mp4"], default="mp4")
    args = ap.parse_args()
    if args.comp:
        COMP = Path(args.comp) / "prev.{:04d}.png"
    if args.out:
        OUT = Path(args.out)
    if args.matte == "png":
        import w5c_comp_v2
        mattes = [(m * 255).round().astype(np.uint8) for m in w5c_comp_v2.load_mattes("png")]
    else:
        mattes = [f.to_ndarray(format="gray") for f in av.open(str(MATTE)).decode(video=0)]
    tmp = Path(tempfile.mkdtemp())
    font = ImageFont.load_default(size=44)
    rows = []
    top = LINE - FEATHER  # au-dessus : plaque + FX ; en dessous : rendu étalonné (fondu compris)
    for i in range(1, N + 1):
        c = np.asarray(Image.open(str(COMP).format(i)).convert("RGB"))
        p = np.asarray(Image.open(str(PLATE).format(i)).convert("RGB"))
        orig = (c == p).all(axis=2)
        a0 = mattes[i - 1][:top] == 0
        rows.append((i, 100 * orig.mean(), 100 * orig[:top].mean(), 100 * orig[top:].mean(),
                     100 * a0.mean(), int((a0 & ~orig[:top]).sum())))
        tint = c.astype(np.float32)
        tint[~orig] = tint[~orig] * 0.45 + np.array([255, 0, 200]) * 0.55
        right = Image.fromarray(tint.astype(np.uint8))
        d = ImageDraw.Draw(right)
        txt = "pixels d'origine : %.1f %%" % rows[-1][1]
        d.rectangle((20, 20, 40 + d.textlength(txt, font=font), 90), fill=(0, 0, 0))
        d.text((30, 28), txt, fill=(255, 255, 255), font=font)
        d.rectangle((20, 100, 520, 160), fill=(0, 0, 0))
        d.text((30, 106), "magenta = genere", fill=(255, 120, 230), font=font)
        both = Image.new("RGB", (c.shape[1] * 2, c.shape[0]))
        both.paste(Image.fromarray(c), (0, 0))
        both.paste(right, (c.shape[1], 0))
        both.resize((both.width // 2, both.height // 2), Image.LANCZOS).save(tmp / f"f_{i:04d}.png")

    with open(f"{OUT}_stats.csv", "w", newline="") as fh:
        w = csv.writer(fh, delimiter=";")
        w.writerow(["image", "pct_origine_total", "pct_origine_au_dessus_ligne", "pct_origine_sous_ligne",
                    "pct_alpha0_au_dessus_ligne", "alpha0_mais_pixel_different"])
        w.writerows([(r[0], *(round(v, 2) for v in r[1:5]), r[5]) for r in rows])
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", "24", "-i", str(tmp / "f_%04d.png"),
                    "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", f"{OUT}.mp4"], check=True)

    col = lambda k: [r[k] for r in rows]
    for name, k in (("total", 1), ("au-dessus de la ligne", 2), ("sous la ligne", 3), ("alpha = 0 au-dessus", 4)):
        v = col(k)
        print(f"{name:24s} min {min(v):5.1f} %  moy {sum(v)/len(v):5.1f} %  max {max(v):5.1f} %")
    print("pixels à alpha = 0 mais différents de la plaque (toutes images) :", sum(col(5)))
    for r in rows:
        if r[0] in (1, 40, 54, 65, 74, 80, 100, 121):
            print(f"  img {r[0]:3d} : total {r[1]:5.1f} %  au-dessus {r[2]:5.1f} %")


if __name__ == "__main__":
    main()
