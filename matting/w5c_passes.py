r"""Passes de production W5C : un EXR multicouche par image, calques nommés (lisibles par Shuffle dans Nuke).

Principe : alpha DOUX (Alpha Gen, nettoyé comme en v3) × IDENTITÉ par élément (couches de la RÉFÉRENCE donnée à LTX,
reconstruites au bit près par w5c_ref_layers.py ; LTX garde le cadrage au pixel près).
  w_tent  = réf. tentacules dilatée (TENT_DIL px) et adoucie
  w_boat  = réf. bateau dilatée (BOAT_DIL px, LTX a redessiné le bateau plus large) et adoucie, prioritaire
  w_spray = 1 - w_tent - w_boat  (gerbes, embruns, sillage : ce qu'aucun objet n'explique)
  écume   = part de spray à la surface de l'eau (fondu vertical FOAM_Y0 -> FOAM_Y1 sous l'horizon) — approximation,
            un vrai critère « au contact de l'eau » viendra du modèle entraîné (étape 2).

Fond et éléments sont cohérents : B = G·étalonné + (1-G)·plaque (G = zone d'eau générée ∪ ellipse du vrai bateau),
fx = clip(étalonné_éléments - (1-α)·B, 0, α), et chaque passe = fx · w_k, α · w_k  (prémultiplié, somme = fx).
=> recomposition :  Σ passes  +  (1 - α) · background  ==  comp v3 (vérifié par --check).

Limite : un seul alpha -> chaque pixel appartient à UN élément ; la brume DEVANT un tentacule va dans la passe
tentacules (pas de couches superposées ; il faudrait Omnimatte ou le modèle entraîné).

Calques (half float, linéaire) :
  plate.R/G/B          plaque native
  background.R/G/B     fond propre : plaque + eau générée dans G (vrai bateau effacé)
  water_fx.R/G/B/A     eau générée étalonnée, prémultipliée par G (A = G)
  tentacles / boat / spray / foam  .R/G/B/A   éléments prémultipliés
  graded.R/G/B         rendu LTX étalonné complet
  mattes.R/G/B/A       alphas : R tentacules, G bateau, B embruns, A écume (pass d'ID)

Usage : .venv\Scripts\python.exe matting\w5c_passes.py [--frames 1,60,121] [--check]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import OpenEXR
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w5c_comp_v2 as V   # noqa: E402
import w5c_comp_v3 as V3  # noqa: E402
import w5c_layers as L    # noqa: E402
import w5c_ref_layers as RL  # noqa: E402

OUT = L.ROOT / "data" / "composed" / "W5C_passes"
REF = L.ROOT / "data" / "composed" / "W5C_ref"
H, W = V.H, V.W
TENT_DIL, BOAT_DIL = 12, 25
ID_BLUR = 2                      # rayon de boîte (px), 2 passes
FOAM_Y0, FOAM_Y1 = 1150, 1230


def soft_id(mask, dil):
    m = RL.dilate(mask > 0.5, dil)
    return V.box_blur(V.box_blur(m.astype(np.float32), ID_BLUR), ID_BLUR)


def write_layers(path, layers):
    ch = {}
    for name, arr in layers.items():
        names = "RGBA"[: arr.shape[2]] if arr.ndim == 3 else "A"
        for k, c in enumerate(names):
            ch[f"{name}.{c}"] = (arr[..., k] if arr.ndim == 3 else arr).astype(np.float16)
    OpenEXR.File({"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}, ch).write(str(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames")
    ap.add_argument("--check", action="store_true", help="vérifie Σ passes + (1-α)·background == comp v3")
    args = ap.parse_args()
    todo = [int(x) for x in args.frames.split(",")] if args.frames else list(range(1, L.N + 1))
    (OUT / "preview").mkdir(parents=True, exist_ok=True)

    mattes = V.load_mattes("png")
    lut = L.fit_lut(mattes)[:2]
    floors = V.static_floor(mattes)
    wmasks = V3.water_masks(mattes)
    yy = np.arange(H, dtype=np.float32)
    cargo = np.repeat(np.exp(-0.5 * ((yy - V3.CARGO_Y) / V3.CARGO_SIGMA) ** 2)[:, None], W, 1)
    boat_hide = V.soft_ellipse(*V3.BOAT_ELLIPSE, V3.BOAT_FEATHER)
    sky = np.ones((H, 1), np.float32)
    foam_w = V.smoothstep(FOAM_Y0, FOAM_Y1, yy)[:, None]

    for i in todo:
        a = L.clean_alpha(mattes[i - 1])
        a = V.remove_static(a, floors[i - 1], sky)
        a = a * (1 - cargo * (1 - V.smoothstep(V3.CARGO_LO, V3.CARGO_HI, a)))
        G = np.maximum(wmasks[i - 1], boat_hide)[..., None]
        g, p = L.load_rgb(str(L.GEN).format(i)), L.load_rgb(str(L.PLATE).format(i))
        full = L.apply_lut(g, lut)
        a = V3.diff_gate(a, full, p)                          # voile d'Alpha Gen là où le rendu = plaque
        k =1 - (1 - V3.ELEM_STRENGTH) * V.smoothstep(V3.ELEM_A0, V3.ELEM_A1, a)[..., None]
        gg = g + k * (full - g)
        A = a[..., None]

        B = G * gg + (1 - G) * p                              # fond : eau générée dans G, plaque ailleurs
        fx = np.minimum(np.clip(gg - (1 - A) * B, 0, None), A)

        ld = lambda d, c: np.asarray(Image.open(REF / d / f"{c}_{i:04d}.png"), dtype=np.float32) / 255
        wb = soft_id(ld("boat", "b"), BOAT_DIL)
        wt = soft_id(ld("tent", "t"), TENT_DIL) * (1 - wb)
        ws = np.clip(1 - wt - wb, 0, 1)
        wf, wa = ws * foam_w, ws * (1 - foam_w)
        parts = {"tentacles": wt, "boat": wb, "spray": wa, "foam": wf}
        layers = {"plate": p, "background": B, "water_fx": np.concatenate([gg * G, G], 2), "graded": full}
        for name, w in parts.items():
            layers[name] = np.concatenate([fx * w[..., None], A * w[..., None]], 2)
        layers["mattes"] = np.stack([a * wt, a * wb, a * wa, a * wf], 2)
        write_layers(OUT / f"passes.{i:04d}.exr", layers)

        # planche : chaque passe sur damier gris (lisibilité), + recomposition
        rec = sum(layers[n][..., :3] for n in parts) + (1 - A) * B
        tiles = [rec] + [layers[n][..., :3] + (1 - layers[n][..., 3:]) * 0.18 for n in parts] + [np.repeat(layers["mattes"][..., :3].max(2, keepdims=True), 3, 2)]
        Image.fromarray(np.concatenate([L.to8(t) for t in tiles], 1)).resize((7 * 272, 480)).save(OUT / "preview" / f"sheet.{i:04d}.png")
        msg = f"img {i:3d} ok"
        if args.check:
            v3 = np.asarray(Image.open(L.ROOT / "data" / "composed" / "W5C_v3" / "preview" / f"prev.{i:04d}.png").convert("RGB")).astype(int)
            d = np.abs(L.to8(rec).astype(int) - v3).max(2)
            msg += f" | recomposition vs v3 : écart max {d.max()}/255, pixels différents {(d > 0).mean()*100:.2f} %"
        print(msg + f" | α : tentacules {(a*wt).sum()/max(a.sum(),1)*100:4.1f} %  bateau {(a*wb).sum()/max(a.sum(),1)*100:4.1f} %  embruns {(a*wa).sum()/max(a.sum(),1)*100:4.1f} %  écume {(a*wf).sum()/max(a.sum(),1)*100:4.1f} %")
    print("ok ->", OUT)


if __name__ == "__main__":
    main()
