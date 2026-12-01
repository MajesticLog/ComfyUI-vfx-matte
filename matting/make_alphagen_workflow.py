"""Génère un workflow ComfyUI Alpha Gen adapté à notre machine.

Part du workflow officiel « LTX-2.5_ICLoRA_AlphaGen_Chunked_Full.json »
(ComfyUI-LTXVideo, prévu pour le transformer dev bf16) et l'adapte à la base
**distillée NVFP4** installée localement, recommandée par le model card :

1. Load Models : transformer distillé NVFP4 + encodeur Gemma int8.
2. Sampler : le scheduler LTXV 15 pas (pour dev) devient les sigmas manuels
   8 pas du workflow distillé officiel ; le décalage de sigmas
   (ModelSamplingLTXV) est contourné, comme dans le workflow distillé.
3. Vidéo source et préfixe de sortie renseignés.

Usage :
    python matting/make_alphagen_workflow.py --video W5C_lossless.mp4 \
        --out matting/workflows/W5C_alphagen_distilled_nvfp4.json
"""

import argparse
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import COMFY  # noqa: E402  (chemins locaux, config.local.toml)

SRC = COMFY / "custom_nodes" / "ComfyUI-LTXVideo" / "example_workflows" / "2.5" / "LTX-2.5_ICLoRA_AlphaGen_Chunked_Full.json"

TRANSFORMER = "ltx-2.5-22b-distilled-transformer-nvfp4.safetensors"
TEXT_ENCODER = "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors"
LORA = "ltx\\ltx-2.5-22b-ic-lora-alpha-gen-0.9.safetensors"
# Sigmas du workflow officiel LTX-2.5_V2V_ICLoRA_Single_Stage_Distilled.json
DISTILLED_SIGMAS = "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0"

BYPASS = 4  # mode ComfyUI « bypass »


def subgraph(wf, name):
    for sg in wf["definitions"]["subgraphs"]:
        if sg["name"] == name:
            return sg
    raise KeyError(name)


def node(nodes, **match):
    hits = [n for n in nodes if all(n.get(k) == v for k, v in match.items())]
    if len(hits) != 1:
        raise RuntimeError(f"{match}: {len(hits)} nœuds trouvés")
    return hits[0]


def set_widgets(n, values, named=None):
    n["widgets_values"] = values
    if named is not None:
        n["widgets_values_named"] = named


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="nom du fichier dans le dossier input de ComfyUI")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix", default="MATTE/alphagen")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    wf = json.loads(SRC.read_text(encoding="utf-8"))
    wf = copy.deepcopy(wf)

    # --- 1. Load Models -----------------------------------------------------
    lm = subgraph(wf, "Load Models")
    unet = node(lm["nodes"], type="UNETLoader")
    unet["widgets_values"][0] = TRANSFORMER
    unet["title"] = "Load distilled transformer (NVFP4)"
    clip = node(lm["nodes"], type="CLIPLoader")
    clip["widgets_values"][0] = TEXT_ENCODER
    lora = node(lm["nodes"], type="LTXICLoRALoaderModelOnly")
    lora["widgets_values"][0] = LORA

    # Le nœud d'instance du sous-graphe (niveau racine) porte les valeurs promues.
    lm_inst = node(wf["nodes"], type=lm["id"])
    lm_inst["widgets_values"] = [
        "ltx-2.5-video-vae-bf16.safetensors", TRANSFORMER, TEXT_ENCODER, LORA, 1,
    ]

    # --- 2. Sampler distillé ------------------------------------------------
    sp = subgraph(wf, "Sampler (per chunk)")
    sched = node(sp["nodes"], type="LTXVScheduler")
    # retirer le lien « steps » (entrée du sous-graphe -> scheduler)
    dead = {inp["link"] for inp in sched["inputs"] if inp.get("link") is not None}
    sp["links"] = [l for l in sp["links"] if l["id"] not in dead]
    for sg_in in sp["inputs"]:
        sg_in["linkIds"] = [i for i in sg_in.get("linkIds", []) if i not in dead]
    sched["type"] = "ManualSigmas"
    sched["title"] = "Schedule (distilled, 8 steps)"
    sched["inputs"] = []
    sched["properties"] = {"Node name for S&R": "ManualSigmas"}
    set_widgets(sched, [DISTILLED_SIGMAS], {"sigmas": DISTILLED_SIGMAS})

    shift = node(sp["nodes"], type="ModelSamplingLTXV")
    shift["mode"] = BYPASS
    shift["title"] = "Shift sigmas (bypassed for distilled)"

    # Supprimer complètement l'entrée « steps » du sous-graphe : sinon ComfyUI
    # retire le widget au chargement et les valeurs suivantes se décalent
    # (cfg reçoit 15, sampler reçoit 1).
    sp_inst = node(wf["nodes"], type=sp["id"])
    k = next(i for i, s in enumerate(sp["inputs"]) if s["name"] == "steps")
    del sp["inputs"][k]
    for l in sp["links"]:  # liens internes partant des entrées du sous-graphe (-10)
        if l["origin_id"] == -10 and l["origin_slot"] > k:
            l["origin_slot"] -= 1
    assert sp_inst["inputs"][k]["name"] == "steps" and sp_inst["inputs"][k]["link"] is None
    del sp_inst["inputs"][k]
    for l in wf["links"]:  # liens racine arrivant sur l'instance : [id, o, os, t, ts, type]
        if l[3] == sp_inst["id"] and l[4] > k:
            l[4] -= 1
    sp_inst["widgets_values"] = [args.seed, 1, "euler"]  # seed ; cfg ; sampler

    # --- 3. Entrée / sortie ---------------------------------------------------
    load = node(wf["nodes"], type="LoadVideo")
    load["widgets_values"][0] = args.video
    save = node(wf["nodes"], type="SaveVideo")
    save["widgets_values"][0] = args.prefix

    # Sortie sans perte : la vidéo (encore non encodée) -> images -> PNG 16 bits.
    # SaveVideo encode en H.264 yuv420p : ses blocs de compression créent de faux alpha 1-5/255.
    src_link = next(l for l in wf["links"] if l[0] == save["inputs"][0]["link"])
    nid, lid = wf["last_node_id"] + 1, wf["last_link_id"] + 1
    x, y = save["pos"]
    wf["links"] += [[lid, src_link[1], src_link[2], nid, 0, "VIDEO"],
                    [lid + 1, nid, 0, nid + 1, 0, "IMAGE"]]
    # la sortie VIDEO du nœud source alimente aussi le nouveau nœud
    origin = node(wf["nodes"], id=src_link[1])
    origin["outputs"][src_link[2]]["links"].append(lid)
    wf["nodes"] += [
        {"id": nid, "type": "GetVideoComponents", "pos": [x, y + 380], "size": [300, 120], "flags": {},
         "order": 21, "mode": 0, "title": "Matte frames (uncompressed)",
         "inputs": [{"name": "video", "type": "VIDEO", "link": lid}],
         "outputs": [{"name": "images", "type": "IMAGE", "links": [lid + 1]},
                     {"name": "audio", "type": "AUDIO", "links": []},
                     {"name": "fps", "type": "FLOAT", "links": []}],
         "properties": {"Node name for S&R": "GetVideoComponents"}, "widgets_values": []},
        {"id": nid + 1, "type": "SaveImageAdvanced", "pos": [x, y + 560], "size": [380, 200], "flags": {},
         "order": 22, "mode": 0, "title": "Save matte PNG 16-bit (lossless)",
         "inputs": [{"name": "images", "type": "IMAGE", "link": lid + 1},
                    {"name": "filename_prefix", "type": "STRING", "widget": {"name": "filename_prefix"}, "link": None},
                    {"name": "format", "type": "COMFY_DYNAMICCOMBO_V3", "widget": {"name": "format"}, "link": None},
                    {"name": "format.bit_depth", "type": "COMBO", "widget": {"name": "format.bit_depth"}, "link": None},
                    {"name": "format.input_color_space", "type": "COMBO",
                     "widget": {"name": "format.input_color_space"}, "link": None}],
         "outputs": [{"name": "images", "type": "IMAGE", "links": None}],
         "properties": {"Node name for S&R": "SaveImageAdvanced"},
         "widgets_values": [args.prefix + "_png/matte", "png", "16-bit", "sRGB"]},
    ]
    wf["last_node_id"], wf["last_link_id"] = nid + 1, lid + 1

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(wf, indent=2, ensure_ascii=False), encoding="utf-8")

    # Vérification : chaque lien référencé par un nœud existe, et inversement.
    for g in [wf] + wf["definitions"]["subgraphs"]:
        ids = {l["id"] if isinstance(l, dict) else l[0] for l in g["links"]}
        used = set()
        for n in g["nodes"]:
            for i in n.get("inputs", []):
                if i.get("link") is not None:
                    used.add(i["link"])
            for o in n.get("outputs", []):
                used.update(o.get("links") or [])
        missing = used - ids
        if missing:
            raise RuntimeError(f"{g.get('name', 'racine')}: liens absents {missing}")
    print(f"OK -> {out}")


if __name__ == "__main__":
    main()
