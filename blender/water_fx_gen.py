r"""Générateur de simulations d'eau (moteur FLIP Fluids) pour le dataset de séparation de passes VFX.

Une simulation = un type d'impact (blender/impacts.py) tiré au sort avec une graine, calculé avec FLIP Fluids,
puis rendu avec Cycles en EXR multicouche. Chaque view layer est un calque :

  full      tout (eau, écume, embruns, bulles, objet) + Cryptomatte + profondeur     -> le « composite »
  object    objet seul ; ce qui est devant lui en holdout                             -> passe objet visible
  fx_spray  embruns seuls ; le reste en holdout                                        -> alpha des embruns visibles
  fx_foam   écume seule ; le reste en holdout                                          -> masque d'écume
  water     surface d'eau (+ bulles sous la surface) ; le reste en holdout             -> masque de surface d'eau
  fx_full   embruns + écume SANS l'objet (objet en « indirect only » : invisible mais ombres/reflets gardés),
            surface en holdout                                                         -> couches complètes, superposables

L'objet reste dans la simulation (c'est lui qui crée les effets) ; il n'est retiré qu'au rendu.

Usage (depuis la racine du dépôt) :
    blender.exe -b --python blender\water_fx_gen.py -- --impact tentacle --seed 1 --res 128 --frames 72 \
        [--render-frames 24,48,72] [--size 960x544] [--samples 32] [--out data/raw/water]
Sorties : <out>/<impact>_s<seed>_r<res>/ : params.json, timings.json, scene.blend, cache/, render/####.exr
"""

import argparse
import math
import json
import random
import shutil
import sys
import time
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from impacts import IMPACTS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FPS = 24
DOMAIN = (10.0, 10.0, 7.0)      # x, y, z (m) ; eau au repos de z = -2 à 0
WATER_DEPTH = 2.0
GROUPS = {                      # collection -> objets de cache FLIP (et objets d'impact)
    "C_water": ["fluid_surface", "whitewater_bubble", "whitewater_dust"],
    "C_foam": ["whitewater_foam"],
    "C_spray": ["whitewater_spray"],
    "C_object": [],             # rempli avec les objets d'impact
}
# view layer -> (collections visibles, collections en « indirect only ») ; tout le reste en holdout
LAYERS = {
    "full": (["C_water", "C_foam", "C_spray", "C_object"], []),
    "object": (["C_object"], []),
    "fx_spray": (["C_spray"], []),
    "fx_foam": (["C_foam"], []),
    "water": (["C_water"], []),
    "fx_full": (["C_spray", "C_foam"], ["C_object"]),
}


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impact", default="tentacle", choices=sorted(IMPACTS))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--res", type=int, default=128)
    ap.add_argument("--frames", type=int, default=72)
    ap.add_argument("--render-frames", default="")      # vide = toutes
    ap.add_argument("--size", default="960x544")
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--out", default=str(ROOT / "data" / "raw" / "water"))
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    return ap.parse_args(argv)


def set_flip_type(o, kind):
    bpy.ops.object.select_all(action="DESELECT")
    o.select_set(True)
    bpy.context.view_layer.objects.active = o
    bpy.ops.flip_fluid_operators.flip_fluid_add()
    o.flip_fluid.object_type = kind


def material(name, color, transmission=0.0, roughness=0.3, ior=1.333, alpha=1.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = roughness
    b.inputs["IOR"].default_value = ior
    b.inputs["Transmission Weight"].default_value = transmission
    b.inputs["Alpha"].default_value = alpha
    return m


def build_scene(a, out):
    bpy.ops.wm.read_homefile(use_empty=True)
    sc = bpy.context.scene
    sc.frame_start, sc.frame_end, sc.render.fps = 1, a.frames, FPS
    rng = random.Random(a.seed)

    dx, dy, dz = DOMAIN
    bpy.ops.mesh.primitive_cube_add(location=(0, 0, -WATER_DEPTH + dz / 2))
    domain = bpy.context.active_object
    domain.name, domain.scale = "Domain", (dx / 2, dy / 2, dz / 2)
    bpy.ops.mesh.primitive_cube_add(location=(0, 0, -WATER_DEPTH / 2))
    water = bpy.context.active_object
    water.name, water.scale = "Sea", (dx / 2, dy / 2, WATER_DEPTH / 2)
    for o in (domain, water):
        bpy.context.view_layer.objects.active = o
        bpy.ops.object.transform_apply(scale=True)

    objs, params = IMPACTS[a.impact](rng, a.frames, FPS)
    set_flip_type(domain, "TYPE_DOMAIN")
    set_flip_type(water, "TYPE_FLUID")
    for o in objs:
        set_flip_type(o, "TYPE_OBSTACLE")
        o.flip_fluid.obstacle.export_animated_mesh = True

    d = sc.flip_fluid.get_domain_properties()
    d.simulation.resolution = a.res
    d.cache.cache_directory = str(out / "cache")
    s = d.surface                     # pas de parois de maillage aux bords du domaine (côtés + fond)
    s.remove_mesh_near_domain = True
    s.remove_mesh_near_domain_distance = 2
    s.remove_mesh_near_domain_sides = (True, True, True, True, True, False)
    w = d.whitewater
    w.enable_whitewater_simulation = True
    w.enable_foam = w.enable_bubbles = w.enable_spray = True

    mats = {
        "M_water": material("M_water", (0.75, 0.9, 0.95), transmission=1.0, roughness=0.03),
        "M_foam": material("M_foam", (0.95, 0.97, 1.0), roughness=0.6),
        "M_spray": material("M_spray", (0.95, 0.97, 1.0), transmission=0.6, roughness=0.2),
        "M_bubble": material("M_bubble", (0.95, 0.97, 1.0), transmission=0.8, roughness=0.1),
        "M_object": material("M_object", (0.35, 0.12, 0.1), roughness=0.45),
    }
    dm = d.materials
    dm.surface_material, dm.whitewater_foam_material = "M_water", "M_foam"
    dm.whitewater_spray_material, dm.whitewater_bubble_material = "M_spray", "M_bubble"
    dm.whitewater_dust_material = "M_bubble"
    for o in objs:
        o.data.materials.append(mats["M_object"])
    # mer lointaine non simulée : grand plan juste sous la surface, cache les bords du domaine
    bpy.ops.mesh.primitive_plane_add(size=400, location=(0, 0, -0.01))
    far = bpy.context.active_object
    far.name = "Sea_far"
    far.data.materials.append(mats["M_water"])
    GROUPS["C_water"] = GROUPS["C_water"] + ["Sea_far"]

    # caméra (tirée au sort autour de l'impact), soleil, ciel uni (HDRI plus tard)
    dist, height, yaw = rng.uniform(9, 16), rng.uniform(1.5, 6), rng.uniform(-0.5, 0.5)

    cam_loc = (dist * math.sin(yaw), -dist * math.cos(yaw), height)
    bpy.ops.object.camera_add(location=cam_loc)
    cam = bpy.context.active_object
    target = bpy.data.objects.new("CamTarget", None)
    target.location = (0, 0, 1.2)
    sc.collection.objects.link(target)
    tc = cam.constraints.new("TRACK_TO")
    tc.target, tc.track_axis, tc.up_axis = target, "TRACK_NEGATIVE_Z", "UP_Y"
    cam.data.lens = rng.uniform(28, 60)
    sc.camera = cam
    sun_el, sun_az = rng.uniform(0.25, 1.2), rng.uniform(0, 6.28)
    bpy.ops.object.light_add(type="SUN", rotation=(1.5708 - sun_el, 0, sun_az))
    sun = bpy.context.active_object.data
    sun.energy, sun.angle = rng.uniform(2.5, 5), math.radians(1.5)   # disque un peu large : reflet moins ponctuel
    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.45, 0.58, 0.75, 1)
    world.node_tree.nodes["Background"].inputs[1].default_value = rng.uniform(0.6, 1.2)
    sc.world = world

    params.update(impact=a.impact, seed=a.seed, resolution=a.res, frames=a.frames, fps=FPS, domain_m=DOMAIN,
                  water_depth_m=WATER_DEPTH, camera={"loc": cam_loc, "lens": cam.data.lens},
                  sun={"elevation": sun_el, "azimuth": sun_az})
    return sc, objs, params


def setup_layers(sc, objs):
    """Range les objets dans des collections et crée un view layer par calque."""
    cols = {}
    for name in GROUPS:
        c = bpy.data.collections.new(name)
        sc.collection.children.link(c)
        cols[name] = c
    GROUPS["C_object"] = [o.name for o in objs]
    for cname, onames in GROUPS.items():
        for on in onames:
            o = bpy.data.objects.get(on)
            if o is None:
                print(f"  (absent : {on})")
                continue
            for c in list(o.users_collection):
                c.objects.unlink(o)
            cols[cname].objects.link(o)

    base = sc.view_layers[0]
    base.name = "full"
    for lname, (visible, indirect) in LAYERS.items():
        vl = sc.view_layers.get(lname) or sc.view_layers.new(lname)
        for lc in vl.layer_collection.children:
            if lc.name not in cols:
                continue
            lc.exclude = False
            lc.holdout = lc.name not in visible and lc.name not in indirect
            lc.indirect_only = lc.name in indirect
        vl.use_pass_z = lname == "full"
        vl.use_pass_cryptomatte_object = lname == "full"


def setup_render(sc, out, a):
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
            if any(dv.type == kind for dv in prefs.devices):
                for dv in prefs.devices:
                    dv.use = dv.type == kind
                break
        except TypeError:
            continue
    r = sc.render
    r.engine = "CYCLES"
    sc.cycles.device = "GPU"
    sc.cycles.samples = a.samples
    sc.cycles.use_denoising = True
    w, h = (int(v) for v in a.size.split("x"))
    r.resolution_x, r.resolution_y, r.resolution_percentage = w, h, 100
    r.film_transparent = True
    r.image_settings.media_type = "MULTI_LAYER_IMAGE"
    r.image_settings.file_format = "OPEN_EXR_MULTILAYER"
    r.image_settings.color_depth = "16"
    r.filepath = str(out / "render" / "")
    return prefs.compute_device_type


def main():
    a = parse()
    base = Path(a.out) if Path(a.out).is_absolute() else ROOT / a.out   # Blender résout autrement les chemins relatifs
    out = base.resolve() / f"{a.impact}_s{a.seed}_r{a.res}"
    if (out / "cache").exists():
        shutil.rmtree(out / "cache")          # sinon FLIP reprend l'ancien calcul
    out.mkdir(parents=True, exist_ok=True)
    timings = {}
    sc, objs, params = build_scene(a, out)
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "scene.blend"))
    (out / "params.json").write_text(json.dumps(params, indent=2, default=list), encoding="utf-8")

    t = time.time()
    res = bpy.ops.flip_fluid_operators.bake_fluid_simulation_cmd()
    timings["bake_s"] = round(time.time() - t, 1)
    print(f"bake : {res} en {timings['bake_s']} s")
    cache = out / "cache"
    timings["cache_mb"] = round(sum(f.stat().st_size for f in cache.rglob("*") if f.is_file()) / 1e6, 1)

    setup_layers(sc, objs)
    timings["device"] = setup_render(sc, out, a)
    bpy.ops.wm.save_mainfile()
    frames = [int(x) for x in a.render_frames.split(",")] if a.render_frames else range(1, a.frames + 1)
    per = []
    for f in frames:
        sc.frame_set(f)
        sc.render.filepath = str(out / "render" / f"{f:04d}")
        t = time.time()
        bpy.ops.render.render(write_still=True)
        per.append(round(time.time() - t, 1))
        print(f"rendu img {f} ({len(LAYERS)} calques) en {per[-1]} s")
    timings["render_s_per_frame"] = per
    (out / "timings.json").write_text(json.dumps(timings, indent=2), encoding="utf-8")
    print("TIMINGS", json.dumps(timings))


main()
