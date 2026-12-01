r"""Test d'installation FLIP Fluids : un cylindre (« tentacule ») jaillit d'un bassin, simulation basse résolution
avec whitewater (écume, bulles, embruns), puis rendu Cycles d'une image en EXR multicouche.

Vérifie : l'add-on compilé se charge en mode console, le moteur calcule, les maillages et particules sont écrits,
le rendu sort les calques attendus.

Usage (depuis la racine du dépôt ; sans --factory-startup, pour charger l'add-on activé dans les préférences) :
    blender.exe -b --python blender\flip_install_test.py -- [--res 64] [--frames 30] [--render 20]
Sorties : data/raw/flip_test/ (scene.blend, cache/, render_####.exr)
"""

import argparse
import sys
import time
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "flip_test"


def args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=64)
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--render", type=int, default=20)
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    return ap.parse_args(argv)


def cube(name, loc, scale):
    bpy.ops.mesh.primitive_cube_add(location=loc)
    o = bpy.context.active_object
    o.name, o.scale = name, scale
    bpy.ops.object.transform_apply(scale=True)
    return o


def set_flip_type(o, kind):
    """Comme le bouton de l'interface : objet actif -> « Add FLIP fluid object », puis le type."""
    bpy.ops.object.select_all(action="DESELECT")
    o.select_set(True)
    bpy.context.view_layer.objects.active = o
    bpy.ops.flip_fluid_operators.flip_fluid_add()
    o.flip_fluid.object_type = kind


def build_scene(a):
    bpy.ops.wm.read_homefile(use_empty=True)
    sc = bpy.context.scene
    sc.frame_start, sc.frame_end = 1, a.frames
    sc.render.fps = 24

    domain = cube("Domain", (0, 0, 2), (2, 2, 2))            # 4 x 4 x 4 m, z de 0 à 4
    pool = cube("Pool", (0, 0, 0.65), (1.95, 1.95, 0.6))     # eau jusqu'à z = 1,25
    bpy.ops.mesh.primitive_cylinder_add(radius=0.3, depth=3, location=(0, 0, -1.2))
    tent = bpy.context.active_object
    tent.name = "Tentacle"
    for f, z in ((1, -1.2), (12, 2.0), (a.frames, 2.3)):     # jaillit en ~0,5 s
        tent.location.z = z
        tent.keyframe_insert("location", index=2, frame=f)

    for o, kind in ((domain, "TYPE_DOMAIN"), (pool, "TYPE_FLUID"), (tent, "TYPE_OBSTACLE")):
        set_flip_type(o, kind)
    tent.flip_fluid.obstacle.export_animated_mesh = True

    d = sc.flip_fluid.get_domain_properties()
    d.simulation.resolution = a.res
    d.cache.cache_directory = str(OUT / "cache")
    w = d.whitewater
    w.enable_whitewater_simulation = True
    w.enable_foam = w.enable_bubbles = w.enable_spray = True

    # caméra, lumière, monde
    bpy.ops.object.camera_add(location=(0, -9, 2.2), rotation=(1.5, 0, 0))
    sc.camera = bpy.context.active_object
    bpy.ops.object.light_add(type="SUN", location=(3, -3, 8), rotation=(0.6, 0.2, 0.4))
    bpy.context.active_object.data.energy = 4
    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.5, 0.6, 0.75, 1)
    sc.world = world
    return sc, domain


def setup_render(sc, frame):
    r = sc.render
    r.engine = "CYCLES"
    sc.cycles.samples = 16
    sc.cycles.device = "GPU"
    r.resolution_x, r.resolution_y, r.resolution_percentage = 640, 360, 100
    r.film_transparent = True
    r.image_settings.media_type = "MULTI_LAYER_IMAGE"      # Blender 5 : choisir d'abord le type de média,
    r.image_settings.file_format = "OPEN_EXR_MULTILAYER"   # seul format proposé ensuite
    r.image_settings.color_depth = "16"
    vl = sc.view_layers[0]
    vl.use_pass_z = True
    vl.use_pass_cryptomatte_object = True
    r.filepath = str(OUT / f"render_{frame:04d}")
    sc.frame_set(frame)


def main():
    a = args()
    OUT.mkdir(parents=True, exist_ok=True)
    mods = [m.module for m in bpy.context.preferences.addons]
    print("add-ons actifs FLIP :", [m for m in mods if "flip" in m])
    sc, domain = build_scene(a)
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT / "scene.blend"))

    t = time.time()
    res = bpy.ops.flip_fluid_operators.bake_fluid_simulation_cmd()
    print(f"bake : {res} en {time.time() - t:.1f} s")

    cache = OUT / "cache" / "bakefiles"
    for kind, pat in (("surface", "[0-9]*.bobj"), ("foam", "foam*.wwp"), ("bubble", "bubble*.wwp"), ("spray", "spray*.wwp")):
        files = sorted(cache.glob(pat)) if cache.exists() else []
        print(f"  {kind:7s}: {len(files)} fichiers, {sum(f.stat().st_size for f in files) / 1e6:.1f} Mo")
    setup_render(sc, a.render)
    bpy.ops.wm.save_mainfile()
    t = time.time()
    bpy.ops.render.render(write_still=True)
    print(f"rendu img {a.render} en {time.time() - t:.1f} s ->", sc.render.filepath)


main()
