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
        [--render-frames 24,48,72] [--size auto|LxH] [--samples 32] [--camera-mode auto|fit|close] [--out data/raw/water]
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
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from impacts import IMPACTS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FPS = 24
DOMAIN = (10.0, 10.0, 7.0)      # x, y, z (m) ; eau au repos de z = -2 à 0
WATER_DEPTH = 2.0
FAR_SIZE = 400.0                # mer lointaine (m)
FAR_OVERLAP = 0.3               # recouvrement mer lointaine / bord du bassin (m) : le bord FLIP s'abaisse sur ~2 cellules
HDRI_DIR = ROOT / "data" / "hdri"   # ciels Poly Haven (CC0), voir data/hdri/LICENCES.md
WW_SCALE = 0.006                 # taille des particules whitewater (défaut FLIP 0,008 : billes trop grosses)
GLOSSY_CLAMP = 3.0               # luminance max du ciel vue dans les reflets/réfractions (cache le disque solaire)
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
    ap.add_argument("--size", default="auto")              # auto = 1088x1920 ou 1920x1088 au hasard
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--camera-mode", default="auto", choices=["auto", "fit", "close"])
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
    # flou de mouvement (embruns filés, comme sur une vraie prise de vue) et particules plus fines
    w.generate_whitewater_motion_blur_data = True
    s.generate_motion_blur_data = True
    r = d.render
    r.render_whitewater_motion_blur = r.render_surface_motion_blur = True
    r.whitewater_particle_scale = WW_SCALE
    sc.render.use_motion_blur = True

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
    # mer lointaine non simulée : plan de 400 m, troué et recalé sur le niveau réel après le bake (fit_far_sea)
    bpy.ops.mesh.primitive_plane_add(size=FAR_SIZE, location=(0, 0, 0))
    far = bpy.context.active_object
    far.name = "Sea_far"
    far.data.materials.append(mats["M_water"])
    GROUPS["C_water"] = GROUPS["C_water"] + ["Sea_far"]

    params.update(impact=a.impact, seed=a.seed, resolution=a.res, frames=a.frames, fps=FPS, domain_m=DOMAIN,
                  water_depth_m=WATER_DEPTH, world=setup_world(sc, rng))
    return sc, objs, params, rng


def setup_world(sc, rng):
    """Ciel HDRI (Poly Haven, CC0) tiré au sort, tourné et dosé au hasard ; pas de lampe soleil.
    Pour les rayons de reflet et de réfraction, le ciel est écrêté à GLOSSY_CLAMP : le disque du soleil
    n'apparaît pas comme une tache dans l'eau, mais il éclaire et fait des ombres normalement."""
    files = sorted(HDRI_DIR.glob("*.hdr"))
    hdri = rng.choice(files)
    rot, strength = rng.uniform(0, 2 * math.pi), rng.uniform(0.6, 1.4)
    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    nt = world.node_tree
    N, L = nt.nodes, nt.links
    bg = N["Background"]
    tc, mp, env = N.new("ShaderNodeTexCoord"), N.new("ShaderNodeMapping"), N.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(str(hdri))
    mp.inputs["Rotation"].default_value[2] = rot
    L.new(tc.outputs["Generated"], mp.inputs["Vector"])
    L.new(mp.outputs["Vector"], env.inputs["Vector"])
    dark = N.new("ShaderNodeMix")                       # min(ciel, GLOSSY_CLAMP) canal par canal
    dark.data_type, dark.blend_type = "RGBA", "DARKEN"
    dark.inputs["Factor"].default_value = 1.0
    dark.inputs[7].default_value = (GLOSSY_CLAMP,) * 3 + (1,)
    L.new(env.outputs["Color"], dark.inputs[6])
    lp, mx = N.new("ShaderNodeLightPath"), N.new("ShaderNodeMath")
    mx.operation = "MAXIMUM"
    L.new(lp.outputs["Is Glossy Ray"], mx.inputs[0])
    L.new(lp.outputs["Is Transmission Ray"], mx.inputs[1])
    sel = N.new("ShaderNodeMix")
    sel.data_type = "RGBA"
    L.new(mx.outputs["Value"], sel.inputs["Factor"])
    L.new(env.outputs["Color"], sel.inputs[6])
    L.new(dark.outputs[2], sel.inputs[7])
    L.new(sel.outputs[2], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = strength
    sc.world = world
    return {"hdri": hdri.stem, "rotation_rad": rot, "strength": strength}


def effect_points(sc, objs, frames, step=3):
    """Points de l'effet sur toute la durée (monde) : sommets des embruns/écume et coins de l'objet."""
    import numpy as np
    pts, obj_pts = [], []
    dg = bpy.context.evaluated_depsgraph_get()
    for f in range(1, frames + 1, step):
        sc.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        for name in ("whitewater_spray", "whitewater_foam"):
            o = bpy.data.objects.get(name)
            if o is None:
                continue
            e = o.evaluated_get(dg)
            m = e.to_mesh()
            mw = e.matrix_world
            co = np.empty(len(m.vertices) * 3, np.float32)
            m.vertices.foreach_get("co", co)
            co = co.reshape(-1, 3)[::7]
            M = np.array(mw)
            pts.append(co @ M[:3, :3].T + M[:3, 3])
            e.to_mesh_clear()
        for o in objs:
            e = o.evaluated_get(dg)
            obj_pts += [tuple(e.matrix_world @ Vector(c)) for c in e.bound_box]
    pts = np.concatenate(pts) if pts else np.zeros((0, 3))
    return pts, obj_pts


def camera_only(mat):
    """Copie du matériau visible seulement des rayons caméra (transparent pour reflets, réfractions, ombres)."""
    m = mat.copy()
    m.name = mat.name + "_camera_only"
    nt = m.node_tree
    out = nt.nodes["Material Output"]
    bsdf = out.inputs["Surface"].links[0].from_node
    lp, tr, mix = (nt.nodes.new(t) for t in ("ShaderNodeLightPath", "ShaderNodeBsdfTransparent", "ShaderNodeMixShader"))
    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs[0])
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(bsdf.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    return m


def fit_far_sea(sc):
    """Raccorde la mer lointaine au bassin simulé, sans marche ni chevauchement.

    Au repos, la surface FLIP flotte quelques cm au-dessus de z = 0 (rayon des particules) : une mer lointaine
    posée à z = 0 laissait une marche visible au bord du domaine. On mesure le niveau (médiane des sommets à
    l'image 1) et l'emprise du maillage, puis on remplace le plan par un anneau : carré de FAR_SIZE m troué au
    centre, au même niveau, recouvrant le bord du bassin de FAR_OVERLAP m (3 mm plus bas, pas de z-fighting).
    Le trou est fermé par une face vue seulement des rayons caméra : elle bouche les creux de vagues qui
    descendent sous l'anneau (sinon fentes d'alpha nul) sans modifier les réfractions du bassin.
    """
    import numpy as np
    sc.frame_set(1)
    o = bpy.data.objects["fluid_surface"]
    e = o.evaluated_get(bpy.context.evaluated_depsgraph_get())
    m = e.to_mesh()
    co = np.empty(len(m.vertices) * 3, np.float32)
    m.vertices.foreach_get("co", co)
    M = np.array(e.matrix_world)
    co = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
    e.to_mesh_clear()
    level = float(np.median(co[:, 2]))
    hx = float(np.abs(co[:, 0]).max()) - FAR_OVERLAP
    hy = float(np.abs(co[:, 1]).max()) - FAR_OVERLAP
    R, z = FAR_SIZE / 2, level - 0.003
    verts = [(-R, -R, z), (R, -R, z), (R, R, z), (-R, R, z),
             (-hx, -hy, z), (hx, -hy, z), (hx, hy, z), (-hx, hy, z)]
    faces = [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7)]
    far = bpy.data.objects["Sea_far"]
    old = far.data
    mesh = bpy.data.meshes.new("Sea_far_ring")
    mesh.from_pydata(verts, [], faces)
    mesh.materials.append(old.materials[0])
    mesh.materials.append(camera_only(old.materials[0]))
    mesh.polygons[4].material_index = 1    # bouche-trou : ne voit que les rayons caméra passant dans un creux
    far.data = mesh
    bpy.data.meshes.remove(old)
    far.location = (0, 0, 0)
    return {"level_m": round(level, 4), "hole_half_m": [round(hx, 3), round(hy, 3)]}


def setup_camera(sc, objs, rng, a):
    """Mode « fit » : tout l'effet (embruns/écume entre les centiles 1 et 99, objet entier, sur toute la durée)
    tient dans l'image. Mode « close » : cadrage serré, l'effet déborde. Orientation portrait/paysage au hasard."""
    import numpy as np
    pts, obj_pts = effect_points(sc, objs, a.frames)
    P = pts
    lo = np.percentile(P, 1, axis=0) if len(P) > 50 else np.full(3, np.inf)
    hi = np.percentile(P, 99, axis=0) if len(P) > 50 else np.full(3, -np.inf)
    O = np.array(obj_pts)
    lo, hi = np.minimum(lo, O.min(0)), np.maximum(hi, O.max(0))
    lo[2] = max(lo[2], -0.5)                             # rien d'utile sous l'eau
    center, radius = (lo + hi) / 2, float(np.linalg.norm(hi - lo) / 2)

    if a.size == "auto":
        a.size = "1088x1920" if rng.random() < 0.5 else "1920x1088"
    w, h = (int(v) for v in a.size.split("x"))
    sc.render.resolution_x, sc.render.resolution_y = w, h
    mode = "fit" if rng.random() < 0.5 else "close"
    if a.camera_mode != "auto":
        mode = a.camera_mode
    bpy.ops.object.camera_add()
    cam = bpy.context.active_object
    cam.data.lens = rng.uniform(24, 70)
    cam.data.sensor_fit = "AUTO"
    sensor = cam.data.sensor_width
    fov_long = 2 * math.atan(sensor / 2 / cam.data.lens)
    fov_short = 2 * math.atan(sensor * min(w, h) / max(w, h) / 2 / cam.data.lens)
    yaw, elev = rng.uniform(0, 2 * math.pi), math.radians(rng.uniform(2, 18))
    direction = Vector((math.cos(elev) * math.sin(yaw), -math.cos(elev) * math.cos(yaw), math.sin(elev)))
    if mode == "fit":
        dist = radius * 1.15 / math.sin(fov_short / 2)
        aim = Vector(center)
    else:
        dist = radius * rng.uniform(0.5, 0.9) / math.sin(fov_short / 2)   # 0,35-0,7 : caméra dans la gerbe
        aim = Vector((center[0], center[1], rng.uniform(lo[2], center[2])))
    dist = max(dist, 3.0)
    cam.location = aim + direction * dist
    if cam.location.z < 0.5:                             # caméra au-dessus de l'eau
        cam.location.z = 0.5
    cam.rotation_euler = (aim - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam.data.clip_end = 1000
    sc.camera = cam
    return {"mode": mode, "size": a.size, "lens": cam.data.lens, "loc": tuple(cam.location), "aim": tuple(aim),
            "effect_bbox": [lo.tolist(), hi.tolist()], "fov_long_deg": math.degrees(fov_long)}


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
    sc, objs, params, rng = build_scene(a, out)
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "scene.blend"))
    (out / "params.json").write_text(json.dumps(params, indent=2, default=list), encoding="utf-8")

    t = time.time()
    res = bpy.ops.flip_fluid_operators.bake_fluid_simulation_cmd()
    timings["bake_s"] = round(time.time() - t, 1)
    print(f"bake : {res} en {timings['bake_s']} s")
    cache = out / "cache"
    timings["cache_mb"] = round(sum(f.stat().st_size for f in cache.rglob("*") if f.is_file()) / 1e6, 1)

    params["far_sea"] = fit_far_sea(sc)
    print("mer lointaine :", params["far_sea"])
    t = time.time()
    params["camera"] = setup_camera(sc, objs, rng, a)
    timings["camera_s"] = round(time.time() - t, 1)
    (out / "params.json").write_text(json.dumps(params, indent=2, default=list), encoding="utf-8")
    print("caméra :", params["camera"]["mode"], params["camera"]["size"], "ciel :", params["world"]["hdri"])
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
