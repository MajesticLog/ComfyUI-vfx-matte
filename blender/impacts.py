"""Catalogue des types d'impacts pour le générateur de simulations d'eau.

Chaque type est une fonction `build(rng, frames, fps) -> (objets_obstacles, params)` enregistrée dans IMPACTS.
- Les objets sont créés dans la scène courante, animés, et deviennent des obstacles FLIP animés.
- `params` (dict JSON) décrit le tirage, pour la traçabilité du dataset.
Repère commun : surface de l'eau au repos à z = 0, impact centré en (0, 0).

Pour ajouter un type : écrire une fonction build_xxx et l'ajouter à IMPACTS. Les sorties sont communes à tous les types.
"""

import math

import bpy

IMPACTS = {}


def register(name):
    def deco(fn):
        IMPACTS[name] = fn
        return fn
    return deco


def _key_loc_rot(o, frame, loc, rot):
    o.location, o.rotation_euler = loc, rot
    o.keyframe_insert("location", frame=frame)
    o.keyframe_insert("rotation_euler", frame=frame)


@register("tentacle")
def build_tentacle(rng, frames, fps):
    """Tentacule : tube effilé et courbé qui jaillit de l'eau, oscille, puis peut replonger."""
    p = {
        "radius": rng.uniform(0.3, 0.9),
        "length": rng.uniform(3.0, 6.0),
        "taper": rng.uniform(0.1, 0.4),                  # rayon du bout / rayon de la base
        "bend_deg": rng.uniform(60, 160),                # 38° sur 5,5 m se voyait à peine (essai r128)
        "rise_speed": rng.uniform(4.0, 14.0),             # m/s
        "lean_deg": rng.uniform(-25, 25),
        "heading_deg": rng.uniform(0, 360),
        "max_height_frac": rng.uniform(0.6, 0.95),        # part de la longueur qui sort de l'eau
        "dive_back": rng.random() < 0.4,
    }
    r, L = p["radius"], p["length"]
    bpy.ops.mesh.primitive_cone_add(vertices=24, radius1=r, radius2=r * p["taper"], depth=L,
                                    location=(0, 0, L / 2))
    o = bpy.context.active_object
    o.name = "Impactor_tentacle"
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.subdivide(number_cuts=12)               # assez de segments pour la courbure
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.scene.cursor.location = (0, 0, 0)
    bpy.ops.object.origin_set(type="ORIGIN_CURSOR")      # origine à la base
    bend = o.modifiers.new("bend", "SIMPLE_DEFORM")
    bend.deform_method, bend.deform_axis = "BEND", "X"    # courbe le tube vertical

    h_top = L * p["max_height_frac"]
    t_rise = max(2, round((h_top + L * 0.1) / p["rise_speed"] * fps))   # images pour sortir
    start = 1 + round(0.25 * fps)                          # 0,25 s d'eau calme au début
    lean, head = math.radians(p["lean_deg"]), math.radians(p["heading_deg"])
    rot = (lean * math.cos(head), lean * math.sin(head), 0)
    z0 = -L - 0.1
    _key_loc_rot(o, 1, (0, 0, z0), rot)
    _key_loc_rot(o, start, (0, 0, z0), rot)
    _key_loc_rot(o, start + t_rise, (0, 0, h_top - L), rot)
    end_z = z0 if p["dive_back"] else h_top - L + 0.2
    _key_loc_rot(o, frames, (0, 0, end_z), (rot[0] * 1.3, rot[1] * 1.3, 0))
    for f, a in ((start, 0.2), (start + t_rise, 1.0), (frames, 0.6)):
        bend.angle = math.radians(p["bend_deg"]) * a
        bend.keyframe_insert("angle", frame=f)
    p.update(start_frame=start, rise_frames=t_rise)
    return [o], p
