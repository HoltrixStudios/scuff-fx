# SPDX-License-Identifier: GPL-3.0-or-later
"""Puts the marks on an object and takes them off again.

The user's material is never edited: the object gets its own copy with our nodes in it, the original waits untouched."""

import json
from collections import Counter
from contextlib import contextmanager

import bpy
import numpy as np
from mathutils import Vector

from . import looks, place
from .looks import LOOKS, ORDER, TAG

TYPES = {"MESH", "CURVE", "SURFACE", "FONT"}
ALPHA = "Scuff FX Alpha"
SHADERS = {"BSDF_PRINCIPLED", "BSDF_GLASS", "BSDF_GLOSSY", "BSDF_REFRACTION", "BSDF_METALLIC", "BSDF_DIFFUSE", "SUBSURFACE_SCATTERING"}
BENDS = {"ARMATURE", "CAST", "CURVE", "DISPLACE", "HOOK", "LAPLACIANDEFORM", "LATTICE", "MESH_DEFORM", "SHRINKWRAP", "SIMPLE_DEFORM", "SMOOTH",
         "CORRECTIVE_SMOOTH", "LAPLACIANSMOOTH", "SURFACE_DEFORM", "WARP", "WAVE", "CLOTH", "SOFT_BODY", "MESH_CACHE", "MESH_SEQUENCE_CACHE", "NODES"}
KEEPS = BENDS - {"NODES"} | {"SUBSURF", "MULTIRES", "MIRROR", "EDGE_SPLIT", "WEIGHTED_NORMAL", "TRIANGULATE"}      # these leave the material slots of the faces alone


# ---------------------------------------------------------------- one click on many objects

_bin, _known = None, {}


@contextmanager
def together():
    """Blender walks through the whole file for every datablock it deletes. So one click collects them and deletes once at its end."""
    global _bin
    if _bin is not None:
        yield
        return
    _bin = []
    try:
        yield
    finally:
        old, _bin = _bin, None
        _known.clear()
        _empty(old)


def _throw(*ids):
    """These can go when the click is done, if nothing uses them any more."""
    with together():
        _bin.extend(ids)


def _empty(ids):
    left = {i for i in ids if i is not None}
    while True:                                              # what is only used by something deleted here comes free in the next round
        left |= {t for t in bpy.data.node_groups if t.get(TAG) in {"inner", "look"}}
        free = {i for i in left if i.users - (1 if i.use_fake_user and isinstance(i, bpy.types.NodeTree) else 0) <= 0}
        if left and bpy.app.version < (5, 0, 0):             # the number of users stays too high there once an object was duplicated: look up who it is
            real = bpy.data.user_map(subset=left)
            free |= {i for i in left if not real.get(i) and (isinstance(i, bpy.types.NodeTree) or not i.use_fake_user)}
        if not free:
            break
        left -= free
        bpy.data.batch_remove(free)
    images = [im for im in bpy.data.images if im.get(TAG) == "prints" and im.users == 0]
    if images:
        bpy.data.batch_remove(images)


# ---------------------------------------------------------------- animation of node values

def _bags(act, slot):
    """What holds the curves of an action. Since Blender 4.4 one action can hold those of others too, each in a slot of its own."""
    if not hasattr(act, "layers"):                           # before Blender 4.4
        return [act]
    return [b for layer in act.layers for strip in layer.strips for b in getattr(strip, "channelbags", ()) if b.slot_handle == slot]


def _curves(act, slot):
    return [c for b in _bags(act, slot) for c in b.fcurves]


def _curve_owners(tree):
    """The curves of this tree (or object)."""
    for act, slot in {_plays(u) for u in _uses(tree.animation_data)}:
        yield from _curves(act, slot)


def animated(tree):
    ad = tree.animation_data
    return set() if ad is None else {c.data_path for c in _curve_owners(tree)} | {d.data_path for d in ad.drivers}


def _motion(x):
    """The curves and drivers of a tree or material, to compare them with those of another one."""
    ad, out = x.animation_data, set()
    if ad is None:
        return out
    for c in _curve_owners(x):
        keys = [(tuple(k.co), tuple(k.handle_left), tuple(k.handle_right), k.interpolation, k.easing) for k in c.keyframe_points]
        out.add((c.data_path, c.array_index, c.mute, c.extrapolation, str(keys), str([_props(m, {"active", "show_expanded"}) for m in c.modifiers])))
    for c in ad.drivers:
        d = c.driver                                         # what a driver reads from its own material is another one in the copy
        reads = [(v.name, v.type, [(t.id.name_full if t.id and t.id_type not in {"MATERIAL", "NODETREE"} else "", t.data_path) for t in v.targets]) for v in d.variables]
        out.add((c.data_path, c.array_index, c.mute, d.type, d.expression, str(reads)))
    return out


def _plays(u):
    """Action and slot of an animation data block or an NLA strip."""
    return u.action, getattr(u, "action_slot_handle", 0)


def _uses(ad):
    return [] if ad is None else [u for u in [ad] + [s for t in ad.nla_tracks for s in t.strips] if u.action]


def _shared(act, slot, tree):
    """Does anything but this tree play this action (and slot)?"""
    for x in bpy.data.user_map(subset={act})[act]:
        for y in (x, getattr(x, "node_tree", None)):
            if y is not None and y != tree and any(_plays(u) == (act, slot) for u in _uses(getattr(y, "animation_data", None))):
                return True
    return False


def _own_curves(tree, paths):
    """Curves of these inputs are about to move. Where another material plays them too, this tree first gets its own action, in the NLA as well."""
    ad, new = tree.animation_data, {}
    for u in _uses(ad):
        act, slot = _plays(u)
        if act not in new:
            if not any(c.data_path in paths for c in _curves(act, slot)) or not _shared(act, slot, tree):
                continue
            new[act] = act.copy()
            _throw(new[act])                                 # goes again when the material it is for does not stay
        u.action = new[act]
        if slot and u.action_slot_handle != slot:
            u.action_slot = next(s for s in new[act].slots if s.handle == slot)


def _move(tree, path, to):
    """What plays on one input plays on another one from now on: keys and drivers. What played there before goes."""
    ad = tree.animation_data
    if ad is None or path == to or path not in animated(tree):
        return
    _own_curves(tree, {path, to})
    for d in [d for d in ad.drivers if d.data_path == to]:
        ad.drivers.remove(d)
    for act, slot in {_plays(u) for u in _uses(ad)}:
        for bag in _bags(act, slot):
            here = [c for c in bag.fcurves if c.data_path == path]
            if here:
                for c in [c for c in bag.fcurves if c.data_path == to]:
                    bag.fcurves.remove(c)
                for c in here:
                    c.data_path = to
    for d in ad.drivers:
        if d.data_path == path:
            d.data_path = to


def _neutral(m):
    """Older Blender versions put this modifier on every new driver, it changes nothing."""
    return m.type == "GENERATOR" and m.mode == "POLYNOMIAL" and m.poly_order == 1 and tuple(m.coefficients) == (0, 1) and not m.use_additive and not m.use_restricted_range and not m.use_influence


def _ours(d):
    """Is this driver the one from _follow, as it was made?"""
    v = d.driver.variables
    return (d.driver.type == "SUM" and len(v) == 1 and v[0].name == "v" and v[0].type == "SINGLE_PROP" and all(_neutral(m) for m in d.modifiers) and not d.mute
            and v[0].targets[0].id_type in {"MATERIAL", "NODETREE"} and ".inputs[" in v[0].targets[0].data_path)


def _follow(socket, source, owner, path):
    """Our input follows an animated value. It is read from the user's own untouched material (or group), which has the same animation."""
    value = source.default_value
    for i in range(len(value)) if hasattr(value, "__len__") else (-1,):
        fc = socket.driver_add("default_value", i) if i >= 0 else socket.driver_add("default_value")
        fc.driver.type = "SUM"
        var = fc.driver.variables.new()
        var.name = "v"
        tg = var.targets[0]
        tg.id_type = "MATERIAL" if isinstance(owner, bpy.types.Material) else "NODETREE"
        tg.id = owner
        tg.data_path = path + (f"[{i}]" if i >= 0 else "")


# ---------------------------------------------------------------- our nodes in a material

def _role(node):
    return node.get(TAG) if node.type == "GROUP" else None


def _same(a, b):
    a, b = (tuple(x) if hasattr(x, "__len__") and not isinstance(x, str) else x for x in (a, b))
    return a == b


def _targets(tree):
    """Surface shaders of this tree that are connected to something."""
    return [n for n in tree.nodes if n.type in SHADERS and any(o.is_linked for o in n.outputs)]


def _has_shader(tree, seen=None):
    seen = seen or set()
    if tree is None or tree.name_full in seen:
        return False
    seen.add(tree.name_full)
    return bool(_targets(tree)) or any(n.type == "GROUP" and _has_shader(n.node_tree, seen) for n in tree.nodes)


def _sees_through(tree):
    for n in tree.nodes:
        if n.type in {"BSDF_GLASS", "BSDF_REFRACTION"} and any(o.is_linked for o in n.outputs):
            return True
        if n.type == "BSDF_PRINCIPLED" and (n.inputs["Transmission Weight"].is_linked or n.inputs["Transmission Weight"].default_value > .1):
            return True
        if n.type == "GROUP" and not _role(n) and n.node_tree and _sees_through(n.node_tree):
            return True
    return False


def _names(node):
    c = "Base Color" if "Base Color" in node.inputs else "Color"
    out = {} if node.type in {"BSDF_GLASS", "BSDF_REFRACTION"} else {"Color": c}
    if node.type not in {"BSDF_DIFFUSE", "SUBSURFACE_SCATTERING"}:
        out["Roughness"] = "Roughness"
    for k in ("Normal", "Coat Roughness", "Coat Normal"):
        if k in node.inputs:
            out[k] = k
    return out


def _route(tree, link_from, muted, to):
    ln = tree.links.new(link_from, to)
    if muted:
        ln.is_muted = True


@contextmanager
def _quiet(tree):
    """After a change that reaches an output, Blender checks every node tree in the file. So the output is unplugged while we work."""
    cut = [(l.from_socket, l.to_socket, l.is_muted) for l in tree.links if l.to_node.type in {"OUTPUT_MATERIAL", "GROUP_OUTPUT"} and l.to_socket.type == "SHADER"]
    for _, to, _ in cut:
        for ln in list(to.links):
            tree.links.remove(ln)
    try:
        yield
    finally:
        for src, to, muted in cut:
            _route(tree, src, muted, to)


def insert(tree, finish, origin=None, made=None):
    """Our Finish group in front of every surface shader. Shaders inside the user's groups get a private copy of that group."""
    made = {} if made is None else made
    moving, shaders = animated(tree), _targets(tree)          # before the output is unplugged
    source = origin.node_tree if isinstance(origin, bpy.types.Material) else origin
    there = animated(source) if source else set()
    with _quiet(tree):
        for n in shaders:
            g = tree.nodes.new("ShaderNodeGroup")
            g.node_tree = finish
            g.name = g.label = "Scuff FX"
            g[TAG] = "finish"
            g.location = (n.location.x - 190, n.location.y - 60)
            g.width = 150
            g.parent = n.parent
            for ours, theirs in _names(n).items():
                s, i = n.inputs[theirs], g.inputs[ours]
                if s.is_linked:
                    ln = s.links[0]
                    src, muted = ln.from_socket, ln.is_muted
                    _route(tree, src, muted, i)
                i.default_value = s.default_value
                path = s.path_from_id("default_value")
                if path in moving and path in there and {x for x in _motion(tree) if x[0] == path} == {x for x in _motion(source) if x[0] == path}:
                    _follow(i, s, origin, "node_tree." + path if isinstance(origin, bpy.types.Material) else path)
                elif path in moving:                         # keys or a driver the user set while the marks were on
                    _move(tree, path, i.path_from_id("default_value"))
                tree.links.new(g.outputs[ours], s)
        for n in list(tree.nodes):
            if n.type == "GROUP" and not _role(n) and _has_shader(n.node_tree):
                src = n.node_tree
                if src.get(TAG) == "inner":
                    continue
                if src not in made:
                    cp = made[src] = src.copy()
                    cp.name = f"ScuffFX {src.name}"
                    cp[TAG] = "inner"
                    cp["scuff_fx_from"] = src
                    insert(cp, finish, src, made)
                n.node_tree = made[src]


def _film(tree):
    """How much light the marks let through, and how much grease shows by itself."""
    clear = _sees_through(tree)
    return .5 if clear else 0.0, .16 if clear else .10 if _has_shader(tree) else .20


# A label or logo is often a flat part with a picture that is see-through around the letters. Marks must not lie on that empty area.
# Even transparency (lens glass, a window) is a real surface and keeps its marks.

def _picture(socket, path, seen):
    """Does a picture drive this input? path: the group nodes we came in through."""
    for ln in socket.links:
        n = ln.from_node
        if (n, path) in seen:
            continue
        seen.add((n, path))
        if n.type in {"TEX_IMAGE", "VERTEX_COLOR"}:
            return True
        if n.type == "GROUP_INPUT":
            ins = [i for i in path[-1].inputs if i.identifier == ln.from_socket.identifier] if path else []
            inside = path[:-1]
        elif n.type == "GROUP" and n.node_tree:
            ins, inside = _ends(n.node_tree, ln.from_socket.identifier), (*path, n)
        else:
            ins, inside = n.inputs, path
        if any(_picture(i, inside, seen) for i in ins):
            return True
    return False


def _ends(tree, identifier):
    return [i for n in tree.nodes if n.type == "GROUP_OUTPUT" and n.is_active_output for i in n.inputs if i.identifier == identifier]


def _opacity(socket, path=()):
    """What makes the shader in this input see-through. None: solid. Otherwise a small description, see _opacity_value."""
    if not socket.is_linked:
        return None
    ln = socket.links[0]
    n = ln.from_node
    if _role(n) == "cover":
        return _opacity(n.inputs["Surface"], path)
    if n.type == "REROUTE":
        return _opacity(n.inputs[0], path)
    if n.type == "BSDF_TRANSPARENT":
        return ("clear",)
    if n.type == "BSDF_PRINCIPLED":
        return ("input", n.name, "Alpha") if _picture(n.inputs["Alpha"], path, set()) else None
    if n.type == "MIX_SHADER":
        a, b = (_opacity(i, path) for i in n.inputs[1:3])
        if ("clear",) in (a, b) and not _picture(n.inputs[0], path, set()):
            return b if a == ("clear",) else a
        return ("mix", n.name, a, b) if a or b else None
    if n.type == "ADD_SHADER":
        return next((d for d in (_opacity(i, path) for i in n.inputs) if d and d != ("clear",)), None)
    if n.type == "GROUP" and n.node_tree:
        for i in _ends(n.node_tree, ln.from_socket.identifier):
            d = _opacity(i, (*path, n))
            return ("group", n.name, i.identifier, d) if d else None
    return None


def _opacity_value(tree, d):
    """The number or socket for such a description. Nodes we need for it are marked and go when the marks go."""
    if d is None or d == ("clear",):
        return 0.0 if d else 1.0
    n = tree.nodes[d[1]]
    if d[0] == "input":
        i = n.inputs[d[2]]
        return i.links[0].from_socket if i.is_linked else i.default_value
    if d[0] == "mix":
        m = tree.nodes.new("ShaderNodeMix")
        m[TAG] = "alpha"
        m.location = (n.location.x, n.location.y - 180)
        m.hide = True
        f = n.inputs[0]
        for i, v in ((0, f.links[0].from_socket if f.is_linked else f.default_value), (2, _opacity_value(tree, d[2])), (3, _opacity_value(tree, d[3]))):
            _give(tree, v, m.inputs[i])
        return m.outputs[0]
    t, name = n.node_tree, f"{ALPHA} {d[2]}"
    if name not in n.outputs:
        t.interface.new_socket(name, in_out="OUTPUT", socket_type="NodeSocketFloat")
        v = _opacity_value(t, d[3])
        for o in t.nodes:
            if o.type == "GROUP_OUTPUT":
                _give(t, v, o.inputs[name])
    return n.outputs[name]


def _give(tree, v, to):
    if isinstance(v, bpy.types.NodeSocket):
        tree.links.new(v, to)
    else:
        to.default_value = v


def _strip_alpha(tree):
    for n in [n for n in tree.nodes if n.get(TAG) == "alpha"]:
        tree.nodes.remove(n)
    if tree.get(TAG) == "inner":
        for i in [i for i in tree.interface.items_tree if i.item_type == "SOCKET" and i.name.startswith(ALPHA)]:
            tree.interface.remove(i)


def _relief(socket):
    """The user's own normal map or bump of the shader behind this input. Bare metal keeps that shape: clips, ribs and letters are often only drawn by it."""
    for ln in socket.links:
        n = ln.from_node
        if n.type in SHADERS:
            i = n.inputs.get("Normal")
            if i and i.is_linked and _role(i.links[0].from_node) == "finish":
                i = i.links[0].from_node.inputs["Normal"]
            return i.links[0].from_socket if i and i.is_linked and not i.links[0].is_muted else None
        if n.type == "REROUTE":
            return _relief(n.inputs[0])
        if n.type in {"MIX_SHADER", "ADD_SHADER"}:
            return next((s for s in map(_relief, (i for i in n.inputs if i.type == "SHADER")) if s), None)
    return None


def insert_cover(tree, cover, film):
    for n in list(tree.nodes):
        if n.type == "OUTPUT_MATERIAL" and n.inputs["Surface"].is_linked:
            ln = n.inputs["Surface"].links[0]
            src, muted = ln.from_socket, ln.is_muted
            g = tree.nodes.new("ShaderNodeGroup")
            g.node_tree = cover
            g.name = g.label = "Scuff FX Top"
            g[TAG] = "cover"
            g.location = (n.location.x - 170, n.location.y + 110)
            g.width = 150
            g.parent = n.parent
            g.inputs["See-through"].default_value, g.inputs["Film"].default_value = film
            clear = _opacity(n.inputs["Surface"])
            g["alpha"] = repr(clear)
            _give(tree, _opacity_value(tree, clear), g.inputs["Alpha"])
            relief = _relief(n.inputs["Surface"])
            if relief:
                tree.links.new(relief, g.inputs["Normal"])
            tree.links.remove(ln)
            _route(tree, src, muted, g.inputs["Surface"])
            tree.links.new(g.outputs["Surface"], n.inputs["Surface"])


def dressed(tree, finish, cover, film=None):
    """Are all our nodes in place, so that only the marks behind them have to change?"""
    for n in _targets(tree):
        for theirs in _names(n).values():
            f = n.inputs[theirs].links[0].from_node if n.inputs[theirs].is_linked else None
            if f is None or _role(f) != "finish" or f.node_tree != finish:
                return False
    for n in tree.nodes:
        if n.type == "OUTPUT_MATERIAL" and n.inputs["Surface"].is_linked:
            f = n.inputs["Surface"].links[0].from_node
            if _role(f) != "cover" or f.node_tree != cover or not _same([round(f.inputs[k].default_value, 5) for k in ("See-through", "Film")], film) or f.get("alpha") != repr(_opacity(f.inputs["Surface"])):
                return False
            if (f.inputs["Normal"].links[0].from_socket if f.inputs["Normal"].is_linked else None) != _relief(f.inputs["Surface"]):
                return False
        elif n.type == "GROUP" and not _role(n) and _has_shader(n.node_tree) and (n.node_tree.get(TAG) != "inner" or not dressed(n.node_tree, finish, cover)):
            return False
    return True


@together()
def strip(tree):
    """Take our nodes out again. What the user changed meanwhile (values, links, keyframes on our inputs) goes back to the shader."""
    _strip(tree, "cover")
    with _quiet(tree):
        _strip(tree, "finish")
        _strip_inner(tree)
        _strip_alpha(tree)
    ad = tree.animation_data
    if ad and ad.action is None and not ad.drivers and not ad.nla_tracks:
        tree.animation_data_clear()


def _strip(tree, role):
    for g in [n for n in tree.nodes if _role(n) == role]:
        for d in [d for d in (tree.animation_data.drivers if tree.animation_data else ()) if _ours(d) and d.data_path in {i.path_from_id("default_value") for i in g.inputs if hasattr(i, "default_value")}]:
            tree.animation_data.drivers.remove(d)            # a driver of the user on our input goes back to the shader with it
        for name in [o.name for o in g.outputs]:
            o, i = g.outputs[name], g.inputs[name]
            src = (i.links[0].from_socket, i.links[0].is_muted) if i.is_linked else None
            for ln in list(o.links):
                to = ln.to_socket
                mine, theirs = (x.path_from_id("default_value") if hasattr(x, "default_value") else "" for x in (i, to))
                had = animated(tree)
                if mine and theirs and i.type == to.type:
                    _move(tree, mine, theirs)
                if mine and (mine in had or theirs not in had) and not i.is_linked and "Normal" not in name and not _same(i.default_value, to.default_value):
                    if i.type == to.type:
                        to.default_value = i.default_value
                if src:
                    _route(tree, src[0], src[1], to)
                else:
                    tree.links.remove(ln)
        tree.nodes.remove(g)


def _strip_inner(tree):
    done = {}
    for n in list(tree.nodes):
        t = n.node_tree if n.type == "GROUP" else None
        if t is None or t.get(TAG) != "inner":
            continue
        if t not in done:
            mine = t.copy()                                # another material may still use the marked one
            strip(mine)
            src = mine.get("scuff_fx_from")
            if src is not None and same_tree(mine, src):
                _throw(mine)
                done[t] = src
            else:
                if src is not None:
                    mine.name = src.name
                for k in (TAG, "scuff_fx_from"):
                    if k in mine:
                        del mine[k]
                done[t] = mine
        n.node_tree = done[t]
    _throw(*done)


# ---------------------------------------------------------------- did the user change something meanwhile

LOOKS_ONLY = {"rna_type", "name", "select", "warning_propagation", "location", "location_absolute", "width", "width_hidden", "height", "hide", "label",
              "color", "use_custom_color", "show_options", "show_preview", "show_texture", "use_fake_user", "use_extra_user", "tag",
              "active_preview", "paint_active_slot", "paint_clone_slot", "color_tag",
              "asset_data"}                                          # a copy never is an asset


def _props(x, skip=()):
    out = {}
    for p in x.bl_rna.properties:
        if p.identifier in skip or p.is_readonly and p.type != "COLLECTION" or p.identifier in LOOKS_ONLY:
            continue
        if p.type in {"BOOLEAN", "INT", "FLOAT", "ENUM", "STRING"}:
            v = getattr(x, p.identifier)
            out[p.identifier] = tuple(np.ravel(v).tolist()) if getattr(p, "is_array", False) else (sorted(v) if isinstance(v, set) else v)
        elif p.type == "POINTER":
            v = getattr(x, p.identifier)
            if v is None or isinstance(v, bpy.types.ID):
                out[p.identifier] = v.name_full if v else None
    return out


def sig_tree(tree, skip=()):
    out = {}
    for n in tree.nodes:
        d = {"type": n.bl_idname, "props": _props(n)}
        for way in ("inputs", "outputs"):
            for i, s in enumerate(getattr(n, way)):
                if hasattr(s, "default_value") and s.path_from_id("default_value") not in skip:
                    v = s.default_value
                    d[f"{way}{i}"] = v.name_full if isinstance(v, bpy.types.ID) else tuple(v) if hasattr(v, "__len__") and not isinstance(v, str) else v
        ramp, curve = getattr(n, "color_ramp", None), getattr(n, "mapping", None)
        if ramp:
            d["ramp"] = [(e.position, tuple(e.color)) for e in ramp.elements] + [ramp.interpolation, ramp.color_mode, ramp.hue_interpolation]
        if isinstance(curve, bpy.types.CurveMapping):
            d["curve"] = [[(tuple(p.location), p.handle_type) for p in c.points] for c in curve.curves]
        out[n.name] = d
    out["links"] = sorted((l.from_node.name, l.from_socket.identifier, l.to_node.name, l.to_socket.identifier, l.is_muted) for l in tree.links)
    return out


def same_tree(a, b):
    """a: what was marked, b: what it was made from. Keys that b has and a has not are no reason to keep a."""
    skip = animated(a) | animated(b)
    return sig_tree(a, skip) == sig_tree(b, skip) and _motion(a) <= _motion(b)


def same_material(a, b):
    return _props(a) == _props(b) and _motion(a) <= _motion(b) and same_tree(a.node_tree, b.node_tree)


# ---------------------------------------------------------------- one object

def why_not(obj):
    if obj is None:
        return "Select an object first"
    if obj.type not in TYPES:
        return f"{obj.name}: works on meshes, curves and text only"
    if obj.library or obj.override_library:
        return f"{obj.name} is linked from another file. Make it local first"
    if obj.mode != "OBJECT":
        return "Leave Edit Mode first"
    if min(abs(x) for x in obj.matrix_world.to_scale()) < 1e-9:
        return f"{obj.name} has a scale of zero"
    if not obj.material_slots and (obj.data.library or obj.data.override_library):
        return f"{obj.name}: its mesh is linked from another file and has no material slot. Make the mesh local first"
    return None


def marked(obj):
    return [s for s in obj.material_slots if s.material and s.material.scuff_fx.on]


def _others(obj, ids):
    """Do other objects use one of these datablocks?"""
    ids = [m for m in ids if m.users - m.use_fake_user > sum(1 for x in obj.material_slots if x.material == m)]
    if not ids:
        return False
    users = bpy.data.user_map(subset=list(ids))
    own = {obj, *(s.material for s in marked(obj)), obj.data}
    return any(isinstance(u, (bpy.types.Object, bpy.types.Material, bpy.types.Mesh, bpy.types.Curve)) and u not in own for i in ids for u in users.get(i, ()))


def _layout(obj):
    """What the size and place of the marks depend on, to notice when the user changes it later."""
    st = obj.scuff_fx
    s = [f"{abs(x):.4g}" for x in obj.matrix_world.to_scale()]
    mods = [(m.type, m.show_viewport, getattr(m, "levels", 0)) for m in obj.modifiers]
    size = "" if st.rest else [f"{x:.3g}" for x in Vector(obj.bound_box[6]) - Vector(obj.bound_box[0])]
    return json.dumps([s, mods, size, f"{bpy.context.scene.unit_settings.scale_length:.6g}"])


def _scale_moves(obj):
    while obj:
        ad = obj.animation_data
        if ad and (any("scale" in c.data_path for c in _curve_owners(obj)) or any("scale" in d.data_path for d in ad.drivers)):
            return True
        obj = obj.parent
    return False


def changed(obj):
    """The object was resized or reshaped after the marks were placed."""
    st = obj.scuff_fx
    if not st.layers or not st.layout:
        return False
    now, then = json.loads(_layout(obj)), json.loads(st.layout)
    if _scale_moves(obj):
        now[0] = then[0]
    return now != then


def measure(obj, *more):
    """Longest side in metres, as the scene says. Of several parts: of all of them together."""
    if more:
        at = np.array([tuple(o.matrix_world @ Vector(c)) for o in (obj, *more) for c in o.bound_box])
        return float((at.max(0) - at.min(0)).max()) * bpy.context.scene.unit_settings.scale_length
    s, b = obj.matrix_world.to_scale(), obj.bound_box
    return max(abs((b[6][i] - b[0][i]) * s[i]) for i in range(3)) * bpy.context.scene.unit_settings.scale_length


def _bends(obj):
    return obj.type == "MESH" and (obj.data.shape_keys is not None or any(m.type in BENDS for m in obj.modifiers))


def _ask_rest(obj):
    """Bending objects: use the shape before bending, so the marks go along with the skin."""
    st, bends = obj.scuff_fx, _bends(obj)
    if bends and not obj.add_rest_position_attribute:
        obj.add_rest_position_attribute = st.rest_set = True
    elif not bends and st.rest_set:
        obj.add_rest_position_attribute = st.rest_set = False


def _use_rest(obj, dg):
    st = obj.scuff_fx
    if not _bends(obj):
        st.rest = False
        return
    ev = obj.evaluated_get(dg)
    me, ok = ev.to_mesh(), False
    at = me.attributes.get("rest_position") if me else None
    if at is not None and at.domain == "POINT" and len(at.data) and len(obj.data.vertices):
        a, b = np.zeros(len(at.data) * 3, "f"), np.zeros(len(obj.data.vertices) * 3, "f")
        at.data.foreach_get("vector", a)
        obj.data.vertices.foreach_get("co", b)
        a, b = a.reshape(-1, 3), b.reshape(-1, 3)
        full = np.linalg.norm(np.ptp(b, 0))
        ok = np.linalg.norm(np.ptp(a, 0)) > .5 * full and (np.abs(a).sum(1) < 1e-9).mean() < .02
        if ok and obj.data.shape_keys is None and all(m.type == "NODES" for m in obj.modifiers if m.type in BENDS):
            c = np.zeros(len(a) * 3, "f")                       # node modifiers often only smooth or add: then nothing bends
            me.vertices.foreach_get("co", c)
            ok = np.abs(c.reshape(-1, 3) - a).max() > 1e-4 * full
    ev.to_mesh_clear()
    if not ok and st.rest_set:
        obj.add_rest_position_attribute = st.rest_set = False
    st.rest = bool(ok)


def _box(obj):
    """Lowest and highest corner, of the shape before bending if the object bends."""
    if not obj.scuff_fx.rest:
        return obj.bound_box[0], obj.bound_box[6]
    co = np.zeros(len(obj.data.vertices) * 3, "f")
    obj.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    return co.min(0).tolist(), co.max(0).tolist()


def up_of(obj):
    """World up, in the object's own metric space."""
    world, turn = obj.matrix_world.to_scale(), obj.matrix_world.to_3x3().inverted() @ Vector((0, 0, 1))
    up = Vector([abs(world[i]) * turn[i] for i in range(3)])
    return up.normalized() if up.length > 0 else Vector((0, 0, 1))


def settle(todo):
    """Measure objects and place what has to be placed. todo: pairs of object and the layers that are new or need new places, None for all.
    Returns the evaluated scene all of them were measured in."""
    for obj, _ in todo:
        _ask_rest(obj)
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    _twins([o for o, _ in todo])
    for obj, layers in todo:
        _settle(obj, layers, dg)
    dust, scuffs = ([o for o, layers in todo if any(l.look == k for l in (o.scuff_fx.layers if layers is None else layers))] for k in ("DUST", "SCUFFS"))
    _together(dust, dg)
    _calm(scuffs)
    return dg


def _twins(obs):
    """The pattern hangs on the origin of each part. Parts with an origin of their own around which they fill the same space, like the drawers of a toolbox or
    the lid and the body of a lighter, would get the very same marks. So each after the largest gets its own arrangement, and keeps it.
    Parts that share one origin share one pattern: it runs on from part to part."""
    if not any(o.scuff_fx.twin < 0 for o in obs):
        return
    box = np.array([[[x * abs(k) for x, k in zip(c, o.matrix_world.to_scale())] for c in (o.bound_box[0], o.bound_box[6])] for o in obs])
    lo, hi, at = box.min(1), box.max(1), np.array([[x for row in o.matrix_world for x in row] for o in obs])
    size = (hi - lo).max(1)
    num = np.array([o.scuff_fx.twin for o in obs])
    for i in sorted((i for i in range(len(obs)) if num[i] < 0), key=lambda i: (-float(f"{size[i]:.3g}"), obs[i].name)):
        meet = (lo < hi[i]).all(1) & (hi > lo[i]).all(1) & (np.abs(at - at[i]).max(1) > 1e-4 * max(size[i], 1e-9))
        used = set(num[meet].tolist())
        num[i] = next(n for n in range(len(obs) + 1) if n not in used)
        obs[i].scuff_fx.twin = int(num[i])


def _teams(obs):
    """Parts that touch are one product. Lowest and highest corners of all parts, and the numbers of the parts of each product."""
    box = np.array([[tuple(o.matrix_world @ Vector(c)) for c in o.bound_box] for o in obs])
    lo, hi = box.min(1), box.max(1)
    gap = .02 * (hi - lo).max()
    left, teams = np.ones(len(obs), bool), []
    while left.any():
        new = [int(left.argmax())]
        left[new] = False
        team = []
        while new:
            i = new.pop()
            team.append(i)
            near = np.nonzero(left & (lo[i] - gap < hi).all(1) & (lo - gap < hi[i]).all(1))[0]
            left[near] = False
            new += near.tolist()
        teams.append(team)
    return lo, hi, teams


def _scuffs(obj):
    return next((l for l in obj.scuff_fx.layers if l.look == "SCUFFS"), None)


def _calm(obs):
    """Large parts get a few placed rubs. The small parts of the same product, like the label on a bottle, then get few as well.
    Parts under the same parent that have scuffs already count, but only obs are changed. A part that is put on alone again stays as it was."""
    if not obs:
        return

    def top(o):
        while o.parent:
            o = o.parent
        return o
    tops = {top(o) for o in obs if o.parent}
    more = [o for o in bpy.context.view_layer.objects if o.parent and _scuffs(o) and top(o) in tops] if tops else []
    every = list(dict.fromkeys([*obs, *more]))
    for team in _teams(every)[2]:
        mixed = any(looks.large(every[i].scuff_fx) for i in team)
        for i in team:
            if i < len(obs) and (len(team) > 1 or mixed):
                _scuffs(every[i]).calm = mixed and not looks.large(every[i].scuff_fx)


def _together(obs, dg):
    """How much larger the product is than each of its parts, and whether the part can be reached from above at all."""
    if not obs:
        return
    lo, hi, teams = _teams(obs)
    for team in teams:
        a, b = lo[team].min(0), hi[team].max(0)
        size = float((b - a).max())
        for i in team:
            st = obs[i].scuff_fx
            own = 2 * max(st.half) / max(st.unit, 1e-12)
            if len(team) > 1 or st.group <= 0:
                st.group = max(size / max(own, 1e-12), 1.0)
            st.open = True
            if len(team) > 1 and size * st.unit < .15:       # liquid in a bottle: nothing falls on it
                top = b[2] + size * .01
                spots = ((x, y) for x in np.linspace(lo[i][0], hi[i][0], 9)[1:-1] for y in np.linspace(lo[i][1], hi[i][1], 9)[1:-1])
                hits = (bpy.context.scene.ray_cast(dg, (x, y, top), (0, 0, -1), distance=size * 1.1) for x, y in spots)
                st.open = any(h[0] and h[4].original == obs[i] for h in hits)


def _settle(obj, layers, dg):
    st = obj.scuff_fx
    before = st.rest
    _use_rest(obj, dg)
    if layers is None or st.rest != before:
        layers = list(st.layers)
    unit = bpy.context.scene.unit_settings.scale_length * st.real
    world = obj.matrix_world.to_scale()
    st.unit = unit
    st.scale = [abs(x) * unit for x in world]
    st.layout = _layout(obj)
    lo, hi = _box(obj)
    st.mid = [(a + b) / 2 * k for a, b, k in zip(lo, hi, st.scale)]
    st.half = [max((b - a) / 2 * k, 1e-7) for a, b, k in zip(lo, hi, st.scale)]
    up = up_of(obj)
    big = looks.large(st)
    need = [l for l in layers if l.look == "PRINTS" or l.look == "SCUFFS" and (big or l.prints)]
    wear = any(l.look == "EDGE" for l in layers)
    for l in st.layers:
        if l.look == "DUST" and not l.lock:
            l.up = up
        elif l.look == "WATER" and l in layers:              # drops ran down when they were wet, turning the object later moves nothing
            l.up = up
    if not need and not wear:
        return
    sf = place.Surface(obj, st.scale, st.rest, dg)
    if wear:
        (st.thick, st.least), st.soft = sf.thickness(), sf.rounded()
    for l in need:
        axis = [0, 0, 0]
        axis[int(np.argmax(sf.size))] = 1
        near = None
        if l.near:
            c = obj.matrix_world.inverted() @ bpy.context.scene.cursor.location
            near = [c[i] * st.scale[i] for i in range(3)]
        l.prints.clear()
        if l.look == "SCUFFS":
            spots = place.rubs(sf, l.seed + 10007 * max(st.twin, 0), l.size) if big else ()
        else:
            spots = place.prints(sf, l.seed + 10007 * max(st.twin, 0), up, axis, near, l.size)
        for d in spots:
            pr = l.prints.add()
            pr.at, pr.out, pr.turn, pr.size, pr.tile = d["at"], d["out"], d["turn"], d["size"], d["tile"]


def push(obj):
    """Write all slider values into the nodes. All numbers of a node go in at once and the tree is reported once:
    after a single value Blender would look through the whole file, for every part again."""
    st = obj.scuff_fx
    t = st.marks
    if t is None:
        return
    world = [abs(x) for x in obj.matrix_world.to_scale()] if not st.scale[0] else [x / st.unit for x in st.scale]
    todo = [("space.scale", tuple(st.scale)), ("space.n", tuple(world)), ("space.rest", (1.0 if st.rest else 0.0,))]
    for l in st.layers:
        todo += looks.values(st, l)
        if l.look == "PRINTS":
            todo += [(f"PRINTS.{i}.on", (0, -1, 0)) for i in range(len(l.prints), looks.places(len(l.prints)))]
    nodes = looks.nodes_of(t)
    for name, v in todo:
        n = nodes.get(name)
        if n is not None:
            (n.outputs if n.type == "VALUE" else n.inputs).foreach_set("default_value", v)
    for tree in {n.id_data for n in nodes.values()}:
        tree.update_tag()


def _keys(st):
    on = {l.look for l in st.layers}
    return on | ({"LARGE"} if "SCUFFS" in on and looks.large(st) else set()) | ({"THIN"} if "EDGE" in on and looks.thin(st) else set())


def _count(st):
    return max([len(l.prints) for l in st.layers if l.look == "PRINTS"] or [0])


@together()
def build(obj):
    """(Re)make the object's own trees and connect them. Splits off from other objects first if they share anything."""
    st = obj.scuff_fx
    if "view" not in _known:
        _known["view"] = view_on()
    keys = _keys(st)
    count = _count(st)
    mats = {s.material for s in marked(obj)}
    alone = st.marks and st.finish and st.cover and st.marks.users - st.marks.use_fake_user <= 3 and not _others(obj, mats)      # 3: the object, Finish and Cover
    if alone and all(dressed(m.node_tree, st.finish, st.cover, _film(m.node_tree)) for m in mats):
        old, st.marks = st.marks, looks.marks_of(obj.name, keys, count, _known, st.marks)
        push(obj)
        for t in (st.finish, st.cover):
            looks.plug(t, st.marks)
        _throw(old)
        return
    old = [t for t in (st.cover, st.finish, st.marks) if t]
    st.cover = st.finish = st.marks = None
    split = {}
    for s in marked(obj):
        if s.material not in split:
            m = s.material
            split[m] = m.copy() if _others(obj, [m]) else m
            if split[m] is not m:
                split[m].name = m.name
        if s.material is not split[s.material]:
            s.material = split[s.material]
    for m in set(split.values()):
        strip(m.node_tree)
    _throw(*old)
    st.marks = looks.marks_of(obj.name, keys, count, _known)
    push(obj)                                                # before anything uses it, see _quiet
    st.finish, st.cover = looks.ends_of(obj.name, st.marks, _known, _known["view"])
    for m in set(split.values()):
        film = _film(m.node_tree)
        insert(m.node_tree, st.finish, m.scuff_fx.original)
        insert_cover(m.node_tree, st.cover, film)


@together()
def refresh(todo):
    """New places, then only the values, or new trees when the number of prints changed. todo: see settle."""
    for obj, _ in todo:
        own(obj)
    settle(todo)
    for obj, _ in todo:
        st = obj.scuff_fx
        if st.marks and st.marks.get("scuff_fx_plan") != looks.plan(_keys(st), _count(st)):
            build(obj)
        else:
            push(obj)


def own(obj):
    """Before a slider changes anything: make sure no other object changes with it."""
    st = obj.scuff_fx
    if st.marks is None:
        if st.layers and marked(obj):
            build(obj)
        return
    if st.marks.users > 3 and any(o != obj and o.scuff_fx.marks == st.marks for o in bpy.data.objects):      # 3: the object, Finish and Cover
        return build(obj)
    if any(_others(obj, [s.material]) for s in marked(obj)):
        build(obj)


NODELESS = bpy.app.version < (5, 0, 0)                       # there a material can have its nodes switched off, or none at all


def _surface(mat):
    t = mat.node_tree if not NODELESS or mat.use_nodes else None
    return t is not None and any(n.type == "OUTPUT_MATERIAL" and n.inputs["Surface"].is_linked for n in t.nodes)


def _blank(m=None):
    """A plain new material to put the marks on. If m shows a colour without nodes it gets the same one."""
    new = bpy.data.materials.new("ScuffFX")
    if NODELESS:
        new.use_nodes = True
        if m and not m.use_nodes:
            n = next(n for n in new.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
            for k, v in (("Base Color", m.diffuse_color), ("Metallic", m.metallic), ("Roughness", m.roughness)):
                n.inputs[k].default_value = v
    return new


def used_slots(obj, dg):
    n = max(len(obj.material_slots), 1)
    if obj.type != "MESH":
        return set(range(n))
    me = obj.data
    if any(m.type not in KEEPS for m in obj.modifiers):      # reading the finished mesh is slow with Subdivision
        ev = obj.evaluated_get(dg)
        me = ev.data if isinstance(ev.data, bpy.types.Mesh) else me
    at = me.attributes.get("material_index")
    if at is None or at.domain != "FACE" or at.data_type != "INT":
        return {0}
    idx = np.zeros(len(at.data), "i")
    at.data.foreach_get("value", idx)
    return set(np.clip(np.unique(idx), 0, n - 1).tolist()) or {0}


def foreign(obj, dg):
    """Does the object get materials from node modifiers, which our copies cannot replace?"""
    if obj.type != "MESH" or not any(x.type == "NODES" and x.show_viewport for x in obj.modifiers):
        return False
    have = {s.material.name_full for s in obj.material_slots if s.material}
    ev = obj.evaluated_get(dg)
    return any(m and m.name_full not in have for m in getattr(ev.data, "materials", ()))


def dress(obj, used, only_active=False):
    """Give every used slot of the object its own marked copy of the material. Returns notes for the user."""
    st, notes = obj.scuff_fx, []
    if not obj.material_slots:
        obj.data.materials.append(None)
        st.added_slot = True
        if not obj.material_slots:
            bpy.context.view_layer.update()
    use = {obj.active_material_index} if only_active else used
    for i, s in enumerate(obj.material_slots):
        m = s.material
        if i not in use or m and m.scuff_fx.on:
            continue
        if m and not _surface(m) and m.node_tree and any(n.type == "OUTPUT_MATERIAL" and n.inputs["Volume"].is_linked for n in m.node_tree.nodes):
            notes.append(f"{m.name} is smoke or fog, it has no surface to mark")
            continue
        blank = m is None or not _surface(m)
        cp = _blank(m) if blank else m.copy()
        cp.name = f"ScuffFX {m.name if m else obj.name}"
        if cp.asset_data:
            cp.asset_clear()
        cp.use_fake_user = False
        info, link = cp.scuff_fx, s.link
        s.link = "OBJECT"
        info.on, info.blank, info.original = True, blank, m
        info.link, info.under = link, s.material if link == "DATA" else None
        s.material = cp
        if m and not blank and not _has_shader(cp.node_tree):
            notes.append(f"{m.name} has no surface shader that can get rough or bumpy, marks only lie on top")
    return notes


@together()
def undress(obj):
    """Everything back. Returns the names of materials that stay because the user edited them meanwhile."""
    st, kept = obj.scuff_fx, []
    trees = [t for t in (st.cover, st.finish, st.marks) if t]
    st.cover = st.finish = st.marks = None
    done = {}
    for s in marked(obj):
        m = s.material
        info = m.scuff_fx
        link, under, orig = info.link, info.under, info.original
        if m not in done:
            mine = m.copy() if _others(obj, [m]) else m
            strip(mine.node_tree)
            if info.blank:
                base = _blank(orig)
                edited = not same_material(mine, base)
                _throw(base)
            else:
                edited = orig is None or not same_material(mine, orig)
            if edited:
                x = mine.scuff_fx
                x.on, x.original, x.under = False, None, None
                mine.name = orig.name if orig else m.name.replace("ScuffFX ", "")
                kept.append(mine.name)
            done[m] = (mine, edited)
        mine, edited = done[m]
        if edited:
            s.material = mine
        else:
            s.material = under if link == "DATA" else (orig if orig else None)
            s.link = link
    _throw(*done, *(mine for mine, _ in done.values()))
    if st.added_slot and len(obj.material_slots) == 1 and obj.material_slots[0].material is None and obj.data.materials[0] is None:
        if not any(o.data == obj.data and o != obj and o.material_slots and o.material_slots[0].material for o in bpy.data.objects):
            with bpy.context.temp_override(object=obj, active_object=obj):
                bpy.ops.object.material_slot_remove()
    if st.rest_set:
        obj.add_rest_position_attribute = False
    obj.property_unset("scuff_fx")
    _throw(*trees)
    return kept


# ---------------------------------------------------------------- room in Cycles
# Cycles keeps at most 255 numbers while it works out a material, with more it draws the material wrong and only says so in the console.
# All looks together take about half of that in Blender 5.0 and 5.1. What a layered material brings to its shaders lies there at the same time.

LIMITED = bpy.app.version < (5, 2, 0)
SIZE = {"VALUE": 1, "VECTOR": 3, "RGBA": 3}
LOST = {"SEPXYZ", "SEPARATE_COLOR", "TEX_WHITE_NOISE", "AMBIENT_OCCLUSION"}      # these keep the place of an output nobody reads


def _source(socket, path):
    """The node output behind an input, through groups and reroutes, and the group nodes around it."""
    while True:
        ln = next((l for l in socket.links if not l.is_muted), None)
        if ln is None:
            return None, path
        n, s = ln.from_node, ln.from_socket
        if n.type == "REROUTE":
            socket = n.inputs[0]
            continue
        if n.type == "GROUP_INPUT" and path:
            ends, path = [i for i in path[-1].inputs if i.identifier == s.identifier], path[:-1]
        elif n.type == "GROUP" and not _role(n) and n.node_tree:
            ends, path = _ends(n.node_tree, s.identifier), (*path, n)
        else:
            return s, path
        if not ends:
            return None, path
        socket = ends[0]


def _brings(tree):
    """How many numbers the user's own nodes keep waiting while the marks are worked out.
    Shaders are worked out one after the other, so only the fullest one counts. What nobody reads stays for all that come after it."""
    lost, layers, waits = 0, 0, []
    seen, known = set(), set()
    shaders = [(n.inputs["Surface"], ()) for n in tree.nodes if n.type == "OUTPUT_MATERIAL" and n.inputs["Surface"].is_linked]
    while shaders:
        s, path = _source(*shaders.pop())
        if s is None or (s.node, path) in seen:
            continue
        n = s.node
        seen.add((n, path))
        under = [i for i in n.inputs if i.type == "SHADER"]
        if under:
            shaders += [(i, path) for i in under if i.is_linked]
            layers += n.type == "MIX_SHADER"
        direct = {}
        for i in n.inputs:
            if not i.is_linked or i.type == "SHADER":
                continue
            s, at = _source(i, path)
            if s is not None and _role(s.node) == "finish":      # ours: the user's value comes in at the other side
                s, at = _source(s.node.inputs[s.name], at) if s.node.inputs[s.name].is_linked else (None, at)
            if s is None or _role(s.node):
                continue
            direct[s, at] = SIZE.get(s.type, 0)
            todo = [(s, at, 1)]
            while todo:
                x, at, times = todo.pop()
                if (x.node, at, times) in known:
                    continue
                known.add((x.node, at, times))
                if x.node.type in LOST:
                    lost += times * sum(SIZE.get(o.type, 0) for o in x.node.outputs if not o.is_linked)
                for j in x.node.inputs:
                    if j.is_linked:
                        y, way = _source(j, at)
                        if y is not None and not _role(y.node):
                            todo.append((y, way, 3 if x.node.type == "BUMP" and j.name == "Height" else times))      # a bump is worked out three times
        waits.append(direct)
    count = Counter(k for direct in waits for k in direct)
    shared = {k: size for direct in waits for k, size in direct.items() if count[k] > 1}      # more than one shader needs it, so it stays all the time
    return lost + layers + sum(shared.values()) + max((sum(size for k, size in direct.items() if k not in shared) for direct in waits), default=0)


def room(obj):
    """Places the fullest material of the object takes, as far as we can tell."""
    keys = [l.look for l in obj.scuff_fx.layers]
    mine = max((looks.ROOM[k] for k in keys), default=0) + looks.ROOM_EACH * max(len(keys) - 1, 0) + looks.ROOM_BOTH * ({"WATER", "DUST"} <= set(keys))
    return mine + max((_brings(m.node_tree) for m in {s.material for s in marked(obj)}), default=0)


TABLE = 65536                                                 # bytes EEVEE has for all typed-in numbers of one material; one more and the object turns pink
ALL_KEPT = bpy.app.version < (5, 1, 0)                        # Blender 5.0 also keeps the numbers no shader reads, colors and rotations among them; later versions drop those


def _numbers(tree, memo):
    """How many typed-in vectors and single numbers the nodes that reach the output bring into EEVEE's table, and how many of the vectors are four numbers long."""
    if tree in memo:                                          # not by name: the trees of all materials have the same one
        return memo[tree]
    back = {}
    for l in tree.links:
        back.setdefault(l.to_node, []).append(l.from_node)
    todo = [n for n in tree.nodes if n.type in {"OUTPUT_MATERIAL", "GROUP_OUTPUT"}]
    used, big, small, long = set(todo), 0, 0, 0
    while todo:
        n = todo.pop()
        for x in back.get(n, ()):
            if x not in used:
                used.add(x)
                todo.append(x)
        if n.type == "GROUP" and n.node_tree is not None:
            a, b, c = _numbers(n.node_tree, memo)
            big, small, long = big + a, small + b, long + c
        if n.type in {"OUTPUT_MATERIAL", "GROUP_OUTPUT", "REROUTE"}:
            continue
        small += n.type == "VALUE"
        for i in n.inputs:
            if not i.is_linked:
                big += i.type in {"VECTOR", "RGBA", "ROTATION"}
                small += i.type in {"VALUE", "INT", "BOOLEAN"}
                long += i.type in {"RGBA", "ROTATION"}
    memo[tree] = big, small, long
    return big, small, long


def table(obj):
    """Bytes of EEVEE's table that the fullest material of the object takes. A single number fits behind a vector of three, the rest go four by four."""
    memo = {}
    counts = [_numbers(m.node_tree, memo) for m in {s.material for s in marked(obj)}]
    return max((16 * (big + -(-max(small - big + long * ALL_KEPT, 0) // 4)) for big, small, long in counts), default=0)


_full = {}


def _kept(what, obj, ask):
    """The answer is kept until the looks or the nodes change, because the panel asks all the time."""
    key = (tuple(l.look for l in obj.scuff_fx.layers), tuple(sorted((m.name_full, len(m.node_tree.nodes), len(m.node_tree.links)) for m in {s.material for s in marked(obj)})))
    if _full.get((what, obj.name_full), (None,))[0] != key:
        _full[what, obj.name_full] = key, ask(obj)
    return _full[what, obj.name_full][1]


def too_full(obj):
    """Will Cycles run out of room?"""
    return LIMITED and _kept("cycles", obj, lambda o: room(o) > looks.ROOM_MOST)


def too_full_eevee(obj):
    """Will EEVEE run out of room?"""
    return _kept("eevee", obj, lambda o: table(o) > TABLE)


# ---------------------------------------------------------------- marks-only view

def view_nodes():
    for t in bpy.data.node_groups:
        if t.get(TAG) == "cover" and t.library is None:
            n = t.nodes.get("view")
            if n:
                yield n.outputs[0]


def view_on():
    return any(s.default_value > 0 for s in view_nodes())


def view_set(on):
    for s in view_nodes():
        if s.default_value != float(on):
            s.default_value = float(on)
