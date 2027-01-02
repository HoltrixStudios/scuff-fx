# SPDX-License-Identifier: GPL-3.0-or-later
"""The seven looks as shader nodes. Every pattern is solid (3D) or placed on the surface, in real millimetres."""

import functools
import math
import os
import random

import bpy
from mathutils import Vector

TAG = "scuff_fx"
TILE_HALF = (9.4, 12.82)      # half size of one print on the sheet, in mm: the print itself is about 15 mm wide
LIFT, REACH = 3.5, 5.0         # mm: how far prints are looked up in front of the surface, and how deep they reach


class Look:
    def __init__(self, name, tip, amount, depth, change, rough, micron):
        self.name, self.tip = name, tip
        self.amount, self.depth, self.change, self.rough, self.micron = amount, depth, change, rough, micron


# In the order they lie on a real surface: wear first, dust last.
LOOKS = {
    "EDGE": Look("Edge Wear", "Worn, chipped edges. Follows the real edges of the shape", .7, .3, .7, .45, 250),
    "SCUFFS": Look("Scuffs", "Rubbed matte patches with fine parallel lines", .55, .3, .9, .60, 40),
    "SCRATCHES": Look("Scratches", "Thin hairline scratches in all directions, long and short", .40, .35, .85, .45, 60),
    "SMUDGES": Look("Smudges", "Soft greasy haze from handling and wiping", .55, .15, .85, .36, 20),
    "PRINTS": Look("Fingerprints", "Separate prints placed like a hand holds the object, some of them smeared", .6, .15, .9, .48, 20),
    "WATER": Look("Water Spots", "Clear drops of water, some of them ran down", .5, .3, 1, .08, 1500),
    "DUST": Look("Dust and Lint", "Specks, fine film and small fibres on everything that faces up", .7, .3, .7, .6, 40),
}
ORDER = list(LOOKS)


def write(sockets, i, v):
    """One value of a node. Written like this Blender takes it as it is. After socket.default_value = v it looks through the whole tree again,
    and with a thousand nodes that is most of the time it takes to put a look on."""
    flat = []
    for k, s in enumerate(sockets):
        x = v if k == i else s.default_value
        flat += x if hasattr(x, "__len__") else (x,)
    sockets.foreach_set("default_value", flat)


class Nodes:
    """Small helper to write node trees as formulas. Every argument is a number, a vector or a socket."""

    def __init__(self, tree):
        self.t = tree

    def add(self, kind, name="", **props):
        n = self.t.nodes.new(kind)
        n.hide = True
        if name:
            n.name = n.label = name
        for k, v in props.items():
            if getattr(n, k) != v:                            # every change makes Blender look through the whole tree
                setattr(n, k, v)
        return n

    def spread(self):
        """All nodes in columns, at once."""
        self.t.nodes.foreach_set("location", [x for i in range(len(self.t.nodes)) for x in ((i // 12) * 190, -(i % 12) * 46)])

    def put(self, socket, v):
        if isinstance(v, bpy.types.NodeSocket):
            self.t.links.new(v, socket)
        elif v is not None:
            if hasattr(socket.default_value, "__len__") and not hasattr(v, "__len__"):
                v = (v,) * len(socket.default_value)
            elif hasattr(v, "__len__") and len(v) < len(socket.default_value):
                v = (*v, 1.0)
            inputs = socket.node.inputs
            if all(hasattr(s, "default_value") for s in inputs):
                write(inputs, next(i for i, s in enumerate(inputs) if s == socket), v)
            else:
                socket.default_value = v

    def val(self, name, v=0.0):
        n = self.add("ShaderNodeValue", name)
        write(n.outputs, 0, v)
        return n.outputs[0]

    def vec(self, name, v=(0, 0, 0)):
        n = self.add("ShaderNodeCombineXYZ", name)
        n.inputs.foreach_set("default_value", v[:3])
        return n.outputs[0]

    def m(self, op, a, b=None, c=None, clamp=False):
        n = self.add("ShaderNodeMath", operation=op, use_clamp=clamp)
        for s, v in zip(n.inputs, (a, b, c)):
            self.put(s, v)
        return n.outputs[0]

    def v(self, op, a, b=None, c=None, name=""):
        n = self.add("ShaderNodeVectorMath", name, operation=op)
        for s, v in zip(n.inputs, (a, b, c)):
            self.put(s, v)
        return n.outputs["Value" if op in {"DOT_PRODUCT", "LENGTH", "DISTANCE"} else "Vector"]

    def times(self, a, k):
        n = self.add("ShaderNodeVectorMath", operation="SCALE")
        self.put(n.inputs[0], a)
        self.put(n.inputs["Scale"], k)
        return n.outputs["Vector"]

    def after(self, v, *last):
        """v as it is, but only worked out when last is done. What is added is far too small to change any number."""
        for x in last:
            if isinstance(x, bpy.types.NodeSocket) and isinstance(v, bpy.types.NodeSocket):
                v = self.m("MULTIPLY_ADD", x, 1e-30, v) if v.type == "VALUE" else self.v("MULTIPLY_ADD", x, (1e-30,) * 3, v)
        return v

    # Cycles never gives back the place of a result nobody reads, and it works some nodes out three times. So every output of these is read.
    def one(self, v, k):
        """Only one of the three numbers of a vector."""
        return self.v("DOT_PRODUCT", v, tuple(float(i == k) for i in range(3)))

    def random(self, v, kind="3D"):
        """A colour and a number, random for every v."""
        n = self.add("ShaderNodeTexWhiteNoise", noise_dimensions=kind)
        self.put(n.inputs["W" if kind == "1D" else "Vector"], v)
        return n.outputs["Color"], n.outputs["Value"]

    def open(self, distance, normal=None, **props):
        """How open the surface is around a point: 1 is free, 0 fully covered."""
        n = self.add("ShaderNodeAmbientOcclusion", only_local=True, **props)
        self.put(n.inputs["Distance"], distance)
        if normal is not None:
            self.put(n.inputs["Normal"], normal)
        return self.after(n.outputs["AO"], n.outputs["Color"])

    def step(self, x, a, b, lo=0.0, hi=1.0):
        """Smooth step from lo at a to hi at b. a may be larger than b."""
        n = self.add("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
        for s, v in zip(n.inputs, (x, a, b, lo, hi)):
            self.put(s, v)
        return n.outputs[0]

    def mix(self, f, a, b, kind="FLOAT"):
        n = self.add("ShaderNodeMix", data_type=kind)
        ia, ib, out = {"FLOAT": (2, 3, 0), "VECTOR": (4, 5, 1), "RGBA": (6, 7, 2)}[kind]
        self.put(n.inputs[0], f)
        self.put(n.inputs[ia], a)
        self.put(n.inputs[ib], b)
        return n.outputs[out]

    def noise(self, p, mm, detail=2.0, rough=.5, color=False):
        n = self.add("ShaderNodeTexNoise")
        self.put(n.inputs["Vector"], p)
        self.put(n.inputs["Scale"], 1 / mm)
        self.put(n.inputs["Detail"], detail)
        self.put(n.inputs["Roughness"], rough)
        return n.outputs[1 if color else 0]

    def warp(self, p, mm, amount, detail=1.0):
        """Bend the space a little, so nothing is perfectly straight or round."""
        return self.v("MULTIPLY_ADD", self.v("SUBTRACT", self.noise(p, mm, detail, color=True), (.5, .5, .5)), (amount,) * 3, p)

    def cells(self, p, mm, shift, spread=.7):
        """One random point per cell. Returns the way to it (in cells), 3 randoms and 1 random."""
        q = self.v("MULTIPLY_ADD", p, (1 / mm,) * 3, (shift, shift * 1.7, shift * .6))
        n = self.add("ShaderNodeTexVoronoi")
        self.put(n.inputs["Vector"], q)
        self.put(n.inputs["Scale"], 1)
        self.put(n.inputs["Randomness"], spread)
        return self.v("SUBTRACT", q, n.outputs["Position"]), n.outputs["Color"], *self.random(n.outputs["Color"])

    def turned(self, v, angles, back=False):
        """v turned by fixed angles, or back again."""
        n = self.add("ShaderNodeVectorRotate", rotation_type="EULER_XYZ", invert=back)
        self.put(n.inputs["Vector"], v)
        self.put(n.inputs["Rotation"], angles)
        return n.outputs[0]

    def direction(self, color):
        return self.v("NORMALIZE", self.v("SUBTRACT", color, (.5, .5, .5)))

    def split(self, v):
        n = self.add("ShaderNodeSeparateXYZ")
        self.put(n.inputs[0], v)
        return n.outputs

    def join(self, x, y, z):
        n = self.add("ShaderNodeCombineXYZ")
        for s, v in zip(n.inputs, (x, y, z)):
            self.put(s, v)
        return n.outputs[0]

    def across(self, d, n, normal, mm):
        """Distance on the surface to the line where the plane (centre, n) cuts it, in mm. No projection, so no seams."""
        lean = self.v("DOT_PRODUCT", n, normal)
        flat = self.m("SQRT", self.m("MAXIMUM", self.m("SUBTRACT", 1, self.m("MULTIPLY", lean, lean)), .04))
        return self.m("DIVIDE", self.m("MULTIPLY", self.v("DOT_PRODUCT", d, n), mm), flat)


class Pattern(Nodes):
    """The tree of one look. What a slider sets comes in from outside, so that all objects can use the same tree."""

    def __init__(self, tree):
        super().__init__(tree)
        self.ins = self.add("NodeGroupInput")

    def ask(self, name, kind="Float", v=None):
        s = self.t.interface.new_socket(name, in_out="INPUT", socket_type="NodeSocket" + kind)
        if v is not None:
            s.default_value = v
        return self.ins.outputs[name]

    def val(self, name, v=0.0):
        return self.ask(name, "Float", v)

    def vec(self, name, v=(0, 0, 0)):
        return self.ask(name, "Vector", v)

    def here(self, name):
        """Three numbers that belong to one object. They stay inside, see OWN."""
        return super().vec(name)


# ---------------------------------------------------------------- the looks
# Each returns dict(mask, height, cover, color, tint): 0 to 1 values, height too (its real size comes from Depth).
# Cycles has room for 255 numbers while it works out a material. Blender 5.0 and 5.1 do everything that can be done at once, and all of it waits there
# until it is used. So the steps of a look, and the looks, are made to come one after the other, see Nodes.after.

def _most(g, one, out):
    return one if out is None else g.m("MAXIMUM", one, out)


def _along(way):
    """Two directions square to way and to each other."""
    x, y, z = way
    size = math.sqrt(x * x + y * y)
    return (y / size, -x / size, 0.0), (x * z / size, y * z / size, -size)


def _hairs(g, p, n, way, wide, long, low, soft, k, rag=None):
    """Long thin lines: the peaks of a noise that is stretched along a stack of planes. Every line has its own length and strength and fades at its ends."""
    one, two = _along(way)
    at = g.join(*(g.m("MULTIPLY_ADD", g.v("DOT_PRODUCT", p, w), 1 / mm, 19.7 * k) for w, mm in ((way, wide), (one, long), (two, long))))
    v = g.noise(at, 1, 1)
    if rag is not None:
        v = g.m("ADD", v, rag)
    return g.m("MULTIPLY", g.step(v, low, g.m("ADD", low, soft)), g.step(g.m("ABSOLUTE", g.v("DOT_PRODUCT", n, way)), .82, .58))      # where the planes lie flat on the surface the lines get broad and short


# Hairlines run in two rough directions, a few across. Way of the planes, width and length in mm, strength.
HAIRS = (((.520, .300, .800), .06, 55, .55), ((.380, .440, .814), .08, 80, .62), ((.659, .220, .719), .05, 42, .50),
         ((-.621, .661, .421), .07, 70, .58), ((-.779, .499, .380), .06, 46, .50), ((.100, -.719, .688), .07, 50, .42))
FAINT = .12      # how deep the faint ones go against the strong ones. As deep as those they all light up next to a bright reflection and look like fur


def _scratches(g, p, sp, amount):
    """Very many faint hairlines, a few strong ones, hardly any gouges."""
    n = sp["n"]
    bent = g.warp(p, 80, 15), g.warp(p, 50, 8)
    def bar(slope, at):                                       # how strong a hair must be to show. Below an Amount of .65 it rises about twice as fast: a low Amount leaves only a few
        return g.m("MAXIMUM", g.m("MULTIPLY_ADD", amount, slope, at), g.m("MULTIPLY_ADD", amount, slope * 1.98, at - slope * .637))
    low = g.m("MULTIPLY_ADD", g.step(g.noise(p, 28, 1), .34, .62), -.10, bar(-.11, .760))      # handled spots have many, others few
    out = deep = None
    for k, (way, wide, long, power) in enumerate(HAIRS):
        out = _most(g, g.m("MULTIPLY", _hairs(g, g.after(bent[k % 2], out), g.after(n, out), way, wide, long, low, .24, k), power), out)
    for k, (i, wide, long, start) in enumerate(((1, .10, 85, .775), (3, .08, 60, .790), (5, .11, 50, .785))):
        last = deep or out                                    # only the last one: waiting for both would keep half a sum in the engine
        deep = _most(g, g.m("MULTIPLY", _hairs(g, g.after(bent[1 - k % 2], last), g.after(n, last), HAIRS[i][0], wide, long, bar(-.10, start), .07, k + 9), .90), deep)
    rag = g.m("MULTIPLY", g.m("SUBTRACT", g.noise(g.after(p, deep), .3, 2), .5), .10)
    deep = _most(g, _hairs(g, g.after(bent[0], deep), g.after(n, deep), (.206, .617, .760), .30, 40, bar(-.08, .85), .05, 30, rag), deep)
    return dict(mask=_most(g, out, deep), height=g.m("MULTIPLY", _most(g, g.m("MULTIPLY", out, FAINT), deep), -1), tint=.85)


WAYS = ((.80, .52, .30), (-.42, .30, .857), (.40, -.80, .45))      # rubs run in three directions


def _rub(g, sp, p, i, wide, long, detail, rough):
    """Parallel streaks: where a stack of planes cuts the surface. Straight on every flat side, without projection. Returns the streaks and
    the space for their patches, longer along the streaks. The last value is 0 where the planes lie almost flat on the surface."""
    way = WAYS[i]
    c = g.v("DOT_PRODUCT", p, way)
    at = g.join(g.m("DIVIDE", c, wide), g.m("DIVIDE", g.v("DOT_PRODUCT", p, WAYS[i - 1]), long), g.m("DIVIDE", g.v("DOT_PRODUCT", p, WAYS[i - 2]), long))
    place = g.v("ADD", p, g.v("ADD", g.times(way, g.m("MULTIPLY", c, .8)), (61.0 * i, 23.0 * i, 0)))
    return g.noise(at, 1, detail, rough), place, g.step(g.m("ABSOLUTE", g.v("DOT_PRODUCT", sp["n"], way)), .94, .76)


def _scuffs(g, p, sp, amount):
    """Rubbed places made of nothing but fine, broken lines: dense in the middle, single ones at the ends. Seen by their gloss, the colour hardly changes."""
    far = g.v("ABSOLUTE", g.v("DIVIDE", g.v("SUBTRACT", sp["p"], g.vec("SCUFFS.mid")), g.vec("SCUFFS.half", (1, 1, 1))))
    x, y, z = g.split(far)                                   # 1 at the outer sides of the object, so two of them near 1 is an edge
    rim = g.step(g.m("MAXIMUM", g.m("MINIMUM", x, y), g.m("MINIMUM", g.m("MAXIMUM", x, y), z)), .72, 1.0)
    grain = g.noise(p, .9, 3, .65)
    low = g.m("MULTIPLY_ADD", rim, -.075, g.m("MULTIPLY_ADD", amount, -.32, .787))
    out = wear = None
    for i in range(3):
        n, q = g.after(sp["n"], out, wear), g.after(p, out, wear)
        firm, place, flat = _rub(g, dict(n=n), q, i, .34, 15, 1, .5)
        fine = _rub(g, dict(n=n), q, i, .13, 9, 1, .5)[0]
        core = g.step(g.noise(place, 25, 2, .5), g.m("ADD", low, .025 * i - .085), g.m("ADD", low, .025 * i + .105))      # most rubs go one way
        some = g.m("MULTIPLY", g.step(core, 0, .10), flat)
        skip = g.step(grain, .30, .56, .35, 1)                # the lines break off and start again

        def lines(streaks, few, many, soft):
            at = g.m("MULTIPLY_ADD", core, many - few, few)
            return g.m("MULTIPLY", g.step(streaks, at, g.m("ADD", at, soft)), g.m("MULTIPLY", some, skip))

        fine, firm = lines(fine, .74, .40, .20), lines(firm, .74, .52, .12)
        haze = g.m("MULTIPLY", g.m("MULTIPLY", core, core), some)
        out = _most(g, g.m("MAXIMUM", g.m("MULTIPLY", haze, .34), g.m("MAXIMUM", g.m("MULTIPLY", fine, .72), g.m("MULTIPLY", firm, .95))), out)
        wear = _most(g, g.m("MAXIMUM", g.m("MULTIPLY", haze, .12), g.m("MAXIMUM", g.m("MULTIPLY", fine, .42), g.m("MULTIPLY", firm, .75))), wear)
    return dict(mask=out, wear=wear, height=g.m("MULTIPLY", out, -.6))


RUBS = 16      # as many as place.TOUCH, half of them show at the normal Amount


def _scuffs_large(g, p, sp, amount):
    """Large objects get few rubbed places, set on the real shape by place.rubs. Each is nothing but very many fine, broken lines, a few of them deeper."""
    pick, size, name, q = (9.0, 0.0, 0.0), (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), sp["p"]
    for i in range(RUBS):
        mp = g.add("ShaderNodeMapping", f"SCUFFS.{i}.map", vector_type="TEXTURE")
        q = q if i % 3 else g.after(q, pick, size, name)
        g.put(mp.inputs["Vector"], q)
        off = g.add("ShaderNodeMath", f"SCUFFS.{i}.on", operation="GREATER_THAN")
        g.put(off.inputs[0], g.v("LENGTH", mp.outputs[0]))
        g.put(off.inputs[1], -1)
        pick = g.mix(off.outputs[0], mp.outputs[0], pick, "VECTOR")
        size = g.mix(off.outputs[0], g.here(f"SCUFFS.{i}.size"), size, "VECTOR")
        name = g.mix(off.outputs[0], g.here(f"SCUFFS.{i}.id"), name, "VECTOR")
    x, y, z = g.split(pick)                                   # -1 to 1 along the rub, across and deep in halves of that
    r1, r2, r3 = g.split(name)
    y, z = g.m("MULTIPLY", y, .5), g.m("MULTIPLY", z, .5)
    y = g.m("ADD", y, g.m("MULTIPLY", g.m("MULTIPLY", x, x), g.m("MULTIPLY_ADD", r1, .10, -.05)))      # an arm swings, so nothing is quite straight
    mm = g.one(size, 0)                                       # half the length in mm
    over = g.m("MULTIPLY_ADD", g.m("MULTIPLY", z, g.step(y, -.10, .10, -1, 1)), -.6, y)      # past an edge the lines go on side by side with it
    a, c, far = g.m("MULTIPLY", x, mm), g.m("MULTIPLY", over, mm), g.m("MULTIPLY", r2, 700)

    def drawn(width, length, k, detail=1):
        """Noise pulled out along the rub: nothing in it is round. Width and length in mm."""
        return g.noise(g.join(g.m("MULTIPLY_ADD", c, 1 / width, far), g.m("DIVIDE", a, length), k), 1, detail)

    wide = g.m("MULTIPLY", g.m("MULTIPLY_ADD", r3, .15, .18), g.m("MULTIPLY_ADD", g.m("MULTIPLY", x, g.m("SUBTRACT", r2, .5)), 1.1, 1))      # one end is wider
    side = g.m("DIVIDE", y, wide)
    way = g.m("ADD", g.m("MULTIPLY", side, side), g.m("MULTIPLY", x, x))
    way = g.m("ADD", way, g.step(g.m("ABSOLUTE", z), .05, .14, 0, 2))      # what slid along it was flat: it ends where the surface turns away
    # How dense the lines are: many in the middle, single ones at the ends. Every bundle of lines starts and stops somewhere else.
    bundle = g.m("MULTIPLY_ADD", g.m("SUBTRACT", drawn(7, 170, 3), .5), 1.5, g.m("MULTIPLY", g.m("SUBTRACT", drawn(1.6, 90, 11), .5), 1.3))
    dense = g.step(g.m("ADD", way, bundle), 1.75, .2)
    some = g.step(dense, 0, .06)
    out = g.m("MULTIPLY", g.step(g.m("ADD", way, bundle), 2.4, 1.5), g.step(g.m("ABSOLUTE", x), 1.28, 1.0))      # single deeper lines run on past the rest
    more = g.m("MULTIPLY_ADD", amount, -.10, .055)
    skip = g.step(drawn(.45, 9, 23, 2), .34, .50, .25, 1)      # they break off and start again

    def lines(width, length, k, few, many, soft, some=some):
        low = g.m("ADD", g.m("MULTIPLY_ADD", dense, many - few, few), more)
        return g.m("MULTIPLY", g.step(drawn(width, length, k), low, g.m("ADD", low, soft)), g.m("MULTIPLY", skip, some))

    fine, firm, deep = lines(.30, 26, 0, .76, .41, .18), lines(.55, 60, 31, .76, .53, .12), lines(.75, 130, 47, .70, .65, .05, out)
    haze = g.m("MULTIPLY", g.m("MULTIPLY", dense, dense), g.step(drawn(2.5, 60, 59), .30, .70, .4, 1))
    strong = g.m("MULTIPLY_ADD", g.step(amount, .1, .8), .45, .62)

    def most(*parts):
        out = None
        for one, k in parts:
            out = _most(g, g.m("MULTIPLY", one, k), out)
        return g.m("MULTIPLY", out, strong, clamp=True)

    # A rub is seen by its gloss, the colour hardly changes. Only a line that went deep is a little lighter.
    return dict(mask=most((haze, .40), (fine, .70), (firm, .85), (deep, 1)), wear=most((haze, .23), (fine, .50), (firm, .68), (deep, .95)),
                height=g.m("MULTIPLY", most((fine, .12), (firm, .3), (deep, .8)), -1))


WIPES = ((-.551, .451, .702), (-.350, .621, .701), (.800, .520, .300))      # mostly one way, the last only where the others lie flat on the surface


def _smudges(g, p, sp, amount):
    low = g.m("MULTIPLY_ADD", amount, -.36, .74)
    out = g.m("MULTIPLY", g.step(g.noise(g.warp(p, 60, 40), 30, 3, .55), g.m("SUBTRACT", low, .08), g.m("ADD", low, .20)), .32)      # grease from many touches
    bent = g.warp(p, 80, 22)                                  # an arm wipes in a slight arc
    start = g.m("SUBTRACT", low, .05)
    free = 1.0
    for i, way in enumerate(WIPES):
        bent, n = g.after(bent, out), g.after(sp["n"], out)
        c = g.v("DOT_PRODUCT", bent, way)
        one, two = (g.v("DOT_PRODUCT", bent, w) for w in _along(way))
        streaks = g.noise(g.join(g.m("DIVIDE", c, 3.4), g.m("DIVIDE", one, 70), g.m("DIVIDE", two, 70)), 1, 4, .58)
        patch = g.noise(g.join(g.m("MULTIPLY_ADD", c, 1 / 20, 7.3 * i), g.m("DIVIDE", one, 52), g.m("DIVIDE", two, 52)), 1, 1)
        flat = g.step(g.m("ABSOLUTE", g.v("DOT_PRODUCT", n, way)), .94, .76)
        wipe = g.m("MULTIPLY", g.step(patch, start, g.m("ADD", low, .24)), g.step(streaks, .27, .72, .25, 1))      # thins out slowly, never stops
        out = _most(g, g.m("MULTIPLY", g.m("MULTIPLY", wipe, 1.15), g.m("MULTIPLY", flat, free), clamp=True), out)
        if i == 1:
            free = g.m("SUBTRACT", 1, flat)
    return dict(mask=out, height=out, film=out)


FLAT = 1.0      # 0: a drop is evenly round, 1: its middle is almost flat


def _water(g, p, sp, amount):
    """Clear drops: low domes as smooth as glass, their height goes with their width. Some ran together, on upright faces a few ran down."""
    n = sp["n"]
    out = None                                                # height in mm
    more = g.step(amount, .5, 1, 0, .10)                      # at the normal Amount every place that has drops is full, so above it new places get some

    def along(d):
        """Along the surface: the way to the middle, and how far the middle lies off the surface."""
        off = g.v("DOT_PRODUCT", d, n)
        return g.v("SUBTRACT", d, g.times(n, off)), g.m("MULTIPLY", off, off)

    def patch(d, big, way):
        """0 in the middle, 1 at the outline, a little longer square to way. Far more when the surface only just touches it."""
        d, off = along(d)
        way = g.v("DOT_PRODUCT", d, way)
        q = g.m("SQRT", g.m("MULTIPLY_ADD", g.m("MULTIPLY", way, way), 1.3, g.v("DOT_PRODUCT", d, d)))
        deep = g.m("SUBTRACT", 1, g.m("DIVIDE", off, .1))
        return g.m("ADD", g.m("DIVIDE", q, g.m("MULTIPLY", big, g.m("SQRT", g.m("MAXIMUM", deep, .01)))), g.m("MULTIPLY", g.m("LESS_THAN", deep, .08), 9))

    def dome(q, wide):
        """Flatter in the middle and steep towards the rim, so lamps are mirrored small and near the rim."""
        q = g.m("MULTIPLY", q, q)
        return g.m("MULTIPLY", g.m("MULTIPLY", g.m("SUBTRACT", 1, q, clamp=True), g.m("MULTIPLY_ADD", q, FLAT / (1 + FLAT), 1 / (1 + FLAT))), wide)

    # Every size has its own slanted grid, or the drops stand in rows. Cell in mm, how many, how free in the cell, size.
    for i, (mm, share, free, grow) in enumerate(((13, 5.2, .45, .20), (7, 5.6, .45, .18), (3.7, 3.6, .60, .14), (2, 2.2, .70, .10))):
        slant = (.61 + .83 * i, .47 + 1.31 * i, .29 + .57 * i)
        p, n = g.after(p, out), g.after(n, out)
        soft = g.warp(p, mm * .75, mm * .16)                  # never quite round
        d, col, rnd, r = g.cells(g.turned(soft, slant), mm, 2.3 + 5.9 * i, free)
        d = g.turned(d, slant, back=True)
        a, b, c = g.split(rnd) if i < 3 else (g.one(rnd, 0), None, None)      # nobody reads the other two of the smallest
        crowd = g.step(g.noise(g.v("SUBTRACT", soft, g.times(d, mm)), 26, 1), g.m("SUBTRACT", .42, more), g.m("SUBTRACT", .58, more))      # asked at the middle of the drop, so none is cut
        on = g.m("LESS_THAN", r, g.m("MULTIPLY", g.m("MULTIPLY", amount, share), crowd))
        big = g.m("MULTIPLY_ADD", g.m("MULTIPLY", g.m("MULTIPLY", a, a), a), grow, .07)
        aside = g.direction(col)
        q = patch(d, big, aside)
        if i < 3:                                             # one that ran into it
            q2 = patch(g.v("SUBTRACT", d, g.times(aside, g.m("MULTIPLY", big, 1.25))), g.m("MULTIPLY", big, g.m("MULTIPLY_ADD", b, .40, .45)), aside)
            q = g.m("SMOOTH_MIN", q, g.m("ADD", q2, g.m("MULTIPLY", g.m("GREATER_THAN", c, .5), 9)), .35)
        out = _most(g, g.m("MULTIPLY", on, dome(q, g.m("MULTIPLY", big, mm))), out)

    # Tracks run towards the ground, as the object stood when the look was put on.
    p, n = g.after(p, out), g.after(n, out)
    up, side, front = (g.vec(f"WATER.{k}", v) for k, v in (("up", (0, 0, 1)), ("side", (1, 0, 0)), ("front", (0, 1, 0))))
    bent = g.warp(p, 14, 2.6)
    d, col, rnd, r = g.cells(g.join(*(g.m("DIVIDE", g.v("DOT_PRODUCT", bent, w), mm) for w, mm in ((side, 15), (front, 15), (up, 62)))), 1, 3.1, .6)
    a, b = g.one(rnd, 0), g.one(rnd, 1)
    x, y, z = g.split(d)
    z = g.m("MULTIPLY", z, 62)
    flat, off = along(g.v("ADD", g.times(side, g.m("MULTIPLY", x, 15)), g.times(front, g.m("MULTIPLY", y, 15))))
    wide = g.v("LENGTH", flat)
    long = g.m("MULTIPLY_ADD", a, 20, 8)
    under = g.m("MINIMUM", g.m("ADD", z, long), 0)            # below the end of the track, where the drop hangs
    last = g.step(z, g.m("SUBTRACT", 3, long), g.m("MULTIPLY", long, -1))
    gaps = g.step(g.noise(g.join(g.m("DIVIDE", z, 5), g.m("MULTIPLY", a, 90), 0), 1, 2, .6), .42, .54, .06, 1)
    trail = g.m("MULTIPLY", gaps, g.step(g.m("DIVIDE", z, long), 1, -.9, .15, 1))      # a thin broken line, strongest low down
    half = g.m("ADD", g.m("MULTIPLY", g.m("MULTIPLY_ADD", b, .20, .30), g.m("MAXIMUM", trail, last)), g.m("MULTIPLY", last, .85))
    q = g.m("DIVIDE", g.m("SQRT", g.m("MULTIPLY_ADD", wide, wide, g.m("MULTIPLY", under, under))), half)
    keep = g.m("MULTIPLY", g.m("LESS_THAN", r, g.m("MULTIPLY", amount, .65)), g.m("MULTIPLY", g.m("LESS_THAN", off, 16), g.step(g.m("ABSOLUTE", g.v("DOT_PRODUCT", n, up)), .5, .25)))
    out = _most(g, g.m("MULTIPLY", dome(q, half), keep), out)
    return dict(mask=g.step(out, 0, .03), height=out)


def _dust(g, p, sp, amount):
    """Grains of very different size in loose drifts, some fibres, hardly any film. Between them the surface stays as it is: dark stays dark, gloss stays gloss."""
    up = g.v("DOT_PRODUCT", sp["world_n"], (0, 0, 1))
    fixed = g.v("DOT_PRODUCT", sp["own_n"], g.vec("DUST.up", (0, 0, 1)))
    face = g.mix(g.val("DUST.lock"), up, fixed)
    lies = g.step(face, -.15, .85)
    far = g.v("ABSOLUTE", g.v("DIVIDE", g.v("SUBTRACT", sp["p"], g.vec("DUST.mid")), g.vec("DUST.half", (1, 1, 1))))
    x, y, z = g.split(far)
    rim = g.step(g.m("MAXIMUM", g.m("MINIMUM", x, y), g.m("MINIMUM", g.m("MAXIMUM", x, y), z)), .80, 1.0, 0, .55)      # wiping leaves some along the borders
    c, a, b = (g.v("DOT_PRODUCT", p, w) for w in ((.501, .802, .325), *_along((.501, .802, .325))))
    wiped = g.step(g.noise(g.join(g.m("DIVIDE", c, 17), g.m("DIVIDE", a, 90), g.m("DIVIDE", b, 90)), 1, 1), .55, .64, 1, .22)
    calm = g.step(g.noise(p, 34, 2), .38, .62, g.val("DUST.least", .22), 1)
    ao = g.open(g.val("DUST.reach", .005), samples=8)
    gap = g.m("MULTIPLY", g.step(ao, .88, .45), g.step(face, -.35, .35, .10, 1))      # no cloth and no wind gets into grooves and corners
    gap = g.m("MULTIPLY", gap, g.step(ao, .03, .18))      # fully covered: a label lies right on top, that is no groove
    dens = g.m("MULTIPLY", amount, g.m("MULTIPLY_ADD", lies, g.m("ADD", g.m("MULTIPLY", calm, wiped), rim), gap))
    loose = g.m("MULTIPLY", dens, g.m("MULTIPLY", g.step(g.noise(p, 7, 2, .55), .38, .66, .22, 1.5), g.step(g.noise(p, 1.7, 2), .40, .64, .35, 1.9)))
    soft = g.val("DUST.even", 0)
    many = g.m("MULTIPLY", loose, g.m("ADD", soft, 1))
    small_rag, large_rag = g.warp(p, .16, .16), g.warp(p, .35, .32)
    n = sp["n"]

    def flat(d, deep):
        """The way to the middle along the surface, and whether the middle is close enough to it."""
        off = g.v("DOT_PRODUCT", d, n)
        return g.v("SUBTRACT", d, g.times(n, off)), g.m("LESS_THAN", g.m("ABSOLUTE", off), deep)

    out = None
    for i, (mm, small, big, share) in enumerate(((.26, .10, .13, 3.4), (.55, .065, .13, 4.0), (1.4, .036, .10, 4.0), (4.5, .020, .042, 2.0))):
        d, col, rnd, r = g.cells(g.after(small_rag if i < 2 else large_rag, out), mm, 4.4 + 3.3 * i)
        a, b = g.one(rnd, 0), g.one(rnd, 1)
        way, near = flat(d, .30)
        thin = g.v("DOT_PRODUCT", way, g.direction(col))
        way = g.m("SQRT", g.m("MULTIPLY_ADD", g.m("MULTIPLY", thin, thin), 2.4, g.v("DOT_PRODUCT", way, way)))      # none is round
        size = g.m("MULTIPLY_ADD", g.m("POWER", a, 4), big, small)      # many tiny, very few large
        one = g.m("MULTIPLY", g.step(way, size, g.m("MULTIPLY", size, .45)), g.m("MULTIPLY", near, g.m("LESS_THAN", r, g.m("MULTIPLY", many, share))))
        out = _most(g, g.m("MULTIPLY", one, g.m("MULTIPLY_ADD", b, .60, .35)), out)
    thread, first = None, out
    for i, (mm, bend, width, share) in enumerate(((3.5, 1.7, .036, .9), (10, 6, .058, 1.8), (21, 14, .08, 2.4))):
        n = g.after(sp["n"], thread or first)
        d, col, rnd, r = g.cells(g.warp(g.after(p, thread or first), mm * .42, bend), mm, 8.8 + 4.7 * i)
        a, b = g.one(rnd, 0), g.one(rnd, 1)
        way, near = flat(d, .32)
        way = g.v("LENGTH", way)
        line = g.step(g.m("ABSOLUTE", g.across(d, g.direction(col), n, mm)), width, width * .4)
        ends = g.step(way, g.m("MULTIPLY_ADD", a, .26, .14), g.m("MULTIPLY_ADD", a, .26, .10))
        one = g.m("MULTIPLY", g.m("MULTIPLY", line, ends), g.m("MULTIPLY", near, g.m("LESS_THAN", r, g.m("MULTIPLY", dens, share))))
        thread = _most(g, g.m("MULTIPLY", one, g.m("MULTIPLY_ADD", b, .4, .5)), thread)
    film = g.m("MULTIPLY", g.step(g.noise(p, .30, 3, .8), .30, .72, .35, 1), g.m("ADD", g.m("MULTIPLY", dens, g.m("MULTIPLY", g.m("MULTIPLY", lies, lies), .065)),
             g.m("MULTIPLY", amount, g.m("MULTIPLY_ADD", gap, g.step(g.noise(p, 5, 2), .30, .62, .10, .42), g.m("MULTIPLY", rim, g.m("MULTIPLY", lies, .16))))))
    # A small thing shows its dust by losing gloss: a soft layer, thickest on what faces straight up, thinner where a finger passed.
    lay = g.m("MULTIPLY", g.m("POWER", lies, 3), g.m("MULTIPLY_ADD", wiped, .55, .45))
    lay = g.m("MULTIPLY", g.m("MULTIPLY", lay, g.m("MULTIPLY_ADD", g.noise(p, 12, 2), .30, .85)), g.m("MULTIPLY_ADD", g.noise(p, .22, 2, .6), .60, .70))
    film = g.m("MAXIMUM", film, g.m("MULTIPLY", g.m("MULTIPLY", lay, g.step(amount, 0, 1.2)), soft))
    solid = g.m("MAXIMUM", out, thread)
    cover = g.m("MAXIMUM", solid, film)
    tone = g.mix(g.step(g.noise(p, .8, 1), .35, .65), (.52, .475, .40, 1), (.36, .335, .30, 1), "RGBA")
    # The soft layer has one tone. Grains and hairs on it are lighter, or they would not be seen.
    tone = g.mix(g.m("MINIMUM", soft, 1), tone, g.mix(g.step(solid, .15, .5), (.60, .565, .50, 1), (.86, .83, .76, 1), "RGBA"), "RGBA")
    return dict(mask=solid, seen=cover, height=solid, cover=cover, color=tone)


def _solid(g, sp, q):
    """Bare at this point, and bare with the cut through the paint left out: 1 or 0 each. q is what the pattern asks for, low where the paint was hit.
    The pattern sets how far the looks may go, and the only question is whether one of them meets the other side of an edge. So a border lies where the edge is exactly that far away,
    and every sample of the picture finds the same place. Comparing how many looks hit with the pattern gives another place each time, which shows as a cloud."""
    n, reach = sp["world_n"], g.val("EDGE.round", .007)
    real = g.step(g.open(reach, n, inside=True, samples=80), .98, .90)      # is there an edge at all? A calmly curved surface has hardly anything straight below it
    q = g.m("MULTIPLY_ADD", g.m("SUBTRACT", 1, real), .8, q)
    side = g.v("NORMALIZE", g.v("CROSS_PRODUCT", n, (.36, .48, .80)))
    other = g.v("CROSS_PRODUCT", n, side)
    # EEVEE only looks at the screen: it answers the slanted looks below with a hit on flat faces too, and then the whole object is bare. So there nothing is, as with _thin.
    # This node tells which engine it is: Cycles gives back a direction of length 1, EEVEE the one that went in.
    long = g.add("ShaderNodeBevel", "EDGE.engine", samples=2)
    g.put(long.inputs["Radius"], 0)
    g.put(long.inputs["Normal"], g.times(n, 4))
    cycles = g.m("LESS_THAN", g.v("LENGTH", long.outputs[0]), 2)

    def bare(q, asked):
        far = g.m("MULTIPLY", reach, g.m("ADD", g.step(q, 1.35, .92, .08, .36), g.step(q, .92, .78, 0, .26)))      # a strip along the edge, and where the paint was hit hard a chip far into the face
        far = g.m("MULTIPLY", far, g.m("MULTIPLY", asked, g.m("LESS_THAN", q, 1.3)))      # a look of length 0 costs nothing
        met = None
        for k in range(3):      # just under the surface, to three sides
            a = k * math.tau / 3
            way = g.v("MULTIPLY_ADD", n, (.36,) * 3, g.v("MULTIPLY_ADD", side, (math.cos(a),) * 3, g.times(other, math.sin(a))))
            one = g.open(far if met is None else g.after(far, met), way, inside=True, samples=32)
            met = one if met is None else g.m("ADD", met, one)
        return g.m("MULTIPLY", cycles, g.m("LESS_THAN", met, g.step(q, .80, .92, 2.93, 2.86)))      # the strip asks for more than one hit, or every rounded side would be bare

    out = bare(q, g.m("GREATER_THAN", real, 0))
    return out, bare(g.m("ADD", g.after(q, out), .06), out), reach


def _real(g, sp, width, reach, asked):
    """Is there really an edge? 1 yes, 0 no. Only asked where there would be wear and where one smooth shading runs over sharp edges, as on many models, so that the direction
    bends across flat faces: there the far side of a thin wall bends the other way, and _thin sees an edge everywhere. The looks go into the material, first some too short to reach
    the far side: on a flat wall they meet nothing and the direction hardly turns. Then two long ones, towards the edge, where the bend always leans, and away from it:
    on a flat wall both meet the same, however thin it is."""
    flat = g.add("ShaderNodeNewGeometry").outputs["True Normal"]
    flat = g.times(flat, g.m("SIGN", g.v("DOT_PRODUCT", flat, sp["world_n"])))
    off = g.v("SUBTRACT", sp["world_n"], flat)
    bent = g.v("LENGTH", off)
    way = g.times(g.v("NORMALIZE", g.v("SUBTRACT", off, g.times(flat, g.v("DOT_PRODUCT", off, flat)))), .94)
    down, wall = g.times(flat, .34), g.val("EDGE.wall", .002)
    asked = g.m("MULTIPLY", asked, g.m("GREATER_THAN", bent, .0002))      # a look of length 0 costs nothing
    short, turn = g.m("MULTIPLY", wall, asked), None
    for _ in range(3):
        one = g.add("ShaderNodeBevel", "EDGE.turn", samples=1)      # the direction at one place close by
        g.put(one.inputs["Radius"], short if turn is None else g.m("MULTIPLY", g.after(wall, turn), asked))
        lean = g.v("LENGTH", g.v("CROSS_PRODUCT", one.outputs[0], sp["world_n"]))
        turn = lean if turn is None else g.m("ADD", turn, lean)
    calm = g.val("EDGE.calm", .01)
    real = g.step(turn, calm, g.m("MULTIPLY", calm, 1.5))
    # The wall is not equally thick everywhere, and where it is thinner than most of it the short looks meet its inner side. The same look away from the edge tells: there both meet as much.
    # Only for walls that _thin can look through at all. Never quite 0: Cycles takes a length that is always 0 for no limit.
    away = g.m("MULTIPLY", asked, g.m("MULTIPLY_ADD", g.m("LESS_THAN", wall, reach), 1.25, 1e-6))
    away = g.open(g.m("MULTIPLY", g.after(wall, real), away), g.v("ADD", down, way), inside=True, samples=96)
    again = g.add("ShaderNodeBevel", "EDGE.turn", samples=8)      # three places close by easily miss an edge, so before it is given up more of them are asked
    g.put(again.inputs["Radius"], g.m("MULTIPLY", g.m("MULTIPLY", wall, asked), g.m("LESS_THAN", away, .99)))
    real = g.m("MAXIMUM", real, g.step(g.v("LENGTH", g.v("CROSS_PRODUCT", again.outputs[0], sp["world_n"])), calm, g.m("MULTIPLY", calm, 1.5)))
    close = g.open(g.m("MULTIPLY", g.after(wall, real), asked), g.v("SUBTRACT", down, way), inside=True, samples=96)
    real = g.m("MAXIMUM", real, g.step(g.m("SUBTRACT", g.m("SUBTRACT", away, close), g.m("MULTIPLY", g.m("LESS_THAN", away, .99), .07)), 0, .06))
    far = g.m("MULTIPLY", g.m("MINIMUM", width, g.m("MULTIPLY", wall, 4.4)), g.m("MULTIPLY", asked, g.m("LESS_THAN", real, 1)))
    near, back = (g.open(far, g.v(op, down, way), inside=True, samples=96) for op in ("SUBTRACT", "ADD"))
    more = g.m("SUBTRACT", back, near)
    more = g.m("MAXIMUM", more, g.m("MULTIPLY", more, g.step(bent, .002, .006, -1, 0)))      # hardly bent: the way to the edge is not sure, but on a flat wall both still meet the same
    return g.mix(asked, 1, g.m("MAXIMUM", real, g.step(more, .05, .13)))


def _thin(g, sp, q):
    """The same for objects with thin parts, where a look into the material would meet the back of a plate and take all of it for an edge. Here the places around a point are asked
    for their direction, as far away as the pattern allows: on a flat plate they all look the same way, however thin it is. One of them on the other side of an edge is enough."""
    n, width, reach = sp["world_n"], g.val("EDGE.width", .003), g.val("EDGE.round", .008)
    far = g.m("MULTIPLY", width, g.m("ADD", g.step(q, 1.40, .50, .30, 1.2), g.step(q, .45, .30, 0, .5)))
    far, met = g.m("MULTIPLY", g.m("MINIMUM", far, reach), g.m("LESS_THAN", q, 1.25)), None
    for k in (3, 4, 6, 8):
        mean = g.add("ShaderNodeBevel", "EDGE.lean", samples=k)
        g.put(mean.inputs["Radius"], far if met is None else g.after(far, met))
        one = g.m("MULTIPLY", g.v("LENGTH", g.v("CROSS_PRODUCT", mean.outputs[0], n)), min(k, 4.2))
        met = one if met is None else g.m("MAXIMUM", met, one)
    flat = g.add("ShaderNodeNewGeometry").outputs["True Normal"]
    off = g.v("LENGTH", g.v("CROSS_PRODUCT", g.after(flat, met), n))      # where one smooth shading runs over sharp edges the direction turns on flat faces too, but only a little
    bare = g.m("GREATER_THAN", met, g.m("ADD", .5, g.m("MINIMUM", g.m("MULTIPLY", off, 6), .3)))
    bare = g.m("MULTIPLY", bare, g.m("GREATER_THAN", _real(g, dict(sp, world_n=g.after(n, bare)), width, reach, bare), .75))
    return bare, g.m("MULTIPLY", bare, g.m("LESS_THAN", q, 1.19)), reach


def _edge(g, p, sp, amount, thin=False):
    """Wear is strongest on the crest of an edge and runs out to both sides. The border comes from the pattern."""
    fine, wide = g.noise(p, 1.9, 3, .5), g.noise(p, 12, 2)
    hits = g.m("MULTIPLY_ADD", g.m("SUBTRACT", fine, .5), 2.2, g.m("MULTIPLY", g.m("SUBTRACT", wide, .5), 1.6))      # some stretches are hit more than others
    bare, inner, reach = (_thin if thin else _solid)(g, sp, g.m("SUBTRACT", g.m("MULTIPLY_ADD", amount, -.60, 1.45), hits))
    air = g.m("GREATER_THAN", g.open(g.m("MULTIPLY", reach, bare), samples=24), .94)      # an inner corner has another side close in front of it, an outer edge never
    bare, inner = g.m("MULTIPLY", bare, air), g.m("MULTIPLY", inner, air)
    primer = g.m("SUBTRACT", bare, inner, clamp=True)         # the cut through the paint, all around a chip
    tint = g.m("MULTIPLY_ADD", g.noise(p, .7, 3, .6), .40, .40)
    # Steel under paint is brushed, never one even tone: without fine lines a flat chip looks like putty. They run in the face: through it only their ends would show, as dots.
    # They change the gloss only, and a thin rounded edge is rubbed smooth: across it they look like a zip.
    way = g.mix(g.m("GREATER_THAN", g.m("ABSOLUTE", g.split(sp["n"])[0]), .75), (.015, 1, 1), (1, .015, 1), "VECTOR")
    flat = g.v("MULTIPLY", sp["n"], sp["n"])
    lines = g.m("MULTIPLY", g.m("MULTIPLY_ADD", g.noise(g.v("MULTIPLY", p, way), .15, 2, .6), 3.6, -1.37, clamp=True), g.m("MULTIPLY_ADD", g.v("DOT_PRODUCT", flat, flat), 4, -2.4, clamp=True))
    return dict(mask=bare, bare=bare, primer=primer, tint=tint, chips=g.m("MULTIPLY_ADD", g.m("ADD", bare, inner), -.5, 1), gloss=g.m("MULTIPLY_ADD", lines, .9, .55))


def _prints(g, p, sp, amount, count):
    q = g.v("ADD", g.times(sp["n"], g.val("PRINTS.lift")), sp["p"])
    out = None
    for part in range(2):                                     # two sets, so prints of different hands can overlap
        pick = (-1.0, -1.0, 0.0)
        for i in range(part, count, 2):
            mp = g.add("ShaderNodeMapping", f"PRINTS.{i}.map", vector_type="TEXTURE")
            q = q if i // 2 % 3 else g.after(q, pick, out)
            g.put(mp.inputs["Vector"], q)
            off = g.add("ShaderNodeMath", f"PRINTS.{i}.on", operation="GREATER_THAN")
            g.put(off.inputs[0], g.v("LENGTH", mp.outputs[0]))
            g.put(off.inputs[1], -1)
            named = g.v("ADD", mp.outputs[0], g.here(f"PRINTS.{i}.id"))
            pick = g.mix(off.outputs[0], named, pick, "VECTOR")
        if isinstance(pick, tuple):
            continue
        x, y, z = g.split(pick)
        number = g.m("ROUND", g.m("DIVIDE", z, 10))
        tile = g.m("MODULO", number, 12)
        u = g.m("DIVIDE", g.m("ADD", g.m("MODULO", tile, 4), g.m("MULTIPLY_ADD", x, .5, .5)), 4)
        v = g.m("DIVIDE", g.m("ADD", g.m("SUBTRACT", 2, g.m("FLOOR", g.m("DIVIDE", g.m("ADD", tile, .01), 4))), g.m("MULTIPLY_ADD", y, .5, .5)), 3)
        im = g.add("ShaderNodeTexImage", image=print_sheet(), extension="CLIP")
        g.put(im.inputs["Vector"], g.join(u, v, 0))
        color, strong = g.random(number, "1D")
        one = g.m("MULTIPLY", g.one(im.outputs["Color"], 0), g.step(g.after(strong, color), .05, .30, .35, 1))
        out = _most(g, one, out)
    m = 0.0 if out is None else g.m("MULTIPLY", out, g.m("MULTIPLY_ADD", amount, .4, .86), clamp=True)
    return dict(mask=m, height=m, film=m)


def print_sheet():
    for im in bpy.data.images:
        if im.get(TAG) == "prints" and im.library is None:
            return im
    im = bpy.data.images.load(os.path.join(os.path.dirname(__file__), "prints.png"))
    im.name = "ScuffFX Prints"
    im.colorspace_settings.name = "Non-Color"
    im[TAG] = "prints"
    im.pack()
    return im


# ---------------------------------------------------------------- the trees: one for each look, and three for each object

def _tree(name, role, ins, outs):
    t = bpy.data.node_groups.new(name, "ShaderNodeTree")
    t[TAG] = role
    for way, items in (("INPUT", ins), ("OUTPUT", outs)):
        for label, kind, default in items:
            s = t.interface.new_socket(label, in_out=way, socket_type="NodeSocket" + kind)
            if default is not None:
                s.default_value = default
    return t, Nodes(t)


def _group(g, tree):
    n = g.add("ShaderNodeGroup")
    n.node_tree = tree
    return n


SPACE = {"Position": "p", "Normal": "n", "World Normal": "world_n", "Object Normal": "own_n"}
OUT = {"Keep": 1.0, "Add": 0.0, "Tint": 0.0, "Height": 0.0, "Chips": 0.0, "Chip Depth": 0.0, "Cover": 0.0, "Color": (.62, .60, .56, 1),
       "Film": 0.0, "Metal": 0.0, "Primer": 0.0, "View": 0.0, "Wear": 0.0, "Steel": 0.0}


def _kind(name):
    return "Color" if name == "Color" else "Float"


def build_look(name, key, kind, count):
    """One look in a tree of its own: Blender looks through the whole tree after every single change, so a tree with all looks takes many times as long to make.
    In: the place, the sliders by their names, see values(), and what the looks before it came to. Out: the same with this look on top."""
    t, _ = _tree(name, "look", (), ())
    g = Pattern(t)
    sp = {k: g.ask(label, "Vector") for label, k in SPACE.items()}
    p = g.v("ADD", g.times(sp["p"], g.val(f"{key}.mm", 1000)), g.vec(f"{key}.shift"))
    amount = g.val(f"{key}.amount")
    if key == "PRINTS":
        r = _prints(g, p, sp, amount, count)
    else:
        r = {"EDGE": functools.partial(_edge, thin=kind == "THIN"), "SCUFFS": _scuffs_large if kind == "LARGE" else _scuffs,
             "SCRATCHES": _scratches, "SMUDGES": _smudges, "WATER": _water, "DUST": _dust}[key](g, p, sp, amount)
    out = {}
    gate = g.m("MULTIPLY", g.val(f"{key}.on", 1.0), g.step(amount, 0, .04))
    mask = g.m("MULTIPLY", r["mask"], gate, clamp=True)
    k = g.m("MULTIPLY", mask, g.val(f"{key}.change"))
    left = g.m("SUBTRACT", 1, k)
    out["Keep"] = g.m("MULTIPLY", left, g.val("Keep", 1.0))
    out["Add"] = g.m("ADD", g.m("MULTIPLY", k, g.val(f"{key}.rough")), g.m("MULTIPLY", left, g.val("Add")))
    out["View"] = _most(g, g.m("MULTIPLY", r["seen"], gate, clamp=True) if "seen" in r else mask, g.val("View"))
    if "height" in r:
        out["Height"] = g.m("MULTIPLY_ADD", g.m("MULTIPLY", r["height"], gate), g.val(f"{key}.depth"), g.val("Height"))
    if key == "EDGE":                                         # no metal under it: the same stuff, paler. Grey or white looks painted on
        bare = g.val("EDGE.metal")
        out["Steel"] = g.m("MULTIPLY", g.val("EDGE.steel", .26), r["gloss"])
        out["Wear"] = g.m("MULTIPLY", g.m("MULTIPLY", mask, g.step(r["tint"], .50, .68, .25, .65)), g.m("SUBTRACT", 1, bare))
        out["Tint"] = g.m("MULTIPLY", g.m("MULTIPLY", mask, r["tint"]), bare)
        out["Chips"], out["Chip Depth"], out["Primer"] = g.m("MULTIPLY", r["chips"], g.val(f"{key}.depth")), mask, r["primer"]
        out["Metal"] = g.m("MULTIPLY", g.m("MULTIPLY", r["bare"], gate, clamp=True), bare)
    elif "tint" in r:
        out["Tint"] = _most(g, g.m("MULTIPLY", mask, r["tint"]), g.val("Tint"))
    if "wear" in r:
        out["Wear"] = _most(g, g.m("MULTIPLY", r["wear"], gate, clamp=True), g.val("Wear"))
    if "film" in r:
        out["Film"] = _most(g, mask, g.val("Film"))
    if "cover" in r:                                          # only one look covers. Where there is next to nothing its colour fades to the usual one
        out["Cover"] = c = g.m("MULTIPLY", r["cover"], gate, clamp=True)
        out["Color"] = g.mix(g.m("DIVIDE", c, g.m("MAXIMUM", c, .0001), clamp=True), OUT["Color"], r["color"], "RGBA")
    o = g.add("NodeGroupOutput")
    for k, v in out.items():
        t.interface.new_socket(k, in_out="OUTPUT", socket_type="NodeSocket" + _kind(k))
        g.put(o.inputs[k], v)
    for i in [i for i in t.interface.items_tree if i.in_out == "INPUT" and not g.ins.outputs[i.name].is_linked]:
        t.interface.remove(i)
    g.spread()
    return t


def build_marks(name, looks):
    """All looks of one object, one after the other. Slider values sit in named nodes, see values()."""
    t, g = _tree(f"ScuffFX Marks {name}", "marks", (), [(k, _kind(k), None) for k in OUT])
    at = g.add("ShaderNodeTexCoord").outputs["Object"]
    rest = g.add("ShaderNodeAttribute", attribute_type="GEOMETRY", attribute_name="rest_position").outputs["Vector"]
    bends = g.val("space.rest")
    here = g.mix(bends, at, rest, "VECTOR")
    geo = g.add("ShaderNodeNewGeometry")
    world_n = g.times(geo.outputs["Normal"], g.m("MULTIPLY_ADD", geo.outputs["Backfacing"], -2, 1))
    turn = g.add("ShaderNodeVectorTransform", vector_type="VECTOR", convert_from="WORLD", convert_to="OBJECT")
    g.put(turn.inputs[0], world_n)
    own_n = g.v("NORMALIZE", g.v("MULTIPLY", turn.outputs[0], g.vec("space.n", (1, 1, 1))))
    # On a bending object the direction before bending is not known. The patterns do without it (0, 0, 0), or they would change with every pose.
    sp = dict(p=g.v("MULTIPLY", here, g.vec("space.scale", (1, 1, 1))), world_n=world_n, own_n=own_n, n=g.times(own_n, g.m("SUBTRACT", 1, bends)))
    now = {}
    for key, look in looks:
        n = _group(g, look)
        n.name = n.label = LOOKS[key].name
        for s in n.inputs:
            if s.name in SPACE:
                g.put(s, g.after(sp[SPACE[s.name]], now.get("Height")))
            elif s.name.startswith(key + "."):
                g.put(s, g.val(s.name) if s.type == "VALUE" else g.vec(s.name))
            else:                                             # nothing before it: the number the socket has is right
                g.put(s, now.get(s.name))
        now.update({s.name: s for s in n.outputs})
    out = g.add("NodeGroupOutput")
    for k, v in OUT.items():
        g.put(out.inputs[k], now.get(k, v))
    g.spread()
    return t


FINISH = ("Color", "Roughness", "Coat Roughness", "Normal", "Coat Normal")


def build_finish(name, marks):
    """Sits in front of a surface shader and changes only what comes in."""
    kinds = {"Color": "Color", "Roughness": "Float", "Coat Roughness": "Float", "Normal": "Vector", "Coat Normal": "Vector"}
    t, g = _tree(f"ScuffFX Finish {name}", "finish", [(k, kinds[k], None) for k in FINISH], [(k, kinds[k], None) for k in FINISH])
    gi, o, mk = g.add("NodeGroupInput").outputs, None, _group(g, marks).outputs
    bw = g.add("ShaderNodeRGBToBW")
    g.put(bw.inputs[0], gi["Color"])
    worn = g.mix(g.step(bw.outputs[0], .62, .84), g.m("MINIMUM", g.m("ADD", bw.outputs[0], .55), .95), .22)      # lighter on dark things, darker on light ones, always about as clear
    tinted = g.mix(mk["Tint"], gi["Color"], g.join(worn, worn, worn), "RGBA")
    # A rub keeps the colour: a little paler, on light things a little darker.
    paler = g.v("MINIMUM", g.v("MULTIPLY_ADD", tinted, (2.0,) * 3, g.join(*(g.m("MULTIPLY_ADD", bw.outputs[0], 2.2, .07),) * 3)), g.v("ADD", tinted, (.40,) * 3))
    rubbed = g.mix(g.step(bw.outputs[0], .60, .74), g.v("MINIMUM", paler, (.95,) * 3), g.times(tinted, .62), "VECTOR")
    res = {"Color": g.mix(mk["Wear"], tinted, rubbed, "RGBA")}
    for k in ("Roughness", "Coat Roughness"):
        res[k] = g.m("MULTIPLY_ADD", gi[k], mk["Keep"], mk["Add"])
    plain = g.add("ShaderNodeNewGeometry").outputs["Normal"]
    for k in ("Normal", "Coat Normal"):
        n = g.mix(g.m("GREATER_THAN", g.v("LENGTH", gi[k]), .001), plain, gi[k], "VECTOR")
        for strength, height in ((mk["Chip Depth"], mk["Chips"]), (1.0, mk["Height"])):
            b = g.add("ShaderNodeBump")
            g.put(b.inputs["Strength"], strength)
            g.put(b.inputs["Distance"], 1.0)
            g.put(b.inputs["Height"], height)
            g.put(b.inputs["Normal"], n)
            n = b.outputs[0]
        res[k] = n
    o = g.add("NodeGroupOutput")
    for k in FINISH:
        g.put(o.inputs[k], res[k])
    g.spread()
    return t


def build_cover(name, marks):
    """Sits in front of the material output and lays grease, minerals and dust on top of any shader."""
    t, g = _tree(f"ScuffFX Cover {name}", "cover", (("Surface", "Shader", None), ("See-through", "Float", 0.0), ("Film", "Float", .04), ("Alpha", "Float", 1.0), ("Normal", "Vector", None)), (("Surface", "Shader", None),))
    gi, mk = g.add("NodeGroupInput").outputs, _group(g, marks).outputs

    def blend(f, a, b):
        n = g.add("ShaderNodeMixShader")
        g.put(n.inputs[0], f)
        g.t.links.new(a, n.inputs[1])
        g.t.links.new(b, n.inputs[2])
        return n.outputs[0]

    metal = g.add("ShaderNodeBsdfAnisotropic")
    g.put(metal.inputs["Color"], g.mix(mk["Primer"], (.45, .455, .46, 1), (.13, .12, .11, 1), "RGBA"))
    g.put(metal.inputs["Roughness"], mk["Steel"])
    step = g.add("ShaderNodeBump")                            # the metal lies a little lower than the paint
    for k, v in (("Strength", mk["Chip Depth"]), ("Distance", 1.0), ("Height", mk["Chips"])):
        g.put(step.inputs[k], v)
    g.put(step.inputs["Normal"], g.mix(g.m("GREATER_THAN", g.v("LENGTH", gi["Normal"]), .001), g.add("ShaderNodeNewGeometry").outputs["Normal"], gi["Normal"], "VECTOR"))
    g.t.links.new(step.outputs[0], metal.inputs["Normal"])
    s = blend(g.m("MULTIPLY", mk["Metal"], gi["Alpha"]), gi["Surface"], metal.outputs[0])
    film = g.m("MULTIPLY", mk["Film"], gi["Film"])
    total = g.m("SUBTRACT", g.m("ADD", mk["Cover"], film), g.m("MULTIPLY", mk["Cover"], film))
    share = g.m("DIVIDE", mk["Cover"], g.m("MAXIMUM", total, .0001), clamp=True)
    color = g.mix(share, (.80, .82, .84, 1), mk["Color"], "RGBA")
    d, l = g.add("ShaderNodeBsdfDiffuse"), g.add("ShaderNodeBsdfTranslucent")
    g.put(d.inputs["Color"], color)
    g.put(l.inputs["Color"], color)
    # Grease lets light through, dust and minerals hardly.
    s = blend(g.m("MULTIPLY", total, gi["Alpha"]), s, blend(g.m("MULTIPLY", gi["See-through"], g.m("MULTIPLY_ADD", share, -.8, 1)), d.outputs[0], l.outputs[0]))
    e = g.add("ShaderNodeEmission")
    g.put(e.inputs["Strength"], g.m("MULTIPLY_ADD", mk["View"], .95, .03))
    s = blend(g.m("MULTIPLY", g.val("view", 0.0), gi["Alpha"]), s, e.outputs[0])
    o = g.add("NodeGroupOutput")
    g.t.links.new(s, o.inputs[0])
    g.spread()
    return t


def places(n):
    """Room for this many prints, in steps, so objects can share one plan."""
    return next((k for k in (0, 16) if n <= k), 40)


def _find(plan, known, make):
    """The tree for this plan. If one is in the file already it is that one, and True.
    known: remembers these trees during one click, so the file is searched once."""
    t = known.get(plan) or next((t for t in bpy.data.node_groups if t.get("scuff_fx_plan") == plan and t.library is None), None)
    old = t is not None
    if not old:
        t = make()
        t["scuff_fx_plan"] = plan
    known[plan] = t
    return t, old


def _copy_or_make(plan, label, name, known, make):
    """An equal tree that is already in the file is copied, which is much faster with many parts."""
    t, old = _find(plan, known, make)
    if old:
        t = t.copy()
        t.name = f"ScuffFX {label} {name}"
    return t


def plug(tree, marks):
    for n in tree.nodes:
        if n.type == "GROUP" and n.node_tree != marks:
            n.node_tree = marks


OWN = {"PRINTS", "LARGE"}      # the places of these are numbers inside the tree of the look, so every object has its own


def _plans(keys, count):
    """Every look of these: its key, its kind, and the plan of its tree."""
    for key in ORDER:
        if key in keys:
            kind = {"SCUFFS": "LARGE", "EDGE": "THIN"}.get(key)
            kind = kind if kind in keys else ""
            yield key, kind, " ".join(x for x in ("Look", key, kind, str(places(count)) if key == "PRINTS" else "") if x)


def plan(keys, count):
    """What the marks tree of an object with these looks is made of."""
    return "Marks " + ", ".join(p for _, _, p in _plans(keys, count))


def _look(name, key, kind, what, count, known):
    if OWN & {key, kind}:
        return _copy_or_make(what, LOOKS[key].name, name, known, lambda: build_look(f"ScuffFX {LOOKS[key].name} {name}", key, kind, count))
    return _find(what, known, lambda: build_look(f"ScuffFX {LOOKS[key].name}", key, kind, count))[0]


def marks_of(name, keys, count, known, before=None):
    """The marks tree of one object. before: the one it had, if nobody else uses it. What is only for this object goes on in the new one."""
    have = {n.node_tree["scuff_fx_plan"]: n.node_tree for n in _own(before)} if before else {}
    t, old = _find(plan(keys, count), known, lambda: build_marks(name, [(key, _look(name, key, kind, what, places(count), known)) for key, kind, what in _plans(keys, count)]))
    if old:
        t = t.copy()
        t.name = f"ScuffFX Marks {name}"
        for n in _own(t):
            what = n.node_tree["scuff_fx_plan"]
            if what not in have:
                have[what] = n.node_tree.copy()
                have[what].name = f"ScuffFX {LOOKS[what.split()[1]].name} {name}"
            n.node_tree = have[what]
    return t


def _own(marks):
    """The nodes with those looks that every object has for itself."""
    return [n for n in marks.nodes if n.type == "GROUP" and n.node_tree and OWN & set(n.node_tree.get("scuff_fx_plan", "").split())]


def nodes_of(marks):
    """All nodes with numbers of this object, by name."""
    return {n.name: n for t in (marks, *(n.node_tree for n in _own(marks))) for n in t.nodes}


def ends_of(name, marks, known, view):
    """Finish and Cover of one object."""
    out = [_copy_or_make(k, k, name, known, lambda: make(name, marks)) for k, make in (("Finish", build_finish), ("Cover", build_cover))]
    for t in out:
        plug(t, marks)
    s = out[1].nodes["view"].outputs[0]
    if s.default_value != float(view):
        s.default_value = float(view)
    return out


# Places every look takes of the 255 in Cycles, measured in Blender 5.0, see marks.room. Another look on top adds little, because they are worked out one
# after the other. Only water and dust together add more. Above ROOM_MOST the user is warned, a little early because the rest is a guess.
ROOM = {"EDGE": 69, "SCUFFS": 55, "SCRATCHES": 55, "SMUDGES": 46, "PRINTS": 59, "WATER": 63, "DUST": 76}
ROOM_EACH, ROOM_BOTH, ROOM_MOST = 4, 8, 240


LARGE = .08      # metres, half the longest side: from here on scuffs are single placed rubs


def large(st):
    return max(st.half) > LARGE


SHARP, ROUND = 2.5e-3, 8e-3      # metres, how far the search for sharp and for rounded edges looks


def thin(st):
    """Are there walls or plates that the search for edges would look through?"""
    return st.thick * .45 < SHARP or st.least < min(ROUND, st.thick * .45)


def values(st, layer):
    """Slider values of one look as (node, its numbers). st is the object's own data."""
    k, look = layer.look, LOOKS[layer.look]
    size, unit = layer.size, st.unit
    rnd = random.Random(f"{k}{layer.seed}" + (f" {st.twin}" if st.twin > 0 else ""))
    yield f"{k}.mm", (1000 / size,)
    yield f"{k}.shift", tuple(rnd.uniform(0, 400) for _ in range(3))
    yield f"{k}.amount", (layer.amount ** 1.5 if layer.calm else layer.amount,)      # nearer to the few placed rubs next to it, and still all of it at 1
    yield f"{k}.on", (0.0 if layer.hide else 1.0,)
    yield f"{k}.change", (layer.change,)
    yield f"{k}.rough", (layer.rough,)
    yield f"{k}.depth", (layer.depth * look.micron * 1e-6 * min(size, 4) / unit,)
    if k in {"SCUFFS", "DUST"}:
        yield f"{k}.mid", tuple(st.mid)
        yield f"{k}.half", tuple(st.half)
    if k == "EDGE":
        if thin(st):
            wide = min(1.25 * SHARP * size, max(st.thick * .45, sorted(st.half)[1] * .08))      # a small part gets a narrow rim
            far = min(wide * 2.6, ROUND * size)
        else:
            most = min(st.thick * .45, max(st.least, ROUND))
            wide, far = min(SHARP * size, most), min(ROUND * size, most)
        yield f"{k}.width", (max(wide, 1e-6) / unit,)
        yield f"{k}.round", (max(far, 1e-6) / unit,)
        yield f"{k}.wall", (max(st.thick * .8, 1e-6) / unit,)
        yield f"{k}.calm", (st.thick * .8 * 34,)               # what turns on a radius of 2 cm or more counts as a flat face with bent shading
        yield f"{k}.metal", (layer.metal,)
        yield f"{k}.steel", (round(.12 * (1 - layer.change) + .224 / .315 * layer.change * layer.rough, 6),)      # polished without Roughness Change, .26 with the sliders as they come
    elif k == "SCUFFS" and large(st):
        n = len(layer.prints)
        shown = 0 if layer.amount <= 0 else max(1, round(n * layer.amount))
        for i, pr in enumerate(layer.prints):
            half = pr.size / 2
            yield f"{k}.{i}.map", (0, 0, 0, *pr.at, *pr.turn, half, half * .5, half * .5)
            yield f"{k}.{i}.on", (0, 1.35 if i < shown else -1, 0)      # a distance is never under -1: not shown
            yield f"{k}.{i}.size", (half * 1000 / size,) * 3
            yield f"{k}.{i}.id", (pr.tile % 10 / 9, pr.tile / 1000, pr.tile // 10 % 10 / 9)
        for i in range(n, RUBS):
            yield f"{k}.{i}.on", (0, -1, 0)
    elif k == "DUST":
        yield f"{k}.reach", (5e-3 * size / unit,)
        yield f"{k}.least", (min(max(.9 - 10 * max(st.half) / size, .22), .7),)      # a drift is larger than a bottle cap: small things are never left out
        even = min(max((.075 - max(st.half) * max(st.group, 1) / size) / .02, 0), 1) if st.open else 0.0
        yield f"{k}.even", (even * .80,)
        yield f"{k}.lock", (1.0 if layer.lock else 0.0,)
        yield f"{k}.up", tuple(layer.up)
    elif k == "WATER":
        up = Vector(layer.up)
        side = up.orthogonal().normalized()
        for name, v in (("up", up), ("side", side), ("front", up.cross(side))):
            yield f"{k}.{name}", tuple(v)
    elif k == "PRINTS":
        lift = 0.0 if st.rest else LIFT * 1e-3 * size
        yield f"{k}.lift", (lift,)
        n = len(layer.prints)
        shown = 0 if layer.amount <= 0 else max(1, round(n * layer.amount))
        for i, pr in enumerate(layer.prints):
            yield f"{k}.{i}.map", (0, 0, 0, *(a + b * lift for a, b in zip(pr.at, pr.out)), *pr.turn,
                                   TILE_HALF[0] * 1e-3 * size * pr.size, TILE_HALF[1] * 1e-3 * size * pr.size, REACH * 1e-3 * size)
            yield f"{k}.{i}.on", (0, 1 if i < shown else -1, 0)
            yield f"{k}.{i}.id", (0, 0, 10.0 * (12 * i + pr.tile))
