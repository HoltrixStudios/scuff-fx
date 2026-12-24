# SPDX-License-Identifier: GPL-3.0-or-later
"""Reads the real surface of an object (in metres) and decides where a hand would leave its prints."""

import math

import numpy as np
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree

from .looks import LIFT, REACH, TILE_HALF

ROW = .0195                                    # finger to finger, in metres
ARC = (0.0, .008, .005, -.006)                 # index, middle, ring and little finger do not end on one line
SEEN = .85                                     # so far out a print can still be seen on its tile, 1 is the end of the tile


class Surface:
    """Triangles in the same space the shader uses: own shape times real scale."""

    def __init__(self, obj, scale, rest, dg):
        ev = obj.evaluated_get(dg)
        me = ev.to_mesh()
        try:
            me.calc_loop_triangles()
            n, k = len(me.vertices), len(me.loop_triangles)
            co, tri = np.zeros(n * 3, "f"), np.zeros(k * 3, "i")
            at = me.attributes.get("rest_position") if rest else None
            if at is not None:
                at.data.foreach_get("vector", co)
            else:
                me.vertices.foreach_get("co", co)
            me.loop_triangles.foreach_get("vertices", tri)
        finally:
            ev.to_mesh_clear()
        self.co = co.reshape(-1, 3).astype("d") * np.array(scale)
        self.tri = tri.reshape(-1, 3)
        a, b, c = (self.co[self.tri[:, i]] for i in range(3)) if k else (np.zeros((0, 3)),) * 3
        cr = np.cross(b - a, c - a)
        length = np.linalg.norm(cr, axis=1)
        self.area = length / 2
        flip = -1.0 if np.prod(np.sign(scale)) < 0 else 1.0
        self.no = flip * cr / np.maximum(length, 1e-30)[:, None]
        self.total = float(self.area.sum())
        self.flip = flip
        self.size = (self.co.max(0) - self.co.min(0)) if n else np.zeros(3)
        self._bvh = None

    @property
    def bvh(self):
        if self._bvh is None:
            self._bvh = BVHTree.FromPolygons(self.co.tolist(), self.tri.tolist(), all_triangles=True)
        return self._bvh

    def points(self, rng, n, weight=None):
        w = self.area if weight is None else self.area * weight
        if w.sum() <= 0:
            w = self.area
        i = rng.choice(len(self.tri), n, p=w / w.sum())
        r, s = rng.random((2, n))
        r = np.sqrt(r)
        a, b, c = (self.co[self.tri[i, k]] for k in range(3))
        return (a * (1 - r)[:, None] + b * (r * (1 - s))[:, None] + c * (r * s)[:, None]), self.no[i]

    def outside(self, p, n):
        """Can a finger come straight at this spot?"""
        reach = float(np.linalg.norm(self.size))
        return self.bvh.ray_cast(p + n * reach * 1e-5, n, reach * 2)[0] is None

    def thickness(self):
        """Wall thickness that 9 of 10 spots have at least, and the one that nearly all have. For the second small faces are asked more often."""
        if not len(self.tri) or self.total <= 0:
            return 1.0, 1.0
        reach = float(np.linalg.norm(self.size))

        def walls(seed, n, weight=None):
            out = []
            for p, n in zip(*self.points(np.random.default_rng(seed), n, weight)):
                p, n = Vector(p), Vector(n)
                d = self.bvh.ray_cast(p - n * reach * 1e-5, -n, reach * 2)[3]
                out.append(reach if d is None else d)
            return out

        wall = walls(1, 160)
        return max(float(np.percentile(wall, 10)), 1e-6), max(float(np.percentile(wall + walls(2, 240, 1 / np.sqrt(np.maximum(self.area, 1e-12))), 1)), 1e-6)

    def body(self):
        """Middle and half size without thin things that stick out far, like an antenna."""
        if not len(self.tri) or self.total <= 0:
            return [0.0] * 3, [1e-7] * 3
        mid = self.co[self.tri].mean(1)
        lo, hi = [], []
        for i in range(3):
            order = np.argsort(mid[:, i])
            part = np.cumsum(self.area[order]) / self.total
            ends = [self.co[self.tri[order[min(int(np.searchsorted(part, x)), len(order) - 1)]], i] for x in (.03, .97)]
            lo.append(float(ends[0].min()))
            hi.append(float(ends[1].max()))
        return [(a + b) / 2 for a, b in zip(lo, hi)], [max((b - a) / 2, 1e-7) for a, b in zip(lo, hi)]

    def rounded(self):
        """0: all outer edges are sharp or nearly, 1: all are rounded by 1.5 to 14 mm. Edges count by length and by how far they turn."""
        k = len(self.tri)
        if not k:
            return 0.0
        ends = np.sort(self.tri[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1).astype("i8")
        key = ends[:, 0] * (len(self.co) + 1) + ends[:, 1]
        order = np.argsort(key, kind="stable")
        same = np.nonzero(key[order][1:] == key[order][:-1])[0]
        e = order[same]
        one, two = e // 3, order[same + 1] // 3
        turn = np.arccos(np.clip((self.no[one] * self.no[two]).sum(1), -1, 1))
        mid = self.co[self.tri].mean(1)
        outer = ((mid[two] - mid[one]) * self.no[one]).sum(1) < 0
        length = np.linalg.norm(self.co[ends[e, 0]] - self.co[ends[e, 1]], axis=1)
        wide = 2 * np.minimum(self.area[one], self.area[two]) / np.maximum(length, 1e-12)
        radius = np.where(turn > .9, 0, wide / np.maximum(turn, 1e-6))
        w = length * turn * outer * (turn > .02)
        soft, sharp = w[(radius >= 1.5e-3) & (radius < 1.4e-2)].sum(), w[radius < 1.5e-3].sum()
        return float(soft / (soft + sharp)) if soft + sharp > 0 else 0.0


def _room(d, scale):
    """The room one print takes in its set, as the nodes see it: from points of the object to its own, where 1 is the end. Also the points where the print is seen."""
    half = np.array((*TILE_HALF, REACH)) * 1e-3 * scale * np.array((d["size"], d["size"], 1))
    turn = np.array(Euler(d["turn"], "XYZ").to_matrix())
    mid = np.array(d["at"]) + np.array(d["out"]) * LIFT * 1e-3 * scale
    a = np.linspace(0, 2 * math.pi, 16, endpoint=False)
    ring = np.concatenate([np.stack((np.cos(a), np.sin(a), a * 0), 1) * k for k in (SEEN, SEEN * .6)] + [np.zeros((1, 3))]) * half
    return mid, turn / half, np.array(d["at"]) + ring @ turn.T


def _bite(a, b):
    """Two prints of one set: does the room of one take away a part of the other that is seen?"""
    return any((np.linalg.norm((q[2] - p[0]) @ p[1], axis=1) < 1).any() for p, q in ((a, b), (b, a)))


def prints(sf, seed, up, long_axis, near=None, scale=1.0):
    """List of dict(at, out, turn, size, tile): grips of a few fingers and a thumb, and single touches."""
    if not len(sf.tri) or sf.total <= 0:
        return []
    want = int(np.clip(10 + sf.total * 1e4 / 15 / scale ** 2, 10, 40))
    rng = np.random.default_rng(seed + 17)
    weight = np.where(sf.no @ np.array(up) < -.6, .1, 1.0)                 # rarely underneath
    if near is not None:
        mid = sf.co[sf.tri].mean(1)
        d = np.linalg.norm(mid - np.array(near), axis=1)
        weight = weight * np.exp(-(d / max(.06 * scale, d.min() * 1.05)) ** 2)
    pts, nos = sf.points(rng, 500, weight)
    if near is not None and len(pts):                                      # big faces: pull the spots to the cursor
        r = np.linalg.norm(pts - np.array(near), axis=1)
        far = r > .10 * scale
        for i in np.nonzero(far)[0]:
            q = Vector(near) + Vector(rng.normal(0, .035 * scale, 3))
            co, no, _, _ = sf.bvh.find_nearest(q)
            if co is not None:
                pts[i], nos[i] = co, np.array(no) * sf.flip
    out, tiles, tries = [], [], 0
    sets, wait, last = ([], []), [], 0                                     # every other print is one set, see looks._prints
    axis = Vector(long_axis)

    def fits(w, k):
        """A set only grows: what was compared once is not compared again, and a place that is taken stays taken."""
        while w[2 + k] is not None and w[2 + k] < len(sets[k]):
            w[2 + k] = None if _bite(w[1], sets[k][w[2 + k]]) else w[2 + k] + 1
        return w[2 + k] is not None

    def offer(d):
        """Prints that would touch go into different sets. One that finds no place in either is left out."""
        nonlocal last
        wait.append([d, _room(d, scale), 0, 0])
        found = True
        while found:
            k = len(out) % 2
            found = next((w for w in wait if fits(w, k)), None)
            if found:
                sets[k].append(found[1])
                out.append(found[0])
                last = tries
            wait[:] = [w for w in wait if w is not found and (w[2] is not None or w[3] is not None)]

    def tile():
        if not tiles:
            tiles.extend(rng.permutation(12).tolist())
        return int(tiles.pop())

    def press(p, n, f, size):
        f = (f - n * f.dot(n))
        if f.length < 1e-4:
            return
        f.normalize()
        f = Matrix.Rotation(math.radians(float(rng.normal(0, 9))), 3, n) @ f
        turn = Matrix((f.cross(n), f, n)).transposed().to_euler("XYZ")
        offer(dict(at=tuple(p), out=tuple(n), turn=tuple(turn), size=size * float(rng.uniform(.90, 1.08)), tile=tile()))

    for p, n in zip(pts, nos):
        if len(out) >= want or len(out) > 3 and tries - last > 40:         # a small thing is full
            break
        tries += 1
        p, n = Vector(p), Vector(n).normalized()
        if tries < 250 and not sf.outside(p, n):
            continue
        around = axis.cross(n)
        if around.length > .5 and rng.random() < .75:                      # a hand closes around the long side
            f = around.normalized() * (1 if rng.random() < .5 else -1)
            f = Matrix.Rotation(math.radians(float(rng.normal(0, 22))), 3, n) @ f
        else:
            f = Matrix.Rotation(float(rng.uniform(0, 2 * math.pi)), 3, n) @ n.orthogonal().normalized()
        if rng.random() < .45:
            press(p, n, f, 1.0)
            continue
        row = n.cross(f)
        first = int(rng.integers(0, 2))
        for i in range(first, min(4, first + int(rng.integers(2, 4)))):
            q = p + row * (i - first) * ROW * scale + f * (ARC[i] + float(rng.normal(0, .0025))) * scale
            co, no, _, d = sf.bvh.find_nearest(q)
            if co is None or d > .009 * scale:
                continue
            no = Vector(no) * sf.flip
            if no.dot(n) < .25:
                continue
            press(co, no, f, .82 if i == 3 else 1.0)
        start, gone = p - n * 1e-5, 0.0                                    # the thumb holds from the other side
        for _ in range(8):
            co, no, _, d = sf.bvh.ray_cast(start, -n, .11 * scale - gone)
            if co is None:
                break
            no = Vector(no) * sf.flip
            gone += d
            if no.dot(n) < -.3 and sf.outside(co, no):
                press(co, no, Matrix.Rotation(math.radians(float(rng.uniform(50, 100))), 3, no) @ f, 1.18)
                break
            start = co - n * max(1e-6, gone * 1e-5)
    return out[:want]


# Where a large object touches others when it is carried, dragged and put down, the most seen places first: front is -Y, X changes sides with the seed.
TOUCH = ((1, -1, 1), (-1, -1, 0), (0, 0, 1), (0, -1, 1), (-1, 1, 1), (1, -1, -1), (-1, -1, 1), (1, 1, 0),
         (0, -1, -1), (1, 0, 1), (0, 1, 1), (-1, -1, -1), (1, -1, 0), (-1, 0, 1), (1, 1, 1), (-1, 1, 0))


def rubs(sf, seed, scale=1.0, sheet=False):
    """List of dict(at, out, turn, size, tile), size is the length in metres. Few rubbed places at corners, edges and everything that sticks out.
    Openings, grilles and hollow places are left out: nothing that passes gets in there. sheet: thin walls are touched too."""
    if not len(sf.tri) or sf.total <= 0:
        return []
    rng = np.random.default_rng(seed + 29)
    mid, half = (np.array(x) for x in sf.body())
    long = 2 * float(half.max())
    pts, nos = (np.concatenate(x) for x in zip(sf.points(rng, 5000), sf.points(rng, 3000, 1 / np.sqrt(np.maximum(sf.area, 1e-12)))))
    far = (pts - mid) / half
    thin = np.abs(far).max(1) > 1.6                          # an antenna is no handle, neither is its tip
    for i, (p, n) in enumerate(zip(pts, nos)):
        n = Vector(n).normalized()
        d = sf.bvh.ray_cast(Vector(p) - n * long * 1e-4, -n, long * .011)[3]
        thin[i] |= (d is not None and not sheet) or n.z < -.5                 # underneath nobody sees it
    rod = thin.copy()
    for i in np.nonzero(~thin & (np.abs(far).max(1) > 1.03))[0]:      # the small end faces of a rod
        thin[i] = rod[np.linalg.norm(pts - pts[i], axis=1) < long * .04].mean() > .4
    if thin.all():
        thin[:] = False
    side = 1 if rng.random() < .5 else -1
    out = []

    def flat(p, n, u, size):
        """How unfit a place is: 0 for a closed surface or a clean edge, more with every hole and step in it."""
        v, bad, high = n.cross(u), 0.0, size * .5
        for a in (-.42, -.21, 0, .21, .42):
            for b in (-.14, -.05, .05, .14):
                d = sf.bvh.ray_cast(p + (u * a + v * b) * size + n * high, -n, size * 2)[3]
                if d is not None:
                    deep = (d - high) / size
                    bad += 1.0 if .03 < deep < .45 else .7 if deep < -.02 else 0
                if abs(b) < .1 and (d is None or deep >= .45):      # on a handle it runs along the bar
                    bad += .4
        return bad / 20

    for kind in TOUCH:
        best = None
        for _ in range(7):
            way = np.array(kind) * (side, 1, 1)
            reach = np.where(thin, -9, far @ way)
            near = np.nonzero(reach > reach.max() - (.22 if all(kind) else .10))[0]
            for i in rng.choice(near, min(4, len(near)), replace=False):
                p, n = Vector(pts[i]), Vector(nos[i]).normalized()
                size = long * float(rng.choice((.16, .23, .32), p=(.35, .35, .3)) * rng.uniform(.88, 1.12)) * min(scale, 3)
                close = min(((p - Vector(o["at"])).length for o in out), default=9e9)
                if close < long * .20 or n.dot(Vector(way)) < .3 or not sf.outside(p, n):
                    continue
                free = [k for k in range(3) if not kind[k]] or [0, 1, 2]
                along = Vector([1.0 if k == free[int(rng.integers(len(free)))] else 0.0 for k in range(3)])
                along -= n * along.dot(n)
                if along.length < .3:
                    along = n.orthogonal()
                along = Matrix.Rotation(math.radians(float(rng.normal(0, 24))), 3, n) @ along.normalized()
                bad = flat(p, n, along, size) + float(rng.uniform(0, .08))
                if best is None or bad < best[0]:
                    best = (bad, p, n, along, size)
        if best and best[0] < .35:
            _, p, n, along, size = best
            turn = Matrix((along, n.cross(along), n)).transposed().to_euler("XYZ")
            out.append(dict(at=tuple(p), out=tuple(n), turn=tuple(turn), size=size, tile=int(rng.integers(1000))))
    if len(out) < 3 and not sheet:                           # a vase or a bottle is thin all over
        out = max(out, rubs(sf, seed, scale, True)[:8], key=len)
    return out
