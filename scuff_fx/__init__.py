# SPDX-License-Identifier: GPL-3.0-or-later
"""Scuff FX: fingerprints, scratches, dust and wear on any object."""

import textwrap

import bpy
from bpy.app.handlers import persistent
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntProperty, PointerProperty, StringProperty)

from . import looks, marks
from .looks import LOOKS, ORDER

SHOW = ("PRINTS", "SMUDGES", "SCRATCHES", "SCUFFS", "EDGE", "DUST", "WATER")
_busy = False


# ---------------------------------------------------------------- what is picked

def _above(o):
    while o.parent:
        o = o.parent
        yield o


def parts(context):
    """The objects everything here works on: the selected ones. A selected parent that cannot have marks itself, such as the empty
    a downloaded model hangs on, stands for all visible parts under it. If some of its parts are selected too, only those count."""
    picked = list(getattr(context, "selected_objects", None) or ())
    out = [o for o in picked if o.type in marks.TYPES]
    tops = set(picked).difference(out, (p for o in out for p in _above(o)))
    if tops:
        out += [o for o in context.view_layer.objects if o.type in marks.TYPES and not tops.isdisjoint(_above(o)) and o.visible_get()
                and not _bare(o) and not (o.hide_render and o.display_type in {"WIRE", "BOUNDS"})]
    return out


def _bare(o):
    return o.type == "MESH" and not o.data.polygons and not o.modifiers


def _refused(context, obs):
    """Why nothing can be put on what is picked. None: it can."""
    a, picked = context.active_object, context.selected_objects
    if a and a.mode != "OBJECT":
        return "Leave Edit Mode first" if a.mode == "EDIT" else "Go to Object Mode first"
    if not picked:
        return "Select an object first"
    if not obs:
        o = a if a in picked else picked[0]
        if o.instance_type == "COLLECTION" and o.instance_collection:
            return f"{o.name} is an instance. Use Object > Apply > Make Instances Real first"
        return marks.why_not(o)
    first = None
    for o in ([a] if a in obs else []) + obs:
        no = marks.why_not(o)
        if no is None:
            return None
        first = first or no
    return first


def _here(context, obs=None):
    """The object whose looks the panel shows."""
    obs, a = parts(context) if obs is None else obs, context.active_object
    has = [o for o in obs if o.scuff_fx.layers or marks.marked(o)]
    if a in has:
        return a
    if a in obs and not _bare(a) and marks.why_not(a) is None:      # nothing on it yet
        return None
    return max(has, key=lambda o: len(o.scuff_fx.layers), default=None)


# ---------------------------------------------------------------- data

def _changed(kind):
    def update(self, context):
        global _busy
        if _busy or not self.look:
            return
        _busy = True
        try:
            obj = self.id_data
            todo = [(obj, self)]
            obs = parts(context)
            for o in obs if obj in obs else ():
                if o != obj and o.library is None:
                    other = next((l for l in o.scuff_fx.layers if l.look == self.look), None)
                    if other:
                        setattr(other, kind, getattr(self, kind))
                        todo.append((o, other))
            if kind in {"seed", "near"} and self.look == "PRINTS" or kind == "seed" and self.look == "SCUFFS" and self.prints:
                marks.refresh([(o, [l]) for o, l in todo])
                return
            with marks.together():
                for o, l in todo:
                    if kind == "lock":
                        l.up = marks.up_of(o)
                    marks.own(o)
                    marks.push(o)
        finally:
            _busy = False
    return update


def _slider(name, tip, kind, lo, hi, default, **kw):
    return FloatProperty(name=name, description=tip, min=lo, max=hi, default=default, options=set(), update=_changed(kind), **kw)


class ScuffPrint(bpy.types.PropertyGroup):
    at: FloatVectorProperty(size=3, precision=6)
    out: FloatVectorProperty(size=3)
    turn: FloatVectorProperty(size=3)
    size: FloatProperty(default=1)
    tile: IntProperty()


class ScuffLayer(bpy.types.PropertyGroup):
    look: StringProperty()
    amount: _slider("Amount", "How many marks there are and how strong", "amount", 0, 1, .5, subtype="FACTOR")
    size: _slider("Size", "1 is the real size: a fingerprint is about 1.5 cm wide", "size", .1, 20, 1, soft_max=5)
    depth: _slider("Depth", "How deep the marks cut in or stand out", "depth", 0, 1, .3, subtype="FACTOR")
    change: _slider("Roughness Change", "How much the marks change the gloss of the surface", "change", 0, 1, .8, subtype="FACTOR")
    rough: _slider("Mark Roughness", "How rough the marks are. A glossy surface gets duller, a matte one gets shinier", "rough", 0, 1, .4, subtype="FACTOR")
    metal: _slider("Bare Metal", "What is under the paint: 1 is bare metal. Set it to 0 for plastic, wood or card, then the same material gets lighter", "metal", 0, 1, 1, subtype="FACTOR")
    seed: IntProperty(name="Seed", description="Another number gives another arrangement", min=0, max=9999, default=0, options=set(), update=_changed("seed"))
    lock: BoolProperty(name="Lock Dust to Object", description="Off: dust lies on whatever faces up right now. On: dust stays where it is when the object turns",
                       options=set(), update=_changed("lock"))
    near: BoolProperty(name="Around 3D Cursor", description="Put the prints around the 3D cursor. Good for large objects such as a car. Switch off and on after moving the cursor",
                       options=set(), update=_changed("near"))
    hide: BoolProperty(name="Hide", description="Switch this look off without removing it", options=set(), update=_changed("hide"))
    up: FloatVectorProperty(size=3, default=(0, 0, 1))
    prints: CollectionProperty(type=ScuffPrint)
    calm: BoolProperty()


def _team(st):
    """The parts the panel works on, and those whose length it shows: the whole product when it was picked by its parent, else the one object."""
    obj, obs = st.id_data, parts(bpy.context)
    team = [o for o in obs if o == obj or o.scuff_fx.layers and o.library is None] if obj in obs else [obj]
    return team, [obj] if obj.select_get() else team


def _real_get(self):
    return marks.measure(*_team(self)[1]) * self.real * 100


def _real_set(self, value):
    team, shown = _team(self)
    now = marks.measure(*shown) * 100
    if now > 0:
        for o in team:                                        # one product has one real size
            o.scuff_fx.real = value / now
        marks.refresh([(o, None) for o in team if o.scuff_fx.layers])


class ScuffObject(bpy.types.PropertyGroup):
    layers: CollectionProperty(type=ScuffLayer)
    active: IntProperty()
    marks: PointerProperty(type=bpy.types.NodeTree)
    finish: PointerProperty(type=bpy.types.NodeTree)
    cover: PointerProperty(type=bpy.types.NodeTree)
    real: FloatProperty(default=1, min=1e-6)
    real_cm: FloatProperty(name="Real Length (cm)", description="Longest side in centimetres, of the whole product if you picked it by its parent. Correct it if the model was not made in its real size: the marks follow",
                           get=_real_get, set=_real_set, min=.01, soft_max=1000, precision=1, options=set())
    unit: FloatProperty(default=1)
    scale: FloatVectorProperty(size=3)
    mid: FloatVectorProperty(size=3)
    half: FloatVectorProperty(size=3, default=(1, 1, 1))
    thick: FloatProperty(default=1)
    least: FloatProperty(default=1)
    soft: FloatProperty()
    group: FloatProperty(default=1)
    twin: IntProperty(default=-1)
    open: BoolProperty(default=True)
    rest: BoolProperty()
    rest_set: BoolProperty()
    added_slot: BoolProperty()
    layout: StringProperty()


class ScuffMaterial(bpy.types.PropertyGroup):
    on: BoolProperty()
    blank: BoolProperty()
    original: PointerProperty(type=bpy.types.Material)
    under: PointerProperty(type=bpy.types.Material)
    link: StringProperty()


class ScuffPick(bpy.types.PropertyGroup):
    look: EnumProperty(name="Look", description="What to put on the object", items=[(k, LOOKS[k].name, LOOKS[k].tip) for k in SHOW], default="PRINTS")


# ---------------------------------------------------------------- operators

class SCUFF_OT_apply(bpy.types.Operator):
    """Put this look on the selected objects. Other looks stay. If the look is already there, it is only fitted again to the size of the object"""
    bl_idname = "scuff_fx.apply"
    bl_label = "Apply"
    bl_options = {"REGISTER", "UNDO"}
    look: EnumProperty(name="Look", items=[(k, LOOKS[k].name, LOOKS[k].tip) for k in SHOW], options={"SKIP_SAVE"})
    only_active: BoolProperty(name="Only the Selected Material Slot", description="Mark only the material slot that is selected, not the whole object", options={"SKIP_SAVE"})

    def invoke(self, context, event):
        self.look = context.window_manager.scuff_fx.look
        return self.execute(context)

    def execute(self, context):
        if not self.properties.is_property_set("look"):
            self.look = context.window_manager.scuff_fx.look
        obs = parts(context)
        no = _refused(context, obs)
        if no:
            self.report({"WARNING"}, no)
            return {"CANCELLED"}
        with marks.together():
            notes, done = self.put_on(obs)
        if notes:
            self.report({"INFO" if done else "WARNING"}, notes[0] if len(notes) == 1 else f"{notes[0]} (and {len(notes) - 1} more)")
        return {"FINISHED"} if done else {"CANCELLED"}

    def put_on(self, obs):
        """Measure everything first, then change materials: one scene update instead of one for every object."""
        global _busy
        notes, todo, done = [], [], 0
        for o in obs:
            no = marks.why_not(o)
            if not no and _bare(o):
                no = f"{o.name} has no faces"
            if no:
                notes.append(no)
                continue
            st = o.scuff_fx
            if not st.layers and marks.marked(o):
                marks.undress(o)
            layer = next((l for l in st.layers if l.look == self.look), None)
            fresh = layer is None
            _busy = True
            try:
                if fresh:
                    layer, d = st.layers.add(), LOOKS[self.look]
                    layer.look, layer.name = self.look, d.name
                    layer.amount, layer.depth, layer.change, layer.rough = d.amount, d.depth, d.change, d.rough
                layer.hide = False
            finally:
                _busy = False
            st.active = next(i for i, l in enumerate(st.layers) if l.look == self.look)
            todo.append((o, [st.layers[-1]] if fresh and len(st.layers) > 1 and not marks.changed(o) else None))      # the looks that are there keep their places
        dg = marks.settle(todo)
        todo, used = [o for o, _ in todo], []
        for o in todo:
            used.append(marks.used_slots(o, dg))
            if not marks.marked(o) and marks.foreign(o, dg):
                notes.append(f"{o.name} gets a material from Geometry Nodes, marks may not reach that part")
        for o, slots in zip(todo, used):
            notes += marks.dress(o, slots, self.only_active)
            if not marks.marked(o):
                marks.undress(o)
                continue
            marks.build(o)
            done += 1
            if marks.too_full(o):
                notes.append(f"{o.name}: {FULL[0]} {FULL[1]}")
            elif "EEVEE" in bpy.context.scene.render.engine and marks.too_full_eevee(o):
                notes.append(f"{o.name}: {' '.join(FULL_EEVEE)}")
        return notes, done


class SCUFF_OT_remove(bpy.types.Operator):
    """Take this look off the selected objects. The other looks stay"""
    bl_idname = "scuff_fx.remove"
    bl_label = "Remove Look"
    bl_options = {"REGISTER", "UNDO"}
    look: StringProperty(options={"SKIP_SAVE", "HIDDEN"})
    everything: BoolProperty(options={"SKIP_SAVE", "HIDDEN"})

    @classmethod
    def description(cls, context, p):
        return "Take all marks off the selected objects and give them their own materials back" if p.everything else "Take this look off the selected objects. The other looks stay"

    def execute(self, context):
        with marks.together():
            return self.take_off(context)

    def take_off(self, context):
        obs = [o for o in parts(context) if o.scuff_fx.layers or marks.marked(o)]
        kept, done = [], 0
        for o in obs:
            no = marks.why_not(o)
            if no:
                self.report({"WARNING"}, no)
                continue
            st = o.scuff_fx
            i = next((i for i, l in enumerate(st.layers) if l.look == self.look), -1)
            if not self.everything:
                if i < 0:
                    continue
                st.layers.remove(i)
                st.active = max(0, min(st.active - (1 if i < st.active else 0), len(st.layers) - 1))
            done += 1
            if self.everything or not st.layers:
                kept += marks.undress(o)
            else:
                marks.build(o)
        if kept:
            self.report({"INFO"}, f"{kept[0]} was edited while the marks were on, so the edited material stays")
        if not done:
            self.report({"WARNING"}, "No marks on the selected objects")
            return {"CANCELLED"}
        return {"FINISHED"}


class SCUFF_OT_select(bpy.types.Operator):
    """Show the sliders of this look"""
    bl_idname = "scuff_fx.select"
    bl_label = "Edit Look"
    bl_options = {"INTERNAL"}
    index: IntProperty()

    def execute(self, context):
        obj = _here(context)
        if obj is None:
            return {"CANCELLED"}
        obj.scuff_fx.active = self.index
        return {"FINISHED"}


class SCUFF_OT_fit(bpy.types.Operator):
    """The object was resized or reshaped after the marks were placed. This fits them again"""
    bl_idname = "scuff_fx.fit"
    bl_label = "Fit Marks Again"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        todo = []
        for o in [o for o in parts(context) if o.scuff_fx.layers]:
            no = marks.why_not(o)
            if no:
                self.report({"WARNING"}, no)
            else:
                todo.append((o, None))
        marks.refresh(todo)
        return {"FINISHED"} if todo else {"CANCELLED"}


class SCUFF_OT_view(bpy.types.Operator):
    """Show the marks in white and nothing else, to place them. Switches itself off when you render or save"""
    bl_idname = "scuff_fx.view"
    bl_label = "Show Only the Marks"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        if not any(True for _ in marks.view_nodes()):
            self.report({"WARNING"}, "There are no marks yet")
            return {"CANCELLED"}
        marks.view_set(not marks.view_on())
        return {"FINISHED"}


# ---------------------------------------------------------------- panel

FULL = ("Too much for this material.", "Blender 5.0 and 5.1 may render it wrong." if bpy.app.version >= (5, 0, 0) else "Blender 4 may render it wrong.", "Remove a look, or use Blender 5.2.")
FULL_EEVEE = ("Too much for EEVEE.", "The object may turn pink.", "Remove a look, or use Cycles.")


class SCUFF_PT_main(bpy.types.Panel):
    bl_label = "Scuff FX"
    bl_idname = "SCUFF_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Polyember"

    def draw(self, context):
        box, wm, obs = self.layout.column(), context.window_manager, parts(context)
        grid = box.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
        for k in SHOW:
            grid.prop_enum(wm.scuff_fx, "look", k)
        no = _refused(context, obs)
        row = box.row()
        row.scale_y = 1.5
        row.enabled = no is None
        row.operator("scuff_fx.apply", icon="CHECKMARK")
        if no:
            col = box.column(align=True)
            for i, line in enumerate(textwrap.wrap(no, 32)):      # longer texts are cut in the middle at the normal panel width
                col.label(text=line, icon="BLANK1" if i else "INFO")
        obj = _here(context, obs)
        if obj is None:
            return
        st = obj.scuff_fx
        if not st.layers:
            box.label(text="Marks from another object", icon="INFO")
            box.operator("scuff_fx.remove", text="Remove All", icon="TRASH").everything = True
            return
        box.separator()
        col = box.column(align=True)
        for i, l in enumerate(st.layers):
            row = col.row(align=True)
            row.operator("scuff_fx.select", text=LOOKS[l.look].name, depress=i == st.active).index = i
            row.prop(l, "hide", text="", icon="HIDE_ON" if l.hide else "HIDE_OFF")
            row.operator("scuff_fx.remove", text="", icon="X").look = l.look
        if marks.changed(obj):
            row = box.row()
            row.alert = True
            row.operator("scuff_fx.fit", icon="FILE_REFRESH")
        full = FULL if marks.too_full(obj) else FULL_EEVEE if "EEVEE" in context.scene.render.engine and marks.too_full_eevee(obj) else ()
        if full:
            col = box.column(align=True)
            col.alert = True
            for i, line in enumerate(full):
                col.label(text=line, icon="NONE" if i else "ERROR")
        l = st.layers[min(st.active, len(st.layers) - 1)]
        if l.look == "EDGE" and context.scene.render.engine != "CYCLES":
            col = box.column(align=True)
            col.label(text="Edge Wear is made for Cycles.", icon="ERROR")
            col.label(text="Other engines do not show it right.")
        col = box.column(align=True)
        grains = l.look == "DUST"                             # they lie on top, the gloss of the surface has no part in them
        for p in ("amount", "size", "depth", "seed") if grains else ("amount", "size", "depth", "change", "seed"):
            col.prop(l, p, slider=p != "seed")
        if l.look == "EDGE":
            col.prop(l, "metal", slider=True)
        same = sum(1 for x in obs if x != obj and any(y.look == l.look for y in x.scuff_fx.layers))
        if same:
            box.label(text=f"Changes {same + 1} {'selected objects' if obj.select_get() else 'parts'}", icon="INFO")
        head, body = box.panel("scuff_fx_more", default_closed=True)
        head.label(text="More")
        if body:
            if not grains:
                body.prop(l, "rough", slider=True)
            if grains:
                body.prop(l, "lock")
            elif l.look == "PRINTS":
                body.prop(l, "near")
            body.prop(st, "real_cm")
        on = marks.view_on()
        col = box.column(align=True)
        col.alert = on
        col.operator("scuff_fx.view", text="Showing Only the Marks" if on else "Show Only the Marks", icon="OVERLAY", depress=on)
        if on:
            col.label(text="Off by itself when you render or save")
        box.operator("scuff_fx.remove", text="Remove All", icon="TRASH").everything = True


class SCUFF_PT_foot(bpy.types.Panel):
    bl_label = ""
    bl_idname = "SCUFF_PT_foot"
    bl_parent_id = "SCUFF_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_options = {"HIDE_HEADER"}

    def draw(self, context):
        self.layout.operator("wm.url_open", text="More add-ons", icon="URL").url = "https://polyember.com/?s=addon-scuff_fx-site#addons"


# ---------------------------------------------------------------- the marks-only view never gets into a render or a file

@persistent
def _view_off(*_):
    marks.view_set(False)


HOOKS = ("render_init", "render_pre", "save_pre", "load_post")
CLASSES = (ScuffPrint, ScuffLayer, ScuffObject, ScuffMaterial, ScuffPick, SCUFF_OT_apply, SCUFF_OT_remove, SCUFF_OT_select, SCUFF_OT_fit, SCUFF_OT_view, SCUFF_PT_main, SCUFF_PT_foot)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Object.scuff_fx = PointerProperty(type=ScuffObject)
    bpy.types.Material.scuff_fx = PointerProperty(type=ScuffMaterial)
    bpy.types.WindowManager.scuff_fx = PointerProperty(type=ScuffPick)
    for h in HOOKS:
        getattr(bpy.app.handlers, h).append(_view_off)


def unregister():
    for h in HOOKS:
        lst = getattr(bpy.app.handlers, h)
        if _view_off in lst:
            lst.remove(_view_off)
    if hasattr(bpy.data, "node_groups"):
        marks.view_set(False)
    for t in (bpy.types.Object, bpy.types.Material, bpy.types.WindowManager):
        del t.scuff_fx
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
