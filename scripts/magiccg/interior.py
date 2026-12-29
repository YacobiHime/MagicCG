# -*- coding: utf-8 -*-
"""内観のシーン：部屋の組み立てと、構図ごとのカメラ・光・現像。

部屋のメッシュは全部のシーンで共有し、シーンごとに光と窓の明るさだけを変える。
"""

import math

import bpy
import numpy as np
from mathutils import Vector

from . import hall, kitchen, living, upstairs
from . import scene as sc
from .interior_mats import grain_uv, worn_edges
from .kit import Mesh, collection, srgb
from .materials import NT
from .parts import Wall

F2, F3, FB, FRONT = hall.F2, hall.F3, upstairs.FB, hall.FRONT          # 2階・3階・寝室の床の高さ、玄関扉の位置


# ------------------------------------------------------------------ 光
def _light(coll, name, kind, loc, target, power, color, glossy=True):
    ld = bpy.data.lights.new(name, kind)
    ld.energy = power
    ld.color = srgb(color) if isinstance(color, str) else color
    ob = bpy.data.objects.new(name, ld)
    ob.location = loc
    ob.rotation_euler = (Vector(loc) - Vector(target)).to_track_quat("Z", "Y").to_euler()
    ob.visible_camera = False
    ob.visible_glossy = glossy
    coll.objects.link(ob)
    return ob


def panel(coll, name, loc, target, size, power, color, spread=180, glossy=False):
    """面の光。窓や天窓から入るやわらかい光に使う"""
    ob = _light(coll, name, "AREA", loc, target, power, color, glossy)
    ob.data.shape = "RECTANGLE"
    ob.data.size, ob.data.size_y = size
    ob.data.spread = math.radians(spread)
    return ob


def bulb(coll, name, loc, power, color, r=.05, glossy=True):
    ob = _light(coll, name, "POINT", loc, (loc[0], loc[1], loc[2] - 1), power, color, glossy)
    ob.data.shadow_soft_size = r
    return ob


def sunlight(coll, name, toward, strength, color, angle=.8):
    """toward=太陽のある向き"""
    ob = _light(coll, name, "SUN", np.asarray(toward, float) * 30, (0, 0, 0), strength, color)
    ob.data.angle = math.radians(angle)
    return ob


def only(ob, *names):
    """光を names の部品にだけ当てる（壁だけ、床だけを明るくしたいとき）"""
    c = bpy.data.collections.new(ob.name + "_Only")
    for n in names:
        c.objects.link(bpy.data.objects[n])
    ob.light_linking.receiver_collection = c
    return ob


def spare(ob, *names, cast=()):
    """names の部品にはこの光を当てず、影も落とさせない（灯の光で、灯の器具そのものが白く飛ぶのを防ぐ）。cast の部品は、光を受けずに影だけ落とす。
    ob に光のリストを渡すと、同じ組をまとめて使う（Blender で使える組は、1つの場面に64まで）"""
    obs = ob if isinstance(ob, list) else [ob]
    for kind, parts in (("receiver", (*names, *cast)), ("blocker", names)):
        c = bpy.data.collections.new("%s_Spare_%s" % (obs[0].name, kind))
        for n in parts:
            c.objects.link(bpy.data.objects[n])
        for q in c.collection_objects:
            q.light_linking.link_state = "EXCLUDE"
        for o in obs:
            setattr(o.light_linking, kind + "_collection", c)
    return ob


def shine(coll, loc, target, size, power, color):
    """床の映り込みだけに見える光。大きさの違う板を重ねて、縁をぼかす"""
    for i, k in enumerate((.45, .75, 1.05, 1.4)):
        ob = panel(coll, "Floor_Shine_%d" % i, loc, target, (size[0] * k, size[1] * (.7 + k * .3)), power * k * (.7 + k * .3) / 4, color, 180, True)
        ob.visible_diffuse = ob.visible_transmission = False


def spot(coll, name, loc, target, power, color, cone, blend=.6, r=.1, rings=None, bars=None, glossy=True, bounce=True):
    """スポット。rings=[(中心からの割合, 色), ...] で中心から縁へ色を変える。bars=(間隔, 影の幅, ずれ) で窓の桟の影を入れる（光源から1 m先での寸法）"""
    ob = _light(coll, name, "SPOT", loc, target, power, color, glossy)
    ob.data.spot_size, ob.data.spot_blend, ob.data.shadow_soft_size = math.radians(cone), blend, r
    if not bounce:
        ob.data.cycles.max_bounces = 0
    if rings:
        ob.data.use_nodes = True
        t = NT(ob.data.node_tree)
        t.N.clear()
        n = t.n("ShaderNodeSeparateXYZ", Vector=t.N.new("ShaderNodeTexCoord").outputs["Normal"]).outputs
        z = t.math("ABSOLUTE", n[2])
        a = t.math("DIVIDE", t.math("ARCCOSINE", t.math("MINIMUM", z, 1.0)), math.radians(cone / 2))
        c = t.ramp(a, [(p, srgb(c)) for p, c in rings])
        k = 1.0
        if bars:
            u = t.math("ADD", t.math("DIVIDE", t.math("DIVIDE", n[0], z), bars[0]), bars[2])
            k = t.rng(t.math("PINGPONG", u, .5), bars[1] * .2, bars[1], .50, 1.0)
        em = t.n("ShaderNodeEmission", Color=c, Strength=k)
        t.L.new(em.outputs[0], t.N.new("ShaderNodeOutputLight").inputs[0])
    return ob


def floor_light(coll, name, loc, power, ramp, x=(0, .15, 1.55), bars=(60, 1.05, .22, .45, -.25)):
    """床に落ちた窓明かり。床の位置から色を決めるスポット。ramp=[(奥行き y, 色の強さ RGB), ...]、
    x=(中心, 明るい半幅, 消える半幅)、bars=(向き（度）, 間隔, 影の幅, 濃さ, ずれ) の斜めの影"""
    ob = _light(coll, name, "SPOT", loc, (loc[0], loc[1], 0), power, "#FFFFFF", False)
    ob.data.spot_size, ob.data.spot_blend, ob.data.shadow_soft_size = math.radians(160), 0, .05
    ob.data.cycles.max_bounces = 0
    ob.data.use_nodes = True
    t = NT(ob.data.node_tree)
    t.N.clear()
    d = t.n("ShaderNodeSeparateXYZ", Vector=t.N.new("ShaderNodeNewGeometry").outputs["Incoming"]).outputs
    far = t.math("DIVIDE", loc[2], t.math("MAXIMUM", t.math("ABSOLUTE", d[2]), .05))         # 光源から床までの距離
    px, py = (t.math("ADD", c, t.math("MULTIPLY", d[i], far)) for i, c in enumerate(loc[:2]))
    y0, y1 = ramp[0][0], ramp[-1][0]
    c = t.ramp(t.rng(py, y0, y1), [((y - y0) / (y1 - y0), k) for y, k in ramp])
    p = t.rng(t.math("ABSOLUTE", t.math("SUBTRACT", px, x[0])), x[1], x[2], 1, 0)
    p = t.math("MULTIPLY", t.math("MULTIPLY", p, p), t.math("SUBTRACT", 3.0, t.math("MULTIPLY", p, 2.0)))
    c = t.mix(1.0, c, t.n("ShaderNodeCombineXYZ", X=t.math("POWER", p, .65), Y=p, Z=t.math("POWER", p, .85)).outputs[0], "MULTIPLY")      # 縁は赤紫に
    a = math.radians(bars[0])
    u = t.math("DIVIDE", t.math("SUBTRACT", t.math("MULTIPLY", py, math.cos(a)), t.math("MULTIPLY", px, math.sin(a))), bars[1])
    u = t.math("ADD", u, bars[4])
    k = t.rng(t.math("PINGPONG", u, .5), bars[2] / bars[1] * .25, bars[2] / bars[1], 1, 0)
    k = t.math("SUBTRACT", 1.0, t.math("MULTIPLY", t.math("MULTIPLY", k, bars[3]), t.rng(py, 6.0, 7.8, 1, .15)))              # 影は奥ほど薄く
    k = t.math("MULTIPLY", k, t.math("DIVIDE", t.math("POWER", far, 3.0), loc[2] ** 3))      # 距離による減り方を打ち消す
    t.L.new(t.n("ShaderNodeEmission", Color=c, Strength=k).outputs[0], t.N.new("ShaderNodeOutputLight").inputs[0])
    return ob


def beams(coll, name, M, quads, color, alpha):
    """光の筋。quads=[(上の左, 上の右, 下の右, 下の左), ...]"""
    for i, q in enumerate(quads):
        m = Mesh(seed=i)
        m.add(q, [(0, 1, 2, 3)], M["beam"], uv=np.array([[(0, 1), (1, 1), (1, 0), (0, 0)]], float))
        ob = m.to_object("%s_%d" % (name, i), coll)
        ob.color = (*srgb(color), alpha)
        ob.visible_shadow = ob.visible_diffuse = ob.visible_glossy = False


# ------------------------------------------------------------------ 現像（合成）
def develop(scene, bloom=(1.0, .35, .6), lift=(1, 1, 1), gamma=(1, 1, 1), gain=(1, 1, 1), edge=None, sat=1.0, soft=0.0):
    """光のにじみ → 色の調整 → 周辺の暗さ。edge=(始まり, 終わり, 色)"""
    old = bpy.data.node_groups.get(scene.name + "_Develop")
    if old:
        bpy.data.node_groups.remove(old)
    g = bpy.data.node_groups.new(scene.name + "_Develop", "CompositorNodeTree")
    g.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    t = NT(g)
    rl = t.N.new("CompositorNodeRLayers")
    rl.scene = scene
    c = rl.outputs["Image"]
    if bloom:
        n = t.n("CompositorNodeGlare", Image=c, Type="Bloom", Quality="High", Threshold=bloom[0], Strength=bloom[1], Size=bloom[2], Smoothness=.4)
        c = n.outputs["Image"]
    if soft:                                                     # ごく弱い全体のにじみ
        c = t.n("CompositorNodeGlare", Image=c, Type="Bloom", Quality="High", Threshold=0.0, Strength=soft, Size=.35, Smoothness=1.0).outputs["Image"]
    n = t.N.new("CompositorNodeColorBalance")
    t.set(n.inputs["Image"], c)
    col = {s.name: s for s in n.inputs if s.type == "RGBA"}
    for k, v in (("Lift", lift), ("Gamma", gamma), ("Gain", gain)):
        t.set(col[k], v)
    c = n.outputs[0]
    if sat != 1.0:
        c = t.n("CompositorNodeHueSat", Image=c, Saturation=sat).outputs[0]
    if edge:
        uv = t.N.new("CompositorNodeImageCoordinates")
        t.set(uv.inputs[0], rl.outputs["Image"])
        d = t.vmath("LENGTH", t.vmath("SUBTRACT", uv.outputs["Normalized"], (.5, .5, 0)))
        k = t.rng(d, edge[0], edge[1])
        c = t.mix(k, c, t.mix(1.0, c, edge[2], "MULTIPLY"))
    t.L.new(c, t.N.new("NodeGroupOutput").inputs[0])
    scene.compositing_node_group = g
    scene.render.use_compositing = True


# ------------------------------------------------------------------ 描画の設定
def use_gpu():
    """GPU で描く。プリファレンスで選んであればそのまま、選んでいなければ使えるもの（OptiX → CUDA …の順）を有効にする。なければ CPU"""
    try:
        p = bpy.context.preferences.addons["cycles"].preferences
    except KeyError:
        return "CPU"
    if p.compute_device_type != "NONE":
        p.refresh_devices()
        if any(d.use and d.type == p.compute_device_type for d in p.devices):
            return p.compute_device_type
    for kind in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
        try:
            p.compute_device_type = kind
        except TypeError:
            continue
        p.refresh_devices()
        if any(d.type == kind for d in p.devices):
            for d in p.devices:
                d.use = d.type == kind
            return kind
    return "CPU"


def cycles(scene, samples=160):
    r, c = scene.render, scene.cycles
    r.engine = "CYCLES"
    r.resolution_percentage = 100
    r.image_settings.file_format = "PNG"
    r.use_stamp_filename = False                                 # 画像に .blend の保存場所を埋め込まない
    r.film_transparent = False
    c.device = "GPU"
    c.samples, c.use_denoising, c.denoising_use_gpu = samples, True, True
    c.adaptive_threshold = .02
    # ビューポート（レンダー表示）：少ないサンプルでノイズ除去し、視点を動かしてもドット状にならないようにする
    c.preview_samples = 64
    c.use_preview_adaptive_sampling = True
    c.use_preview_denoising = True
    c.preview_denoiser = "AUTO"                                   # GPU（NVIDIA）なら OptiX、なければ OpenImageDenoise
    c.preview_denoising_input_passes = "RGB_ALBEDO_NORMAL"
    c.preview_denoising_start_sample = 1
    c.preview_denoising_use_gpu = True
    c.max_bounces, c.diffuse_bounces, c.glossy_bounces, c.transmission_bounces, c.transparent_max_bounces = 7, 4, 4, 4, 24
    c.caustics_reflective = c.caustics_refractive = False
    c.sample_clamp_indirect = 4.0
    c.blur_glossy = .5
    vs = scene.view_settings
    vs.view_transform, vs.look, vs.exposure, vs.gamma = "Standard", "None", 0.0, 1.0


OFF = {"sky_col": (1, 1, 1), "sky_st": 0.0, "front_col": (1, 1, 1), "front_st": 0.0, "door_col": (1, 1, 1), "door_st": 0.0, "well_col": (1, 1, 1), "well_st": 0.0,
       "cor_col": (1, 1, 1), "cor_st": 0.0, "bed_col": (1, 1, 1), "bed_st": 0.0, "liv_col": (1, 1, 1), "liv_st": 0.0, "kit_col": (1, 1, 1), "kit_st": 0.0, "lamps": 0.0, "lines": 0.0}


def view(name, colls, size, loc, yaw, f, center, ambient=("#000000", 0.0), haze=("#000000", 0.0, 0.0, 0.0), samples=160, **values):
    """1つの構図。yaw=+Y から左へ何度向くか。values=窓と照明の明るさ（OFF の項目を上書き）"""
    s = sc.new_scene(name)
    for c in colls:
        s.collection.children.link(c)
    L = collection(name + "_Light", s)
    a = math.radians(yaw)
    sc.camera(s, L, name + "_Camera", loc, (-math.sin(a), math.cos(a)), f, size, center)
    s.camera.data.clip_start = .05
    s.camera.data.clip_end = 200
    for k, v in {**OFF, **values}.items():
        s[k] = [float(x) for x in srgb(v)] if isinstance(v, str) else [float(x) for x in v] if np.ndim(v) else float(v)
    sc.haze(s, srgb(haze[0]), *haze[1:])
    w = bpy.data.worlds.new(name + "_World")
    w.use_nodes = True
    b = w.node_tree.nodes.get("Background") or w.node_tree.nodes.new("ShaderNodeBackground")
    b.inputs[0].default_value = (*srgb(ambient[0]), 1)
    b.inputs[1].default_value = ambient[1]
    s.world = w
    cycles(s, samples)
    return s, L


# ------------------------------------------------------------------ 構図
def sun_mask(coll, name, M, sun, shift, skip):
    """日差しの型。正面の5枚の窓に合わせた穴のあいた板を横へ shift だけずらして置き、sun だけに影を落とす。
    元絵の床の光の帯は、窓の位置どおりの日差しでは同じ場所に来ないため。skip=sun をさえぎらない部品の名前"""
    m = Mesh()
    Wall(m, M, (shift, -.05, 0), (1, 0, 0)).fill(-9, 9, -1, 12, "joint", [(k * .994 - .29, k * .994 + .29, 3.88, 6.60) for k in range(-2, 3)])
    ob = m.to_object(name, coll)
    ob.visible_camera = ob.visible_diffuse = ob.visible_glossy = ob.visible_transmission = False
    link = bpy.data.collections.new(name + "_Skip")
    for n in skip:
        link.objects.link(bpy.data.objects[n])
    for c in link.collection_objects:
        c.light_linking.link_state = "EXCLUDE"
    sun.light_linking.blocker_collection = link


def shade(coll, name, x0, x1, y0, y1, z):
    """影だけを落とす板（日差しを正面の窓からだけ入れるために、天窓をふさぐ）"""
    m = Mesh()
    m.add([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)], [(0, 1, 2, 3)], bpy.data.materials.get("Shade") or bpy.data.materials.new("Shade"))
    ob = m.to_object(name, coll)
    ob.visible_camera = ob.visible_diffuse = ob.visible_glossy = ob.visible_transmission = False


def passage_light(coll, power, color):
    """短い通路の奥に見える、廊下の壁だけを照らす光"""
    x = (hall.PASS[0] + hall.PASS[1]) / 2
    only(panel(coll, "Passage_End", (x, upstairs.CY0 + .30, F2 + 2.2), (x, upstairs.CY1, F2 + 2.0), (1.8, 2.2), power, color, 150), "Corridor_Walls")


def hall_night(M, C):
    """参考画像1：夜の玄関ホール。天窓の青い光と、床に落ちる暖かい光"""
    s, L = view("Hall_Night", [C["hall"], C["passage"], C["corridor"], C["landing"]], (1344, 1888), (0, .22, 1.28), 0, 1981, (702, 1282), ("#3491FF", .01), ("#4A628A", .030, 5.0, .42),
                sky_col="#EEF3FF", sky_st=1.6, front_col="#2A3A5A", front_st=.5, door_col="#C8D8FF", door_st=.25, cor_col="#5C7CB4", cor_st=.10, lamps=.05, lines=.022)
    passage_light(L, 8, "#8CD0F0")
    panel(L, "Skylight", (0, 6.2, 7.28), (0, 6.2, 0), (2.9, 10.2), 15, "#7CB4FF", 115)
    only(panel(L, "Skylight_On_Stairs", (.4, 7.6, 7.2), (.2, 10.6, 2.6), (2.6, 3.0), 130, "#B4C8FF", 130, True), "Hall_Stairs")
    spot(L, "Moon_On_Wall", (-2.6, 3.4, 12.6), (.15, 12.6, 5.0), 19000, "#D8E0FF", 23, 1.0, 1.4, bounce=False)
    only(floor_light(L, "Window_Light", (0, 4.6, 6.2), 16000, [(4.0, (.566, .804, .95)), (5.4, (.590, .692, .680)), (6.0, (.477, .417, .315)), (6.8, (.235, .148, .080)), (7.8, (.185, .125, .075)),
                                                              (9.0, (.125, .075, .050)), (10.5, (.085, .036, .024)), (12.0, (.030, .014, .012)), (13.0, (0, 0, 0))]), "Hall_Floor", "Hall_Rug")
    only(panel(L, "Floor_Blue", (0, 7.6, 6.6), (0, 7.6, 0), (4.5, 8.0), 170, "#7AA4FF", 170), "Hall_Floor", "Hall_Rug")
    panel(L, "Fill_Front", (0, .3, 4.2), (0, 9, 1.5), (4.0, 2.0), 14, "#4C8CFF", 120)
    panel(L, "Fireplace", (0, 12.95, 2.9), (0, 14.5, 1.0), (2.6, .5), 2.6, "#A0C4FF", 170)
    panel(L, "Stairs_Front", (-.4, 6.6, 6.6), (.2, 11.1, 3.9), (3.0, .8), 12, "#8CB4F0", 120, True)
    beams(L, "Shaft", M, [((-1.5, y, 7.3), (1.5, y, 7.3), (3.0, y + 1.0, 2.4), (-3.0, y + 1.0, 2.4)) for y in (4.5, 7.5)], "#B4C4FF", .16)
    beams(L, "Shaft_L", M, [((-1.4, 10.6, 7.3), (.3, 10.6, 7.3), (.2, 11.6, 2.4), (-1.8, 11.6, 2.4))], "#AEB4FF", .40)
    beams(L, "Shaft_R", M, [((-.3, 10.4, 7.3), (1.5, 10.4, 7.3), (3.0, 11.4, 2.4), (-.2, 11.4, 2.4))], "#B0D2FA", .50)
    develop(s, (1.0, .30, .65), edge=(.40, .95, (.50, .52, .62)))
    return s


def hall_day(M, C):
    """参考画像3：昼の玄関ホール。正面の大窓から日が差し、床に窓の形の光が並ぶ"""
    s, L = view("Hall_Day", [C["hall"], C["passage"], C["corridor"], C["landing"], C["hall_day"]], (1600, 958), (1.63, -.465, 1.753), 16.23, 1418, (702, 462), ("#C8C0E0", .04), ("#A9A6BC", .018, 6.0, .35),
                sky_col="#FFFFFF", sky_st=2.0, front_col="#FFFBF2", front_st=2.0, door_col="#FFFFFF", door_st=1.0,
                cor_col="#FFFFFF", cor_st=1.0)
    shade(L, "Shade", -3.5, 2, 0, 12.4, 7.7)
    passage_light(L, 420, "#F6FFF6")
    sun = sunlight(L, "Sun", (-.389, -1.136, 1.0), 22, "#FFEAC4", 1.0)
    sun_mask(L, "Shade_Windows", M, sun, -1.5, ("Entrance_Screen", "Hall_Walls"))
    panel(L, "Front_Windows", (0, .10, 5.2), (0, 9, 2.5), (4.8, 2.7), 90, "#F4F4FF", 170)
    panel(L, "Skylight", (0, 6.2, 7.28), (0, 6.2, 0), (2.9, 10.2), 60, "#F0F0FF", 170)
    panel(L, "Skylight_Far", (0, 10.4, 7.2), (.6, 12.6, 5.0), (2.8, 1.4), 40, "#FFF6F2", 150)
    spot(L, "Sky_On_Back_Wall", (-1.4, 4.2, 6.9), (.6, 12.6, 5.6), 2300, "#FFFFFF", 38, .12, .10)
    spot(L, "Ray_On_Fireplace", (-1.8, 3.0, 6.4), (.45, 13.4, .15), 16000, "#FFF4D8", 6.5, .3, .04)
    only(panel(L, "Stairs", (1.6, 6.0, 3.6), (2.45, 9.9, .9), (1.2, 1.2), 45, "#FFDDB8", 120), "Hall_Stairs")
    only(panel(L, "Left_Wall", (1.6, 2.6, 4.2), (-3.2, 6.2, 1.8), (2.0, 2.4), 110, "#F0ECFF", 150), "Hall_Walls")
    only(panel(L, "Right_Wall", (-1.8, 4.4, 4.8), (3.2, 7.4, 2.8), (2.0, 2.4), 165, "#F6F4FF", 150), "Hall_Walls")
    only(panel(L, "Floor_Warm", (-.4, 8.6, 5.0), (-.4, 9.0, 0), (3.6, 4.0), 45, "#FFC48C", 150), "Hall_Floor", "Hall_Rug")
    panel(L, "Fireplace", (0, 12.95, 2.9), (0, 14.5, 1.0), (2.6, .5), 13, "#CED6EC", 170)
    only(panel(L, "Mantel", (-.6, 11.6, 2.0), (0, 14.2, .8), (1.0, 1.0), 26, "#F4F0F4", 120), "Hall_Fireplace")
    develop(s, (1.0, .35, .65), edge=(.50, 1.0, (.70, .58, .70)))
    return s


def hall_front(M, C):
    """参考画像4：階段の下から玄関の側を振り返る。縦長の大窓が5枚"""
    s, L = view("Hall_Front", [C["hall"], C["passage"], C["corridor"], C["landing"]], (1524, 1350), (0, 11.0, 1.25), 180, 1654, (800, 992), ("#B9A8C8", .02), ("#D8CCD8", .010, 6.0, .03),
                sky_col="#FFFFFF", sky_st=2.4, front_col="#F8F9FF", front_st=3.2, door_col="#E6EBFF", door_st=1.6)
    shade(L, "Shade", -3.5, 2, 0, 12.4, 7.7)
    sunlight(L, "Sun", (-.225, -.731, .644), 16, "#FFEAC8", 1.2)
    panel(L, "Front_Windows", (0, .10, 5.2), (0, 9, 2.5), (4.8, 2.7), 60, "#F6EEFF", 170)
    panel(L, "Porch", (0, FRONT + .15, 1.9), (0, 0, .8), (1.9, 1.6), 100, "#F4F4FF")
    panel(L, "Window_Wall", (0, 4.4, 5.6), (0, 0, 5.4), (4.0, 1.6), 230, "#F4ECE8", 70)
    for i, x in enumerate((1.6, -1.6)):
        only(panel(L, "Side_Wall_%d" % i, (x, 5.6, 4.2), (-2 * x, 3.0, 3.0), (2.0, 2.4), 175, "#F6F0FF", 150), "Hall_Walls", "Hall_Pictures")
    shine(L, (0, -1.35, 1.3), (0, 4, 1.2), (1.28, 2.4), 32, "#FFE6BE")
    for i, x in enumerate((1.2, -1.2)):
        panel(L, "Recess_%d" % i, (x, .4, 1.9), (2.08 * x, -.8, 1.7), (.8, 1.6), 5, "#E4D4F4", 140)
    develop(s, (.95, .70, .70), edge=(.45, .95, (.58, .50, .56)))
    return s


def entrance(M, C):
    """参考画像2：薄暗い玄関。扉の丸窓と扇窓だけが明るい"""
    s, L = view("Entrance", [C["hall"]], (1600, 960), (0, 7.1, 1.27), 180, 1870, (802, 590), ("#FFE7E1", .05), ("#98A7AB", .02, 5.0, .25),
                sky_col="#B8B4C8", sky_st=.4, front_col="#C8C4D8", front_st=.5, door_col="#F4F5F8", door_st=1.6, lamps=.30)
    panel(L, "Porch", (0, FRONT + .15, 1.9), (0, 0, .6), (1.9, 1.6), 8, "#EDEFF8")
    panel(L, "Porch_Lamp", (0, -3.35, 3.0), (0, -3.35, 0), (.8, .8), 80, "#F4F0F6")
    panel(L, "Hall_Dim", (0, 4.5, 6.8), (0, 1.0, 1.0), (2.8, 4.0), 12, "#C8C8E8")
    panel(L, "Recess_0", (1.2, .4, 1.9), (2.5, -.8, 1.7), (.8, 1.6), 2.4, "#D0BEF4", 140)
    panel(L, "Recess_1", (-1.2, .4, 1.9), (-2.5, -.8, 1.7), (.8, 1.6), 2.4, "#D0BEF4", 140)
    panel(L, "Screen", (0, 3.4, 2.6), (0, -1.5, 1.6), (3.2, 1.0), 5, "#D8E0F0", 120, True)
    only(panel(L, "Beam", (0, 2.6, 5.4), (0, .4, 3.5), (3.6, .5), 60, "#E3E4EC", 120, True), "Hall_Walls", "Entrance_Screen")
    shine(L, (0, -1.35, 1.05), (0, 4, .9), (1.28, 1.9), 10, "#FFDDBA")
    develop(s, (1.0, .45, .55), edge=(.35, .85, (.62, .60, .64)), sat=.78)
    return s


def corridor(M, C):
    """参考画像5：2階の廊下。右の窓から青白い光が入り、奥はかすむ"""
    s, L = view("Corridor", [C["corridor"], C["passage"]], (1600, 960), (12.3, 14.17, F2 + 1.45), 90, 1350, (650, 545), ("#D8D0E4", .02), ("#CFC4D4", .016, 6.0, .80),
                cor_col="#F6F7FF", cor_st=1.0, well_col="#E4E8FF", well_st=1.0)
    y0, y1 = upstairs.CY0, upstairs.CY1
    for i, (x, w) in enumerate(zip(upstairs.WINDOWS[1:], (45, 78, 30, 30, 30, 30, 30, 60))):
        panel(L, "Window_%d" % (i + 1), (x, y1 - .06, F2 + 2.1), (x, y0, F2 + 1.3), (1.6, 2.0), w, "#FBF8FF", 170)
    panel(L, "Near", (12.7, 14.6, F2 + 2.6), (9.6, 13.4, F2 + 1.6), (.8, 1.2), 75, "#FFFFF8", 160)
    panel(L, "Ceiling", (6.0, 14.45, F2 + 1.0), (6.0, 14.45, F2 + 3.7), (13.0, .8), 95, "#FCFAFF")
    panel(L, "Floor", (6.0, 14.45, F2 + 3.3), (6.0, 14.45, F2), (13.0, .7), 14, "#F8F8FF")
    develop(s, (1.0, .30, .6), edge=(.45, 1.0, (.62, .56, .64)))
    return s


def bedroom(M, C):
    """参考画像6：寝室。窓からの日がベッドの脇の床と丸テーブルに当たる"""
    s, L = view("Bedroom", [C["bedroom"]], (1498, 898), (9.83, 13.15, FB + 1.40), 202, 1738, (750, 239), ("#C8C0E8", .02), ("#E8E4F0", .02, 4.0, .16),
                bed_col="#FFFFFF", bed_st=1.05)
    spare(sunlight(L, "Sun", (-.086, -.78, .62), 30, "#FFD4A4", .9), "Bedroom_Bedspread", "Bedroom_Bed", cast=("Bedroom_Curtains",))
    panel(L, "Window", (11.25, 7.02, FB + 1.70), (11.35, 11.12, FB + .7), (1.0, 1.9), 20, "#FFFEF5", 170)
    only(panel(L, "East_Wall", (11.45, 11.12, FB + 1.6), (12.9, 10.22, FB + 1.3), (.8, 1.2), 20, "#FFFFEA", 90), "Bedroom_Walls")
    only(panel(L, "Bed", (11.15, 8.12, FB + 2.4), (12.25, 10.72, FB + .6), (1.2, 1.2), 22, "#FFF6EA", 150), "Bedroom_Bedspread")
    only(panel(L, "Curtains", (11.25, 8.42, FB + 1.9), (11.25, 7.02, FB + 1.7), (1.6, 1.2), 8, "#FFF6E6", 150), "Bedroom_Curtains")
    only(spot(L, "Cabinet", (11.05, 10.02, FB + 2.3), (12.9, 8.97, FB + 1.42), 600, "#FFE8B4", 34, 1.0, .1), "Bedroom_Bed")
    only(spot(L, "Table_Top", (11.13, 7.27, FB + 2.6), (11.03, 8.35, FB + .61), 900, "#FFF0E4", 19, .25, .03), "Bedroom_Furniture")
    panel(L, "Floor", (10.85, 10.32, FB + 2.8), (10.75, 10.12, FB), (2.4, 2.4), 11, "#F4F4FF", 150)
    develop(s, (1.0, .35, .6), edge=(.42, .94, (.66, .54, .70)))
    return s


def living_room(M, C):
    """参考画像7：夜のリビング。シャンデリアの光が主役で、部屋の隅は暗い"""
    s, L = view("Living", [C["living"]], (1600, 954), (4.10, 6.97, 1.15), 248.5, 1330, (800, 480), ("#FFE8D1", .03), ("#5A3A30", .0, .0, .0), liv_col="#FFFFFF", liv_st=1.0, lamps=1.0)
    x, y = living.at(4.30, 2.05)
    spare(bulb(L, "Chandelier", (x, y, 2.02), 400, "#FFDEC2", .10), "Living_Chandelier")
    ob = spare(panel(L, "Ceiling", (x, y, 2.55), (x, y, 3.6), (2.2, 2.2), 300, "#FFEEE2", 160), "Living_Chandelier")
    ob.data.cycles.max_bounces = 0                               # 天井だけを明るくし、部屋の影は薄めない
    bulb(L, "Floor_Lamp", (*living.at(3.98, -.45), 1.70), 6, "#FFDCB0", .12, False)
    panel(L, "Room", (5.4, 6.4, 3.1), (8.6, 4.4, .6), (1.6, 1.6), 2.5, "#FFE6D4", 140)
    panel(L, "East_Wall", (x + .9, y, 2.2), (11.7, 4.0, 1.9), (.9, .9), 26, "#FFDCBC", 110)
    panel(L, "Moon", (9.8, 2.0, 1.8), (8.2, 4.8, .4), (1.4, 1.6), 4, "#C8C8F0", 150)
    develop(s, (1.0, .30, .55), edge=(.32, .88, (.40, .31, .34)))
    return s


def kitchen_room(M, C):
    """台所。朝、東の窓からの日が床と調理台に差し、北の窓からやわらかい光が入る"""
    s, L = view("Kitchen", [C["kitchen"]], (1600, 960), (11.05, 8.72, 1.50), 31, 880, (800, 455), ("#E8E0DC", .06), ("#D8D4D0", .008, 6.0, .10), kit_col="#FBFCFF", kit_st=1.15, lamps=.30)
    a, b, z0, z1 = kitchen.WIN_N
    sunlight(L, "Sun", (1.0, .16, .62), 9, "#FFE2B4", .9)
    panel(L, "North_Window", ((a + b) / 2, kitchen.Y1 - .12, (z0 + z1) / 2), ((a + b) / 2, 10.0, .7), (b - a - .1, z1 - z0 - .1), 120, "#F2F6FF", 170)
    c, d, z0, z1 = kitchen.WIN_E
    panel(L, "East_Window", (kitchen.X1 - .12, (c + d) / 2, (z0 + z1) / 2), (9.0, 11.6, .6), (d - c, z1 - z0), 40, "#FFF4E2", 170)
    for i, y in enumerate(kitchen.LAMPS):
        spare(bulb(L, "Lamp_%d" % i, (kitchen.TABLE[0], y, 1.93), 14, "#FFDDB0", .05, False), "Kitchen_Lamps")
    panel(L, "Ceiling", (9.8, 11.4, 2.2), (9.8, 11.4, 3.2), (3.0, 4.5), 22, "#FFF8EE", 170)
    develop(s, (1.0, .25, .55), edge=(.46, .98, (.68, .62, .62)))
    return s


def hall_3f(M, C):
    """3階ホール。階段を上りきった先（モデルにした洋館の2階ホールにならった部屋）"""
    s, L = view("Hall_3F", [C["landing"], C["hall"], C["passage"], C["corridor"]], (1600, 960), (-7.85, 11.35, F3 + 1.50), 221, 930, (800, 470), ("#D8D4DC", .30), well_col="#F4F6FF",
                well_st=1.05, sky_col="#FFFFFF", sky_st=1.0, front_col="#FFFFFF", front_st=1.0, lamps=.36)
    panel(L, "Well_Windows", (hall.WELL[1] - .10, 8.0, F3 + 2.2), (-6.5, 8.0, F3 + .8), (5.6, 1.7), 190, "#F2F2FF", 170)
    panel(L, "North_Windows", (-5.9, upstairs.LN - .10, F3 + 2.1), (-5.9, 9.0, F3 + .8), (4.6, 1.3), 80, "#F0F2FF", 170)
    bulb(L, "Chandelier", (-5.6, 8.1, F3 + 2.35), 40, "#FFE2B8", .25, False)
    develop(s, (1.0, .25, .55), edge=(.45, .95, (.70, .68, .72)))
    return s


VIEWS = {"hall_night": hall_night, "entrance": entrance, "hall_day": hall_day, "hall_front": hall_front, "hall_3f": hall_3f, "corridor": corridor, "bedroom": bedroom, "living": living_room,
         "kitchen": kitchen_room}
ROOMS = {"hall": ("Hall", hall.build), "hall_day": ("Hall_Day_Props", hall.day_props), "passage": ("Passage", hall.passage), "landing": ("Landing", upstairs.landing), "corridor": ("Corridor", upstairs.corridor),
         "bedroom": ("Bedroom", upstairs.bedroom), "living": ("Living_Room", living.build), "kitchen": ("Kitchen", kitchen.build)}
WELL_ROOMS = ("hall", "passage", "corridor", "landing")            # 吹き抜けから見える部屋
NEEDS = {"hall_night": WELL_ROOMS, "entrance": ("hall",), "hall_day": (*WELL_ROOMS, "hall_day"), "hall_front": WELL_ROOMS, "hall_3f": WELL_ROOMS,
         "corridor": ("corridor", "passage"), "bedroom": ("bedroom",), "living": ("living",), "kitchen": ("kitchen",)}


def build_rooms(M, views=None):
    """構図（views）に要る部屋だけを作って、コレクションの辞書で返す"""
    C = {}
    for k in dict.fromkeys(r for v in (views or VIEWS) for r in NEEDS[v]):
        name, fn = ROOMS[k]
        C[k] = bpy.data.collections.new(name)
        fn(M, C[k])
    for me in bpy.data.meshes:
        grain_uv(me)
        worn_edges(me)
    return C
