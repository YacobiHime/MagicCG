# -*- coding: utf-8 -*-
"""町のシーンの組み立て：三咲町と社木の町を、洋館の門の先につなげる。

町の部品は地図の座標（門が原点、北が +y）で作り、Town_Root にまとめて洋館の座標へ置く。
参考画像ごとに、同じ町を写す Scene（Town_Rain など）を作る。部品は共有し、カメラ・光・天気だけを変える。
"""

import math
import time

import bmesh
import bpy
import numpy as np

from . import campus, drive, estate, grove, hillside, interior, landmarks, park, scene, street, uptown, weather
from . import townmap as tm
from .kit import collection, srgb
from .materials import sky_world
from .world import smooth


# ------------------------------------------------------------------ 座標
def to_world(p):
    """地図の座標 → 洋館の座標"""
    p = np.asarray(p, float)
    c, s = math.cos(tm.TURN), math.sin(tm.TURN)
    q = p.copy()
    q[..., 0] = drive.GATE[0] + p[..., 0] * c - p[..., 1] * s
    q[..., 1] = drive.GATE[1] + p[..., 0] * s + p[..., 1] * c
    return q


def to_map(p):
    """洋館の座標 → 地図の座標"""
    p = np.asarray(p, float)
    c, s = math.cos(tm.TURN), math.sin(tm.TURN)
    x, y = p[..., 0] - drive.GATE[0], p[..., 1] - drive.GATE[1]
    return np.stack([x * c + y * s, -x * s + y * c], -1)


GROUND = np.array([(-140, -256), (286, 168)])             # estate.ground のある範囲（洋館の座標）
BACK = 214.0                                              # 門からここまで奥へ行くと、町の地形（裏山）に変わる


def estate_hole(x, y):
    """洋館のシーンの地面（estate.ground）を使う所"""
    p = to_world(np.stack([x, y], -1))
    return np.all((p > GROUND[0] + 10) & (p < GROUND[1] - 10), -1) & (tm.to_gate(x, y)[1] < BACK)


def estate_wood(x, y):
    """洋館のシーンの木（estate.trees, drive.forest）がある所と、前庭・坂道・門の前の道"""
    p = to_world(np.stack([x, y], -1))
    u, v = tm.to_gate(x, y)
    a = np.abs(u)
    hit = np.hypot(p[..., 0] - 2, p[..., 1] - 6) < 114
    hit |= (a < 72) & (v > -40) & (v < 90) | (a < 154) & (v > -130) & (v < -32) | (a < 134) & (v > -40) & (v < 66)
    hit |= (v > 219) & (v < 412) & (u > -.40 * (v + 14)) & (u < .54 * (v + 14))
    return hit | drive.blocked(u, v, 5.0)


def site_area(x, y, pad=0.0):
    """作り込む場所・決まった使い道の土地・坂道の中か"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    hit = tm.road_near(x, y, 40.0)[0] < 4.0 + pad
    for Q in tm.LOTS.values():
        hit |= tm.within(Q, np.stack([x, y], -1), -pad)
    for line, half, _ in tm.TRAILS.values():
        hit |= drive.near(line, x, y, 40.0)[0] < half + 1.0 + pad
    u, v = tm.Site.all["vista"].local(x, y)               # 眺めの階段と、見晴らし
    return hit | (np.abs(u) < 5 + pad + .85 * np.clip(v, 0, 110)) & (v > -8 - pad) & (v < 125)


# ------------------------------------------------------------------ 町
class Town:
    """組み立ての途中の部品をまとめて持つ。T=町の材質、M=外観の材質"""
    PARTS = ("Ground", "Buildings", "Greens", "Street_Things", "Vista", "Rain", "Slope", "Downtown", "Main", "School", "Park", "Landmarks")

    def __init__(self, s, T, M, lib, draft=False, hole=estate_hole, focus=None):
        """focus=(x, y, 半径) を渡すと、その中だけを作る（確認用）"""
        self.s, self.T, self.M, self.draft = s, T, M, draft
        self.c = {k: collection("Town_" + k, s) for k in self.PARTS}
        self.log, self.t0 = [], time.time()
        self.B = tm.blocks()
        tab = self.tab = street.covered(self.B)
        if focus:
            c = np.array([b.c for b in self.B])
            self.B = [b for b, k in zip(self.B, np.hypot(c[:, 0] - focus[0], c[:, 1] - focus[1]) < focus[2]) if k]
        self.lap("街区")
        gap = lambda x, y: hillside.patched(x, y) | (hole(x, y) & ~street.near_cover(tab, x, y, 6.0) if hole else False)
        street.terrain(T, M, self.c["Ground"], tab, gap, hillside.sunk, draft)
        hillside.slopes(self)
        self.lap("地形")
        self.K, self.G = street.prototypes(T, M, draft)
        self.shrubs = hillside.shrubs(M, draft)
        self.lap("原型")
        self.A = street.town(T, self.B, self.K, self.c["Buildings"], lambda x, y: hillside.keep_out(x, y) | uptown.keep_out(x, y))
        self.lap("敷地")
        steep = tm.Site.all["slope"]
        wide = lambda b: 3.0 if np.all(np.abs(steep.local(*b.c) - np.array([0, 140])) < (75, 180)) else 9.0 if np.hypot(b.c[0] - 400, b.c[1] + 1700) < 1350 or b.c[1] > -900 and b.c[0] < 900 else street.FLAT
        street.pave(T, self.B, self.c["Ground"], street.spacing(self.B, wide))
        street.verge(T, M, self.B, self.c["Ground"], tab)
        self.lap("道")
        street.trees(self.B, self.A, self.G, self.c["Greens"], site_area)
        taken = lambda x, y, p: site_area(x, y, p) | (estate_wood(x, y) if hole else False)
        n = street.woods(M, self.G, self.c["Greens"], tab, taken, draft, focus)
        yard = lambda x, y: np.any([tm.within(tm.LOTS[k], np.stack([x, y], -1), -50.0) for k in tm.WILD_LOTS], 0)      # 郊外の敷地の前は、開けておく
        street.roadside(self.G, self.c["Greens"], lambda x, y, p: taken(x, y, p) | yard(x, y) | street.near_cover(tab, x, y, 3.0))
        hillside.wayside(self, lib, bool(hole), lambda x, y, p: site_area(x, y, p) | street.near_cover(tab, x, y, 3.0))
        self.lap("木")
        street.poles(T, self.B, self.c["Street_Things"], hillside.no_poles)
        street.river(T, self.c["Ground"])
        self.rail = street.rails(T, self.c["Ground"])
        self.lap("電柱・川・線路")
        print("街区 %d、建物 %d、林のかたまり %d" % (len(self.B), len(self.A), n))

    def grove(self):
        """公園・学校・並木の木。使う場所を作る時に、一度だけ用意する"""
        if not hasattr(self, "W"):
            self.W = grove.kit(self.T, self.M, self.draft)
        return self.W

    def lap(self, k):
        self.log.append("%s %.0f" % (k, time.time() - self.t0))

    def root(self):
        """町の部品とカメラ・光を Town_Root にまとめて、門の先へ置く"""
        ob = bpy.data.objects.new("Town_Root", None)
        ob.empty_display_size = 40
        ob.location, ob.rotation_euler = (*drive.GATE, 0), (0, 0, tm.TURN)
        self.c["Ground"].objects.link(ob)
        for c in [*self.c.values(), *(bpy.data.collections[k] for k in self.lights)]:
            for o in c.all_objects:
                if o.parent is None and o is not ob:
                    o.parent = ob
        return ob


# ------------------------------------------------------------------ 場面
# 参考画像ごとの場面。cam=(x, y, z)（場所の座標）、yaw=前から左へ何度、f・center は参考画像（ref の大きさ）の画素、scale=描く大きさの倍率
VIEWS = {
    "vista": dict(site="vista", ref=(640, 335), scale=2.5, cam=(0, -1.8, 1.5), f=502, center=(320, 75)),
    "rain": dict(site="rain", ref=(745, 575), scale=2, cam=(0, 0, 4.24), f=2028, center=(355, 175)),
    "slope": dict(site="slope", ref=(1280, 720), scale=1.25, cam=(0, 0, 1.6), f=2400, center=(640, 350)),
    "downtown": dict(site="downtown", ref=(775, 1050), scale=1.6, cam=(0, 0, 1.6), f=900, center=(445, 890)),
    "school": dict(site="school", ref=(640, 359), scale=2.5, cam=(-10, .9, 1.6), f=351, center=(320, 215), yaw=-23),
    "park_gate": dict(site="park_gate", ref=(640, 359), scale=2.5, cam=(0, 0, 1.75), f=500, center=(320, 133)),
    "park_path": dict(site="park_path", ref=(1280, 768), scale=1.25, cam=(0, 0, 3.40), f=1000, center=(640, 430)),
    "main": dict(site="main", ref=(1280, 768), scale=1.25, cam=(-2.45, 0, 1.76), f=820, center=(470, 437)),
}


def view(w, key, F):
    """参考画像ごとの Scene を作る"""
    v = VIEWS[key]
    S = tm.Site.all[v["site"]]
    name = "Town_" + key.title().replace("_", "")
    s = scene.new_scene(name)
    for k in w.PARTS:
        s.collection.children.link(w.c[k])
    L = collection(name + "_Light", s)
    w.lights.append(L.name)
    k = v["scale"]
    yaw = S.a + math.radians(v.get("yaw", 0.0))
    x, y = S.world(*v["cam"][:2])
    cam = scene.camera(s, L, name + "_Camera", (float(x), float(y), S.z + v["cam"][2]), (math.cos(yaw), math.sin(yaw)), v["f"] * k, tuple(int(round(q * k)) for q in v["ref"]), tuple(q * k for q in v["center"]))
    cam.data.clip_start, cam.data.clip_end = .05, 40000
    cam["size"] = tuple(int(round(q * k)) for q in v["ref"])
    interior.cycles(s, 160)
    s.cycles.max_bounces, s.cycles.transparent_max_bounces = 5, 32
    s.render.use_persistent_data = True
    s["wet"] = 0.0
    lens = weather.Lens(v["cam"], v["f"], v["center"], v.get("yaw", 0.0))
    LOOK[key](w, s, L, S, lens, F, v)
    return s


def sun(L, S, name, toward, power, color, angle=.6):
    """場所の座標の向き（x=右、y=前、z=上）で太陽を置く"""
    x, y, z = toward
    return interior.sunlight(L, name, (x * S.X[0] + y * S.Y[0], x * S.X[1] + y * S.Y[1], z), power, color, angle)


def turned(S, d):
    """場所の座標での向き → 洋館の座標での向き（空の模様に使う）"""
    x, y = d[0] * S.X + d[1] * S.Y
    c, s = math.cos(tm.TURN), math.sin(tm.TURN)
    return (x * c - y * s, x * s + y * c, d[2])


def look_vista(w, s, L, S, lens, F, v):
    sun(L, S, "Sun_Vista", (-.12, 1.0, .62), 2.6, (1.0, .93, .84), 3.0)
    s.world = weather.overcast("Sky_Vista", "#F6EFDF", "#B4ADA6", "#77716E", "#A9B2D6", .85, .47, .8, 2.2, (turned(S, (-.03, 1.0, .12)), "#FFF9E6", .035), (.0, .10))
    scene.haze(s, srgb("#BFC7D2"), .00062, 40, .66)
    weather.rays(F, L, S, lens, [(300, -50, 196, 150, 22, 80, .46, 60), (312, -50, 262, 150, 20, 70, .50, 61), (330, -50, 352, 130, 20, 70, .40, 62), (350, -50, 440, 125, 22, 66, .42, 63), (288, -50, 110, 140, 20, 80, .30, 64), (364, -50, 540, 110, 20, 60, .26, 65)])
    weather.fog(L, S, lens, [("Vista_Glow", "#FFF6E4", .75, .25, (60, 40, 600, 118, 5200)), ("Vista_Blue", "#7C96C6", .42, .25, (-260, 170, 900, 560, 64))])
    interior.develop(s, (.95, .45, .7), gain=(1.03, 1.01, 1.0), sat=.95)


def look_rain(w, s, L, S, lens, F, v):
    s["wet"] = 1.0
    sun(L, S, "Sun_Rain", (.10, 1.0, 1.15), .9, (.93, .95, 1.0), 25.0).visible_glossy = False
    sun(L, S, "Sun_Rain_Front", (-.30, -1.0, .75), .9, (.78, .86, 1.0), 40.0).visible_glossy = False
    s.world = weather.overcast("Sky_Rain", "#F4F6FC", "#E9EDF8", "#D5DBEC", "#A3AEE0", .84)
    scene.haze(s, srgb("#BFCDE6"), .019, 22, .95)
    hillside.rain_front(w, L)
    weather.rainfall(F, L, S, lens, v["ref"], 650)
    W = "#EEF2FC"
    weather.fog(L, S, lens, [
        *(("Rain_Glow_%d" % d, "#FAFCFF", a, .25, (-120, -330, 860, y, d)) for d, a, y in ((72, 1.0, 300), (66, .75, 190), (61, .60, 165), (57, .50, 150), (53, .36, 140), (50, .25, 130))),
        ("Rain_Mist_Top", W, .30, .3, (120, -120, 640, 190, 44)), ("Rain_Mist_Mid", "#C6CFEA", .50, .5, (160, 170, 700, 375, 32)),
        ("Rain_Mist_Left", "#9FA3D6", .55, .4, (-260, 400, 250, 760, 9)), ("Rain_Mist_Right", "#9A9ED2", .55, .4, (420, 360, 900, 760, 9.2)), ("Rain_Mist_Low", "#A9AEDC", .34, .3, (-60, 500, 800, 700, 8.6))])
    weather.droplets(F, L, S, lens, [(56, 520, 21, .30), (203, 60, 11, .55), (287, 95, 9, .60), (190, 133, 10, .45), (378, 103, 7, .55), (520, 447, 11, .30), (199, 417, 7, .40), (497, 62, 8, .45), (290, 468, 8, .35),
                                     (120, 300, 8, .25), (441, 38, 10, .55), (585, 205, 8, .4), (330, 247, 5, .35), (34, 494, 7, .35), (660, 68, 9, .28), (240, 22, 6, .5)])
    s.camera.data.dof.use_dof = True
    s.camera.data.dof.focus_distance, s.camera.data.dof.aperture_fstop = 27.0, 2.2
    interior.develop(s, (.92, .40, .6), gain=(.92, 1.01, 1.05), sat=.95)


def look_slope(w, s, L, S, lens, F, v):
    sun(L, S, "Sun_Slope", (.78, -.50, 1.0), 6.6, (1.0, .94, .87), .5)
    s.world = sky_world("Sky_Slope", srgb("#A9C4DC"), srgb("#E4E8EE"), (1, 1, 1), srgb("#A9A8DA"), .95, "cirrus")
    scene.haze(s, srgb("#EDE8F6"), .0040, 62, .80)
    interior.develop(s, (.98, .35, .6), gain=(1.03, 1.0, 1.03), sat=.92)


def look_downtown(w, s, L, S, lens, F, v):
    sun(L, S, "Sun_Downtown", (-.62, .30, 1.0), 3.4, (1.0, .96, .90), 2.0)
    s.world = weather.fair("Sky_Downtown", "#8DB8CB", "#C4DCE4", "#EEF3F5", "#AEB8DC", 1.55, .462, 1.5, 1.4)
    scene.haze(s, srgb("#DCE6F0"), .0066, 22, .93)
    weather.fog(L, S, lens, [("Downtown_Blue", "#5E6CB8", .34, .2, (-420, 520, 420, 1500, 5.2)), ("Downtown_Glow", "#F4F8FB", .45, .1, (320, 620, 570, 960, 150))])
    interior.develop(s, (.95, .40, .6), gain=(1.0, 1.0, 1.04), sat=.88)


def look_main(w, s, L, S, lens, F, v):
    sun(L, S, "Sun_Main", (-.52, .62, .95), 6.4, (1.0, .93, .82), .5)
    s.world = weather.fair("Sky_Main", "#86C0DC", "#D5E8F2", "#EEF3F8", "#A9B0DC", 1.0, .56, .8, 2.2, low=.6)
    scene.haze(s, srgb("#E2DDF2"), .0052, 48, .95)
    interior.develop(s, (.95, .40, .6), gain=(1.03, 1.0, 1.0), sat=1.0)


def look_school(w, s, L, S, lens, F, v):
    sun(L, S, "Sun_School", (-.80, -.55, .75), 3.2, (1.0, .98, .93), 9.0)
    s.world = weather.overcast("Sky_School", "#E2DFE4", "#D6D6DB", "#C9C9D0", "#B4BCCC", 1.0, .5, .8, 2.2)
    scene.haze(s, srgb("#CDCCD6"), .0032, 22, .85)
    weather.fog(L, S, lens, [("School_Violet", "#A9A0B8", .26, .3, (380, 110, 575, 268, 17.6)), ("School_Far", "#CFCDD8", .45, .3, (440, 130, 660, 240, 46)), ("School_Trees", "#C9C8D0", .22, .4, (-40, -60, 330, 190, 15.5))])
    interior.develop(s, (.95, .35, .6), gain=(.98, 1.0, 1.01), sat=.86)


def look_park_gate(w, s, L, S, lens, F, v):
    sun(L, S, "Sun_Park_Gate", (-.52, -.73, .83), 7.0, (1.0, .95, .87), .5)
    s.world = weather.fair("Sky_Park_Gate", "#8CC6D6", "#D9EDF2", "#F2F5F8", "#A9ABCE", .85, .55, .9, 2.0)
    scene.haze(s, srgb("#CFC8DC"), .0040, 30, .9)
    weather.fog(L, S, lens, [("Gate_Violet", "#6C5C80", .40, .3, (-40, 60, 250, 200, 15.5)), ("Gate_Far", "#A08CB4", .30, .3, (230, 70, 600, 160, 45))])
    interior.develop(s, (.95, .40, .6), gain=(1.0, 1.0, 1.02), sat=.95)


def look_park_path(w, s, L, S, lens, F, v):
    sun(L, S, "Sun_Park_Path", (-.80, -.20, .72), 8.0, (1.0, .95, .90), .5)
    s.world = weather.fair("Sky_Park_Path", "#9ED3D6", "#E0EEEC", "#F4F6F6", "#A3A2D2", .72, .56, .9, 2.0)
    scene.haze(s, srgb("#A48CA2"), .0080, 34, .92)
    weather.fog(L, S, lens, [("Path_Violet", "#6E5A74", .42, .3, (-60, 150, 760, 452, 43)), ("Path_Pink", "#C890A8", .36, .3, (740, 270, 1340, 452, 44)), ("Path_Light", "#E8DCE4", .30, .3, (-60, 395, 1340, 440, 74))])
    interior.develop(s, (.95, .40, .6), gain=(1.0, .98, 1.03), sat=.95)


LOOK = {"vista": look_vista, "rain": look_rain, "slope": look_slope, "downtown": look_downtown, "main": look_main, "school": look_school, "park_gate": look_park_gate, "park_path": look_park_path}


def sites(w, keys=None):
    """作り込む場所。keys で一部だけ作る（確認用）"""
    every = {"approach": hillside.approach, "vista": hillside.vista, "rain": hillside.rain, "slope": hillside.slope, "downtown": uptown.downtown, "main": uptown.main, "school": campus.school, "parks": park.parks, "landmarks": landmarks.landmarks}
    for k, fn in every.items():
        if keys is None or k in keys:
            fn(w)
            w.lap(k)
    w.lights = []


# ------------------------------------------------------------------ 全体の Scene「Town」
# 見て回るカメラ： 場所（None=地図の座標、gate=門の座標、house=洋館の座標）、位置、見る点（高さは場所の地面から。地図の座標では標高）、焦点距離（幅 1600 の画素）
CAMERAS = {
    "aerial": (None, (-900, -4300, 1050), (1900, -900, -60), 1500),
    "hill": (None, (-420, 330, 210), (900, -900, -60), 1300),
    "mansion": ("house", (44, -84, 26), (0, 6, 3), 1400),
    "lane": ("gate", (22, -10.0, 1.6), (118, -12, 1.2), 1500),
    "slope_top": ("gate", (108, -11.6, 1.6), (150, -15.6, .4), 1000),
    "church": ("church", (-14, -40, 3.2), (4, 0, 9), 1120),
    "station": ("station", (-34, 60, 3), (0, 120, 12), 800),
    "aquarium": ("aquarium", (-20, -56, 3), (10, 0, 7), 990),
    "tsukiji": ("tsukiji", (4, -61, 2.6), (0, 0, 7), 960),
    "apartment": ("apartment", (7, -22.5, 1.6), (-5, 0, 3.0), 1080),
    "arcade": ("arcade", (0, -36, 1.7), (0, 0, 5), 990),
    "old_school": ("old_school", (-14, -50, 2.4), (2, 10, 4), 1200),
    "reien": ("reien", (-6, -120, 9), (2, 0, 8), 1200),
    "funfair": ("amusement", (0, -330, 5), (0, -200, 12), 1200),
}


def place(site, p):
    """カメラの表の座標 → 地図の座標"""
    if site is None:
        return tuple(float(v) for v in p)
    if site == "house":
        return (*(float(v) for v in to_map(p[:2])), float(p[2]))
    if site == "gate":
        x, y = tm.from_gate(p[0], p[1])
        return float(x), float(y), float(tm.height(x, y)) + p[2]
    S = tm.Site.all[site]
    x, y = S.world(p[0], p[1])
    return float(x), float(y), S.z + p[2]


def overall(w, s):
    """町と洋館をまとめて見る Scene の、光・空・カメラ"""
    from mathutils import Vector
    L = collection("Town_Light", s)
    w.lights.append(L.name)
    c, k = math.cos(-tm.TURN), math.sin(-tm.TURN)
    x, y, z = -.42, -1.0, .80                             # 洋館の Scene と同じ向きの日ざし
    interior.sunlight(L, "Sun_Town", (x * c - y * k, x * k + y * c, z), 5.2, (1.0, .95, .87), .5)
    s.world = weather.fair("Sky_Town", "#8CC0D6", "#D9EAF0", "#F2F5F8", "#A9B2D8", .85, .52, .9, 2.0)
    scene.haze(s, srgb("#CBD2E0"), .00012, 60, .62)
    out = {}
    for name, (site, a, b, f) in CAMERAS.items():
        a, b = Vector(place(site, a)), Vector(place(site, b))
        cd = bpy.data.cameras.new("Town_Cam_" + name.title().replace("_", ""))
        cd.sensor_width, cd.lens, cd.clip_start, cd.clip_end = 36.0, 36.0 * f / 1600, .1, 40000
        ob = bpy.data.objects.new(cd.name, cd)
        ob.location, ob.rotation_euler = a, (b - a).to_track_quat("-Z", "Y").to_euler()
        ob["size"] = (1600, 960)
        L.objects.link(ob)
        out[name] = ob
    interior.cycles(s, 160)
    s.cycles.max_bounces, s.cycles.transparent_max_bounces = 5, 32
    s.render.use_persistent_data = True
    s["wet"] = 0.0
    interior.develop(s, (.95, .40, .6))
    s.camera = out["hill"]
    s.render.resolution_x, s.render.resolution_y = 1600, 960
    return out


def chart(w, town):
    """地図の画像と同じ範囲を真上から写す Scene「Town_Map」。光は全体の Scene と同じで、かすみはかけない"""
    s = scene.new_scene("Town_Map")
    for k in w.PARTS:
        s.collection.children.link(w.c[k])
    s.collection.children.link(bpy.data.collections["Town_Light"])
    cd = bpy.data.cameras.new("Town_Map_Camera")
    cd.type, cd.ortho_scale, cd.clip_end = "ORTHO", 2000 * tm.S, 10000
    ob = bpy.data.objects.new(cd.name, cd)
    ob.location = (*tm.px(1000, 708.5), 2500)
    ob["size"] = (2000, 1417)
    bpy.data.collections["Town_Light"].objects.link(ob)
    interior.cycles(s, 160)
    s.cycles.max_bounces, s.cycles.transparent_max_bounces = 5, 32
    s.render.use_persistent_data = True
    s["wet"] = 0.0
    s.world = town.world
    scene.haze(s, srgb("#CBD2E0"), 0.0, 60, 0.0)
    interior.develop(s, (.95, .40, .6), gain=(1.25, 1.25, 1.25))
    s.camera = ob
    s.render.resolution_x, s.render.resolution_y = ob["size"]
    return s


# ------------------------------------------------------------------ 洋館とつなぐ
HOUSE = ("House_Rooms", "House_Shell", "House_Doors", "House_Ground", "House_Trees", "House_Gate", "House_Forest")


def join():
    """洋館を組み立てる前に呼ぶ：丘の外側の地形を町につなぎ、門の先の坂道から木をよける"""
    drive.OUTSIDE = tm.outside
    drive.ROADS = [(np.column_stack(tm.to_gate(*tm.SLOPE_ROAD.T)), 3.6)]


def joined(w, house, scenes):
    """洋館ができたあと：後ろの山は町の地形に置きかえ、洋館の部品を町の Scene にも入れる"""
    drive.OUTSIDE, drive.ROADS = None, []
    wood = bpy.data.collections["House_Forest"]
    back = collection("House_Backdrop", house)            # 門から見た時だけの背景。町の Scene では使わない
    for g in bpy.data.collections:                        # 光の当て分けは、森と同じにする
        if g.name.endswith("_Receivers") and wood.name in g.children:
            state = g.collection_children[0].light_linking.link_state
            g.children.link(back)
            for q in g.collection_children:
                q.light_linking.link_state = state
    for ob in list(wood.objects):
        if ob.name == "Drive_Mountain" or ob.name.startswith("Drive_Mist"):
            back.objects.link(ob)
            wood.objects.unlink(ob)
    me = bpy.data.objects["Drive_Mountain_Trees"].data
    P = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", P)
    P = P.reshape(-1, 3)
    P[:, 2] = tm.height(*tm.from_gate(P[:, 0].astype(float), P[:, 1].astype(float))) - .06
    me.vertices.foreach_set("co", P.ravel())
    # 町の街区と重なる所は、洋館側の地面と木をのぞく。坂道の下の地面は、路面より低くする
    for name in ("Estate_Ground", "Drive_Ground"):
        me = bpy.data.objects[name].data
        P = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", P)
        P = P.reshape(-1, 3)
        d, t = tm.road_near(*to_map(P[:, :2].astype(float)).T, 9.0)
        k = (d < 9.0) & (t > .5)
        P[k, 2] = np.minimum(P[k, 2], np.interp(t[k], tm.SLOPE_S, tm.SLOPE_Z) - .22 * smooth(1, 8, t[k]) + .4 * np.maximum(d[k] - 4.5, 0))
        hit = street.is_covered(w.tab, *to_map(P[:, :2].astype(float)).T, 0.0)
        P[hit, 2] -= 1.2                                  # はしは、街区や町の地形の下へもぐらせる
        lo, hi = GROUND[0] + 2, GROUND[1] - 2
        back = tm.to_gate(*to_map(P[:, :2].astype(float)).T)[1]
        P[np.any((P[:, :2] < lo) | (P[:, :2] > hi), 1) | (back > BACK + 8), 2] -= .8
        me.vertices.foreach_set("co", P.ravel())
        b = bmesh.new()
        b.from_mesh(me)
        b.verts.ensure_lookup_table()
        bmesh.ops.delete(b, geom=[f for f in b.faces if all(hit[v.index] or back[v.index] > BACK + 14 for v in f.verts)], context="FACES")
        b.to_mesh(me)
        b.free()
    for ob in wood.objects:
        a = ob.data.attributes.get("scl") if ob.type == "MESH" else None
        if a is None:
            continue
        P, S = np.empty(len(ob.data.vertices) * 3, np.float32), np.empty(len(ob.data.vertices) * 3, np.float32)
        ob.data.vertices.foreach_get("co", P)
        a.data.foreach_get("vector", S)
        x, y = tm.from_gate(*P.reshape(-1, 3)[:, :2].T.astype(float))
        out = street.near_cover(w.tab, x, y, 3.0)
        if ob.name == "Drive_Far":                        # 遠くから見る粗い木は、道の近くでははぶく（hillside.wayside が細かい木を植える）
            out |= np.minimum(drive.near(drive.LANE, *P.reshape(-1, 3)[:, :2].T.astype(float), 60.0)[0], tm.road_near(x, y, 60.0)[0]) < 34
        S.reshape(-1, 3)[out] = 0
        a.data.foreach_set("vector", S)
    for s in scenes:
        for k in HOUSE:
            s.collection.children.link(bpy.data.collections[k])
        for k, v in interior.OFF.items():
            s[k] = [float(x) for x in v] if np.ndim(v) else float(v)
        s["lamps"] = float(house["lamps"])


def calm(mats, lamps=False):
    """かすみの色を、光源として数えない（木の葉が全部光源になると、描く時間が5倍、メモリーが2倍になる）。lamps=明かりの材質は光源のまま残す"""
    lit = lambda n: n.type == "EMISSION" or n.type == "BSDF_PRINCIPLED" and (n.inputs["Emission Strength"].is_linked or n.inputs["Emission Strength"].default_value > 0)
    for m in mats:
        if isinstance(m, bpy.types.Material) and m.node_tree and not (lamps and any(map(lit, m.node_tree.nodes))):
            m.cycles.emission_sampling = "NONE"


def build(M, I, T, F, lib, draft=False, house=True, focus=None, keys=None):
    """洋館と町をひとつにまとめる。M=外観、I=内観、T=町、F=天気の材質。focus・keys は一部だけ作る時（確認用）。
    → (洋館の Scene, 全体の Scene, そのカメラ, 参考画像ごとの Scene)"""
    est = None
    if house:
        join()
        est = estate.build(M, I, lib, draft)[0]
    s = scene.new_scene("Town")
    w = Town(s, T, M, lib, draft, estate_hole if house else None, focus)
    sites(w, keys)
    cams = overall(w, s)
    views = {k: view(w, k, F) for k in VIEWS}
    views["map"] = chart(w, s)
    w.root()
    if house:
        joined(w, est, [s, *views.values()])
    calm([*T.values(), *M.values()])
    calm(I.values(), True)
    print("、".join(w.log))
    return est, s, cams, views
