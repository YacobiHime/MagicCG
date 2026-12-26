# -*- coding: utf-8 -*-
"""町の場面の空と天気：曇り空・雨の空、雨の筋、にじむ水滴、霧、雲間の光。"""

import bpy
import math

import numpy as np

from .kit import Mesh, srgb, unit
from .materials import NT, coords, mist_card, new_mat
from .townkit import place


def _world(name):
    w = bpy.data.worlds.get(name) or bpy.data.worlds.new(name)
    w.use_nodes = True
    w.node_tree.nodes.clear()
    return w, NT(w.node_tree)


def _finish(w, t, seen, light, strength):
    """seen=カメラに写る空、light=照らす空の色"""
    lp = t.N.new("ShaderNodeLightPath")
    cam = t.n("ShaderNodeBackground", Color=seen, Strength=1.0)
    amb = t.n("ShaderNodeBackground", Color=light, Strength=strength)
    mx = t.N.new("ShaderNodeMixShader")
    t.set(mx.inputs[0], lp.outputs["Is Camera Ray"])
    t.set(mx.inputs[1], amb.outputs[0])
    t.set(mx.inputs[2], cam.outputs[0])
    out = t.N.new("ShaderNodeOutputWorld")
    t.set(out.inputs[0], mx.outputs[0])
    return w


def overcast(name, low, high, dark, light, strength, cover=.5, scale=1.0, stretch=2.6, glow=None, rise=(.02, .26)):
    """雲におおわれた空。low=地平線の近くの明るい所、high=上の雲の色、dark=雲のかげ。glow=(向き, 色, 広さ) で雲の切れ間を明るくする。rise=地平線の明るさが雲の色に変わる高さ"""
    w, t = _world(name)
    d = coords(t, "Generated")
    sep = t.N.new("ShaderNodeSeparateXYZ")
    t.set(sep.inputs[0], d)
    z = sep.outputs[2]
    dv = t.math("ADD", t.math("MAXIMUM", z, 0.0), .12)
    p = t.n("ShaderNodeCombineXYZ", X=t.math("DIVIDE", sep.outputs[0], dv), Y=t.math("DIVIDE", sep.outputs[1], dv)).outputs[0]
    q = t.n("ShaderNodeMapping", Vector=p, Rotation=(0, 0, .4), Scale=(scale, scale * stretch, 1)).outputs[0]
    n = t.noise(q, .55, 7.0, .60, .3)
    c = t.mix(t.rng(n, cover - .14, cover + .16), srgb(high), srgb(dark))
    c = t.mix(t.rng(z, *rise), srgb(low), c)
    if glow:
        k = t.rng(t.vmath("DOT_PRODUCT", d, tuple(unit(glow[0]))), 1 - glow[2], 1.0)
        c = t.mix(t.math("MULTIPLY", k, t.rng(n, cover + .22, cover - .10, .35, 1.0)), c, srgb(glow[1]))
    return _finish(w, t, c, srgb(light) if isinstance(light, str) else light, strength)


def fair(name, zenith, horizon, cloud, light, strength, cover=.52, scale=1.0, stretch=1.5, turn=.5, rise=(.04, .55), low=.35):
    """晴れた空。小さなちぎれ雲が、群れになって散らばる。cover=雲の少なさ、low=地平線の近くの白っぽさ"""
    w, t = _world(name)
    d = coords(t, "Generated")
    sep = t.N.new("ShaderNodeSeparateXYZ")
    t.set(sep.inputs[0], d)
    z = sep.outputs[2]
    dv = t.math("ADD", t.math("MAXIMUM", z, 0.0), .14)
    p = t.n("ShaderNodeCombineXYZ", X=t.math("DIVIDE", sep.outputs[0], dv), Y=t.math("DIVIDE", sep.outputs[1], dv)).outputs[0]
    q = t.n("ShaderNodeMapping", Vector=p, Rotation=(0, 0, turn), Scale=(scale, scale * stretch, 1)).outputs[0]
    big, fine = t.noise(q, .8, 3.0, .5, .4), t.noise(q, 5.5, 8.0, .66, .7)
    n = t.math("ADD", t.math("MULTIPLY", big, .62), t.math("MULTIPLY", fine, .38))
    a = t.rng(n, cover - .035, cover + .075)
    a = t.math("MULTIPLY", a, t.rng(t.noise(q, 14.0, 5.0, .7), .30, .62, .45, 1.0))
    a = t.math("MULTIPLY", a, t.rng(z, 0.0, .05))         # 地平線から下では、雲が縦のすじに引きのばされるので消す
    c = t.mix(t.rng(z, *rise), srgb(horizon), srgb(zenith))
    c = t.mix(t.math("MULTIPLY", a, .92), c, srgb(cloud))
    c = t.mix(t.rng(z, .24, .02, 0.0, low), c, srgb(cloud))
    return _finish(w, t, c, srgb(light) if isinstance(light, str) else light, strength)


# ------------------------------------------------------------------ 材質
def materials():
    F = {}
    m, t = new_mat("Weather_Rain")                        # 雨の筋。両はしが消える
    uv = coords(t, "UV")
    s = t.N.new("ShaderNodeSeparateXYZ")
    t.set(s.inputs[0], uv)
    a = t.math("MULTIPLY", t.math("SUBTRACT", 1.0, t.math("ABSOLUTE", t.math("SUBTRACT", t.math("MULTIPLY", s.outputs[1], 2.0), 1.0))), t.n("ShaderNodeSeparateColor", Color=t.attr("tint").outputs["Color"]).outputs[0])
    F["rain"] = _card(m, t, a, (1, 1, 1))
    m, t = new_mat("Weather_Drop")                        # レンズの近くの、ぼけた水滴
    d = t.vmath("LENGTH", t.vmath("SUBTRACT", coords(t, "UV"), (.5, .5, 0)))
    a = t.math("MULTIPLY", t.rng(d, .34, .5, 1.0, 0.0), t.math("ADD", .55, t.math("MULTIPLY", t.rng(d, .2, .46), .45)))
    a = t.math("MULTIPLY", a, t.n("ShaderNodeSeparateColor", Color=t.attr("tint").outputs["Color"]).outputs[0])
    F["drop"] = _card(m, t, a, (1, 1, 1))
    m, t = new_mat("Weather_Ray")                         # 雲間の光の筋：上が濃く、下とわきへ消える
    s = t.N.new("ShaderNodeSeparateXYZ")
    t.set(s.inputs[0], coords(t, "UV"))
    side = t.rng(t.math("ABSOLUTE", t.math("SUBTRACT", s.outputs[0], .5)), .05, .5, 1.0, 0.0)
    a = t.math("MULTIPLY", t.math("MULTIPLY", side, t.math("MULTIPLY", t.rng(s.outputs[1], 0.0, .75), t.rng(s.outputs[1], .92, 1.0, 1.0, 0.0))), t.n("ShaderNodeSeparateColor", Color=t.attr("tint").outputs["Color"]).outputs[0])
    F["ray"] = _card(m, t, a, srgb("#FFF3DA"))
    return F


def _card(m, t, alpha, color):
    mx = t.N.new("ShaderNodeMixShader")
    t.set(mx.inputs[0], t.math("MULTIPLY", alpha, t.N.new("ShaderNodeLightPath").outputs["Is Camera Ray"]))
    t.set(mx.inputs[1], t.N.new("ShaderNodeBsdfTransparent").outputs[0])
    t.set(mx.inputs[2], t.n("ShaderNodeEmission", Color=color).outputs[0])
    out = t.N.new("ShaderNodeOutputMaterial")
    t.set(out.inputs[0], mx.outputs[0])
    m.surface_render_method = "BLENDED"
    m.diffuse_color = (*color, .2)
    m.cycles.emission_sampling = "NONE"
    return m


def ghost(ob):
    """写すだけで、影も照り返しも作らない"""
    ob.visible_shadow = ob.visible_diffuse = ob.visible_glossy = False
    return ob


# ------------------------------------------------------------------ 画面に合わせた板
class Lens:
    """カメラから見た画素の位置で物を置く。cam=(x, y, z)（場所の座標、+y から左へ yaw 度を向く）、f・中心は参考画像の画素"""

    def __init__(self, cam, f, center, yaw=0.0):
        self.o, self.f, self.c, self.r = np.asarray(cam, float), f, center, (math.cos(math.radians(yaw)), math.sin(math.radians(yaw)))

    def at(self, px, py, d):
        px, py, d = np.asarray(px, float), np.asarray(py, float), np.asarray(d, float)
        x, (c, s) = (px - self.c[0]) / self.f * d, self.r
        return self.o + np.stack([x * c - d * s, x * s + d * c, (self.c[1] - py) / self.f * d], -1)


def quads(m, mat, lens, box, tint=None):
    """box=[(x0, y0, x1, y1, 奥行き)]（画素）"""
    for i, (x0, y0, x1, y1, d) in enumerate(box):
        m.add([lens.at(x0, y1, d), lens.at(x1, y1, d), lens.at(x1, y0, d), lens.at(x0, y0, d)], [(0, 1, 2, 3)], mat, None if tint is None else np.array([[tint[i]] * 3]), uv=[[(0, 0), (1, 0), (1, 1), (0, 1)]])


def rainfall(F, coll, site, lens, size, n=1100, seed=9, near=5.0, far=40.0, lean=.02):
    """雨の筋"""
    m = Mesh(seed)
    r = m.rng
    d = near * (far / near) ** r.random(n)
    px, py = r.uniform(-20, size[0] + 20, n), r.uniform(-60, size[1] + 20, n)
    L, w = r.uniform(.10, .34, n) * np.interp(d, [near, far], [.55, 1.7]), r.uniform(.0016, .0032, n) * np.interp(d, [near, far], [.7, 2.6])
    p = lens.at(px, py, d)
    a = r.uniform(.05, .32, n) * np.interp(py, [0, size[1]], [1.15, .45])
    x, z = np.array([1.0, 0, 0]), unit(np.array([lean, 0, 1.0]))
    V = np.stack([p - x * w[:, None] - z * L[:, None], p + x * w[:, None] - z * L[:, None], p + x * w[:, None] + z * L[:, None], p - x * w[:, None] + z * L[:, None]], 1)
    m.add(V.reshape(-1, 3), np.arange(4 * n).reshape(-1, 4), F["rain"], a, uv=np.tile(np.array([(0, 0), (1, 0), (1, 1), (0, 1)], float), (n, 1, 1)))
    return ghost(place(m.to_object(site.name.title() + "_Rainfall", coll), site))


def droplets(F, coll, site, lens, spots, d=2.2, name="_Drops"):
    """ぼけた水滴。spots=[(x, y, 半径, 濃さ)]（画素）"""
    m = Mesh(3)
    quads(m, F["drop"], lens, [(x - r, y - r, x + r, y + r, d + i * .003) for i, (x, y, r, a) in enumerate(spots)], [s[3] for s in spots])
    return ghost(place(m.to_object(site.name.title() + name, coll), site))


def fog(coll, site, lens, cards):
    """霧の板。cards=[(名前, 色, 濃さ, むら, (x0, y0, x1, y1, 奥行き))]"""
    for name, col, amax, rough, box in cards:
        m = Mesh(4)
        quads(m, mist_card("Mist_" + name, srgb(col), amax, rough), lens, [box])
        ghost(place(m.to_object(name, coll), site))


def rays(F, coll, site, lens, items, name="_Rays"):
    """雲間からさす光。items=[(上のx, 上のy, 下のx, 下のy, 上の幅, 下の幅, 濃さ, 奥行き)]（画素）"""
    m = Mesh(5)
    for x0, y0, x1, y1, w0, w1, a, d in items:
        n = 8
        for i in range(n):                                # 台形にすると模様がゆがむので、短く分ける
            s, e = i / n, (i + 1) / n
            P = [(x0 + (x1 - x0) * u + k * (w0 + (w1 - w0) * u) / 2, y0 + (y1 - y0) * u) for u, k in ((e, -1), (e, 1), (s, 1), (s, -1))]
            m.add([lens.at(px, py, d) for px, py in P], [(0, 1, 2, 3)], F["ray"], np.array([[a] * 3]), uv=[[(0, 1 - e), (1, 1 - e), (1, 1 - s), (0, 1 - s)]])
    return ghost(place(m.to_object(site.name.title() + name, coll), site))
