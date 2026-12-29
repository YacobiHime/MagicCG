# -*- coding: utf-8 -*-
"""内観の材質（Cycles 用）。

木目は、UV「Grain」（面のいちばん長い辺の向きが u。grain_uv() で全部の面に付ける）に沿って流す。
窓の光と照明の明るさは、シーンのカスタムプロパティで変えられる：
  <窓の名前>_col / <窓の名前>_st … 窓の外の色と明るさ（sky=天窓、front=ホール正面、door=玄関扉、cor=廊下、bed=寝室、liv=リビング、kit=台所）
  lamps … 照明器具のガラスの光り方（0 で消灯）
  lines … 木の縁の線の光り方（夜の絵で輪郭を見せる。0 で光らない）
"""

import numpy as np

from . import patterns as pt
from .hall import F2, F3, R
from .kit import srgb, unit
from .materials import branch_image, coords, dabs, finish, new_mat


# ------------------------------------------------------------------ 木目の向き
def grain_uv(me):
    """面ごとに、いちばん長い辺の向きを u、直交する向きを v とする UV（単位 m）を付ける"""
    if me.uv_layers.get("Grain") or not len(me.polygons):
        return
    nl, nf = len(me.loops), len(me.polygons)
    co, vi = np.empty(len(me.vertices) * 3, np.float32), np.empty(nl, np.int32)
    st, tot, nrm = np.empty(nf, np.int32), np.empty(nf, np.int32), np.empty(nf * 3, np.float32)
    me.vertices.foreach_get("co", co)
    me.loops.foreach_get("vertex_index", vi)
    me.polygons.foreach_get("loop_start", st)
    me.polygons.foreach_get("loop_total", tot)
    me.polygons.foreach_get("normal", nrm)
    P = co.reshape(-1, 3).astype(float)[vi]
    face = np.repeat(np.arange(nf), tot)
    nxt = np.arange(nl) + 1
    nxt[st + tot - 1] = st
    E = P[nxt] - P
    L = (E ** 2).sum(1)
    longest = np.nonzero(L >= np.maximum.reduceat(L, st)[face] * (1 - 1e-4) - 1e-12)[0][::-1]
    first = np.zeros(nf, int)
    first[face[longest]] = longest                               # 同じ長さなら、最初の辺
    e = unit(E[first])
    e *= np.where(e @ np.array([1.0, .93, .87]) < 0, -1, 1)[:, None]
    b = np.cross(nrm.reshape(-1, 3), e)
    uv = np.stack([(P * e[face]).sum(1), (P * b[face]).sum(1)], 1)
    act = me.uv_layers.active_index if len(me.uv_layers) else -1
    me.uv_layers.new(name="Grain").uv.foreach_set("vector", (np.round(uv * 2048) / 2048).astype(np.float32).ravel())
    if act >= 0:
        me.uv_layers.active_index = act


def worn_edges(me, width=.0125):
    """木の角を明るくする：面取りや繰形の細い面（幅が width m より狭い）の色を、材質の edge 倍にする。
    印として tint のアルファを 0 にしておき、シーンの lines の値に応じて薄く光らせる（暗い絵で輪郭線を見せるため）"""
    k = np.array([mt.get("edge", 1.0) if mt else 1.0 for mt in me.materials] or [1.0])
    nf = len(me.polygons)
    if not nf or (k == 1).all():
        return
    co = np.empty(len(me.vertices) * 3, np.float32)
    vi, area, tot, mi = np.empty(len(me.loops), np.int32), np.empty(nf, np.float32), np.empty(nf, np.int32), np.empty(nf, np.int32)
    me.vertices.foreach_get("co", co)
    me.loops.foreach_get("vertex_index", vi)
    me.polygons.foreach_get("area", area)
    me.polygons.foreach_get("loop_total", tot)
    me.polygons.foreach_get("material_index", mi)
    P = co.reshape(-1, 3)[vi]
    end = np.cumsum(tot)
    nxt = np.arange(len(vi)) + 1
    nxt[end - 1] = end - tot
    longest = np.maximum.reduceat(np.linalg.norm(P[nxt] - P, axis=1), end - tot)
    thin = (area / np.maximum(longest, 1e-6) < width) & (longest > width * 2)
    col = np.empty(nf * 4, np.float32)
    at = me.attributes["tint"].data
    at.foreach_get("color", col)
    col = col.reshape(-1, 4)
    col[:, :3] *= np.where(thin[:, None], k[mi][:, None] ** np.array([.94, 1.0, 1.06]), 1.0)      # 縁は少し灰色寄り
    col[thin & (k[mi] > 1), 3] = 0
    at.foreach_set("color", col.ravel())


# ------------------------------------------------------------------ 道具
def uvmap(t, name="UVMap"):
    n = t.N.new("ShaderNodeUVMap")
    n.uv_map = name
    return n.outputs[0]


def tinted(t, c):
    return t.mix(1.0, c, t.attr("tint").outputs["Color"], "MULTIPLY")


def surf(t, color, rough=.5, spec=.5, metal=0.0, normal=None, **kw):
    b = t.n("ShaderNodeBsdfPrincipled", Base_Color=color, Roughness=rough, Metallic=metal)
    t.set(b.inputs["Specular IOR Level"], spec)
    if normal is not None:
        t.set(b.inputs["Normal"], normal)
    for k, v in kw.items():
        t.set(b.inputs[k.replace("_", " ")], v)
    return b.outputs[0]


def bump(t, height, strength=.2, dist=.004):
    return t.n("ShaderNodeBump", Strength=strength, Distance=dist, Height=height).outputs[0]


def scene_value(t, key):
    a = t.attr(key, "VIEW_LAYER")
    return a.outputs["Color"], a.outputs["Fac"]


def quiet(m):
    """見た目だけの発光にする（照明の計算には使わない）"""
    m.cycles.emission_sampling = "NONE"
    return m


# ------------------------------------------------------------------ 木
def wood(name, base, dark=.42, light=1.65, fig=1.0, rough=.36, spec=.5, boards=None, coat=0.0, warm=.06, edge=3.0):
    """ニスを塗った木。boards=(板幅, 角度) で、斜めにも張れる羽目板の目地を入れる。edge=角の面取りの明るさ（worn_edges）"""
    m, t = new_mat(name)
    m["edge"] = edge
    base = np.array(srgb(base) if isinstance(base, str) else base)
    g = uvmap(t, "Grain")
    seam = None
    sep = t.n("ShaderNodeSeparateColor", Color=t.attr("tint").outputs["Color"])
    off = t.math("MULTIPLY", sep.outputs[0], 53.0)               # 板ごとに木目をずらす
    if boards and boards[1]:
        g = t.n("ShaderNodeVectorRotate", {"rotation_type": "Z_AXIS"}, Vector=g, Angle=boards[1]).outputs[0]
    s = t.N.new("ShaderNodeSeparateXYZ")
    t.set(s.inputs[0], g)
    u, v = s.outputs[0], s.outputs[1]
    if boards:
        k = t.math("DIVIDE", v, boards[0])
        off = t.math("ADD", off, t.math("MULTIPLY", t.math("FLOOR", k), 7.31))
        seam = t.rng(t.math("PINGPONG", k, .5), .0, .045, 1.0, 0.0)
    vec = lambda a, b, o: t.n("ShaderNodeCombineXYZ", X=t.math("MULTIPLY", u, a), Y=t.math("MULTIPLY", v, b), Z=t.math("ADD", off, o)).outputs[0]
    n1 = t.noise(vec(.9, 8.0, 0.0), 1.0, 3.0, .55)               # 幅のある濃淡
    wob = t.noise(vec(1.3, 5.0, 9.0), 1.0, 2.0, .5)
    ring = t.math("SINE", t.math("ADD", t.math("MULTIPLY", v, 170.0), t.math("MULTIPLY", wob, 46.0)))
    fine = t.noise(vec(5.0, 210.0, 3.0), 1.0, 2.0, .6)           # 細い導管
    k = t.math("ADD", t.math("MULTIPLY", t.math("SUBTRACT", n1, .5), 1.25 * fig), t.math("MULTIPLY", ring, .085 * fig))
    k = t.math("ADD", t.math("ADD", k, t.math("MULTIPLY", t.math("SUBTRACT", fine, .5), .62 * fig)), .5)
    w = np.array([1 + warm, 1, 1 - warm])
    c = t.ramp(k, [(.12, tuple(base * dark * (2 - w))), (.5, tuple(base)), (.88, tuple(np.minimum(base * light * w, 1)))])
    c = tinted(t, c)
    c = t.mix(1.0, c, t.ramp(t.noise(coords(t), .9, 3.0), [(.3, .86), (.7, 1.12)]), "MULTIPLY")          # 大きなむら
    if boards:
        c = t.mix(1.0, c, t.ramp(t.n("ShaderNodeTexWhiteNoise", {"noise_dimensions": "1D"}, W=off).outputs[0], [(0, .82), (1, 1.16)]), "MULTIPLY")
        c = t.mix(t.math("MULTIPLY", seam, .8), c, tuple(base * .16))
    r = t.math("ADD", rough - .07, t.math("MULTIPLY", n1, .14))
    h = fine if seam is None else t.math("SUBTRACT", t.math("MULTIPLY", fine, .3), seam)
    line = t.math("MULTIPLY", t.math("SUBTRACT", 1.0, t.attr("tint").outputs["Alpha"]), scene_value(t, "lines")[1])
    return quiet(finish(m, t, surf(t, c, r, spec, normal=bump(t, h, .22, .0012 if seam is None else .003), Coat_Weight=coat, Coat_Roughness=.20,
                                Emission_Color=(.60, .66, 1.0), Emission_Strength=line), tuple(base)))


# ------------------------------------------------------------------ 壁・床・石・金物
def plaster(name, base, var=.035, rough=.86):
    m, t = new_mat(name)
    p = coords(t)
    b = np.array(srgb(base))
    c = tinted(t, b)
    c = t.mix(1.0, c, t.ramp(t.noise(p, .8, 4.0, .6), [(.3, tuple(1 - var * np.array([1.2, 1.0, .5]))), (.7, tuple(1 + var * np.array([.9, 1, .7])))]), "MULTIPLY")
    c = t.mix(1.0, c, t.ramp(dabs(t, p, 2.6), [(0, 1 - var * .7), (1, 1 + var * .7)]), "MULTIPLY")
    h = t.math("ADD", t.noise(p, 34.0, 3.0), t.math("MULTIPLY", t.noise(p, 5.0, 2.0), 1.5))
    return finish(m, t, surf(t, c, rough, .18, normal=bump(t, h, .10, .006)), tuple(b))


def flat(name, base, var=.08, scale=6.0, rough=.6, spec=.4, metal=0.0, dark=None, **kw):
    """単色に、少しのむら。dark=くすみの色"""
    m, t = new_mat(name)
    p = coords(t)
    b = np.array(srgb(base))
    c = tinted(t, tuple(b))
    n = t.noise(p, scale, 4.0, .6)
    c = t.mix(1.0, c, t.ramp(n, [(.3, 1 - var), (.7, 1 + var)]), "MULTIPLY")
    if dark is not None:
        c = t.mix(t.rng(t.noise(p, scale * 2.3, 4.0, .65), .48, .72, 0, .75), c, srgb(dark))
    r = t.math("ADD", rough - .05, t.math("MULTIPLY", n, .10))
    return finish(m, t, surf(t, c, r, spec, metal, **kw), tuple(b))


def marble(name, base, vein, rough=.28):
    m, t = new_mat(name)
    p = coords(t)
    q = t.vmath("ADD", p, t.vmath("SCALE", t.noise(p, 2.2, 4.0, color=True), scale=.55))
    v = t.math("ABSOLUTE", t.math("SUBTRACT", t.noise(q, 2.4, 6.0, .62), .5))
    c = t.mix(t.rng(v, .0, .055, .75, 0.0), srgb(base), srgb(vein))
    c = t.mix(t.rng(t.noise(p, 1.3, 4.0), .42, .7, 0, .45), c, srgb(vein))
    return finish(m, t, surf(t, tinted(t, c), rough, .5), srgb(base))


def cloth(name, img, scale=1.0, rough=.9, sheen=.0, uv="UVMap", weave=0.0, var=.05, gain=None, trans=0.0):
    """布・紙。img=絵柄、scale=1 m あたりの繰り返し"""
    m, t = new_mat(name)
    u = uvmap(t, uv)
    if scale != 1.0:
        u = t.vmath("MULTIPLY", u, (scale, scale, 1.0) if np.ndim(scale) == 0 else (*scale, 1.0))
    c = t.n("ShaderNodeTexImage", {"image": img}, Vector=u).outputs["Color"]
    if gain is not None:
        c = t.mix(1.0, c, gain, "MULTIPLY")
    c = tinted(t, c)
    if var:
        c = t.mix(1.0, c, t.ramp(t.noise(coords(t), 1.4, 4.0), [(.3, 1 - var), (.7, 1 + var)]), "MULTIPLY")
    nrm = bump(t, t.noise(coords(t), 260.0, 2.0), weave, .002) if weave else None
    s = surf(t, c, rough, .15, normal=nrm, Sheen_Weight=sheen, Sheen_Roughness=.4)
    if trans:
        tr = t.n("ShaderNodeBsdfTranslucent", Color=c)
        mx = t.N.new("ShaderNodeMixShader")
        mx.inputs[0].default_value = trans
        t.set(mx.inputs[1], s)
        t.set(mx.inputs[2], tr.outputs[0])
        s = mx.outputs[0]
    return finish(m, t, s, (.5, .4, .4))


def printed(name, img, scale, rough=.4, spec=.4, metal=0.0, var=.05, depth=0.0, coat=0.0):
    """つやのある面に絵柄（象嵌タイル・型押しの壁紙・漆喰の天井）。metal>0 で、絵柄の明るい所だけ金属の箔になる。depth=明るさを高さとみなす凹凸"""
    m, t = new_mat(name)
    u = t.vmath("MULTIPLY", uvmap(t), (*np.broadcast_to(scale, 2), 1.0))
    q = t.n("ShaderNodeTexImage", {"image": img}, Vector=u).outputs["Color"]
    k = t.n("ShaderNodeRGBToBW", Color=q).outputs[0]
    n = t.noise(coords(t), 1.1, 4.0, .6)
    c = t.mix(1.0, tinted(t, q), t.ramp(n, [(.3, 1 - var), (.7, 1 + var)]), "MULTIPLY")
    r = t.math("ADD", rough - .06, t.math("MULTIPLY", t.noise(coords(t), 9.0, 3.0), .12))
    return finish(m, t, surf(t, c, r, spec, t.math("MULTIPLY", t.rng(k, .05, .22), metal) if metal else 0.0, bump(t, k, depth, .004) if depth else None, Coat_Weight=coat, Coat_Roughness=.15), (.4, .3, .25))


def velvet(name, base, light, dark):
    """毛並みのあるビロード：正面は暗く、傾いた面が明るい"""
    m, t = new_mat(name)
    f = t.n("ShaderNodeLayerWeight", Blend=.35).outputs["Facing"]
    n = t.noise(coords(t), 3.2, 4.0, .6)
    k = t.math("ADD", t.math("MULTIPLY", f, .85), t.math("MULTIPLY", n, .38))
    c = t.ramp(k, [(.10, srgb(dark)), (.42, srgb(base)), (.95, srgb(light))])
    return finish(m, t, surf(t, tinted(t, c), .75, .12, Sheen_Weight=.55, Sheen_Roughness=.35, Sheen_Tint=(*srgb(light), 1)), srgb(base))


def curtain_fire(name):
    """リビングの赤いカーテン：縦に流れる橙と黄のかすり"""
    m, t = new_mat(name)
    p = coords(t)
    q = t.n("ShaderNodeSeparateXYZ", Vector=uvmap(t)).outputs
    vec = lambda a, b, o: t.n("ShaderNodeCombineXYZ", X=t.math("MULTIPLY", q[0], a), Y=t.math("MULTIPLY", q[1], b), Z=o).outputs[0]
    n = t.noise(vec(34.0, 6.0, 0.0), 1.0, 4.0, .62, .6)
    c = t.ramp(n, [(.30, srgb("#6E1E1C")), (.50, srgb("#9E3428")), (.63, srgb("#AE4430")), (.71, srgb("#C27C3C")), (.82, srgb("#CC9C50"))])
    c = t.mix(1.0, tinted(t, c), t.ramp(t.noise(p, 2.0, 3.0), [(.3, .85), (.7, 1.1)]), "MULTIPLY")
    return finish(m, t, surf(t, c, .8, .15, Sheen_Weight=.25), srgb("#B23A22"))


def carpet(name, base, dark, light):
    m, t = new_mat(name)
    p = coords(t)
    n = t.noise(p, 1.1, 4.0, .6)
    f = t.noise(p, 190.0, 2.0, .7)
    c = t.ramp(t.math("ADD", t.math("MULTIPLY", n, .55), t.math("MULTIPLY", f, .45)), [(.32, srgb(dark)), (.5, srgb(base)), (.68, srgb(light))])
    return finish(m, t, surf(t, c, .97, .08, normal=bump(t, f, .5, .004)), srgb(base))


def canvas(name, img, gain=1.0):
    m, t = new_mat(name)
    c = t.n("ShaderNodeTexImage", {"image": img, "extension": "EXTEND"}, Vector=uvmap(t)).outputs["Color"]
    c = t.mix(1.0, c, tuple(np.broadcast_to(gain, 3)), "MULTIPLY")
    return finish(m, t, surf(t, c, .42, .35, normal=bump(t, t.noise(coords(t), 160.0, 2.0), .12, .002)), (.4, .4, .35))


# ------------------------------------------------------------------ ガラスと光
def pane(name, tint=(.93, .95, .97), rough=.01, ior=1.45, haze=0.0, vessel=False):
    """薄い板ガラス（光は通し、浅い角度で映り込む）。vessel=True は器やほや。内側の面の全反射で、ふちが黒くなるのを防ぐ"""
    m, t = new_mat(name)
    lp = t.N.new("ShaderNodeLightPath")
    f = t.math("MULTIPLY", t.n("ShaderNodeFresnel", IOR=ior).outputs[0], t.math("SUBTRACT", 1.0, lp.outputs["Is Shadow Ray"]))
    if vessel:
        f = t.math("MULTIPLY", f, t.math("SUBTRACT", 1.0, t.N.new("ShaderNodeNewGeometry").outputs["Backfacing"]))
    mx = t.N.new("ShaderNodeMixShader")
    t.set(mx.inputs[0], f)
    t.set(mx.inputs[1], t.n("ShaderNodeBsdfTransparent", Color=tint).outputs[0])
    t.set(mx.inputs[2], t.n("ShaderNodeBsdfGlossy", Color=(1, 1, 1), Roughness=rough).outputs[0])
    s = mx.outputs[0]
    if haze:
        k = t.N.new("ShaderNodeMixShader")
        k.inputs[0].default_value = haze
        t.set(k.inputs[1], s)
        t.set(k.inputs[2], surf(t, (.7, .72, .75), .3, .5))
        s = k.outputs[0]
    return finish(m, t, s, (.6, .65, .7), haze=False)


def opal(name, color, glow=1.0, warm=None, rough=.25):
    """乳白ガラスの笠。シーンの lamps の値に応じて光る"""
    m, t = new_mat(name)
    c = srgb(color)
    f = t.n("ShaderNodeLayerWeight", Blend=.5).outputs["Facing"]
    e = t.mix(f, srgb(warm or color), tuple(x * .55 for x in srgb(warm or color)))
    s = surf(t, tinted(t, c), rough, .5, Emission_Color=tinted(t, e), Emission_Strength=t.math("MULTIPLY", scene_value(t, "lamps")[1], glow))
    return quiet(finish(m, t, s, c))


def window(name, key, look=None, shine=1.0):
    """窓の外の光。カメラと映り込みにだけ見え、太陽の光は通す。明るさと色はシーンの <key>_col と <key>_st"""
    m, t = new_mat(name)
    col, st = scene_value(t, key + "_col")[0], scene_value(t, key + "_st")[1]
    c = col if look is None else t.mix(1.0, look(t), col, "MULTIPLY")
    lp = t.N.new("ShaderNodeLightPath")
    vis = t.math("ADD", lp.outputs["Is Camera Ray"], t.math("MULTIPLY", lp.outputs["Is Glossy Ray"], shine), clamp=shine <= 1)
    em = t.n("ShaderNodeEmission", Color=c, Strength=t.math("MULTIPLY", st, vis))
    mx = t.N.new("ShaderNodeMixShader")
    t.set(mx.inputs[0], lp.outputs["Is Shadow Ray"])
    t.set(mx.inputs[1], em.outputs[0])
    t.set(mx.inputs[2], t.N.new("ShaderNodeBsdfTransparent").outputs[0])
    return quiet(finish(m, t, mx.outputs[0], (.8, .85, .95), haze=False))


def look_woods(t, floor=F2):
    """廊下の窓の外：かすんだ森。縦の幹と、明るい空。floor=その階の床の高さ"""
    p = coords(t)
    s = t.n("ShaderNodeSeparateXYZ", Vector=p).outputs
    z = t.math("SUBTRACT", s[2], floor)
    leaf = t.noise(p, 1.5, 5.0, .62, .4)
    trunk = t.noise(t.vmath("MULTIPLY", p, (2.6, 1, .16)), 1.0, 3.0, .55)
    k = t.math("ADD", t.math("MULTIPLY", leaf, .75), t.math("ADD", t.math("MULTIPLY", trunk, .45), t.math("MULTIPLY", t.math("SUBTRACT", z, 2.0), .07)))
    return t.ramp(k, [(.36, srgb("#8B93B2")), (.48, srgb("#AFB8D0")), (.60, srgb("#D6DDEC")), (.72, srgb("#F4F7FC"))])


def look_garden(t):
    """寝室の窓の外：青空と、朝もやの木立"""
    p = coords(t)
    s = t.n("ShaderNodeSeparateXYZ", Vector=p).outputs
    z = t.math("SUBTRACT", s[2], F2 + R)                         # 寝室の床からの高さ
    edge = t.math("ADD", z, t.math("MULTIPLY", t.math("SUBTRACT", t.noise(p, 3.4, 5.0, .65), .5), .55))
    f = t.noise(p, 13.0, 4.0, .72)
    trees = t.ramp(f, [(.34, srgb("#C2C7C6")), (.50, srgb("#DADDDC")), (.68, srgb("#F6F7F6"))])
    sky = t.ramp(t.rng(z, 1.9, 2.75), [(0, srgb("#FFFFFF")), (.35, srgb("#E4F2FA")), (1, srgb("#8CC8EC"))])
    return t.mix(t.rng(edge, 1.70, 1.92), trees, sky)


def look_branches(t):
    """リビングの窓の外：夜の裸木"""
    p = t.n("ShaderNodeSeparateXYZ", Vector=coords(t)).outputs
    uv = t.n("ShaderNodeCombineXYZ", X=t.math("MULTIPLY", t.math("ADD", p[0], p[1]), .155), Y=t.math("MULTIPLY", p[2], .30)).outputs[0]
    im = t.n("ShaderNodeTexImage", {"image": branch_image()}, Vector=uv).outputs["Color"]
    k = t.n("ShaderNodeRGBToBW", Color=im).outputs[0]
    c = t.ramp(k, [(.02, srgb("#85808E")), (.06, srgb("#6E6976")), (.10, srgb("#544F5C")), (.40, srgb("#4A4653"))])
    return t.mix(t.rng(p[2], .3, 1.0, .5, 0.0), c, srgb("#6A6E5E"))


def look_frosted(t):
    """リビングのガラス扉：上は青白く、下は絨毯の色を映す"""
    p = coords(t)
    z = t.n("ShaderNodeSeparateXYZ", Vector=p).outputs[2]
    c = t.ramp(t.rng(z, .25, 1.9), [(0, srgb("#4A2E30")), (.35, srgb("#5C4B51")), (.65, srgb("#7C6E71")), (1, srgb("#8A8082"))])
    return t.mix(1.0, c, t.ramp(t.noise(t.vmath("MULTIPLY", p, (1, 5, .35)), 1.0, 3.0), [(.3, .72), (.7, 1.18)]), "MULTIPLY")


def mirror(name):
    m, t = new_mat(name)
    return finish(m, t, surf(t, (.72, .76, .80), .035, .5, 1.0), (.6, .65, .7))


def etch(name):
    m, t = new_mat(name)
    mx = t.N.new("ShaderNodeMixShader")
    mx.inputs[0].default_value = .50
    t.set(mx.inputs[1], t.N.new("ShaderNodeBsdfTransparent").outputs[0])
    t.set(mx.inputs[2], surf(t, (.75, .76, .78), .3, .5, Emission_Color=(.5, .52, .56), Emission_Strength=.03))
    return quiet(finish(m, t, mx.outputs[0], (.7, .7, .7), haze=False))


def beam_card(name):
    """光の筋の板：加算で光る。UVの v=1 が光源側。色と濃さはオブジェクトの色（ob.color）で決める"""
    m, t = new_mat(name)
    oi = t.N.new("ShaderNodeObjectInfo")
    s = t.n("ShaderNodeSeparateXYZ", Vector=uvmap(t)).outputs
    x = t.math("ABSOLUTE", t.math("SUBTRACT", s[0], .5))
    a = t.math("MULTIPLY", t.rng(x, .10, .5, 1.0, 0.0), t.math("POWER", t.rng(s[1], 0, 1, 0, 1, False), 1.6))
    n = t.noise(t.n("ShaderNodeCombineXYZ", X=t.math("MULTIPLY", s[0], 9.0), Y=t.math("MULTIPLY", s[1], .8), Z=t.math("MULTIPLY", oi.outputs["Random"], 9.0)).outputs[0], 1.0, 2.0)
    a = t.math("MULTIPLY", a, t.rng(n, .25, .75, .55, 1.0))
    em = t.n("ShaderNodeEmission", Color=oi.outputs["Color"], Strength=t.math("MULTIPLY", t.math("MULTIPLY", a, oi.outputs["Alpha"]), t.N.new("ShaderNodeLightPath").outputs["Is Camera Ray"]))
    ad = t.N.new("ShaderNodeAddShader")
    t.set(ad.inputs[0], em.outputs[0])
    t.set(ad.inputs[1], t.N.new("ShaderNodeBsdfTransparent").outputs[0])
    return quiet(finish(m, t, ad.outputs[0], (.7, .7, 1), haze=False))


def screen(name):
    """消えたブラウン管"""
    m, t = new_mat(name)
    s = t.n("ShaderNodeSeparateXYZ", Vector=coords(t)).outputs
    c = t.ramp(t.rng(s[2], .7, 1.4), [(0, srgb("#17171A")), (1, srgb("#4A4643"))])
    return finish(m, t, surf(t, c, .10, .5, Coat_Weight=.6, Coat_Roughness=.03), (.1, .1, .1))


# ------------------------------------------------------------------ 一式
def build():
    M = {}
    # 木
    M["wood"] = wood("Wood_Walnut", "#45332F", rough=.32, edge=6.0)
    M["wood_dark"] = wood("Wood_Dark", "#3A2A27", rough=.34, edge=6.0)
    M["wood_door"] = wood("Wood_Door", "#43271D", rough=.30, coat=.2, edge=1.7)
    M["wood_front"] = wood("Wood_Front", "#7C6858", rough=.38, edge=1.5)
    M["wood_ceil"] = wood("Wood_Ceiling", "#66503F", rough=.55, spec=.35, edge=2.5)
    M["wood_diag"] = wood("Wood_Ceiling_Diagonal", "#5E4A3C", rough=.6, spec=.3, boards=(.105, .785), edge=1.5)
    M["wood_side"] = wood("Wood_Console", "#4E352B", rough=.34)
    M["wood_carved"] = wood("Wood_Carved", "#6C5848", rough=.42, fig=.5, edge=2.0)
    M["wood_cor"] = wood("Wood_Corridor", "#271F22", rough=.30, warm=.02, edge=4.5)
    M["wood_cor_door"] = wood("Wood_Corridor_Door", "#352C29", rough=.32)
    M["wood_hall2"] = wood("Wood_Landing", "#4A2C1F", rough=.32)
    M["wood_panel"] = wood("Wood_Landing_Panel", "#A5683A", rough=.34, light=1.35, dark=.62, edge=1.5)
    M["wood_mid"] = wood("Wood_Chair", "#6A3E26", rough=.32)
    M["wood_cab"] = wood("Wood_Cabinet", "#4A3A28", rough=.36, fig=1.3, edge=2.0)
    M["wood_floor"] = wood("Wood_Floor_Planks", "#6A5145", rough=.22, spec=.5, fig=.55, edge=1.0)
    M["wood_red"] = wood("Wood_Round_Table", "#5C3C32", rough=.24, coat=.3, edge=2.0)
    M["wood_black"] = wood("Wood_Bentwood", "#2B2322", rough=.24, coat=.3)
    M["wood_seat"] = wood("Wood_Seat", "#3A2A26", rough=.18, coat=.5)
    M["wood_liv"] = wood("Wood_Living", "#663E22", rough=.32, light=1.6, coat=.10, edge=2.4)
    M["wood_liv_dark"] = wood("Wood_Living_Dark", "#4A3024", rough=.34)
    M["wood_liv_ceil"] = wood("Wood_Living_Ceiling", "#A08778", rough=.5, spec=.35, boards=(.10, .785), edge=1.4)
    M["wood_liv_frame"] = wood("Wood_Living_Ceiling_Frame", "#7C604E", rough=.48, spec=.35, edge=1.8)
    M["wood_table"] = wood("Wood_Low_Table", "#5A3828", rough=.17, coat=.5)
    M["wood_gold"] = wood("Wood_Sofa", "#8A5426", rough=.28, light=1.9, coat=.3, edge=1.0)
    M["parquet"] = wood("Floor_Parquet", "#8F6E4C", dark=.68, light=1.16, fig=.8, rough=.16, spec=.55, coat=.35, edge=1.0)
    M["herringbone"] = wood("Floor_Herringbone", "#B9814F", dark=.6, light=1.35, rough=.24, spec=.5, coat=.2, edge=1.0)
    M["joint"] = flat("Floor_Joint", "#2A1B14", rough=.8)
    # 壁・石・床
    M["plaster"] = plaster("Plaster_White", "#EFECEF")
    M["plaster_lav"] = plaster("Plaster_Lavender", "#B7A7C0")
    M["plaster_cor"] = plaster("Plaster_Corridor", "#DCCFD6")
    M["plaster_cor_dark"] = plaster("Plaster_Corridor_Window_Side", "#584A54")
    M["plaster_bed"] = plaster("Plaster_Bedroom", "#D3D0DC")
    M["ceiling_cor"] = plaster("Plaster_Corridor_Ceiling", "#C9B6C2")
    M["paint_sash"] = flat("Paint_Sash", "#A6AACB", .05, 5.0, .45, .4)
    M["paint_sill"] = flat("Paint_Sill", "#E6DCE2", .04, 5.0, .55, .3)
    M["marble"] = marble("Marble_Cream", "#E3E0E0", "#C2BCBD")
    M["tile_white"] = flat("Tile_White", "#E9E8E6", .05, 3.0, .16, .5)
    M["tile_black"] = flat("Tile_Black", "#3A393C", .15, 3.0, .16, .5)
    M["soot"] = flat("Soot", "#141212", .3, 9.0, .95, .1)
    M["soil_pot"] = flat("Pot_Soil", "#2A2018", rough=.95, spec=.1)
    M["carpet_cor"] = carpet("Carpet_Corridor", "#7B6F7C", "#706473", "#877B87")
    # 金物・小物
    M["brass"] = flat("Brass", "#A8925A", .10, 9.0, .24, .5, .9, dark="#4E4524")
    M["brass_bed"] = flat("Brass_Bed", "#8E8656", .16, 7.0, .28, .5, .8, dark="#454028")
    M["brass_old"] = flat("Brass_Old", "#9C8450", .16, 14.0, .36, .5, .85, dark="#54452A")
    M["brass_pale"] = flat("Brass_Pale", "#B4AF92", .12, 14.0, .36, .5, .6, dark="#7E785C")
    M["bronze"] = flat("Bronze", "#5E554C", .2, 20.0, .34, .5, .85, dark="#332C27")
    M["gilt"] = flat("Gilt_Frame", "#B89C62", .18, 16.0, .52, .5, .55, dark="#6A5432")
    M["frame_black"] = flat("Frame_Black", "#2A2624", .2, 16.0, .3, .5)
    M["silver"] = flat("Silver", "#C3C4C8", .08, 9.0, .25, .5, .9)
    M["pewter"] = flat("Pewter", "#8C8B8C", .16, 18.0, .30, .5, .85, dark="#55524F")
    M["steel_lamp"] = flat("Lamp_Steel", "#4C4C52", .08, 9.0, .28, .5, .85)
    M["iron_black"] = flat("Iron_Black", "#211E20", .15, 18.0, .38, .5, .3)
    M["iron_grate"] = flat("Iron_Grate", "#54555A", .15, 18.0, .42, .5, .3)
    M["sash_dark"] = flat("Skylight_Bars", "#4A4C5A", .1, 9.0, .6, .3)
    M["radiator"] = flat("Radiator_Dark", "#5C5557", .12, 8.0, .38, .5, .25)
    M["radiator_white"] = flat("Radiator_Cream", "#B9AFB2", .08, 8.0, .36, .5)
    M["radiator_plum"] = flat("Radiator_Plum", "#94838E", .12, 8.0, .34, .5, .1)
    M["dial"] = flat("Clock_Dial", "#E2DDD0", .05, 9.0, .35, .4)
    M["glaze"] = flat("Pot_Glaze", "#17181C", .1, 7.0, .10, .5)
    M["tv_body"] = flat("TV_Body", "#201F20", .05, 30.0, .42, .4)
    M["tv_screen"] = screen("TV_Screen")
    M["mirror"] = mirror("Mirror")
    M["paper"] = flat("Book_Pages", "#D9CDB0", .06, 60.0, .9, .1)
    M["book_y"] = flat("Book_Ochre", "#B59A44", rough=.7)
    M["book_g"] = flat("Book_Gray", "#6C6A66", rough=.7)
    M["book_r"] = flat("Book_Red", "#7A3A30", rough=.7)
    M["stem"] = flat("Plant_Stem", "#4E6A34", rough=.6)
    M["leaf_in"] = flat("Plant_Leaf", "#4F7434", .25, 14.0, .42, .4)
    M["petal_white"] = flat("Petal_White", "#E8E6E2", .04, 9.0, .7, .2, Subsurface_Weight=.2, Subsurface_Radius=(.01, .01, .01))
    M["petal_cream"] = flat("Petal_Cream", "#F1ECCB", .05, 9.0, .6, .2, Subsurface_Weight=.2, Subsurface_Radius=(.01, .01, .006))
    M["petal_yellow"] = flat("Petal_Yellow", "#CDBB4E", rough=.6)
    M["fringe"] = flat("Gold_Fringe", "#B9933F", .15, 40.0, .55, .4, .2, dark="#6B4F1E")
    M["sheet"] = flat("Bed_Sheet", "#DAD8DC", rough=.9, spec=.1)
    M["cushion_g"] = velvet("Cushion_Green", "#5C6B3A", "#8E9C5A", "#2C3520")
    # 台所
    M["wood_kit"] = wood("Wood_Kitchen", "#5C3B27", rough=.36, light=1.5, coat=.06, edge=2.2)
    M["wood_top"] = wood("Wood_Worktop", "#A07A54", dark=.62, light=1.28, rough=.44, edge=1.25)
    M["plaster_kit"] = plaster("Plaster_Kitchen", "#C9B992", .08)
    M["tile_ivory"] = flat("Tile_Buff", "#A08D68", .10, 3.0, .30, .45)
    M["tile_brick"] = flat("Tile_Brick_Red", "#5F4037", .14, 3.0, .28, .5)
    M["grout"] = flat("Tile_Grout", "#A9A195", rough=.9, spec=.15)
    M["slab"] = flat("Stone_Slab", "#77736F", .12, 5.0, .6, .3)
    M["porcelain"] = flat("Porcelain", "#EFEDE7", .02, 4.0, .10, .5)
    M["stoneware"] = flat("Stoneware", "#B5A488", .10, 12.0, .32, .5, dark="#7D6A50")
    M["enamel_white"] = flat("Enamel_White", "#E9E7E0", .02, 4.0, .14, .5)
    M["enamel_cream"] = flat("Enamel_Cream", "#DCD2B6", .02, 3.0, .16, .5)
    M["cast_iron"] = flat("Cast_Iron", "#2B2A2D", .18, 22.0, .36, .5, .35)
    M["copper"] = flat("Copper", "#C0714A", .12, 9.0, .22, .5, .95, dark="#7A4630")
    M["tin"] = flat("Tin", "#A6A7A8", .10, 10.0, .32, .5, .85, dark="#77777A")
    M["basket"] = flat("Wicker", "#8E6A40", .22, 40.0, .7, .3)
    M["cork"] = flat("Cork", "#A98458", .16, 60.0, .85, .2)
    M["ember"] = opal("Stove_Ember", "#7A2A10", 5.0, "#FF6A24", .8)
    M["tea"] = flat("Tea", "#6A2E14", .05, 9.0, .06, .5)
    M["soup"] = flat("Soup", "#A8622E", .18, 24.0, .16, .5)
    M["bread"] = flat("Bread_Crust", "#9A5E2E", .26, 16.0, .7, .2, dark="#5E3216")
    M["dough"] = flat("Dough", "#E4D6B8", .05, 9.0, .75, .2)
    M["flour"] = flat("Flour", "#EFEBE2", .04, 30.0, .95, .1)
    M["pasta"] = flat("Pasta", "#D2AE66", .20, 60.0, .7, .3)
    M["bean"] = flat("Beans", "#6E3A2A", .45, 90.0, .5, .4)
    M["spice"] = flat("Spice", "#9C5A28", .20, 80.0, .9, .1)
    M["apple"] = flat("Apple", "#A32A22", .30, 9.0, .22, .5, dark="#B58A34")
    M["lemon"] = flat("Lemon", "#D8B636", .08, 30.0, .38, .4)
    M["carrot"] = flat("Carrot", "#C8642A", .14, 30.0, .5, .3)
    M["onion"] = flat("Onion", "#B67A3E", .18, 14.0, .36, .4)
    M["potato"] = flat("Potato", "#9C7A4E", .18, 18.0, .8, .2)
    M["garlic"] = flat("Garlic", "#E3DCCD", .10, 14.0, .6, .3)
    M["herb"] = flat("Herb", "#5E6E44", .30, 20.0, .8, .2)
    M["herb_dry"] = flat("Herb_Dry", "#8A7A56", .30, 20.0, .85, .15)
    M["linen_plain"] = flat("Linen_Plain", "#DCD5C6", .06, 40.0, .92, .1)
    M["linen"] = cloth("Linen_Gingham", pt.gingham("Pat_Gingham", "#4E7363"), 5.0, .9, .1, weave=.15, trans=.35, var=.03)
    # 合体版だけの部屋（食堂・図書室・客間など）。19世紀の英国の屋敷にあわせ、濃い木・くすんだ漆喰・型押しの紙・象嵌タイルでまとめる
    M["wood_maho"] = wood("Wood_Mahogany", "#54271A", rough=.24, light=1.7, coat=.35, edge=2.2)
    M["wood_oak"] = wood("Wood_Oak", "#64452A", rough=.40, dark=.48, light=1.45, edge=1.9)
    M["wood_lib"] = wood("Wood_Library", "#46291B", rough=.30, light=1.6, coat=.12, edge=2.8)
    M["wood_jac"] = wood("Wood_Oak_Black", "#3B2618", rough=.38, light=1.7, coat=.06, edge=3.0)
    M["wood_walnut"] = wood("Wood_Walnut_Burr", "#4E3420", rough=.26, light=1.75, fig=1.35, coat=.30, edge=2.4)
    M["wood_attic"] = wood("Wood_Attic", "#6A4E36", rough=.62, spec=.3, dark=.45, light=1.5, edge=1.6)
    M["wood_attic_boards"] = wood("Wood_Attic_Boards", "#8A6D4F", rough=.62, spec=.3, dark=.55, light=1.4, boards=(.14, 0), edge=1.3)
    M["wood_drab"] = wood("Wood_Painted_Drab", "#5C5138", rough=.42, dark=.74, light=1.18, fig=.45, warm=.03, edge=1.6)
    M["boards_buff"] = wood("Boards_Painted_Buff", "#B29E76", rough=.50, dark=.78, light=1.10, fig=.4, boards=(.095, 0), warm=.03, edge=1.1)
    M["boards_dark"] = wood("Boards_Dark", "#432C1C", rough=.40, dark=.5, light=1.5, boards=(.115, 0), edge=1.8)
    M["floor_old"] = wood("Floor_Old_Boards", "#4A3222", rough=.30, spec=.5, dark=.5, light=1.45, fig=.8, coat=.10, edge=1.0)
    M["floor_scrub"] = wood("Floor_Scrubbed", "#83674A", rough=.58, spec=.35, dark=.55, light=1.35, fig=.9, edge=1.0)
    M["floor_parquet_old"] = wood("Floor_Old_Parquet", "#6E4628", dark=.55, light=1.4, rough=.24, spec=.5, coat=.2, edge=1.0)
    M["piano_black"] = wood("Piano_Rosewood", "#2C1710", rough=.13, light=1.9, fig=1.1, coat=.7, edge=2.6)
    M["ivory"] = flat("Ivory", "#DED0AC", .06, 9.0, .22, .5)
    M["leather"] = flat("Leather_Brown", "#5B3020", .22, 7.0, .42, .5, dark="#3A1D14")
    M["leather_green"] = flat("Leather_Green", "#2C4032", .18, 7.0, .42, .5, dark="#1C2A20")
    M["leather_red"] = flat("Leather_Red", "#5E221C", .18, 7.0, .40, .5, dark="#34120F")
    M["felt_green"] = flat("Billiard_Felt", "#2A5A40", .06, 60.0, .95, .1, Sheen_Weight=.3)
    M["canvas_plain"] = flat("Canvas_Plain", "#CDBE9C", .06, 30.0, .9, .1)
    M["water"] = pane("Bath_Water", (.80, .90, .92), .02, 1.33)
    # 漆喰と塗り壁：煤とランプの煙で黄ばんだ色
    M["plaster_ceil"] = plaster("Plaster_Smoked_Ceiling", "#C9BB9B", .06)
    M["plaster_buff"] = plaster("Plaster_Buff", "#B59F74", .07)
    M["plaster_olive"] = plaster("Plaster_Olive", "#6C6644", .08)
    M["plaster_attic"] = plaster("Plaster_Attic", "#BFB193", .09)
    # タイル
    M["tile_cream"] = flat("Tile_Wall_Cream", "#CBBE9A", .06, 3.0, .13, .5, dark="#AF9F78")
    M["tile_bottle"] = flat("Tile_Wall_Bottle_Green", "#1F3E33", .28, 5.0, .10, .5)
    M["tile_oxblood"] = flat("Tile_Wall_Oxblood", "#561E1C", .28, 5.0, .10, .5)
    M["tile_peacock"] = flat("Tile_Wall_Peacock", "#1D4A55", .30, 5.0, .10, .5)
    M["tile_amber"] = flat("Tile_Wall_Amber", "#8E5E2A", .26, 5.0, .10, .5)
    M["marble_black"] = marble("Marble_Black", "#25221F", "#7E7058", .16)
    M["marble_grey"] = marble("Marble_Grey", "#BDB6A6", "#7F786A", .22)
    M["lead"] = flat("Window_Lead", "#33343A", .12, 20.0, .5, .5, .5)
    for k, c in (("navy", "#232C3E"), ("green", "#28392C"), ("wine", "#4A1E24"), ("tan", "#77552F"), ("black", "#241E1A"), ("cream", "#A08E66"), ("rust", "#673420"), ("teal", "#2C4140"), ("brown", "#4C3020")):
        M["book_" + k] = flat("Book_" + k.title(), c, .16, 30.0, .6, .3)
    # 壁紙。ダマスク（1 m に横 1.9 回）、枝葉の木版、型押しの金唐革紙とリンクラスタ
    wp = lambda n, img, sc=(1.9, 1.35): cloth(n, img, sc, .82, var=.07)
    A, B = pt.acanthus, pt.bough
    M["paper_dining"] = wp("Wallpaper_Dining", A("Pat_Wall_Dining", "#4A1A1C", "#6E302C", "#88483A", "#341012", seed=11))
    M["paper_music"] = wp("Wallpaper_Music", A("Pat_Wall_Music", "#334442", "#54665A", "#717E68", "#24312F", seed=17))
    M["paper_master"] = wp("Wallpaper_Master", A("Pat_Wall_Master", "#35272F", "#574350", "#735B5C", "#231A22", seed=13))
    M["paper_study"] = wp("Wallpaper_Study", A("Pat_Wall_Study", "#3A3D28", "#5C5C3A", "#777248", "#26281A", seed=19))
    M["paper_guest"] = wp("Wallpaper_Guest", B("Pat_Wall_Guest", "#BDAE88", "#75603A", ["#77835A", "#5E6E4C", "#8C8E5A"], [("#9C5644", "#D8B878"), ("#7E5464", "#CDAE74")], "#AC9D76"), (1.15, 1.15))
    M["paper_dressing"] = wp("Wallpaper_Dressing", B("Pat_Wall_Dressing", "#2E3C36", "#6E5A34", ["#5E7650", "#48624A", "#7A8656"], [("#A0584A", "#D2AC62"), ("#BC9C68", "#74382A")], "#3C4C42", seed=5), (1.15, 1.15))
    M["paper_garret"] = wp("Wallpaper_Garret", pt.stripes("Pat_Wall_Garret", "#BFAE84", "#B09C70", "#7E5E40", n=5), (1.5, 1.5))
    M["paper_leather"] = printed("Wallpaper_Gilt_Leather", A("Pat_Wall_Gilt_Leather", "#3E2116", "#A67F3E", "#6E4A22", "#22100B", relief=.8, seed=23), (1.7, 1.2), .40, .5, .55, .12, .25)
    M["paper_leather_green"] = printed("Wallpaper_Gilt_Leather_Green", A("Pat_Wall_Gilt_Leather_Green", "#22332A", "#8E7440", "#5E4C26", "#141F19", relief=.8, seed=29), (1.7, 1.2), .40, .5, .55, .12, .25)
    M["lincrusta"] = printed("Lincrusta_Brown", A("Pat_Lincrusta", "#4C2E1C", "#5C3A24", "#4C2E1C", None, relief=1.0, seed=31), (2.4, 1.9), .42, .45, 0.0, .10, .3)
    M["frieze_gold"] = printed("Frieze_Gold", A("Pat_Frieze_Gold", "#8A6A3A", "#B08E52", "#7A5C30", "#5E4524", relief=.8, seed=37), (2.6, 2.1), .46, .45, .35, .10, .25)
    M["ceil_pressed"] = printed("Ceiling_Pressed_Plaster", pt.pressed("Pat_Ceiling_Pressed", "#C6B68F"), (1.0, 1.0), .80, .2, 0.0, .09, .15)
    M["ceil_gilt"] = printed("Ceiling_Pressed_Gilt", pt.pressed("Pat_Ceiling_Gilt", "#7C5A32", k=1.1), (1.0, 1.0), .48, .4, .30, .12, .2)
    # 床の象嵌タイル（1 m に 2.5 周＝20 cm の八角）
    Q = lambda n, *c, **k: printed("Floor_Encaustic_" + n, pt.quarry("Pat_Encaustic_" + n, *c, **k), (2.5, 2.5), .30, .5, 0.0, .10)
    M["encaustic_red"] = Q("Red", "#A8845A", "#643024", "#2C2826", "#6E3426")
    M["encaustic_blue"] = Q("Blue", "#C4B791", "#33505E", "#5E3024", "#33505E", star=True, seed=2)
    M["encaustic_brown"] = Q("Brown", "#94724A", "#3E2C20", "#4C2A20", "#3E2C20", star=True, seed=4)
    # 布
    M["velvet_red"] = velvet("Velvet_Red", "#5E1A1C", "#A04E46", "#2A0C0C")
    M["velvet_blue"] = velvet("Velvet_Blue", "#28404C", "#6A8890", "#122028")
    M["velvet_rose"] = velvet("Velvet_Plum", "#4E2E38", "#94747A", "#26161C")
    M["velvet_moss"] = velvet("Velvet_Moss", "#444A26", "#8C8E54", "#1E2210")
    M["curtain_blue"] = cloth("Curtain_Blue", A("Pat_Curtain_Blue", "#2C4450", "#54707A", seed=41), 1.6, .85, .3, trans=.15)
    M["curtain_wine"] = cloth("Curtain_Wine", A("Pat_Curtain_Wine", "#541C20", "#7E3A34", seed=43), 1.6, .85, .3, trans=.15)
    M["curtain_rose"] = cloth("Curtain_Plum", A("Pat_Curtain_Plum", "#452A32", "#6C4E52", seed=47), 1.6, .85, .3, trans=.18)
    M["curtain_moss"] = cloth("Curtain_Moss", A("Pat_Curtain_Moss", "#39452C", "#667048", seed=53), 1.6, .85, .3, trans=.15)
    M["curtain_linen"] = flat("Curtain_Linen", "#CFC2A2", .06, 30.0, .92, .1)
    M["tapestry"] = cloth("Tapestry", B("Pat_Tapestry", "#3A2E22", "#8A6E40", ["#6E7244", "#565E3A", "#84784A"], [("#96503A", "#C8A05A"), ("#A88A5A", "#6A3626")], "#4A3C2A", seed=9), 2.2, .92, .2, weave=.3, uv="Grain")
    M["quilt_blue"] = cloth("Quilt_Patchwork", pt.patchwork("Pat_Quilt_Patchwork", ["#6E2C2C", "#303E52", "#B8A87C", "#56623F", "#8A6C42", "#C8BC9C", "#50343E"]), .85, .92, .1, weave=.2, var=.05)
    M["quilt_red"] = cloth("Quilt_Patchwork_Red", pt.patchwork("Pat_Quilt_Patchwork_Red", ["#6E2A28", "#8A4A38", "#B8A880", "#4C2A2C", "#A08050", "#C8BC9A"], seed=8), .85, .92, .1, weave=.2, var=.05)
    M["quilt_rose"] = cloth("Quilt_Plum", A("Pat_Quilt_Plum", "#432E36", "#786060", "#948078", seed=59), (1.9, 1.5), .7, .3, var=.05)
    M["quilt_crewel"] = cloth("Quilt_Crewel", B("Pat_Quilt_Crewel", "#C6B994", "#705A36", ["#5E7050", "#4A6060", "#808450"], [("#944C3C", "#CDA868"), ("#4C5E74", "#C0A066")], None, seed=15), 1.35, .92, .1, weave=.25, var=.04)
    M["dress_a"] = flat("Dress_Navy", "#262E42", .10, 20.0, .9, .1, Sheen_Weight=.2)
    M["dress_b"] = flat("Dress_Moss", "#4C5236", .10, 20.0, .9, .1, Sheen_Weight=.2)
    M["dress_c"] = flat("Dress_Wine", "#54222A", .10, 20.0, .9, .1, Sheen_Weight=.2)
    pal = lambda *c: c
    M["rug_dining"] = cloth("Rug_Dining", pt.rug("Pat_Rug_Dining", .62, pal("#5E2224", "#3E181C", "#222C40", "#BFA274", "#542424", "#A07446", "#1E1014"), 12), weave=.25)
    M["rug_lib"] = cloth("Rug_Library", pt.rug("Pat_Rug_Library", 1.35, pal("#5C2824", "#22303A", "#2C4238", "#BCA478", "#4C2420", "#96764C", "#1A1614"), 14), weave=.25)
    M["rug_music"] = cloth("Rug_Music", pt.rug("Pat_Rug_Music", 1.0, pal("#5C5A48", "#3C4A50", "#5E3230", "#C0B08A", "#4C5450", "#9C8458", "#262A2C"), 16), weave=.25)
    M["rug_master"] = cloth("Rug_Master", pt.rug("Pat_Rug_Master", 1.4, pal("#523444", "#38283A", "#2E3E48", "#B8A078", "#5E3C48", "#94744C", "#1E1620"), 18), weave=.25)
    M["runner"] = cloth("Rug_Runner", pt.rug("Pat_Rug_Runner", .25, pal("#5A2626", "#3C1C20", "#263044", "#B89C6E", "#4C2224", "#8E6A42", "#1E1416"), 20), weave=.25)
    M["globe_map"] = cloth("Globe_Map", pt.earth("Pat_Earth"), 1.0, .35, var=.02, gain=(.84, .78, .64))
    M["canvas_map"] = canvas("Picture_Map", pt.earth("Pat_Map", 900, 520, 23), (.82, .74, .58))
    M["canvas_stars"] = canvas("Picture_Star_Chart", pt.zodiac("Pat_Star_Chart", "#B8A274", "#4C3820", 512, 6))
    M["zodiac"] = canvas("Painted_Zodiac", pt.zodiac("Pat_Zodiac", "#17223A", "#B8924A"))
    M["sheet_music"] = canvas("Sheet_Music", pt.ruled("Pat_Sheet_Music"), (.90, .84, .68))
    M["chessboard"] = canvas("Chessboard", pt.chessboard("Pat_Chessboard", "#C8B486", "#2E1A12"))
    # 古い肖像・切り絵・植物図譜
    M["canvas_lady"] = canvas("Picture_Lady", pt.portrait("Pic_Lady", "#2A1C14", "#1E2430", "#E0D6C0", 3))
    M["canvas_woman"] = canvas("Picture_Woman", pt.portrait("Pic_Woman", "#6A4A2C", "#4A1E22", "#D8CCB0", 8))
    M["canvas_gent"] = canvas("Picture_Gentleman", pt.portrait("Pic_Gentleman", "#4A3A2A", "#221E1A", "#E6E0D0", 12, bun=False))
    M["canvas_cut"] = canvas("Picture_Silhouette", pt.silhouette("Pic_Silhouette"))
    M["canvas_herb"] = canvas("Picture_Herbal", pt.herbal("Pic_Herbal", 2))
    M["canvas_herb2"] = canvas("Picture_Herbal_2", pt.herbal("Pic_Herbal_2", 5, leafc="#5E7048", petal="#5E5A86"))
    # 色ガラスと、ガス灯・石油ランプの光
    for k, c in (("ruby", (.62, .10, .08)), ("amber", (.92, .60, .20)), ("moss", (.36, .52, .26)), ("cobalt", (.16, .28, .58)), ("straw", (.92, .84, .60)), ("rose", (.80, .48, .46))):
        M["glass_" + k] = pane("Glass_Stained_" + k.title(), c, .04)
    M["glass_leaded"] = pane("Glass_Leaded", (.88, .90, .80), .03)
    M["gas_shade"] = opal("Lamp_Gas_Shade", "#DCCDA8", 1.15, "#FFD79A")
    M["oil_shade"] = opal("Lamp_Oil_Shade", "#D8C9A2", .95, "#FFD090")
    M["oil_shade_green"] = opal("Lamp_Oil_Shade_Green", "#2E5A42", .50, "#5E9A62")
    M["flame"] = opal("Lamp_Flame", "#FFD28A", 8.0, "#FFC062")
    # ガラスと光
    M["glass_jar"] = pane("Glass_Jar", (.94, .96, .94), vessel=True)
    M["glass_pane"] = pane("Glass_Pane")
    M["glass_clock"] = pane("Glass_Clock", (.55, .50, .48))
    M["glass_dark"] = pane("Glass_Transom", (.30, .30, .34), haze=.25)
    M["etch"] = etch("Glass_Etching")
    M["globe"] = opal("Lamp_Globe", "#D5D8DE", 2.2, "#F4F0EA")
    M["glass_shade"] = opal("Lamp_Shade_Ribbed", "#C9D2DE", 2.0, "#FFE6C0")
    M["glass_dome"] = opal("Lamp_Dome", "#C4C6CC", 1.6, "#F4F0F4", .2)
    M["tulip_warm"] = opal("Lamp_Tulip", "#E8DED6", .42, "#FFEEDC")
    M["bulb_warm"] = opal("Lamp_Bulb_Warm", "#FFF2DC", 5.0, "#FFF0D8")
    M["shade_warm"] = opal("Floor_Lamp_Shade", "#CDC2B4", .32, "#EFDCC4")
    M["win_sky"] = window("Window_Skylight", "sky")
    M["win_hall"] = window("Window_Hall_Front", "front")
    M["win_door"] = window("Window_Front_Door", "door")
    M["win_well"] = window("Window_Stairwell", "well", lambda t: look_woods(t, F3))
    M["win_cor"] = window("Window_Corridor", "cor", look_woods)
    M["win_bed"] = window("Window_Bedroom", "bed", look_garden)
    M["win_liv"] = window("Window_Living", "liv", look_branches, .5)
    M["win_kit"] = window("Window_Kitchen", "kit", lambda t: look_woods(t, 0.0))
    M["win_door_liv"] = window("Window_Living_Door", "liv", look_frosted, .5)
    M["beam"] = beam_card("Light_Beam")
    # 絵・絨毯・布
    L = pt.landscape
    M["canvas_coast"] = canvas("Picture_Coast", L("Pic_Coast", 300, 420, ("#E9A071", "#F0D2A8", "#F4E0C0"), [(.42, .10, "#B8785C"), (.55, .22, "#7E6A62"), (.72, .30, "#5B5148")],
                                                   (.66, "#4C7F9C"), 3))
    M["canvas_hall"] = canvas("Picture_Waterfall", L("Pic_Waterfall", 240, 400, ("#C9BE8C", "#7E7A50"), [(.30, .30, "#6E6A40"), (.55, .30, "#3E4228")], (.80, "#5E6A4A"), 11,
                                                      (16, .5, .10, "#4A5230")))
    M["canvas_lake"] = canvas("Picture_Lake", L("Pic_Lake", 420, 350, ("#A9BCC4", "#DDE0D4", "#EDEDE6"), [(.40, .14, "#8FA39A"), (.52, .10, "#6E8A70")], (.64, "#7F9CA2"), 7,
                                                 (22, .56, .10, "#5E7A56")))
    M["lake_view"] = canvas("Picture_Villa", L("Pic_Villa", 420, 420, ("#8E93A2", "#B4B4B8", "#C6C4C4"), [(.50, .06, "#5E6A4C")], (.60, "#5D6E5C"), 21, (26, .56, .07, "#58703E"), True))
    M["canvas"] = canvas("Picture_Flowers", pt.still_life("Pic_Flowers"))
    M["canvas_moor"] = canvas("Picture_Moor", L("Pic_Moor", 420, 300, ("#7E8CA0", "#C3B6A6", "#E6CFA6"), [(.45, .12, "#6A6C70"), (.60, .16, "#5C5238"), (.78, .16, "#403A28")], None, 31))
    M["canvas_birch"] = canvas("Picture_Birch", L("Pic_Birch", 300, 400, ("#B9C6BE", "#DCD9C0"), [(.42, .12, "#8C9A84"), (.62, .10, "#7A7A50")], (.80, "#8A9A98"), 37, (20, .62, .09, "#8E8A4A")))
    M["rug_hall"] = cloth("Rug_Hall", pt.rug("Pat_Rug_Hall", 1.9 / 2.42, ("#B4935E", "#8A6A44", "#5A5046", "#E0CB98", "#7C5A40", "#C2A066", "#3C2E28"), 2), weave=.25)
    M["rug_red"] = cloth("Rug_Landing", pt.rug("Pat_Rug_Red", 1.5, ("#9A3A34", "#6A2428", "#2E3A58", "#E2C79A", "#7A2C2E", "#C08A5A", "#2A1A20"), 5), weave=.25)
    M["rug_living"] = cloth("Carpet_Living", pt.damask("Pat_Carpet_Living"), 1.15, weave=.35, var=.10, gain=(.74, .62, .60))
    M["wallpaper"] = cloth("Wallpaper_Wreaths", pt.wallpaper("Pat_Wallpaper"), (2.0, 1.78), .8, var=.03)
    M["bedspread"] = cloth("Bedspread", pt.lattice("Pat_Bedspread"), 7.6, .92, .15, trans=.12, var=.02)
    M["curtain_green"] = cloth("Curtain_Green", pt.brocade("Pat_Curtain_Green", "#74796B", "#A9AE98"), 5.0, .85, .2, trans=.35)
    M["curtain_red"] = curtain_fire("Curtain_Red")
    M["curtain_red_plain"] = flat("Curtain_Valance", "#963024", .12, 5.0, .85, .15, Sheen_Weight=.3)
    M["cord"] = flat("Curtain_Cord", "#D9CDB8", .08, 60.0, .8, .2)
    M["brocade"] = cloth("Chair_Brocade", pt.brocade("Pat_Chair", "#8A7A58", "#C9B488", seed=9), 6.0, .85, .2, uv="Grain")
    M["velvet"] = velvet("Velvet_Olive", "#6C6428", "#BDB256", "#2B2A15")
    return M

