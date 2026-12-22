# -*- coding: utf-8 -*-
"""材質。色は参考画像から採った値を基準にしている。

SHADING = "paint" : 参考画像に合わせた、筆むらのある塗り（既定）
SHADING = "toon"  : 以前と同じ、明るさを3段に区切るトゥーン調（EEVEE専用）

霧は、材質の中でカメラからの距離に応じて色を混ぜて表現する。濃さと色はシーンの
カスタムプロパティ（haze_color / haze_density / haze_start / haze_max）で変えられる。
"""

import math

import bpy
import numpy as np

from .kit import srgb

SHADING = "paint"


class NT:
    """ノードを短く書くための小さな包み"""

    def __init__(self, tree):
        self.t = tree
        self.N, self.L = tree.nodes, tree.links

    def set(self, sock, v):
        if v is None:
            return
        if isinstance(v, bpy.types.NodeSocket):
            self.L.new(v, sock)
        elif np.ndim(v) == 1 and len(v) == 3 and sock.type == "RGBA":
            sock.default_value = (*v, 1.0)
        else:
            sock.default_value = v

    def n(self, kind, props=None, **inputs):
        nd = self.N.new(kind)
        for k, v in (props or {}).items():
            setattr(nd, k, v)
        for k, v in inputs.items():
            self.set(nd.inputs[k.replace("_", " ")], v)
        return nd

    def math(self, op, a, b=None, c=None, clamp=False):
        nd = self.N.new("ShaderNodeMath")
        nd.operation = op
        nd.use_clamp = clamp
        for i, v in enumerate((a, b, c)):
            if v is not None:
                self.set(nd.inputs[i], v)
        return nd.outputs[0]

    def vmath(self, op, a, b=None, scale=None):
        nd = self.N.new("ShaderNodeVectorMath")
        nd.operation = op
        self.set(nd.inputs[0], a)
        if b is not None:
            self.set(nd.inputs[1], b)
        if scale is not None:
            self.set(nd.inputs["Scale"], scale)
        return nd.outputs["Value"] if op in ("DOT_PRODUCT", "LENGTH") else nd.outputs[0]

    def mix(self, fac, a, b, blend="MIX"):
        nd = self.N.new("ShaderNodeMix")
        nd.data_type = "RGBA"
        nd.blend_type = blend
        socks = [s for s in nd.inputs if s.enabled]
        self.set(socks[0], fac)
        self.set(socks[1], a)
        self.set(socks[2], b)
        return next(s for s in nd.outputs if s.enabled)

    def noise(self, vec, scale, detail=2.0, rough=0.5, dist=0.0, color=False):
        nd = self.n("ShaderNodeTexNoise", Vector=vec, Scale=scale, Detail=detail, Roughness=rough,
                    Distortion=dist)
        return nd.outputs["Color" if color else 0]

    def ramp(self, fac, stops, mode="LINEAR"):
        nd = self.N.new("ShaderNodeValToRGB")
        cr = nd.color_ramp
        cr.interpolation = mode
        while len(cr.elements) < len(stops):
            cr.elements.new(0.5)
        for e, (p, c) in zip(cr.elements, stops):
            e.position = p
            e.color = (c, c, c, 1) if np.ndim(c) == 0 else (*c, 1)
        self.set(nd.inputs[0], fac)
        return nd.outputs[0]

    def rng(self, v, a, b, c=0.0, d=1.0, smooth=True):
        nd = self.N.new("ShaderNodeMapRange")
        nd.interpolation_type = "SMOOTHSTEP" if smooth else "LINEAR"
        for i, x in enumerate((v, a, b, c, d)):
            self.set(nd.inputs[i], x)
        return nd.outputs[0]

    def attr(self, name, kind="GEOMETRY"):
        nd = self.N.new("ShaderNodeAttribute")
        nd.attribute_name = name
        nd.attribute_type = kind
        return nd


# ------------------------------------------------------------------ 霧
def haze_group():
    g = bpy.data.node_groups.get("Haze")
    if g:
        return g
    g = bpy.data.node_groups.new("Haze", "ShaderNodeTree")
    g.interface.new_socket("Shader", in_out="INPUT", socket_type="NodeSocketShader")
    g.interface.new_socket("Shader", in_out="OUTPUT", socket_type="NodeSocketShader")
    t = NT(g)
    gi, go = t.N.new("NodeGroupInput"), t.N.new("NodeGroupOutput")
    dist = t.N.new("ShaderNodeCameraData").outputs["View Distance"]
    v = lambda k: t.attr(k, "VIEW_LAYER")
    d = t.math("MAXIMUM", t.math("SUBTRACT", dist, v("haze_start").outputs["Fac"]), 0.0)
    e = t.math("EXPONENT", t.math("MULTIPLY", t.math("MULTIPLY", d, v("haze_density").outputs["Fac"]), -1.0))
    fac = t.math("MULTIPLY", t.math("SUBTRACT", 1.0, e), v("haze_max").outputs["Fac"])
    cam = t.N.new("ShaderNodeLightPath").outputs["Is Camera Ray"]
    fac = t.math("MULTIPLY", fac, cam)
    em = t.n("ShaderNodeEmission", Color=v("haze_color").outputs["Color"])
    mx = t.N.new("ShaderNodeMixShader")
    t.set(mx.inputs[0], fac)
    t.set(mx.inputs[1], gi.outputs[0])
    t.set(mx.inputs[2], em.outputs[0])
    t.L.new(mx.outputs[0], go.inputs[0])
    return g


def new_mat(name):
    old = bpy.data.materials.get(name)
    if old:
        bpy.data.materials.remove(old)
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    m.node_tree.nodes.clear()
    return m, NT(m.node_tree)


def finish(m, t, shader, base, haze=True, alpha=None, blend=False):
    """トゥーンへの切り替え・透過・霧をかけて出力につなぐ"""
    if haze:
        g = t.N.new("ShaderNodeGroup")
        g.node_tree = haze_group()
        t.set(g.inputs[0], shader)
        shader = g.outputs[0]
    if alpha is not None:
        mx = t.N.new("ShaderNodeMixShader")
        t.set(mx.inputs[0], alpha)
        t.set(mx.inputs[1], t.N.new("ShaderNodeBsdfTransparent").outputs[0])
        t.set(mx.inputs[2], shader)
        shader = mx.outputs[0]
    out = t.N.new("ShaderNodeOutputMaterial")
    t.set(out.inputs["Surface"], shader)
    m.diffuse_color = (*base, 1.0)
    if blend:
        m.surface_render_method = "BLENDED"
    return m


def lit(t, color, rough=0.85, spec=0.2, metal=0.0, normal=None):
    """塗り（またはトゥーン）の陰影"""
    if SHADING == "toon":
        d = t.n("ShaderNodeBsdfDiffuse", Color=(1, 1, 1))
        if normal is not None:
            t.set(d.inputs["Normal"], normal)
        s = t.N.new("ShaderNodeShaderToRGB")
        t.set(s.inputs[0], d.outputs[0])
        v = t.math("MULTIPLY", t.n("ShaderNodeRGBToBW", Color=s.outputs[0]).outputs[0], 0.7)
        r = t.ramp(v, [(0.0, (0.30, 0.31, 0.42)), (0.16, (0.66, 0.67, 0.74)), (0.5, (1, 1, 1))], "CONSTANT")
        return t.n("ShaderNodeEmission", Color=t.mix(1.0, color, r, "MULTIPLY")).outputs[0]
    b = t.n("ShaderNodeBsdfPrincipled", Base_Color=color, Roughness=rough, Metallic=metal)
    t.set(b.inputs["Specular IOR Level"], spec)
    if normal is not None:
        t.set(b.inputs["Normal"], normal)
    return b.outputs[0]


def coords(t, kind="Object"):
    return t.N.new("ShaderNodeTexCoord").outputs[kind]


def dabs(t, vec, scale, warp=0.35):
    """筆で置いたような、ふちの揺れた色の斑（0〜1）"""
    w = t.vmath("SCALE", t.vmath("SUBTRACT", t.noise(vec, scale * 1.7, 2.0, color=True), (0.5, 0.5, 0.5)),
                scale=warp * 2 / scale)
    v = t.n("ShaderNodeTexVoronoi", Vector=t.vmath("ADD", vec, w), Scale=scale)
    return t.n("ShaderNodeSeparateColor", Color=v.outputs["Color"]).outputs[0]


def painted(name, base, var=0.18, scale=3.0, warm=(1.06, 1.0, 0.9), cool=(0.9, 0.97, 1.08), dirt=0.0,
            dirt_col=(0.05, 0.035, 0.02), streak=0.0, moss=0.0, moss_col=None, rough=0.85, spec=0.2,
            metal=0.0, bump=0.0, bump_scale=30.0, dab=0.12):
    """石・木・漆喰など：面ごとの tint × 大きなむら × 筆の斑 × 汚れ・雨だれ・苔"""
    m, t = new_mat(name)
    p = coords(t)
    c = t.mix(1.0, base, t.attr("tint").outputs["Color"], "MULTIPLY")
    n1 = t.noise(p, scale, 4.0, 0.6)
    lo = tuple((1 - var) * x for x in cool)
    hi = tuple((1 + var) * x for x in warm)
    c = t.mix(1.0, c, t.ramp(n1, [(0.3, lo), (0.7, hi)]), "MULTIPLY")
    if dab:
        c = t.mix(1.0, c, t.ramp(dabs(t, p, scale * 3.5), [(0, 1 - dab), (1, 1 + dab)]), "MULTIPLY")
    if streak:
        v = t.vmath("MULTIPLY", p, (4.0, 4.0, 0.35))
        c = t.mix(t.math("MULTIPLY", t.rng(t.noise(v, 1.6, 4.0), 0.48, 0.72), streak), c, dirt_col)
    if dirt:
        c = t.mix(t.math("MULTIPLY", t.rng(t.noise(p, scale * 0.45, 5.0, 0.65), 0.45, 0.75), dirt), c, dirt_col)
    if moss:
        c = t.mix(t.math("MULTIPLY", t.rng(t.noise(p, scale * 0.7, 5.0, 0.7), 0.52, 0.66), moss), c,
                  moss_col or srgb("#5E6B2C"))
    nrm = None
    if bump and SHADING == "paint":
        b = t.n("ShaderNodeBump", Strength=bump, Distance=0.02, Height=t.noise(p, bump_scale, 4.0, 0.6))
        nrm = b.outputs[0]
    return finish(m, t, lit(t, c, rough, spec, metal, nrm), base)


# ------------------------------------------------------------------ 葉
PALETTES = {
    # 暗い内側 → 影 → 中間 → 日向 → 照り返し（参考画像の葉から採色）
    "gold":   ("#33290A", "#565012", "#857E1E", "#B9AF2C", "#E2D94E"),
    "olive":  ("#2B2708", "#4A4615", "#706C22", "#9C9738", "#C6BF54"),
    "green":  ("#1C2716", "#34462A", "#547038", "#7D9A46", "#AFC05E"),
    "deep":   ("#1A2827", "#2B413B", "#43604F", "#66825E", "#93A874"),
    "orange": ("#3A2410", "#69401C", "#9C6328", "#C48A38", "#E3B45E"),
    "rust":   ("#382320", "#62402F", "#925F42", "#B9825A", "#D8AA80"),
    "ochre":  ("#4A3A26", "#6E5C3A", "#93804E", "#B6A268", "#D3C48C"),
    "violet": ("#38313C", "#524A58", "#6F6672", "#8E8590", "#AFA7AC"),
    "conifer": ("#0E1717", "#1C2C2B", "#304643", "#4C635C", "#70857A"),
    "autumn": ("#5A2609", "#994512", "#CC6C1A", "#E5982C", "#F1C25A"),
    "dry":    ("#1C1407", "#4E3D1D", "#8C753E", "#C3AB68", "#EADCA4"),
    "bush":   ("#0E1607", "#263A10", "#4C7018", "#80A62A", "#BBD450"),
}


def leaf(name, pal, trans=0.35, gain=1.0):
    """葉：tint.r＝明るさの段（0 内側の影〜1 日向）、tint.g＝1枚ごとのばらつき"""
    m, t = new_mat(name)
    cols = [srgb(c) for c in PALETTES[pal]]
    sep = t.n("ShaderNodeSeparateColor", Color=t.attr("tint").outputs["Color"])
    rnd = t.N.new("ShaderNodeObjectInfo").outputs["Random"]
    c = t.ramp(sep.outputs[0], [(0.02, cols[0]), (0.28, cols[1]), (0.52, cols[2]), (0.76, cols[3]), (1.0, cols[4])])
    hsv = t.n("ShaderNodeHueSaturation", Color=c)
    t.set(hsv.inputs["Hue"], t.math("ADD", 0.488, t.math("ADD", t.math("MULTIPLY", sep.outputs[1], 0.016),
                                                          t.math("MULTIPLY", rnd, 0.012))))
    t.set(hsv.inputs["Value"], t.math("MULTIPLY", t.rng(sep.outputs[1], 0, 1, 0.82, 1.2, False), gain))
    c = hsv.outputs[0]
    geo = t.N.new("ShaderNodeNewGeometry")
    flip = t.math("SUBTRACT", 1.0, t.math("MULTIPLY", geo.outputs["Backfacing"], 2.0))
    nrm = t.vmath("SCALE", geo.outputs["Normal"], scale=flip)
    if SHADING == "toon":
        return finish(m, t, lit(t, c, normal=nrm), cols[2])
    d = t.n("ShaderNodeBsdfDiffuse", Color=c, Normal=nrm)
    tr = t.n("ShaderNodeBsdfTranslucent", Color=t.mix(1.0, c, (1.15, 1.2, 0.6), "MULTIPLY"), Normal=nrm)
    mx = t.N.new("ShaderNodeMixShader")
    mx.inputs[0].default_value = trans
    t.set(mx.inputs[1], d.outputs[0])
    t.set(mx.inputs[2], tr.outputs[0])
    return finish(m, t, mx.outputs[0], cols[2])


def veined(name, dark, mid, light, vein, gloss=0.35):
    """近くで見える葉（蔦・手前の大きな葉）：UVで葉脈を描く。u=幅(0〜1) v=付け根→先"""
    m, t = new_mat(name)
    sep = t.N.new("ShaderNodeSeparateXYZ")
    t.set(sep.inputs[0], coords(t, "UV"))
    u = t.math("ABSOLUTE", t.math("SUBTRACT", sep.outputs[0], 0.5))
    v = sep.outputs[1]
    tint = t.n("ShaderNodeSeparateColor", Color=t.attr("tint").outputs["Color"])
    mid_rib = t.rng(u, 0.012, 0.035, 1.0, 0.0)
    side = t.math("PINGPONG", t.math("SUBTRACT", t.math("MULTIPLY", v, 6.0), t.math("MULTIPLY", u, 6.5)), 0.5)
    side = t.math("MULTIPLY", t.rng(side, 0.03, 0.11, 1.0, 0.0), 0.55)
    ribs = t.math("MAXIMUM", mid_rib, side)
    blot = t.noise(coords(t), 28.0, 3.0)
    k = t.math("ADD", t.math("MULTIPLY", tint.outputs[0], 0.7), t.math("MULTIPLY", blot, 0.42))
    c = t.ramp(k, [(0.18, dark), (0.5, mid), (0.88, light)])
    c = t.mix(t.math("MULTIPLY", tint.outputs[1], 0.38), c, srgb("#A8922C"))
    c = t.mix(t.math("MULTIPLY", ribs, 0.45), c, vein)
    hgt = t.math("SUBTRACT", 1.0, ribs)
    nrm = None
    if SHADING == "paint":
        nrm = t.n("ShaderNodeBump", Strength=0.35, Distance=0.004, Height=hgt).outputs[0]
        d = lit(t, c, gloss, 0.18, 0.0, nrm)
        tr = t.n("ShaderNodeBsdfTranslucent", Color=c)
        mx = t.N.new("ShaderNodeMixShader")
        mx.inputs[0].default_value = 0.22
        t.set(mx.inputs[1], d)
        t.set(mx.inputs[2], tr.outputs[0])
        return finish(m, t, mx.outputs[0], mid)
    return finish(m, t, lit(t, c), mid)


# ------------------------------------------------------------------ 窓に映る木の枝
def branch_image(name="WindowReflection", W=1024, H=512, seed=5):
    """窓ガラスに映り込む裸木の影。スクリプトで描いて .blend に埋め込む"""
    img = bpy.data.images.get(name)
    if img:
        return img
    r = np.random.default_rng(seed)
    yy = np.linspace(0, 1, H)[:, None]
    a = np.repeat(0.36 + 0.32 * yy, W, 1).astype(np.float32)

    def seg(x0, y0, x1, y1, w0, w1, val):
        n = int(max(abs(x1 - x0), abs(y1 - y0)) / max(1.0, 0.4 * min(w0, w1))) + 2
        for k in np.linspace(0, 1, n):
            x, y, w = x0 + (x1 - x0) * k, y0 + (y1 - y0) * k, w0 + (w1 - w0) * k
            i0, i1 = max(0, int(y - w)), min(H, int(y + w) + 1)
            for ox in (-W, 0, W):
                j0, j1 = max(0, int(x + ox - w)), min(W, int(x + ox + w) + 1)
                if i1 > i0 and j1 > j0:
                    a[i0:i1, j0:j1] = np.minimum(a[i0:i1, j0:j1], val)

    def grow(x, y, ang, L, w, val, depth):
        for _ in range(4):
            ang += r.normal(0, 0.16)
            x1, y1 = x + L / 4 * math.cos(ang), y + L / 4 * math.sin(ang)
            seg(x, y, x1, y1, w, w * 0.85, val)
            x, y, w = x1, y1, w * 0.85
            if depth > 0 and r.random() < 0.8:
                grow(x, y, ang + r.choice((-1, 1)) * r.uniform(0.35, 0.9), L * r.uniform(0.5, 0.75), w * 0.6,
                     val, depth - 1)
        if depth > 0:
            grow(x, y, ang + r.normal(0, 0.3), L * 0.7, w * 0.8, val, depth - 1)

    for val, cnt, w in ((0.27, 9, 3.0), (0.17, 8, 5.0), (0.09, 5, 9.0)):
        for _ in range(cnt):
            grow(r.uniform(0, W), 0, math.pi / 2 + r.normal(0, 0.15), H * r.uniform(0.35, 0.55), w, val, 3)
    img = bpy.data.images.new(name, W, H)
    px = np.ones((H, W, 4), np.float32)
    px[..., 0], px[..., 1], px[..., 2] = a * 1.02, a, a * 1.0
    img.pixels.foreach_set(px.ravel())
    img.pack()
    return img


def window_glass(name="Window_Glass", reflect=0.75):
    """窓：木の枝の映り込み＋カーテンの気配。UVは壁に沿った実寸(m)"""
    m, t = new_mat(name)
    uv = t.vmath("MULTIPLY", coords(t, "UV"), (0.11, 0.2, 1.0))
    im = t.n("ShaderNodeTexImage", {"image": branch_image()}, Vector=uv).outputs["Color"]
    c = t.mix(1.0, im, srgb("#C3B9B8"), "MULTIPLY")
    c = t.mix(1.0, c, t.attr("tint").outputs["Color"], "MULTIPLY")
    em = t.n("ShaderNodeEmission", Color=c, Strength=reflect)
    gl = t.n("ShaderNodeBsdfPrincipled", Base_Color=(0.02, 0.02, 0.025), Roughness=0.12)
    ad = t.N.new("ShaderNodeAddShader")
    t.set(ad.inputs[0], em.outputs[0])
    t.set(ad.inputs[1], gl.outputs[0])
    return finish(m, t, ad.outputs[0], (0.12, 0.12, 0.13))


def iron():
    """青みを帯びた黒鉄。縦枠に水色の照り返しが走る"""
    m, t = new_mat("Iron_Blue")
    p = coords(t)
    z = t.N.new("ShaderNodeSeparateXYZ")
    t.set(z.inputs[0], p)
    n = t.noise(p, 9.0, 4.0)
    c = t.ramp(n, [(0.3, srgb("#121A1A")), (0.6, srgb("#203032")), (0.8, srgb("#384F52"))])
    c = t.mix(t.rng(z.outputs[2], 1.0, 2.05, 0.0, 0.45), c, srgb("#7F9FA3"))
    band = t.rng(t.noise(t.vmath("MULTIPLY", p, (0.6, 0.2, 3.1)), 1.0, 1.0), 0.66, 0.74)
    s = lit(t, t.mix(t.math("MULTIPLY", band, 0.6), c, srgb("#3F98A8")), 0.34, 0.6, 0.1)
    ad = t.N.new("ShaderNodeAddShader")
    t.set(ad.inputs[0], s)
    glint = t.n("ShaderNodeEmission", Color=srgb("#2E9DB0"), Strength=t.math("MULTIPLY", band, 0.22))
    t.set(ad.inputs[1], glint.outputs[0])
    return finish(m, t, ad.outputs[0], srgb("#35484C"))


def glass_lamp():
    m, t = new_mat("Lamp_Glass")
    s = t.n("ShaderNodeBsdfPrincipled", Base_Color=srgb("#B9B7A4"), Roughness=0.15)
    return finish(m, t, s.outputs[0], srgb("#B9B7A4"), alpha=0.30, blend=True)


def ground_soil(name, soil, grass, path=None):
    """地面：土と草のまだら。tint.r＝道らしさ（0 草地〜1 道）、tint.g＝日だまり"""
    m, t = new_mat(name)
    p = coords(t)
    sep = t.n("ShaderNodeSeparateColor", Color=t.attr("tint").outputs["Color"])
    g = t.mix(t.rng(t.noise(p, 0.9, 5.0, 0.65), 0.4, 0.6), soil, grass)
    g = t.mix(1.0, g, t.ramp(dabs(t, p, 7.0), [(0, 0.65), (1, 1.4)]), "MULTIPLY")
    if path is not None:
        q = t.mix(t.rng(t.noise(p, 2.2, 5.0, 0.6), 0.35, 0.65), path, tuple(0.62 * x for x in path))
        q = t.mix(1.0, q, t.ramp(dabs(t, t.vmath("MULTIPLY", p, (1, 2.4, 1)), 5.0), [(0, 0.8), (1, 1.2)]), "MULTIPLY")
        edge = t.math("ADD", sep.outputs[0], t.math("MULTIPLY", t.math("SUBTRACT", t.noise(p, 3.5, 4.0), 0.5), 0.7))
        g = t.mix(t.rng(edge, 0.42, 0.62), g, q)
    nrm = None
    if SHADING == "paint":
        nrm = t.n("ShaderNodeBump", Strength=0.5, Distance=0.05, Height=t.noise(p, 14.0, 4.0)).outputs[0]
    return finish(m, t, lit(t, g, 0.95, 0.1, 0.0, nrm), soil)


def mist_card(name, color, amax, noise=0.0):
    """霧の板：中央が濃く、ふちへ向かって消える"""
    m, t = new_mat(name)
    uv = coords(t, "UV")
    d = t.vmath("LENGTH", t.vmath("SUBTRACT", uv, (0.5, 0.5, 0.0)))
    a = t.rng(d, 0.05, 0.5, 1.0, 0.0)
    if noise:
        a = t.math("MULTIPLY", a, t.rng(t.noise(uv, 3.0, 4.0), 0.3, 0.75, 1 - noise, 1.0))
    mx = t.N.new("ShaderNodeMixShader")
    t.set(mx.inputs[0], t.math("MULTIPLY", a, amax))
    t.set(mx.inputs[1], t.N.new("ShaderNodeBsdfTransparent").outputs[0])
    t.set(mx.inputs[2], t.n("ShaderNodeEmission", Color=color).outputs[0])
    out = t.N.new("ShaderNodeOutputMaterial")
    t.set(out.inputs[0], mx.outputs[0])
    m.surface_render_method = "BLENDED"
    m.diffuse_color = (*color, 0.2)
    return m


# ------------------------------------------------------------------ 空
def sky_world(name, zenith, horizon, cloud, light, strength, style):
    """空。カメラに映る空は描いた雲、照明としての空は一定の色"""
    w = bpy.data.worlds.get(name) or bpy.data.worlds.new(name)
    w.use_nodes = True
    w.node_tree.nodes.clear()
    t = NT(w.node_tree)
    d = coords(t, "Generated")
    sep = t.N.new("ShaderNodeSeparateXYZ")
    t.set(sep.inputs[0], d)
    z = sep.outputs[2]
    c = t.mix(t.rng(z, 0.12, 0.5), horizon, zenith)
    # 雲の層：方向を高さで割って、空の天井に貼り付いた模様にする
    dv = t.math("ADD", z, 0.16)
    x, y = t.math("DIVIDE", sep.outputs[0], dv), t.math("DIVIDE", sep.outputs[1], dv)
    pv = t.n("ShaderNodeCombineXYZ", X=x, Y=y).outputs[0]
    if style == "cumulus":
        n = t.noise(t.vmath("MULTIPLY", d, (2.2, 2.2, 4.2)), 1.7, 7.0, 0.56, 0.25)
        cov = t.math("ADD", n, t.rng(z, 0.28, 0.52, 0.17, -0.07))
        a = t.rng(cov, 0.50, 0.66)
        body = t.mix(t.rng(t.noise(t.vmath("MULTIPLY", d, (2, 2, 5)), 4.0, 5.0), 0.35, 0.65),
                     tuple(0.86 * v for v in cloud), cloud)
    else:                                   # 刷毛で掃いたような巻雲
        rot = t.n("ShaderNodeMapping", Vector=pv, Rotation=(0, 0, 0.95), Scale=(1.3, 4.6, 1.0)).outputs[0]
        n = t.noise(rot, 1.5, 9.0, 0.66, 0.5)
        big = t.noise(pv, 0.8, 3.0)
        a = t.math("MULTIPLY", t.rng(n, 0.40, 0.68), t.rng(big, 0.25, 0.62, 0.25, 1.0))
        a = t.math("MAXIMUM", a, t.rng(z, 0.34, 0.1, 0.0, 0.55))
        body = cloud
    c = t.mix(a, c, body)
    lp = t.N.new("ShaderNodeLightPath")
    cam = t.n("ShaderNodeBackground", Color=c, Strength=1.0)
    amb = t.n("ShaderNodeBackground", Color=light, Strength=strength)
    mx = t.N.new("ShaderNodeMixShader")
    t.set(mx.inputs[0], lp.outputs["Is Camera Ray"])
    t.set(mx.inputs[1], amb.outputs[0])
    t.set(mx.inputs[2], cam.outputs[0])
    out = t.N.new("ShaderNodeOutputWorld")
    t.set(out.inputs[0], mx.outputs[0])
    return w


# ------------------------------------------------------------------ 一式
def build():
    M = {}
    P = painted
    # 門
    M["stone"] = P("Gate_Stone", srgb("#F1E5D2"), 0.10, 4.0, dirt=0.6, dirt_col=srgb("#A08B68"), streak=0.4, bump=0.14, dab=0.07)
    M["stone_joint"] = P("Gate_Joint", srgb("#3A2E22"), 0.1)
    M["iron"] = iron()
    M["lamp_metal"] = P("Lamp_Metal", srgb("#34362F"), 0.25, 14.0, rough=0.5, spec=0.5, metal=0.3)
    M["lamp_glass"] = glass_lamp()
    M["bulb"] = P("Lamp_Bulb", srgb("#EDE9CF"), 0.05)
    M["ivy"] = veined("Ivy_Leaf", srgb("#0B2009"), srgb("#3C641C"), srgb("#93A834"), srgb("#A9B84C"), 0.6)
    M["ivy_stem"] = P("Ivy_Stem", srgb("#4A3622"), 0.2, 8.0)
    M["bigleaf"] = veined("Foreground_Leaf", srgb("#0A150A"), srgb("#274A22"), srgb("#64864A"), srgb("#86A266"), 0.6)
    M["pave"] = P("Pavement_Cream", srgb("#D9C8A6"), 0.14, 2.5, dirt=0.4, dirt_col=srgb("#8F8160"), bump=0.3)
    M["pave_joint"] = P("Pavement_Joint", srgb("#5B5A38"), 0.3, 6.0)
    M["wall_dark"] = P("Wall_Brick_Dark", srgb("#7A5F4A"), 0.2, 3.0, dirt=0.4)
    # 洋館
    M["plaster"] = P("Mansion_Plaster", srgb("#F7EEDB"), 0.10, 0.9, streak=0.32, dirt_col=srgb("#8A7354"),
                     dirt=0.35, moss=0.12, bump=0.2, dab=0.06)
    M["timber"] = P("Mansion_Timber", srgb("#59463C"), 0.25, 5.0, bump=0.4, bump_scale=22.0)
    M["frame"] = P("Mansion_Window_Frame", srgb("#806A5E"), 0.2, 5.0, bump=0.3)
    M["frame_light"] = P("Mansion_Window_Frame_Light", srgb("#B9A791"), 0.18, 5.0, dirt=0.4)
    M["trim"] = P("Mansion_Trim", srgb("#7B6E64"), 0.2, 4.0, dirt=0.3)
    M["slate"] = P("Mansion_Slate", srgb("#66625F"), 0.22, 0.8, moss=0.42, moss_col=srgb("#5C5F33"), rough=0.75,
                   spec=0.3, dab=0.2)
    M["slate_green"] = P("Mansion_Slate_Green", srgb("#75846A"), 0.2, 0.8, moss=0.40, moss_col=srgb("#7F8A3E"),
                         rough=0.8, dab=0.22)
    M["brick"] = P("Mansion_Brick", srgb("#B07A66"), 0.22, 1.2, dirt=0.55, dirt_col=srgb("#4A3A38"), moss=0.15, dab=0.12)
    M["brick_sand"] = P("Mansion_Brick_Sand", srgb("#DDB878"), 0.16, 1.0, dirt=0.4, dirt_col=srgb("#8C6A42"),
                        moss=0.25, dab=0.14)
    M["mortar"] = P("Mansion_Mortar", srgb("#4B4240"), 0.1)
    M["mortar_sand"] = P("Mansion_Mortar_Sand", srgb("#A48653"), 0.1)
    M["glass"] = window_glass()
    M["curtain"] = P("Mansion_Curtain", srgb("#B9AFA0"), 0.1, 4.0)
    M["dark"] = P("Mansion_Shadow", srgb("#1B1716"), 0.0, dab=0)
    M["flue"] = P("Mansion_Flue", srgb("#7B7A72"), 0.3, 5.0, metal=0.4, rough=0.45, spec=0.5)
    M["vine"] = P("Mansion_Vine", srgb("#4A3B2E"), 0.2, 6.0)
    M["rubble"] = P("Terrace_Rubble", srgb("#7C7260"), 0.28, 1.6, moss=0.45, dirt=0.5, bump=0.6, dab=0.22)
    M["coping"] = P("Terrace_Coping", srgb("#847A66"), 0.25, 1.4, moss=0.5, dirt=0.45, bump=0.6, dab=0.2)
    M["court_pave"] = P("Court_Pavement", srgb("#D3C1B2"), 0.22, 1.2, dirt=0.35, dirt_col=srgb("#4E4238"), moss=0.18, bump=0.4)
    # 木
    M["bark"] = P("Bark", srgb("#6E5A44"), 0.3, 3.0, moss=0.25, bump=0.8, bump_scale=9.0, dab=0.2)
    M["bark_dark"] = P("Bark_Dark", srgb("#352A2E"), 0.35, 3.0, cool=(0.9, 0.92, 1.2), bump=0.9, bump_scale=8.0, dab=0.25)
    M["bark_blue"] = P("Bark_Blue", srgb("#77788C"), 0.3, 2.0, cool=(0.85, 0.92, 1.25), dab=0.2)
    M["twig_white"] = P("Twig_Pale", srgb("#B5A48F"), 0.2, 3.0)
    for k in PALETTES:
        M["leaf_" + k] = leaf("Leaf_" + k.capitalize(), k)
    # 地面
    M["soil"] = ground_soil("Forest_Ground", srgb("#4C3A20"), srgb("#46591F"), srgb("#BEAC95"))
    M["soil_dry"] = ground_soil("Court_Ground", srgb("#5E4C2C"), srgb("#7F7438"), srgb("#A48C70"))
    M["hill"] = P("Far_Hill", srgb("#857450"), 0.3, 0.03, dab=0.3)
    M["mist_blue"] = mist_card("Mist_Blue", srgb("#6FA0A4"), 0.12, 0.6)
    M["mist_violet"] = mist_card("Mist_Violet", srgb("#463350"), 0.46, 0.45)
    M["glow"] = mist_card("Sky_Glow", srgb("#F4F2F6"), 0.5, 0.0)
    return M
