# -*- coding: utf-8 -*-
"""町の材質。模様のある壁・屋根・舗装は UV（実寸 m：横 u、縦 v）で描く。

同じ形の家をたくさん並べても単調にならないよう、壁や屋根の色は1軒ごとの乱数（Object Info の Random）で palette から選ぶ。
地面の材質は、シーンのカスタムプロパティ wet（0=乾いた道、1=雨）で、濡れた色と水たまりに変わる。
"""

from .kit import srgb
from .materials import coords, dabs, finish, lit, new_mat


def value(t, key):
    """シーンのカスタムプロパティ"""
    return t.attr(key, "VIEW_LAYER").outputs["Fac"]


def lerp(t, w, a, b):
    """数どうしの混ぜ合わせ"""
    return t.math("ADD", t.math("MULTIPLY", t.math("SUBTRACT", 1.0, w), a), t.math("MULTIPLY", w, b))


def chance(t, key):
    """1軒ごとの乱数。key を変えると別の値になる"""
    r = t.N.new("ShaderNodeObjectInfo").outputs["Random"]
    return t.math("FRACT", t.math("MULTIPLY", r, key))


def pick(t, cols, key):
    cols = [srgb(c) if isinstance(c, str) else c for c in cols]
    if len(cols) == 1:
        return cols[0]
    return t.ramp(chance(t, key), [(i / len(cols), c) for i, c in enumerate(cols)], "CONSTANT")


def tint(t):
    return t.attr("tint").outputs["Color"]


def mul(t, a, b):
    return t.mix(1.0, a, b, "MULTIPLY")


def split(t, v):
    s = t.N.new("ShaderNodeSeparateXYZ")
    t.set(s.inputs[0], v)
    return s.outputs


def uvec(t, a, b, c=0.0):
    return t.n("ShaderNodeCombineXYZ", X=a, Y=b, Z=c).outputs[0]


def bricks(t, uv, w, h, gap, offset=.5, soft=.1):
    """れんが割り。1つごとの乱数（0〜1）と、目地（0〜1）"""
    nd = t.n("ShaderNodeTexBrick", Vector=uv, Color1=(0, 0, 0), Color2=(1, 1, 1), Mortar=(.5, .5, .5), Scale=1.0, Mortar_Size=gap, Mortar_Smooth=soft, Brick_Width=w, Row_Height=h)
    nd.offset = offset
    return t.n("ShaderNodeSeparateColor", Color=nd.outputs["Color"]).outputs[0], nd.outputs["Fac"]


# ------------------------------------------------------------------ 壁・屋根
def coat(name, cols, key=3.7, pat=None, var=.10, streak=.25, dirt=.2, dirt_col="#6B6257", rough=.8, spec=.25, metal=0.0, dab=.06, fine=0.0, bump=.25):
    """外壁・屋根・塀。cols=色（複数なら1軒ごとに選ぶ） pat=模様"""
    m, t = new_mat(name)
    p, uv = coords(t), coords(t, "UV")
    off = t.vmath("SCALE", (31.0, 17.0, 5.0), scale=chance(t, 91.7))      # むらの位置を1軒ごとにずらす
    q = t.vmath("ADD", p, off)
    c = mul(t, pick(t, cols, key), tint(t))
    height = None
    kind = pat[0] if pat else None
    s = split(t, uv)
    if kind == "lap":                                     # 横張りのサイディング
        f = t.math("FRACT", t.math("DIVIDE", s[1], pat[1]))
        c = mul(t, c, t.ramp(f, [(0, .72), (.07, .97), (.9, 1.02), (1, 1.05)]))
        height = f
    elif kind == "brick":                                 # タイル・ブロック・れんが (w, h, 目地, 目地の色, ずらし, ばらつき)
        _, w, h, gap, mortar, offset, amp = pat
        r, k = bricks(t, uv, w, h, gap, offset)
        c = mul(t, c, t.ramp(r, [(0, 1 - amp), (1, 1 + amp)]))
        c = t.mix(k, c, mul(t, srgb(mortar), tint(t)))
        height = t.math("SUBTRACT", 1.0, k)
    elif kind == "kawara":                                # 日本瓦
        r, k = bricks(t, uv, .27, .235, .004, 0.0)
        a = t.math("ABSOLUTE", t.math("SUBTRACT", t.math("FRACT", t.math("DIVIDE", s[0], .27)), .5))
        f = t.math("FRACT", t.math("DIVIDE", s[1], .235))
        c = mul(t, c, t.ramp(r, [(0, .84), (1, 1.14)]))
        c = mul(t, c, t.ramp(a, [(.0, .62), (.16, 1.0), (.5, 1.16)]))
        c = mul(t, c, t.ramp(f, [(0, .50), (.14, .95), (1, 1.06)]))
        height = t.math("ADD", t.math("MULTIPLY", a, 1.6), t.math("MULTIPLY", f, .5))
    elif kind == "shingle":                               # 薄い板の屋根
        r, k = bricks(t, uv, .91, .18, .006)
        c = mul(t, c, t.ramp(r, [(0, .88), (1, 1.10)]))
        c = t.mix(t.math("MULTIPLY", k, .55), c, (.02, .02, .025))
        height = t.math("SUBTRACT", 1.0, k)
    elif kind == "seam":                                  # 金属の縦はぜ
        f = t.math("PINGPONG", s[0], pat[1] / 2)
        c = mul(t, c, t.ramp(t.math("DIVIDE", f, pat[1]), [(0, 1.2), (.05, .75), (.10, 1.0)]))
        height = t.rng(f, 0.0, .03, 1.0, 0.0)
    elif kind == "panel":                                 # 大きな板の継ぎ目 (w, h)
        r, k = bricks(t, uv, pat[1], pat[2], .008, 0.0)
        c = mul(t, c, t.ramp(r, [(0, .97), (1, 1.03)]))
        c = t.mix(t.math("MULTIPLY", k, .5), c, (.05, .05, .055))
    c = mul(t, c, t.ramp(t.noise(q, .55, 4.0, .6), [(.3, tuple(x * (1 - var) for x in (.95, .98, 1.05))), (.7, tuple(x * (1 + var) for x in (1.04, 1.0, .94)))]))
    if dab:
        c = mul(t, c, t.ramp(dabs(t, q, 3.2), [(0, 1 - dab), (1, 1 + dab)]))
    if fine:
        c = mul(t, c, t.ramp(t.noise(q, 60.0, 2.0, .7), [(.25, 1 - fine), (.75, 1 + fine)]))
    d = srgb(dirt_col)
    if streak:                                            # 雨だれ
        v = t.vmath("MULTIPLY", q, (3.2, 3.2, .22))
        c = t.mix(t.math("MULTIPLY", t.rng(t.noise(v, 1.5, 4.0), .5, .78), streak), c, d)
    if dirt:
        c = t.mix(t.math("MULTIPLY", t.rng(t.noise(q, .9, 5.0, .65), .5, .78), dirt), c, d)
    nrm = None
    if height is not None and bump:
        nrm = t.n("ShaderNodeBump", Strength=bump, Distance=.02, Height=height).outputs[0]
    base = srgb(cols[0]) if isinstance(cols[0], str) else cols[0]
    return finish(m, t, lit(t, c, rough, spec, metal, nrm), base)


def bark(name, dark, mid, light, scale=(7.0, 7.0, 1.7), bump=.9):
    """木の幹。縦にのびるひび割れと、こけのむら"""
    m, t = new_mat(name)
    p = coords(t)
    n = t.noise(t.vmath("MULTIPLY", p, scale), 1.0, 6.0, .68, .7)
    c = t.ramp(n, [(.36, srgb(dark)), (.47, srgb(mid)), (.66, srgb(light))])
    c = mul(t, mul(t, c, tint(t)), t.ramp(t.noise(p, .9, 4.0, .6), [(.3, .80), (.7, 1.12)]))
    c = t.mix(t.math("MULTIPLY", t.rng(t.noise(p, 2.3, 4.0, .6), .54, .68), .35), c, srgb("#8D9280"))
    b = t.n("ShaderNodeBump", Strength=bump, Distance=.03, Height=n)
    return finish(m, t, lit(t, c, .95, .1, 0.0, b.outputs[0]), srgb(mid))


def plane_bark(name):
    """プラタナスの幹。うすい樹皮がまだらにはがれて、白・灰・黄土の斑になる"""
    m, t = new_mat(name)
    p = coords(t)
    q = t.vmath("ADD", t.vmath("MULTIPLY", p, (1.0, 1.0, .72)), t.vmath("SCALE", t.vmath("SUBTRACT", t.noise(p, 5.0, 3.0, color=True), (.5, .5, .5)), scale=.16))
    a, b = t.noise(q, 3.1, 2.0, .5), t.noise(t.vmath("ADD", q, (7.0, 3.0, 1.0)), 5.2, 2.0, .5)
    c = t.mix(t.rng(a, .485, .505), srgb("#D8D0C2"), srgb("#9C9486"))
    c = t.mix(t.rng(b, .555, .575), c, srgb("#7A7058"))
    c = t.mix(t.rng(b, .385, .365), c, srgb("#EFEAE0"))
    edge = t.math("MULTIPLY", t.rng(a, .455, .485), t.rng(a, .53, .505))
    c = t.mix(t.math("MULTIPLY", edge, .55), c, srgb("#5F574A"))
    n = t.noise(t.vmath("MULTIPLY", p, (9.0, 9.0, 3.0)), 1.0, 6.0, .68, .7)
    c = mul(t, mul(t, c, tint(t)), t.ramp(n, [(.30, .74), (.62, 1.08)]))
    h = t.math("ADD", t.math("MULTIPLY", n, .5), t.math("MULTIPLY", t.rng(a, .47, .52), .6))
    k = t.n("ShaderNodeBump", Strength=.7, Distance=.02, Height=h)
    return finish(m, t, lit(t, c, .9, .15, 0.0, k.outputs[0]), srgb("#C9C1B2"))


def plain(name, base, rough=.5, spec=.4, metal=0.0, var=.06, scale=3.0, dirt=0.0, dirt_col="#5A4A3A"):
    """無地。面ごとの tint を掛ける"""
    m, t = new_mat(name)
    p = coords(t)
    b = srgb(base) if isinstance(base, str) else base
    c = mul(t, b, tint(t))
    if var:
        c = mul(t, c, t.ramp(t.noise(p, scale, 3.0, .6), [(.3, 1 - var), (.7, 1 + var)]))
    if dirt:
        c = t.mix(t.math("MULTIPLY", t.rng(t.noise(p, scale * .8, 5.0, .7), .5, .72), dirt), c, srgb(dirt_col))
    return finish(m, t, lit(t, c, rough, spec, metal), b)


def paint(name, rough=.45, spec=.4, glow=0.0, metal=0.0):
    """tint をそのまま色にする（看板・車・小物）。glow=光る強さ"""
    m, t = new_mat(name)
    p = coords(t)
    c = mul(t, tint(t), t.ramp(t.noise(p, 1.3, 3.0, .6), [(.3, .93), (.7, 1.05)]))
    s = lit(t, c, rough, spec, metal)
    if glow:
        ad = t.N.new("ShaderNodeAddShader")
        t.set(ad.inputs[0], s)
        t.set(ad.inputs[1], t.n("ShaderNodeEmission", Color=c, Strength=glow).outputs[0])
        s = ad.outputs[0]
    return finish(m, t, s, (.6, .6, .6))


def rubble(name, cols, size=.62, joint="#4E4A42", dark=.35):
    """石を乱雑に積んだ壁（UV は実寸 m）。大きさのちがう石を、ひび割れ状の目地で分ける"""
    m, t = new_mat(name)
    uv = coords(t, "UV")
    q = t.vmath("ADD", uv, t.vmath("SCALE", t.noise(uv, 1.6, 1.0, color=True), scale=.12))
    A = dict(Vector=q, Scale=1 / size)
    v = t.n("ShaderNodeTexVoronoi", {"feature": "F1"}, **A)
    e = t.n("ShaderNodeTexVoronoi", {"feature": "DISTANCE_TO_EDGE"}, **A).outputs[0]
    h = t.n("ShaderNodeSeparateColor", Color=v.outputs["Color"]).outputs[0]
    c = t.ramp(h, [(i / (len(cols) - 1), srgb(k)) for i, k in enumerate(cols)])
    c = mul(t, mul(t, c, tint(t)), t.ramp(t.noise(uv, 5.0, 5.0, .7), [(.3, .82), (.7, 1.12)]))
    c = mul(t, c, t.ramp(t.noise(uv, .35, 3.0), [(.3, .86), (.7, 1.08)]))
    k = t.rng(t.math("ADD", e, t.math("MULTIPLY", t.math("SUBTRACT", t.noise(uv, 9.0, 3.0), .5), .02)), .006, .024, 1.0, 0.0)
    c = t.mix(t.math("MULTIPLY", k, .85), c, srgb(joint))
    w = t.rng(t.noise(t.vmath("MULTIPLY", uv, (2.4, .25, 1)), 1.4, 4.0), .46, .74)      # 雨だれの黒ずみ
    c = t.mix(t.math("MULTIPLY", w, dark), c, srgb("#4A4840"))
    b = t.n("ShaderNodeBump", Strength=.6, Distance=.03, Height=t.math("ADD", t.rng(e, 0.0, .03), t.math("MULTIPLY", t.noise(uv, 8.0, 4.0), .5)))
    return finish(m, t, lit(t, c, .9, .15, 0.0, b.outputs[0]), srgb(cols[0]))


# ------------------------------------------------------------------ 窓
def glass(name, deep="#39434F", curtain="#C9C3B8", rough=.05, spec=.85, up=.35):
    """外から見た窓。tint.r=カーテンの明るさ、tint.g=1枚ごとの明暗。上のほうに空の映り込みをのせる"""
    m, t = new_mat(name)
    s = t.n("ShaderNodeSeparateColor", Color=tint(t))
    r = chance(t, 57.3)
    k = t.math("FRACT", t.math("ADD", s.outputs[0], r))
    c = t.mix(t.rng(k, .35, .8), srgb(deep), srgb(curtain))
    c = mul(t, c, t.ramp(t.math("FRACT", t.math("ADD", s.outputs[1], t.math("MULTIPLY", r, 7.0))), [(0, .55), (1, 1.05)]))
    n = t.noise(t.vmath("MULTIPLY", coords(t), (1, 1, .45)), .8, 1.0)
    c = t.mix(t.math("MULTIPLY", t.rng(n, .36, .66), up), c, srgb("#93A5BD"))
    return finish(m, t, lit(t, c, rough, spec), srgb(deep))


def mirror(name, deep="#4A4640", mid="#8B7A68", sky="#C2D0DA"):
    """並木の映る大きなガラス。下のほうは木の茶色、上のほうは空の色"""
    m, t = new_mat(name)
    p = coords(t)
    s = t.n("ShaderNodeSeparateColor", Color=tint(t))
    n = t.noise(t.vmath("MULTIPLY", p, (1, 1, .55)), 1.1, 6.0, .70, .5)
    c = t.mix(t.rng(n, .36, .56), srgb(deep), srgb(mid))
    c = t.mix(t.rng(t.math("ADD", n, t.math("MULTIPLY", t.math("SUBTRACT", s.outputs[0], .5), .30)), .50, .62), c, srgb(sky))
    c = mul(t, c, t.ramp(s.outputs[1], [(0, .72), (1, 1.08)]))
    return finish(m, t, lit(t, c, .05, .85), srgb(mid))


def facade(name, cols, bay, floor, win, key=4.3, deep="#3D4A5A", light="#A9BCD0", band=False, base_rough=.7):
    """遠くのビルの壁。UV（m）から窓の並びを描く。win=(左, 右, 下, 上) は1区画の中の窓の範囲（0〜1）"""
    m, t = new_mat(name)
    s = split(t, coords(t, "UV"))
    a, b = t.math("DIVIDE", s[0], bay), t.math("DIVIDE", s[1], floor)
    f, g = t.math("FRACT", a), t.math("FRACT", b)
    inside = lambda x, lo, hi, e: t.math("MULTIPLY", t.rng(x, lo - e, lo + e), t.rng(x, hi - e, hi + e, 1.0, 0.0))
    k = inside(g, win[2], win[3], .012)
    if not band:
        k = t.math("MULTIPLY", k, inside(f, win[0], win[1], .012))
    n = t.n("ShaderNodeTexWhiteNoise", Vector=uvec(t, t.math("FLOOR", a), t.math("FLOOR", b), chance(t, 13.1)))
    n.noise_dimensions = "3D"
    w = t.mix(t.math("MULTIPLY", n.outputs[0], .75), srgb(deep), srgb(light))
    if band:                                              # 連続窓の縦の桟
        w = t.mix(t.math("MULTIPLY", t.rng(t.math("PINGPONG", f, .5), .0, .05, 1.0, 0.0), .6), w, srgb("#C5C9CE"))
    wall = mul(t, pick(t, cols, key), tint(t))
    q = t.vmath("ADD", coords(t), t.vmath("SCALE", (31.0, 17.0, 5.0), scale=chance(t, 91.7)))
    wall = mul(t, wall, t.ramp(t.noise(q, .12, 4.0), [(.3, .92), (.7, 1.06)]))
    wall = t.mix(t.math("MULTIPLY", t.rng(t.noise(t.vmath("MULTIPLY", q, (2, 2, .12)), 1.2, 4.0), .5, .8), .22), wall, srgb("#6B6660"))
    c = t.mix(k, wall, w)
    return finish(m, t, lit(t, c, lerp(t, k, base_rough, .08), lerp(t, k, .25, .9)), srgb(cols[0]))


# ------------------------------------------------------------------ 地面
def ground(name, base, grain=.10, blot=.10, crack=0.0, pat=None, tufts=0.0, tuft_col="#7C7A3E", rough=.92, pool=1.0, leaves=0.0, soak=(.27, .37, .41), green=0.0):
    """アスファルト・コンクリート・舗装・芝生。wet で濡れる。pool=水たまりのできやすさ、soak=ぬれた時の色の倍率、green=芝の青い所の多さ"""
    m, t = new_mat(name)
    p, uv = coords(t), coords(t, "UV")
    c = mul(t, srgb(base), tint(t))
    c = mul(t, c, t.ramp(t.noise(p, .33, 4.0, .6), [(.3, 1 - blot), (.7, 1 + blot)]))
    c = mul(t, c, t.ramp(t.noise(p, 2.4, 4.0, .65), [(.3, 1 - blot * .8), (.7, 1 + blot * .8)]))
    c = mul(t, c, t.ramp(t.noise(p, 55.0, 2.0, .7), [(.25, 1 - grain), (.75, 1 + grain)]))
    if pat:
        _, w, h, gap, mortar, offset, amp, *warp = pat    # warp=石のふちのゆがみ
        if warp:
            uv = t.vmath("ADD", uv, t.vmath("SCALE", t.vmath("SUBTRACT", t.noise(uv, 1.7, 3.0, color=True), (.5, .5, .5)), scale=warp[0]))
        r, k = bricks(t, uv, w, h, gap, offset)
        c = mul(t, c, t.ramp(r, [(0, 1 - amp), (1, 1 + amp)]))
        c = t.mix(t.math("MULTIPLY", k, .8), c, srgb(mortar))
    if crack:
        v = t.n("ShaderNodeTexVoronoi", {"feature": "DISTANCE_TO_EDGE"}, Vector=t.vmath("ADD", p, t.vmath("SCALE", t.noise(p, 1.4, 3.0, color=True), scale=.9)), Scale=.30)
        k = t.math("MULTIPLY", t.rng(v.outputs[0], .001, .0034, 1.0, 0.0), t.rng(t.noise(p, .10, 2.0), .50, .60))
        c = t.mix(t.math("MULTIPLY", k, crack), c, (.03, .03, .035))
    if tufts:
        c = t.mix(t.math("MULTIPLY", t.rng(t.noise(p, 1.6, 5.0, .7), .52, .66), tufts), c, srgb(tuft_col))
    if green:
        c = t.mix(t.math("MULTIPLY", t.rng(t.noise(p, .016, 4.0, .6), .44, .56), green), c, mul(t, c, (.74, .98, .52)))
    if leaves:
        v = t.n("ShaderNodeTexVoronoi", Vector=p, Scale=9.0)
        k = t.math("MULTIPLY", t.rng(v.outputs["Distance"], .22, .30, 1.0, 0.0), t.rng(t.noise(p, .7, 4.0), .42, .62))
        c = t.mix(t.math("MULTIPLY", k, leaves), c, t.ramp(t.n("ShaderNodeSeparateColor", Color=v.outputs["Color"]).outputs[0], [(0, srgb("#8A5A2C")), (.5, srgb("#B98A48")), (1, srgb("#C9A86A"))]))
    wet = value(t, "wet")
    low = t.rng(t.noise(t.vmath("MULTIPLY", p, (1, .55, 1)), .42, 3.0, .55), .575, .625)
    pud = t.math("MULTIPLY", t.math("MULTIPLY", low, pool), wet)
    c = t.mix(wet, c, mul(t, c, soak))
    c = t.mix(t.math("MULTIPLY", pud, .6), c, (.035, .04, .05))
    film = t.rng(t.noise(p, 3.0, 4.0, .65), .3, .7, .30, .62)
    r = lerp(t, pud, lerp(t, wet, rough, film), .025)
    b = t.n("ShaderNodeBump", Strength=t.math("MULTIPLY", t.math("SUBTRACT", 1.0, pud), .35), Distance=.008, Height=t.noise(p, 38.0, 3.0, .7))
    return finish(m, t, lit(t, c, r, lerp(t, pud, lerp(t, wet, .18, .10), .75), 0.0, b.outputs[0]), srgb(base))


def road_paint(name, base, wear=.5):
    """道の白線。かすれて下のアスファルトがのぞく"""
    m, t = new_mat(name)
    p = coords(t)
    k = t.rng(t.math("ADD", t.noise(p, 7.0, 6.0, .72), t.math("MULTIPLY", t.math("SUBTRACT", t.noise(p, .8, 2.0), .5), .5)), .36 + .16 * wear, .50 + .16 * wear, 1.0, 0.0)
    k = t.math("MAXIMUM", k, 1 - wear * .9)
    c = t.mix(k, srgb("#77767A"), mul(t, srgb(base), tint(t)))
    c = mul(t, c, t.ramp(t.noise(p, 55.0, 2.0, .7), [(.25, .92), (.75, 1.06)]))
    wet = value(t, "wet")
    c = t.mix(t.math("MULTIPLY", wet, .5), c, mul(t, c, (.62, .66, .76)))
    return finish(m, t, lit(t, c, lerp(t, wet, .85, .40), lerp(t, wet, .2, .25)), srgb(base))


def land(name):
    """町の外の地面。畑や田の区切りを、大きなむらで描く。tint.r=畑らしさ"""
    m, t = new_mat(name)
    p = coords(t)
    s = t.n("ShaderNodeSeparateColor", Color=tint(t))
    g = t.ramp(t.noise(p, .012, 5.0, .62), [(.32, srgb("#5C6238")), (.5, srgb("#7A7545")), (.7, srgb("#8F8355"))])
    q = t.n("ShaderNodeMapping", Vector=p, Rotation=(0, 0, .14)).outputs[0]
    r, k = bricks(t, q, 62.0, 27.0, .9, .4)
    f = t.ramp(r, [(0, srgb("#8D8A52")), (.25, srgb("#A3945E")), (.5, srgb("#7B8548")), (.75, srgb("#9A8563")), (1, srgb("#B0A06C"))])
    f = t.mix(k, f, srgb("#6E6B45"))
    c = t.mix(s.outputs[0], g, f)
    c = mul(t, c, t.ramp(t.noise(p, .5, 5.0, .7), [(.3, .80), (.7, 1.15)]))
    return finish(m, t, lit(t, c, .95, .1), srgb("#7A7545"))


def water(name):
    m, t = new_mat(name)
    p = coords(t)
    b = t.n("ShaderNodeBump", Strength=.35, Distance=.3, Height=t.noise(t.vmath("MULTIPLY", p, (1, 2.2, 1)), .35, 4.0, .6))
    return finish(m, t, lit(t, t.mix(t.noise(p, .02, 3.0), srgb("#3F5560"), srgb("#5E7478")), .06, .7, 0.0, b.outputs[0]), srgb("#4C646C"))


def clear(name, tone="#DDE8EC", alpha=.28, rough=.05):
    """透ける板（カーポートの屋根・ショーウィンドウ）"""
    m, t = new_mat(name)
    return finish(m, t, lit(t, srgb(tone), rough, .8), srgb(tone), alpha=alpha, blend=True)


# ------------------------------------------------------------------ 一式
WALLS = ["#EDE8DE", "#E4D9C4", "#F3F1EC", "#D9D3C8", "#D6C3A4", "#C9CCD0", "#EFE3CC", "#BFB3A2", "#E9EBEC", "#C7B08F", "#F2ECE0", "#A9A39B", "#DFE4E6", "#E8DCC8"]
ROOFS = ["#5C6068", "#4A4D55", "#6E5247", "#7C4B3C", "#565F6E", "#3F434B", "#5E6B62", "#6A6460", "#8A5A42", "#4B5668", "#575452", "#676D78"]
TILES = ["#5B6069", "#4D525C", "#6B707A", "#565B66", "#7A4C38", "#62666F", "#485060"]


def build():
    T = {}
    # 家
    T["siding"] = coat("Town_Siding", WALLS, pat=("lap", .17), streak=.14, dirt=.10, var=.05, rough=.75)
    T["stucco"] = coat("Town_Stucco", WALLS, key=5.3, streak=.26, dirt=.16, var=.06, fine=.05, dab=.025)
    T["green"] = coat("Town_Hedge_Core", ["#26331A", "#2E3A1C", "#1E2C1C"], key=4.9, streak=0, dirt=0, var=.35, fine=.35, dab=.3)
    T["tile"] = coat("Town_Tile", ["#A98C70", "#8C6A54", "#B9A48A", "#7D6A60", "#C8BBA8", "#9A5F48"], key=6.1, pat=("brick", .227, .06, .004, "#9A9288", .5, .12), streak=.15, dirt=.1)
    T["brick"] = coat("Town_Brick", ["#A9714C"], pat=("brick", .21, .07, .006, "#8E7A66", .5, .20), streak=.12, dirt=.18)
    T["conc"] = coat("Town_Concrete", ["#B9B5AE"], pat=("panel", 1.8, .9), streak=.42, dirt=.3, fine=.05, dirt_col="#5F5B54")
    T["conc_white"] = coat("Town_Concrete_White", ["#E9E7E4", "#E2DDD2", "#EDEDEE", "#DAD5CC"], key=7.7, streak=.22, dirt=.12, fine=.03, dab=.02)
    T["cb"] = coat("Town_Block_Wall", ["#A9A59E", "#B5B0A6", "#9A9892"], pat=("brick", .40, .20, .008, "#8A867E", .5, .07), streak=.35, dirt=.3, fine=.08, dirt_col="#5C5A4E")
    T["retain"] = coat("Town_Retaining", ["#9C978C", "#8E8A80", "#A7A194"], pat=("brick", .46, .30, .014, "#6E6A5E", .5, .14), streak=.45, dirt=.4, fine=.08, dirt_col="#5A5A44")
    T["rubble"] = rubble("Town_Rubble", ["#8B8A80", "#A09E90", "#7C7C76", "#AAA897", "#929083"], .30)
    T["rubble_white"] = rubble("Town_Rubble_White", ["#A8A79E", "#B8B6AC", "#9C9B94", "#B2AE9F"], .24, "#5E5A54", .25)
    T["crazy"] = rubble("Town_Crazy_Paving", ["#C9BFB0", "#B9B0A3", "#D3CABB", "#B0A79C", "#C1B9AA"], .52, "#6A6258", 0.0)
    T["rock"] = coat("Town_Rock", ["#A7A19A"], var=.22, streak=.45, dirt=.45, dirt_col="#5A5650", fine=.3, bump=.9)
    T["park_lawn"] = ground("Town_Park_Lawn", "#8E7B62", .16, .18, 0, None, .45, "#77753F", pool=.2, leaves=.95, green=.85)
    T["paver"] = ground("Town_Paver", "#BDB1A1", .07, .12, 0, ("brick", .42, .21, .012, "#7C7468", .5, .14, .02), pool=.4)
    T["park_stone"] = ground("Town_Park_Stone", "#A89C96", .12, .22, 0, ("brick", 1.02, .60, .020, "#5C5250", .5, .20, .05), pool=.4)
    T["ashlar"] = coat("Town_Ashlar", ["#CEC4B0"], pat=("brick", 1.25, .42, .006, "#A39986", .5, .05), streak=.40, dirt=.28, dirt_col="#6B6354")
    T["wood_old"] = coat("Town_Wood_Old", ["#6B5140", "#57463A", "#7A6350"], pat=("lap", .15), streak=.3, dirt=.25)
    T["kawara"] = coat("Town_Kawara", TILES, key=8.3, pat=("kawara",), rough=.45, spec=.45, streak=0, dirt=.18, bump=.5)
    T["slate"] = coat("Town_Slate", ROOFS, key=8.9, pat=("shingle",), rough=.7, streak=0, dirt=.22)
    T["metal_roof"] = coat("Town_Metal_Roof", ["#5F7186", "#7D8791", "#6C4A42", "#4E6A62", "#8C9299"], key=9.7, pat=("seam", .42), rough=.45, spec=.5, streak=0, dirt=.25, dirt_col="#7A5238")
    T["roof_flat"] = coat("Town_Flat_Roof", ["#A6A5A2", "#8F9499", "#7E8C86", "#B4B1AA"], key=9.1, streak=0, dirt=.45, var=.14, fine=.05)
    T["soffit"] = plain("Town_Soffit", "#CFC9BE", .8, .2)
    # 窓と金物
    T["pane"] = glass("Town_Window")
    T["pane_tree"] = mirror("Town_Window_Avenue")
    T["alu"] = plain("Town_Aluminium", "#AEB2B6", .35, .5, .5, .03)
    T["alu_dark"] = plain("Town_Aluminium_Dark", "#4C423B", .4, .5, .3, .03)
    T["white"] = plain("Town_White_Paint", "#E8E8E6", .5, .4, 0, .04, dirt=.15, dirt_col="#8C8478")
    T["steel"] = plain("Town_Steel", "#8D9094", .45, .5, .5, .08, dirt=.2, dirt_col="#6A4A36")
    T["steel_dark"] = plain("Town_Steel_Dark", "#33363A", .5, .5, .3, .08)
    T["rust"] = plain("Town_Rust", "#8A5A40", .8, .2, .1, .2, 2.0, .6, "#5A3222")
    T["bark"] = bark("Town_Bark", "#5B514C", "#94867C", "#B9ABA0")
    T["bark_plane"] = plane_bark("Town_Bark_Plane")
    T["pole"] = coat("Town_Pole", ["#A7A49E"], streak=.4, dirt=.2, fine=.06)
    T["black"] = plain("Town_Black", "#1D1D20", .6, .3)
    T["tyre"] = plain("Town_Tyre", "#26262A", .85, .2)
    T["fence_wood"] = coat("Town_Fence_Wood", ["#B0905F"], pat=("lap", .09), streak=.35, dirt=.3, dirt_col="#5A4630")
    # tint が色そのものになる材質
    T["paint"] = paint("Town_Paint")
    T["sign"] = paint("Town_Sign", .4, .4, .30)
    T["glow"] = paint("Town_Glow", .4, .4, 1.1)
    T["gloss"] = paint("Town_Gloss", .12, .7)
    # 地面
    T["asphalt"] = ground("Town_Asphalt", "#86858A", .10, .08, .55)
    T["walk"] = ground("Town_Sidewalk", "#A8A39C", .07, .09, 0, ("brick", .30, .30, .010, "#77736B", 0.0, .08), pool=.7)
    T["walk_red"] = ground("Town_Sidewalk_Red", "#A87F78", .07, .09, 0, ("brick", .20, .10, .006, "#7E6A66", .5, .12), pool=.7)
    T["flag"] = ground("Town_Flagstone", "#7D7C80", .08, .12, 0, ("brick", .92, .46, .011, "#48474A", .5, .24), pool=.5, leaves=.25)
    T["gutter"] = ground("Town_Gutter", "#B2AEA6", .07, .10, 0, ("brick", .60, 9.0, .016, "#6A675F", 0.0, .08), tufts=.25, pool=.25, soak=(.66, .72, .84))
    T["curb"] = ground("Town_Curb", "#BDB9B1", .06, .08, 0, ("brick", .60, 9.0, .012, "#77736A", 0.0, .06), pool=0, soak=(.66, .72, .84))
    T["lot"] = ground("Town_Lot", "#A79F92", .10, .16, 0, None, .55, pool=.4)
    T["gravel"] = ground("Town_Gravel", "#A9A297", .22, .10, 0, None, .3, pool=.3)
    T["yard"] = ground("Town_Yard", "#7E6F55", .14, .16, 0, None, .8, "#6F7238", pool=.4)
    T["lawn"] = ground("Town_Lawn", "#8A7F4C", .16, .16, 0, None, .6, "#6B7038", pool=.2, leaves=.85)
    T["line"] = road_paint("Town_Line", "#EDEDEA", .55)
    T["line_new"] = road_paint("Town_Line_New", "#F2F2EF", .25)
    T["line_orange"] = road_paint("Town_Line_Orange", "#E8A23A", .4)
    T["slab_dark"] = ground("Town_Slab_Dark", "#82858A", .12, .16, .0, ("brick", 1.9, 1.30, .012, "#55585E", .0, .07), rough=.8, pool=.7, soak=(.42, .47, .52))
    T["dirt"] = ground("Town_Dirt", "#B9A78E", .10, .10, 0, None, .10, pool=.5)
    T["land"] = land("Town_Land")
    T["water"] = water("Town_Water")
    T["clear"] = clear("Town_Clear")
    # 遠くのビル
    white = ["#E6E4E0", "#D8D3CA", "#C9C6C2", "#E9E9EA", "#BFC4CA", "#D5CDBF", "#B9B1A6"]
    T["fac_punch"] = facade("Facade_Punched", white, 3.2, 3.5, (.18, .82, .28, .80))
    T["fac_band"] = facade("Facade_Band", ["#DCDCDB", "#C6CBD2", "#E4DFD5", "#AEB6C0", "#CFC7BB"], 1.5, 3.6, (0, 1, .30, .82), 5.9, band=True)
    T["fac_glass"] = facade("Facade_Glass", ["#7C95AE", "#6B8AA6", "#8FA6B8", "#64798F"], 1.6, 3.8, (.05, .95, .06, .94), 6.7, "#4C6E8E", "#A6C6DC", base_rough=.3)
    T["fac_flat"] = facade("Facade_Flats", ["#EDEAE4", "#E3D8C6", "#F1F0EE", "#D7CDBE", "#DCE0E4"], 3.0, 2.9, (.12, .88, .34, .92), 7.3, "#5A5F6B", "#B8BCC4")
    T["fac_tile"] = facade("Facade_Tile", ["#A98D74", "#B8A48C", "#8E7568", "#C2B4A2", "#9C8A7A"], 2.6, 3.3, (.24, .76, .26, .76), 8.1)
    return T
