# -*- coding: utf-8 -*-
"""町を作る道具：実寸の UV がつくメッシュ、日本語の文字、電柱・標識・車・室外機などの小物。

T=町の材質（town_mats.py）、M=木や草の材質（materials.py）
"""

import math

import bpy
import numpy as np
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt

from .kit import Mesh, catmull, srgb, unit
from .plants import leaf_quads, sphere_dirs

_GLYPH = {}


def glyph(ch):
    """1文字の形（頂点, 三角形, 幅）。Blender に入っている字形を使う"""
    if ch not in _GLYPH:
        c = bpy.data.curves.new("glyph", "FONT")
        c.body, c.size, c.resolution_u, c.fill_mode = ch, 1.0, 3, "FRONT"
        ob = bpy.data.objects.new("glyph", c)
        s = bpy.context.scene
        s.collection.objects.link(ob)
        me = bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()))
        V = np.zeros(len(me.vertices) * 3)
        me.vertices.foreach_get("co", V)
        me.calc_loop_triangles()
        F = np.zeros(len(me.loop_triangles) * 3, int)
        me.loop_triangles.foreach_get("vertices", F)
        V = V.reshape(-1, 3)[:, :2]
        w = (V[:, 0].max() if len(V) else .3) + .05
        bpy.data.objects.remove(ob)
        bpy.data.curves.remove(c)
        bpy.data.meshes.remove(me)
        _GLYPH[ch] = (V, F.reshape(-1, 3), w)
    return _GLYPH[ch]


class Build(Mesh):
    """Mesh に、実寸（m）の UV がつく面を足したもの"""

    def quad(self, p, mat, tint=None, u0=0.0, v0=0.0, uv=None):
        """4点の面。u は p0→p1、v は p0→p3 の向き"""
        p = np.asarray(p, float)
        if uv is None:
            a = np.linalg.norm(p[1] - p[0])
            c = unit(p[1] - p[0]) if a > 1e-9 else np.array([1., 0, 0])
            d3, d2 = (p[3] - p[0]) @ c, (p[2] - p[0]) @ c
            h = lambda q: float(np.linalg.norm((q - p[0]) - ((q - p[0]) @ c) * c))
            uv = [(u0, v0), (u0 + a, v0), (u0 + d2, v0 + h(p[2])), (u0 + d3, v0 + h(p[3]))]
        self.add(p, [(0, 1, 2, 3)], mat, tint, uv=[uv])

    def wall(self, a, b, z0, z1, mat, tint=None, u0=0.0):
        """a→b の縦の面（進む向きの右が表）"""
        self.add([(*a, z0), (*b, z0), (*b, z1), (*a, z1)], [(0, 1, 2, 3)], mat, tint, uv=[[(u0, z0), (u0 + math.dist(a, b), z0), (u0 + math.dist(a, b), z1), (u0, z1)]])

    def block(self, mn, mx, mat, top=None, tint=None, ttint=None, bottom=False):
        """箱。側面は u=横 v=高さ、上面は別の材質にできる"""
        x0, y0, z0 = np.minimum(mn, mx)
        x1, y1, z1 = np.maximum(mn, mx)
        v = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
        f = [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
        uv = [[(a, z0), (b, z0), (b, z1), (a, z1)] for a, b in ((x0, x1), (y0, y1), (-x1, -x0), (-y1, -y0))]
        self.add(v, f, mat, tint, uv=uv)
        t = ttint if ttint is not None else tint
        g, w = [(4, 5, 6, 7)], [[(x0, y0), (x1, y0), (x1, y1), (x0, y1)]]
        if bottom:
            g.append((0, 3, 2, 1))
            w.append([(x0, y0), (x0, y1), (x1, y1), (x1, y0)])
        self.add(v, g, top or mat, t, uv=w)

    def text(self, s, o, x, z, size, mat, tint=(1, 1, 1), align=0.0, vertical=False, gap=0.0, wide=1.0):
        """文字を並べる。o=基準の点、x=文字の横の向き、z=上の向き。align：横書きは 0=左 .5=中央、縦書きは o が上の中央"""
        o, x, z = np.asarray(o, float), unit(x), unit(z)
        tint = np.asarray(tint, float)
        if vertical:
            y = 0.0
            for ch in s:
                if ch == " ":
                    y -= size * .5
                    continue
                V, F, w = glyph("|" if ch == "ー" else ch)
                c = (V[:, :1].max() + V[:, :1].min()) / 2
                P = o + ((V[:, :1] - c) * size * wide) * x + ((V[:, 1:] - .80) * size + y) * z
                self.add(P, F, mat, np.tile(tint, (len(F), 1)))
                y -= size * (1.02 + gap)
            return -y
        W = sum((glyph(c)[2] if c != " " else .3) + gap for c in s)
        u = -W * align
        for ch in s:
            if ch == " ":
                u += .3 + gap
                continue
            V, F, w = glyph(ch)
            self.add(o + ((V[:, :1] + u) * size * wide) * x + (V[:, 1:] * size) * z, F, mat, np.tile(tint, (len(F), 1)))
            u += w + gap
        return W * size * wide

    def rod(self, a, b, r, mat, sides=6, tint=None):
        self.tube([a, b], r, mat, sides, tint=tint, smooth=sides > 4)

    def bush(self, c, rad, mat, n=120, size=.13, tone=.5, squash=.8, core=None):
        """葉のかたまり。core=すきまから見える中身の材質"""
        r = self.rng
        if core is not None:
            self.lathe([(0, -.55), (.55, -.42), (.80, 0), (.60, .5), (0, .72)], core, (0, 0, 0), 9, smooth=True)
            V, k = self.V[-1]
            self.V[-1] = ((V - self.T) * (np.asarray(rad) * np.array([1, 1, squash])) + np.asarray(c, float) @ self.R.T + self.T, k)
        d = sphere_dirs(r, n)
        d[:, 2] = np.abs(d[:, 2]) * 1.0 - .25
        q = np.asarray(c, float) + d * np.asarray(rad) * r.uniform(.72, 1.05, n)[:, None] * np.array([1, 1, squash])
        leaf_quads(self, mat, q, unit(d + r.normal(0, .45, (n, 3))), size * r.uniform(.6, 1.3, n), tone + .32 * d[:, 2] + r.normal(0, .13, n), shade_nrm=unit(d + (0, 0, .2)))

    def hedge(self, a, b, w, z0, z1, mat, dens=90, size=.10, tone=.5, core=None):
        """刈り込んだ生け垣（a→b、厚さ w）"""
        r = self.rng
        a, b = np.asarray(a, float), np.asarray(b, float)
        L = float(np.linalg.norm(b - a))
        t = (b - a) / L
        s = np.array([-t[1], t[0]])
        H = z1 - z0
        A = 2 * L * H + L * w + 2 * w * H
        n = int(A * dens)
        k = r.random(n) * A
        u, v, h = r.random(n) * L, r.uniform(-.5, .5, n) * w, r.random(n) * H
        N = np.zeros((n, 3))
        side = k < 2 * L * H
        g = np.where(r.random(n) < .5, -1.0, 1.0)
        v = np.where(side, g * w / 2, v)
        N[side, :2] = (g[side, None] * s)
        top = (~side) & (k < 2 * L * H + L * w)
        h = np.where(top, H, h)
        N[top, 2] = 1
        end = ~side & ~top
        u = np.where(end, np.where(g > 0, L, 0), u)
        N[end, :2] = g[end, None] * t
        p = np.column_stack([a + t * u[:, None] + s * v[:, None], z0 + h]) + N * r.normal(-.02, .04, n)[:, None] + r.normal(0, .02, (n, 3))
        c = tone + .26 * (h / H - .5) + .16 * N[:, 2] + r.normal(0, .13, n)
        leaf_quads(self, mat, p, unit(N + r.normal(0, .5, (n, 3))), size * r.uniform(.6, 1.3, n), c, shade_nrm=unit(N + r.normal(0, .2, (n, 3))))
        if core is not None:
            q = s * (w / 2 - .05)
            self.prism([(*(a + q), z0), (*(a - q), z0), (*(b - q), z0), (*(b + q), z0)], (0, 0, H - .05), core)

    def to_mesh(self, name):
        """葉の法線は渡したとおりに、壁や箱の平らな面は面の向きのままにする"""
        leafy, self.has_normals = self.has_normals, False
        me = super().to_mesh(name)
        self.has_normals = leafy
        if leafy:
            k = len(me.loops)
            N, vi = np.zeros(k * 3, np.float32), np.zeros(k, np.int32)
            me.corner_normals.foreach_get("vector", N)
            me.loops.foreach_get("vertex_index", vi)
            N = N.reshape(-1, 3)
            G = np.vstack([np.zeros_like(v) if n is None else n for v, n in self.V])
            has = np.concatenate([np.full(len(v), n is not None) for v, n in self.V])[vi]
            N[has] = G[vi[has]]
            me.normals_split_custom_set(N)
        return me


def make(name, coll, fn, seed=0, parent=None):
    """fn(m) で形を作って、1つの部品にする"""
    m = Build(seed)
    fn(m)
    return m.to_object(name, coll, parent)


def place(ob, site, x=0.0, y=0.0, z=0.0, turn=0.0, scale=1.0):
    """作り込む場所（townmap.Site）の座標に置く。x=右、y=前、z=原点からの高さ"""
    ob.location = (*site.world(x, y), site.z + z)
    ob.rotation_euler = (0, 0, site.a - math.pi / 2 + turn)
    ob.scale = (scale,) * 3 if np.ndim(scale) == 0 else scale
    return ob


def put(name, coll, site, fn, seed=0, **at):
    """場所の座標で形を作って置く"""
    return place(make(name, coll, fn, seed), site, **at)


# ------------------------------------------------------------------ 電柱と電線
def pole(m, T, x=0.0, y=0.0, z=0.0, h=11.5, arms=2, trafo=True, turn=0.0, lamp=False, steps=True, low=True):
    """コンクリートの電柱。電線は腕木の向き（turn）と直角に張る"""
    c, s = math.cos(turn), math.sin(turn)
    P = lambda a, b, d: (x + a * c - b * s, y + a * s + b * c, z + d)
    m.tube([P(0, 0, -.5), P(0, 0, h * .5), P(0, 0, h)], [.175, .15, .11], T["pole"], 10)
    for i in range(arms):
        d = h - .35 - i * .85
        m.beam(P(-.85, 0, d), P(.85, 0, d), .08, .08, T["steel"])
        for a in (-.75, -.35, .35, .75):
            m.lathe([(.03, 0), (.055, .04), (.035, .08), (.055, .12), (.02, .17)], T["white"], P(a, 0, d + .04), 6)
    if trafo:
        for a in ((-.42, .0), (.42, .0)) if m.rng.random() < .45 else ((.0, -.40),):
            m.lathe([(.0, 0), (.24, 0), (.26, .05), (.26, .72), (.24, .78), (0, .80)], T["steel"], P(a[0], a[1], h - 3.0), 12, tint=(1.05, 1.05, 1.08))
        m.beam(P(-.7, 0, h - 3.05), P(.7, 0, h - 3.05), .08, .08, T["steel"])
    if low:                                               # 通信線の金具と箱
        m.beam(P(-.05, 0, h - 5.0), P(.55, 0, h - 5.0), .05, .05, T["steel"])
        m.block(np.array(P(-.16, -.30, h - 5.6)), np.array(P(.16, -.12, h - 5.15)), T["steel"])
    if steps:
        for k, d in enumerate(np.arange(2.4, h - 1.5, .45)):
            m.rod(P(0, 0, d), P(.30 if k % 2 else -.30, 0, d), .010, T["steel"], 4)
    m.lathe([(.178, 0), (.178, 1.25)], T["paint"], P(0, 0, .9), 10, tint=(.52, .50, .46))
    if lamp:
        street_arm(m, T, P(0, 0, 0), h * .47, (c, s))


def street_arm(m, T, o, h, d, L=1.1):
    """電柱につく街灯"""
    o = np.asarray(o, float) + (0, 0, h)
    d = np.array([d[0], d[1], 0.0])
    P = catmull([o, o + d * L * .45 + (0, 0, .28), o + d * L + (0, 0, .30)], 5)
    m.tube(P, .022, T["steel"], 6)
    e = P[-1]
    m.tube([e - d * .10, e + d * .12, e + d * .42, e + d * .50], [.03, .075, .085, .02], T["steel"], 8, flat=.6, ref=(0, 0, 1))
    m.tube([e + d * .08 - (0, 0, .03), e + d * .40 - (0, 0, .03)], .05, T["glow"], 6, tint=(.9, .9, .86), flat=.5, ref=(0, 0, 1))


def wire(m, T, a, b, sag=.03, r=.011, n=10, mat=None):
    """たるんだ電線"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = np.linspace(0, 1, n + 1)[:, None]
    P = a + (b - a) * t
    P[:, 2] -= (4 * t * (1 - t))[:, 0] * np.linalg.norm(b - a) * sag
    m.tube(P, r, mat or T["black"], 4, caps=False, smooth=True)


def span(m, T, a, b, turn_a, turn_b, h=11.5, sag=.022, arms=2, extra=True):
    """2本の電柱のあいだの電線。a, b=足元の点"""
    r = m.rng
    for i in range(arms):
        d = h - .35 - i * .85 + .2
        for k in (-.75, -.35, .35, .75):
            p = np.asarray(a, float) + (k * math.cos(turn_a), k * math.sin(turn_a), d)
            q = np.asarray(b, float) + (k * math.cos(turn_b), k * math.sin(turn_b), d)
            wire(m, T, p, q, sag * r.uniform(.8, 1.25), .009)
    if extra:
        for k, d, w in ((.5, h - 5.0, .022), (.42, h - 5.15, .016), (.2, h - 4.2, .013), (-.1, h - 5.4, .018)):
            p = np.asarray(a, float) + (k * math.cos(turn_a), k * math.sin(turn_a), d)
            q = np.asarray(b, float) + (k * math.cos(turn_b), k * math.sin(turn_b), d)
            wire(m, T, p, q, sag * r.uniform(1.0, 1.7), w)


# ------------------------------------------------------------------ 標識
def disc(m, c, n, r, mat, tint, seg=28, off=0.0, inner=0.0):
    """円い板（inner>0 で輪）"""
    c, n = np.asarray(c, float), unit(n)
    x = unit(np.cross((0, 0, 1.0), n))
    y = np.cross(n, x)
    a = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    ring = lambda q: c + n * off + q * (np.cos(a)[:, None] * x + np.sin(a)[:, None] * y)
    if inner:
        V = np.vstack([ring(r), ring(inner)])
        i = np.arange(seg)
        j = (i + 1) % seg
        m.add(V, np.stack([i, j, j + seg, i + seg], 1), mat, np.tile(tint, (seg, 1)))
    else:
        m.add(ring(r), [list(range(seg))], mat, np.array([tint]))


RED, BLUE, WHITE, YELLOW = srgb("#C8342E"), srgb("#2C5FA8"), srgb("#F1F0EC"), srgb("#F0BE28")


def sign_limit(m, T, c, n, num="30", r=.30):
    """最高速度の標識"""
    n = unit(n)
    x = np.cross((0, 0, 1.0), n)
    disc(m, c, n, r, T["steel"], (1, 1, 1), off=-.006)
    disc(m, c, n, r, T["paint"], WHITE, off=.002)
    disc(m, c, n, r * .97, T["paint"], RED, off=.004, inner=r * .74)
    m.text(num, np.asarray(c, float) + n * .007 - np.array([0, 0, r * .34]), x, (0, 0, 1), r * .98, T["paint"], BLUE, align=.5)


def sign_nopark(m, T, c, n, r=.30):
    """駐車禁止の標識"""
    n = unit(n)
    x = np.cross((0, 0, 1.0), n)
    disc(m, c, n, r, T["steel"], (1, 1, 1), off=-.006)
    disc(m, c, n, r, T["paint"], BLUE, off=.002)
    disc(m, c, n, r * .97, T["paint"], RED, off=.004, inner=r * .78)
    d = unit(x * .72 - np.array([0, 0, .72]))
    e = np.cross(n, d)
    c = np.asarray(c, float) + n * .005
    m.add([c - d * r * .85 - e * r * .10, c + d * r * .85 - e * r * .10, c + d * r * .85 + e * r * .10, c - d * r * .85 + e * r * .10], [(0, 1, 2, 3)], T["paint"], np.array([RED]))


def sign_post(m, T, p, n, items, h=2.6, r=.030, col=(1.25, 1.25, 1.28)):
    """標識の柱。items=[("30",), ("nopark",), ("plate", 文字)] を上から並べる"""
    p, n = np.asarray(p, float), unit(np.asarray(n, float))
    m.tube([p - (0, 0, .3), p + (0, 0, h)], r, T["steel"], 8, tint=col)
    z = h - .30
    for it in items:
        c = p + n * (r + .02) + (0, 0, z)
        if it[0] == "nopark":
            sign_nopark(m, T, c, n)
            z -= .63
        elif it[0] == "plate":
            x = np.cross((0, 0, 1.0), n)
            q = c + (0, 0, .20)
            m.add([q - x * .24 - (0, 0, .07), q + x * .24 - (0, 0, .07), q + x * .24 + (0, 0, .07), q - x * .24 + (0, 0, .07)], [(0, 1, 2, 3)], T["paint"], np.array([WHITE]))
            m.text(it[1], q + n * .004 - (0, 0, .045), x, (0, 0, 1), .12, T["paint"], BLUE, align=.5)
            z -= .2
        elif it[0] == "school":                           # 通学路（黄色のひし形）
            school_sign(m, T, c - (0, 0, .05), n)
            z -= .75
        else:
            sign_limit(m, T, c, n, it[0])
            z -= .63


def school_sign(m, T, c, n, r=.42):
    c, n = np.asarray(c, float), unit(n)
    x, z = np.cross((0, 0, 1.0), n), np.array([0, 0, 1.0])
    for k, off, col in ((1.0, 0, (.02, .02, .02)), (.93, .004, YELLOW)):
        m.add([c + n * off + d * r * k for d in (-x, -z, x, z)], [(0, 1, 2, 3)], T["paint"], np.array([col]))
    q0 = r / .42
    for dx, s in ((-.09 * q0, q0), (.10 * q0, .78 * q0)):  # 歩く2人の形
        o = c + n * .008 + x * dx - z * .17 * q0
        disc(m, o + z * .33 * s, n, .052 * s, T["black"], (1, 1, 1), 12)
        P = lambda a, b: o + x * a * s + z * b * s
        for q in ([(-.055, .10), (.055, .10), (.045, .27), (-.045, .27)], [(-.045, -.08), (.0, -.08), (.03, .11), (-.04, .11)], [(.035, -.08), (.08, -.06), (.05, .11), (.0, .11)],
                  [(.04, .24), (.115, .15), (.095, .13), (.03, .20)], [(-.04, .24), (-.10, .14), (-.08, .12), (-.03, .20)]):
            m.add([P(*v) for v in q], [(0, 1, 2, 3)], T["black"])


# ------------------------------------------------------------------ 車
def car(m, T, kind="sedan", col=(.8, .8, .82), o=(0, 0, 0), turn=0.0, low=None, lamp=(.55, .04, .03), pane=.1):
    """車。+y が前。kind=sedan（角ばったセダン） kei（軽） van（箱型） truck（荷台つきトラック）。lamp=尾灯の色 pane=窓の明るさ"""
    o = np.asarray(o, float)
    c, s = math.cos(turn), math.sin(turn)
    keep = m.R, m.T
    m.frame(m.R @ o + m.T, m.R @ np.array([c, s, 0]))
    W, st, cab = {
        # 横から見た形： (y, 下のはし, 肩の高さ)、客室： (y, 屋根の高さ)
        "sedan": (.84, [(-2.22, .24, .80), (-2.16, .20, .93), (-1.30, .19, .97), (-.2, .18, .95), (.95, .19, .92), (2.0, .22, .82), (2.18, .28, .72), (2.22, .36, .62)],
                  [(-1.42, .97), (-.82, 1.36), (.12, 1.38), (.92, .93)]),
        "kei": (.735, [(-1.68, .42, .92), (-1.62, .28, 1.0), (0, .22, .99), (1.1, .24, .95), (1.62, .28, .80), (1.70, .42, .66)], [(-1.62, 1.0), (-1.42, 1.55), (.35, 1.60), (1.05, .96)]),
        "van": (.845, [(-2.30, .42, 1.0), (-2.25, .28, 1.08), (0, .24, 1.08), (1.7, .26, 1.04), (2.22, .30, .84), (2.30, .42, .70)], [(-2.27, 1.06), (-2.16, 1.90), (1.05, 1.96), (1.80, 1.05)]),
        "truck": (.85, [(-2.3, .55, .80), (-2.25, .50, .82), (.55, .45, .86), (.70, .30, 1.05), (2.15, .30, 1.0), (2.28, .40, .75)], [(.72, 1.05), (.80, 1.93), (1.75, 1.95), (2.12, 1.02)]),
    }[kind]
    st, cab = np.array(st, float), np.array(cab, float)
    y = np.linspace(st[0, 0], st[-1, 0], 23)
    lo, hi = np.interp(y, st[:, 0], st[:, 1]), np.interp(y, st[:, 0], st[:, 2])
    e = np.clip(np.minimum(y - y[0], y[-1] - y) / .28, 0, 1)
    w = W * (.93 + .07 * np.sqrt(1 - (1 - e) ** 2))
    sec = lambda k, a: np.stack([np.full(len(y), 0) + w * a[0], y, lo + (hi - lo) * a[1]], 1)
    prof = [(-.90, 0), (-1, .16), (-1.0, .62), (-.985, .88), (-.93, 1.0), (0, 1.035), (.93, 1.0), (.985, .88), (1.0, .62), (1, .16), (.90, 0)]
    low = low or tuple(np.asarray(col) * .92)
    G = np.stack([sec(0, a) for a in prof], 1)
    m.grid(G, T["gloss"], np.tile(np.array([low if i in (0, 9) else col for i in range(10)]), (len(y) - 1, 1)))
    for j, f in ((0, -1), (-1, 1)):                       # 前後の面
        P = G[j]
        m.add(P, [list(range(len(P)))[::f]], T["gloss"], np.array([col]))
    m.add(np.array([(-w[0] * .88, y[0], lo[0]), (w[0] * .88, y[0], lo[0]), (w[-1] * .88, y[-1], lo[-1]), (-w[-1] * .88, y[-1], lo[-1])]), [(0, 1, 2, 3)], T["black"])
    # 客室
    yb, zt = cab[:, 0], cab[:, 1]
    A, B, C, D = [(yb[i], zt[i]) for i in range(4)]
    bw, tw = W * .925, W * .76
    base_b, base_f = float(np.interp(A[0], y, hi)) + .02, float(np.interp(D[0], y, hi)) + .02
    V = [(-bw, A[0], base_b), (bw, A[0], base_b), (tw, B[0], B[1]), (-tw, B[0], B[1]), (-tw, C[0], C[1]), (tw, C[0], C[1]), (bw, D[0], base_f), (-bw, D[0], base_f)]
    m.add(V, [(0, 1, 2, 3), (3, 2, 5, 4), (4, 5, 6, 7), (1, 6, 5, 2), (7, 0, 3, 4)], T["gloss"], np.array([col] * 5))
    m.box((-tw + .03, B[0] + .04, B[1]), (tw - .03, C[0] - .04, B[1] + .035), T["gloss"], col, bevel=.03)
    V = np.array(V, float)

    def win(a, b, c_, d, k=.07, out=.006):                # 窓：面の内側に少し浮かせる
        P = np.array([a, b, c_, d])
        n = unit(np.cross(P[1] - P[0], P[3] - P[0]))
        q = P.mean(0)
        P = q + (P - q) * (1 - k * 2.2 / np.maximum(np.linalg.norm(P - q, axis=1), .3))[:, None] + n * out
        m.add(P, [(0, 1, 2, 3)], T["pane"], np.array([(pane, .9, .5)]))
    win(V[0], V[1], V[2], V[3])
    win(V[4], V[5], V[6], V[7])
    for i, j, k_, l in ((1, 6, 5, 2), (7, 0, 3, 4)):
        a, b, c_, d = V[i], V[j], V[k_], V[l]
        cuts = [0, .5, 1.0] if kind != "van" else [0, .36, .68, 1.0]
        if kind == "truck":
            cuts = [0, 1.0]
        for u0, u1 in zip(cuts[:-1], cuts[1:]):
            win(a + (b - a) * u0, a + (b - a) * u1, d + (c_ - d) * u1, d + (c_ - d) * u0, .035)
    # タイヤ
    wr = .31 if kind != "kei" else .27
    ya, yf = st[0, 0] + (.86 if kind != "kei" else .55), st[-1, 0] - (.80 if kind != "kei" else .55)
    for yy in (ya, yf):
        for sx in (-1, 1):
            q = np.array([sx * (W - .10), yy, wr])
            m.tube([q - (sx * .10, 0, 0), q + (sx * .085, 0, 0)], wr, T["tyre"], 18, smooth=False)
            m.tube([q + (sx * .08, 0, 0), q + (sx * .095, 0, 0)], wr * .62, T["alu"], 14, smooth=False)
            a = np.linspace(0, np.pi, 11)                 # 車輪のまわりの暗い弓形
            R = wr + .055
            P = [(sx * (W + .004), yy + R * math.cos(t), max(wr + R * math.sin(t), .2)) for t in a]
            m.add(P, [list(range(11))[::-sx]], T["black"])
    # 灯火・番号札・バンパー
    yb_, yf_ = y[0], y[-1]
    if kind == "sedan":
        m.box((-W * .97, yb_ - .07, .22), (W * .97, yb_ + .12, .50), T["gloss"] if low is not None and sum(low) > 1.2 else T["steel_dark"], np.asarray(low) * .9 if sum(low) > 1.2 else (1.2, 1.2, 1.25), bevel=.03)
        m.box((-W * .97, yf_ - .12, .36), (W * .97, yf_ + .06, .54), T["steel_dark"], (1.2, 1.2, 1.25), bevel=.03)
        m.box((-W * .93, yb_ - .012, .60), (W * .93, yb_ + .03, .80), T["gloss"], (.05, .05, .06))
        for sx in (-1, 1):
            for a, b, q in ((.47, .90, lamp), (.38, .47, tuple(np.asarray(lamp) + .14))):
                m.box((sx * W * a, yb_ - .022, .615), (sx * W * b, yb_ + .03, .785), T["gloss"], q, bevel=.008)
            m.box((sx * W * .55, yf_ - .02, .57), (sx * W * .93, yf_ + .018, .70), T["gloss"], (.85, .86, .88), bevel=.01)
        plate = .69
        m.box((-W * .52, yf_ - .02, .57), (W * .52, yf_ + .012, .69), T["black"])
    else:
        for sx in (-1, 1):
            h0, h1 = (.95, 1.35) if kind == "van" else (.70, .92)
            m.box((sx * W * .80, yb_ - .015, h0 - .1), (sx * W * .97, yb_ + .05, h1 - .1), T["gloss"], (.55, .05, .03), bevel=.01)
            m.box((sx * W * .55, yf_ - .06, .60), (sx * W * .92, yf_ + .012, .76), T["gloss"], (.85, .86, .88), bevel=.02)
        plate = .58
        m.box((-W * .95, yb_ - .03, .34), (W * .95, yb_ + .05, .52), T["gloss"], low, bevel=.03)
        m.box((-W * .95, yf_ - .05, .34), (W * .95, yf_ + .03, .54), T["gloss"], low, bevel=.03)
    for yy, d in ((yb_ - .028, -1), (yf_ + .035, 1)):
        q = np.array([0, yy, plate if d < 0 else .44])
        m.add([q + (-d * -.165, 0, -.082), q + (-d * .165, 0, -.082), q + (-d * .165, 0, .082), q + (-d * -.165, 0, .082)], [(0, 1, 2, 3)], T["paint"], np.array([(.88, .88, .86)]))
        if d < 0:
            m.text("12-34", q + (0, -.004, -.055), (1, 0, 0), (0, 0, 1), .105, T["paint"], (.05, .22, .12), align=.5)
            m.text("三咲 50", q + (0, -.004, .035), (1, 0, 0), (0, 0, 1), .038, T["paint"], (.05, .22, .12), align=.5)
    if kind == "truck":                                   # 荷台の箱
        m.block((-.95, st[0, 0] - .05, .82), (.95, .55, 2.55), T["paint"], tint=(.86, .87, .88), bottom=True)
        for a in np.linspace(-.9, .9, 7):
            m.box((a - .02, st[0, 0] - .065, .86), (a + .02, st[0, 0] - .05, 2.5), T["steel"])
    for sx in (-1, 1):                                    # ドアミラー
        m.box((sx * (W + .02), D[0] - .28, base_f + .02), (sx * (W + .17), D[0] - .20, base_f + .15), T["gloss"], low, bevel=.02)
    m.R, m.T = keep


CARS = [("sedan", "#E9E9EA"), ("sedan", "#2B2D33"), ("kei", "#F1F0EE"), ("kei", "#9FB7C6"), ("van", "#C9CCD1"), ("sedan", "#A8ACB2"), ("kei", "#C9A7A0"), ("van", "#3A4458"), ("sedan", "#6E2A2C"), ("kei", "#D8D3B8")]


# ------------------------------------------------------------------ 家のまわりの物
def aircon(m, T, p, n, s=1.0):
    """エアコンの室外機。p=置く点（下の中央）、n=正面の向き"""
    p, n = np.asarray(p, float), unit(np.asarray(n, float))
    keep = m.R, m.T
    m.frame(m.R @ p + m.T, m.R @ np.array([-n[1], n[0], 0]))
    m.box((-.39 * s, -.14 * s, .06), (.39 * s, .14 * s, .60 * s), T["white"], .95, bevel=.012)
    for k in (.17, .13, .09, .05):
        disc(m, (-.09 * s, -.142 * s, .33 * s), (0, -1, 0), k * s * 1.25, T["steel_dark"], (.9, .9, .9) if k in (.17, .09) else (1.6, 1.6, 1.6), 16, off=.002 + (.17 - k) * .02)
    m.box((-.33 * s, -.12, 0), (-.27 * s, .12, .06), T["black"])
    m.box((.27 * s, -.12, 0), (.33 * s, .12, .06), T["black"])
    m.R, m.T = keep


def pot(m, T, M, p, r=.16, h=.24, leaf="leaf_green", n=60, up=.35, col=(.42, .24, .16)):
    """植木鉢"""
    p = np.asarray(p, float)
    m.lathe([(r * .72, 0), (r, h * .9), (r * 1.08, h * .9), (r * 1.08, h), (r * .9, h), (r * .88, h - .03), (0, h - .03)], T["paint"], p, 12, tint=col)
    m.bush(p + (0, 0, h + up * .5), up * .75, M[leaf], n, .085, .5, 1.0)


def vending(m, T, p, n, col=(.75, .12, .10)):
    """自動販売機"""
    p, n = np.asarray(p, float), unit(np.asarray(n, float))
    keep = m.R, m.T
    m.frame(m.R @ p + m.T, m.R @ np.array([-n[1], n[0], 0]))
    m.box((-.5, -.36, .06), (.5, .36, 1.83), T["gloss"], col, bevel=.02)
    m.box((-.45, -.375, .92), (.45, -.34, 1.74), T["glow"], (.78, .84, .88))
    for i in range(3):
        for j in range(8):
            a = m.rng.random(3) * .7 + .15
            m.box((-.41 + j * .106, -.385, 1.02 + i * .24), (-.34 + j * .106, -.37, 1.17 + i * .24), T["glow"], a)
    m.box((-.40, -.372, .22), (.25, -.35, .42), T["black"])
    m.box((.28, -.375, .5), (.42, -.35, .85), T["steel"], .8)
    m.R, m.T = keep


def guardrail(m, T, line, zs, h=.72, step=2.0, white=(1, 1, 1), tall=1.0):
    """ガードレール（波形の板と支柱）。line=(n,2)、zs=地面の高さ、tall=板の大きさの倍率。板は進む向きの左側に出る"""
    P = np.column_stack([line, zs])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1))]
    t = np.arange(0, s[-1] + .01, .5)
    Q = np.stack([np.interp(t, s, P[:, i]) for i in range(3)], 1)
    d = unit(np.gradient(Q, axis=0) * (1, 1, 0))
    n = np.stack([-d[:, 1], d[:, 0], np.zeros(len(d))], 1)
    prof = np.array([(.02, .155), (.055, .13), (.085, .10), (.085, .055), (.025, .02), (.025, -.02), (.085, -.055), (.085, -.10), (.055, -.13), (.02, -.155)]) * tall
    G = Q[:, None] + n[:, None] * (prof[None, :, :1] + .06) + np.array([0, 0, 1.0]) * (prof[None, :, 1:] + h - .155 * tall)
    m.grid(G, T["white"], np.tile(np.asarray(white, float), ((len(G) - 1) * 9, 1)))
    m.grid(G[:, ::-1] - n[:, None] * .004, T["white"], np.tile(np.asarray(white, float) * .9, ((len(G) - 1) * 9, 1)))
    for u in np.arange(.3, s[-1], step):
        c = np.array([np.interp(u, s, P[:, i]) for i in range(3)])
        k = np.array([np.interp(u, t, n[:, i]) for i in range(3)])
        m.tube([c - (0, 0, .5), c + (0, 0, h + .06)], .057, T["white"], 12, tint=white)
        m.lathe([(.057, 0), (.045, .03), (0, .045)], T["white"], c + (0, 0, h + .06), 12, tint=white)
        m.beam(c + k * .04 + (0, 0, h - .155 * tall), c + k * .12 + (0, 0, h - .155 * tall), .07, .10, T["steel"])


def rampart(m, P, zb, zt, th, mat, cap=None, tint=None, s0=0.0):
    """折れ線 P にそった石垣・塀。進む向きの右が表。zb, zt=下と上のはしの高さ、th=厚み"""
    P = np.asarray(P, float)
    n = len(P)
    zb, zt = np.broadcast_to(zb, (n,)).astype(float), np.broadcast_to(zt, (n,)).astype(float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))] + s0
    d = unit(np.gradient(P, axis=0)) if n > 2 else np.tile(unit(P[1] - P[0]), (2, 1))
    B = P + np.stack([-d[:, 1], d[:, 0]], 1) * th
    c = lambda q, z: np.column_stack([q, z])
    m.grid(np.stack([c(P, zt), c(P, zb)], 1), mat, tint, smooth=False, uv=np.stack([c(s, zt), c(s, zb)], 1))
    m.grid(np.stack([c(B, zb), c(B, zt)], 1), mat, tint, smooth=False, uv=np.stack([c(s, zb), c(s, zt)], 1))
    m.grid(np.stack([c(B, zt), c(P, zt)], 1), cap or mat, tint, smooth=False, uv=np.stack([c(s, zt * 0 + th), c(s, zt * 0)], 1))
    for i, f in ((0, 1), (-1, -1)):
        m.add([(*B[i], zb[i]), (*P[i], zb[i]), (*P[i], zt[i]), (*B[i], zt[i])], [(0, 1, 2, 3)[::f]], mat, tint, uv=[[(0, zb[i]), (th, zb[i]), (th, zt[i]), (0, zt[i])][::f]])


def resample(P, step):
    """折れ線を、ほぼ step ごとの点に分ける（角の点は残す）"""
    P = np.asarray(P, float)
    out = [P[:1]]
    for a, b in zip(P[:-1], P[1:]):
        k = max(1, int(round(np.linalg.norm(b - a) / step)))
        out.append(a + (b - a) * (np.arange(1, k + 1) / k)[:, None])
    return np.vstack(out)


def sheet(m, mat, ring, zf, step=2.0, holes=(), lift=0.0, tint=None, edge=None, more=None, skirt=.12, back=0.0):
    """多角形の中に、高さ zf(x, y) の地面を張る。ring・holes=ふちの折れ線（閉じる）、step=三角形の大きさ、edge=ふちの点の間かく、more=ほかに通したい点、skirt=ふちの側面の深さ、back=側面を内側へずらす幅（縁石の面と重なるとき）"""
    loops = [resample(np.vstack([q, q[:1]]), edge or step)[:-1] for q in (np.asarray(q, float)[:, :2] for q in (ring, *holes))]
    A = loops[0]
    X, Y = np.meshgrid(np.arange(A[:, 0].min(), A[:, 0].max(), step), np.arange(A[:, 1].min(), A[:, 1].max(), step * .866))
    X = X + (np.arange(len(X)) % 2)[:, None] * step * .5
    p = np.column_stack([X.ravel(), Y.ravel()])
    ok = inside(A, p) & (near(A, p) > step * .45)
    for q in loops[1:]:
        ok &= ~inside(q, p) & (near(q, p) > step * .45)
    p = p[ok]
    if more is not None:
        ok = inside(A, more) & (near(A, more) > .4)
        for q in loops[1:]:
            ok &= ~inside(q, more) & (near(q, more) > .4)
        p = np.vstack([p, more[ok]])
    V = np.vstack([*loops, p])
    E, k = [], 0
    for q in loops:
        E += [(k + i, k + (i + 1) % len(q)) for i in range(len(q))]
        k += len(q)
    V2, _, F, *_ = delaunay_2d_cdt([Vector(v) for v in V], E, [], 1, 1e-4)
    V, F = np.array([tuple(v) for v in V2]), np.array([f[:3] for f in F])
    c = V[F].mean(1)
    ok = inside(A, c)
    for q in loops[1:]:
        ok &= ~inside(q, c)
    F = F[ok]
    a, b = V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]
    flip = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0] < 0
    F[flip] = F[flip][:, ::-1]
    for i, q in enumerate(loops if skirt else ()):        # 下がのぞかないように、ふちに側面を付ける
        x, y = q.T
        if (np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) > 0) == (i > 0):
            q = q[::-1]                                   # 外を向かせる
        if back:
            d = np.roll(q, -1, 0) - np.roll(q, 1, 0)
            q = q + np.column_stack([-d[:, 1], d[:, 0]]) / np.maximum(np.hypot(*d.T), 1e-6)[:, None] * back
        q = np.vstack([q, q[:1]])
        z = zf(q[:, 0], q[:, 1]) + lift
        m.grid(np.stack([np.column_stack([q, z]), np.column_stack([q, z - skirt])], 1), mat, tint, smooth=False, uv=np.stack([q, q], 1))
    m.add(np.column_stack([V, zf(V[:, 0], V[:, 1]) + lift]), F, mat, tint, smooth=True, uv=V[F])


def inside(Q, p):
    """点 p（n, 2）が多角形 Q（どんな形でもよい）の中にあるか"""
    Q, p = np.asarray(Q, float), np.asarray(p, float)
    a, b = Q, np.roll(Q, -1, 0)
    got = np.zeros(len(p), bool)
    for (x0, y0), (x1, y1) in zip(a, b):
        if y0 != y1:
            got ^= ((y0 > p[:, 1]) != (y1 > p[:, 1])) & (p[:, 0] < (x1 - x0) * (p[:, 1] - y0) / (y1 - y0) + x0)
    return got


def near(Q, p, closed=True):
    """点 p から折れ線 Q までの距離"""
    Q, p = np.asarray(Q, float), np.asarray(p, float)
    d = np.full(len(p), 1e9)
    for a, b in zip(Q, np.roll(Q, -1, 0)) if closed else zip(Q[:-1], Q[1:]):
        t = np.clip(((p - a) @ (b - a)) / max((b - a) @ (b - a), 1e-9), 0, 1)
        d = np.minimum(d, np.linalg.norm(p - a - t[:, None] * (b - a), axis=1))
    return d


def grate(m, T, a, b, z, w=.42, step=.6):
    """側溝のふた（コンクリート）。1枚おきに細い穴があく"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = math.dist(a, b)
    t = (b - a) / L
    s = np.array([-t[1], t[0]])
    z = np.broadcast_to(z, (2,))
    for u in np.arange(0, L - step * .5, step):
        q = m.jitter(.10, .02)
        p0, p1 = a + t * (u + .006), a + t * (u + step - .006)
        zz = [z[0] + (z[1] - z[0]) * k / L for k in (u, u + step)]
        o = [(*(p0 - s * w / 2), zz[0]), (*(p1 - s * w / 2), zz[1]), (*(p1 + s * w / 2), zz[1]), (*(p0 + s * w / 2), zz[0])]
        m.prism([np.array(v) - (0, 0, .08) for v in o], (0, 0, .08), T["gutter"], q)
        for k in (.2, .4, .6, .8):                        # 水の落ちる細い穴
            c = p0 + (p1 - p0) * k
            zc = zz[0] + (zz[1] - zz[0]) * k + .003
            m.add([(*(c - t * .017 - s * .26 * w), zc), (*(c + t * .017 - s * .26 * w), zc), (*(c + t * .017 + s * .26 * w), zc), (*(c - t * .017 + s * .26 * w), zc)], [(0, 1, 2, 3)], T["black"])


def manhole(m, T, c, r=.33, nz=(0, 0, 1)):
    c = np.asarray(c, float)
    x = unit(np.cross((0, 1, 0), nz))
    y = np.cross(nz, x)
    a = np.linspace(0, 2 * np.pi, 28, endpoint=False)
    R = lambda q, h: c + np.asarray(nz) * h + q * (np.cos(a)[:, None] * x + np.sin(a)[:, None] * y)
    m.add(R(r * 1.12, .006), [list(range(28))], T["gutter"], np.array([(.8, .8, .8)]))
    m.add(R(r, .010), [list(range(28))], T["steel_dark"], np.array([(2.1, 2.0, 1.9)]))
    for k in np.arange(-.8, .81, .2):
        for h in np.arange(-.8, .81, .2):
            if k * k + h * h < .72:
                q = c + np.asarray(nz) * .013 + x * k * r + y * h * r
                m.add([q - x * .022 * r * 3, q - y * .022 * r * 3, q + x * .022 * r * 3, q + y * .022 * r * 3], [(0, 1, 2, 3)], T["steel_dark"], np.array([(3.2, 3.0, 2.8)]))
