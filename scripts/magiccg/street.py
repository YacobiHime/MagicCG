# -*- coding: utf-8 -*-
"""町の地面と街並み：地形・道路・敷地の割りつけ・家やビルのばらまき・電柱・川・線路。

街区（townmap.Block）のまわりに道の半分ずつを付けて作るので、となりの街区と合わさって道になる。
建物は原型（homes.py）を、点に複製するノードで並べる。1軒ごとに向き・大きさ・色が変わる。
"""

import math

import bpy
import numpy as np

from . import drive, homes
from . import townmap as tm
from .kit import Mesh, srgb, unit
from .plants import broadleaf, conifer
from .townkit import make, place, pole, span
from .world import smooth

SLAB = .10                                                # 道から敷地の地面までの段差
CURB = .15                                                # 歩道の高さ


# ------------------------------------------------------------------ ばらまき
def strew_group():
    """点に部品を複製するノード。属性 idx=種類 rot=向き（3軸） scl=大きさ。作業中の表示では、keep の割合だけ出す"""
    g = bpy.data.node_groups.get("Town_Strew")
    if g:
        return g
    g = bpy.data.node_groups.new("Town_Strew", "GeometryNodeTree")
    new = g.interface.new_socket
    new("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    new("Parts", in_out="INPUT", socket_type="NodeSocketCollection")
    k = new("Viewport", in_out="INPUT", socket_type="NodeSocketFloat")
    k.default_value, k.min_value, k.max_value = 1.0, 0.0, 1.0
    new("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = g.nodes, g.links
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
    ci = N.new("GeometryNodeCollectionInfo")
    ci.inputs["Separate Children"].default_value = ci.inputs["Reset Children"].default_value = True
    L.new(gi.outputs[1], ci.inputs[0])
    io = N.new("GeometryNodeInstanceOnPoints")
    io.inputs["Pick Instance"].default_value = True

    def attr(name, kind):
        a = N.new("GeometryNodeInputNamedAttribute")
        a.data_type = kind
        a.inputs[0].default_value = name
        return next(s for s in a.outputs if s.enabled and s.name == "Attribute")
    rv = N.new("FunctionNodeRandomValue")                 # 作業中の表示で間引く
    rv.data_type = "BOOLEAN"
    view = N.new("GeometryNodeIsViewport")
    sw = N.new("GeometryNodeSwitch")
    sw.input_type = "FLOAT"
    a, b = [s for s in sw.inputs if s.enabled][1:]
    a.default_value = 1.0
    L.new(view.outputs[0], sw.inputs[0])
    L.new(gi.outputs[2], b)
    L.new(next(s for s in sw.outputs if s.enabled), next(s for s in rv.inputs if s.enabled and s.name == "Probability"))
    L.new(next(s for s in rv.outputs if s.enabled), io.inputs["Selection"])
    L.new(gi.outputs[0], io.inputs["Points"])
    L.new(ci.outputs[0], io.inputs["Instance"])
    L.new(attr("idx", "INT"), io.inputs["Instance Index"])
    e = N.new("FunctionNodeEulerToRotation")
    L.new(attr("rot", "FLOAT_VECTOR"), e.inputs[0])
    L.new(e.outputs[0], io.inputs["Rotation"])
    L.new(attr("scl", "FLOAT_VECTOR"), io.inputs["Scale"])
    L.new(io.outputs[0], go.inputs[0])
    return g


def strew(name, coll, parts, P, idx, rot, scl=1.0, keep=1.0):
    """P:(n,3) rot:(n,) か (n,3) scl:(n,) か (n,3)"""
    P = np.asarray(P, np.float32).reshape(-1, 3)
    n = len(P)
    if n == 0:
        return None
    me = bpy.data.meshes.new(name)
    me.vertices.add(n)
    me.vertices.foreach_set("co", P.ravel())
    me.attributes.new("idx", "INT", "POINT").data.foreach_set("value", np.broadcast_to(np.asarray(idx, np.int32), (n,)).copy())
    R, S = np.asarray(rot, np.float32), np.asarray(scl, np.float32)
    if R.ndim < 2:
        R = np.stack([np.zeros(n), np.zeros(n), np.broadcast_to(R, (n,))], 1).astype(np.float32)
    if S.ndim < 2:
        S = np.repeat(np.broadcast_to(S, (n,))[:, None], 3, 1).copy()
    me.attributes.new("rot", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", R.ravel())
    me.attributes.new("scl", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", S.ravel())
    ob = bpy.data.objects.new(name, me)
    coll.objects.link(ob)
    md = ob.modifiers.new("Strew", "NODES")
    md.node_group = strew_group()
    for i in md.node_group.interface.items_tree:
        v = {"Parts": parts, "Viewport": float(keep)}.get(i.name)
        if v is not None:
            try:
                md[i.identifier] = v
            except Exception:
                getattr(md.properties.inputs, i.identifier).value = v       # Blender 5.2 以降
    return ob


class Kit:
    """原型の置き場。シーンには出さず、strew から番号で使う"""

    def __init__(self, name):
        self.c, self.index, self.ob = bpy.data.collections.new(name), {}, {}

    def add(self, key, fn, seed=0):
        i = len(self.index)
        ob = make("%s_%03d_%s" % (self.c.name, i, key), self.c, fn, seed)
        self.index[key], self.ob[key] = i, ob
        return ob

    def copy(self, key, name, coll, site, x, y, z=0.0, turn=0.0, scale=1.0):
        """原型と同じ形を1つ、場所の座標に置く"""
        ob = bpy.data.objects.new(name, self.ob[key].data)
        coll.objects.link(ob)
        return place(ob, site, x, y, z, turn, scale)

    def mesh(self, key, me):
        i = len(self.index)
        ob = bpy.data.objects.new("%s_%03d_%s" % (self.c.name, i, key), me)
        self.c.objects.link(ob)
        self.index[key], self.ob[key] = i, ob
        return ob

    def __getitem__(self, k):
        return self.index[k]

    def family(self, head):
        return np.array([i for k, i in self.index.items() if k.startswith(head)])


# ------------------------------------------------------------------ 地形
def covered(blocks, step=4.0):
    """街区でおおわれている所の表（地形をその下へ沈めるため）"""
    lo = tm.ROOT.min(0) - 20
    n = np.ceil((tm.ROOT.max(0) + 20 - lo) / step).astype(int)
    g = np.zeros(n, bool)
    for b in blocks:
        if b.use in ("wood", "river"):
            continue
        i0, i1 = np.floor((b.P.min(0) - lo) / step).astype(int), np.ceil((b.P.max(0) - lo) / step).astype(int) + 1
        i0 = np.maximum(i0, 0)
        X, Y = np.meshgrid(lo[0] + np.arange(i0[0], i1[0]) * step, lo[1] + np.arange(i0[1], i1[1]) * step, indexing="ij")
        s = g[i0[0]:i1[0], i0[1]:i1[1]]
        s |= tm.within(b.P, np.stack([X, Y], -1)[:s.shape[0], :s.shape[1]], -.1)
    return g, lo, step


def is_covered(tab, x, y, reach=8.0):
    g, lo, step = tab
    if not np.size(x):
        return np.ones(np.shape(x), bool)
    ok = np.ones(np.shape(x), bool)
    for dx in (-reach, 0, reach):
        for dy in (-reach, 0, reach):
            i, j = np.rint((x + dx - lo[0]) / step).astype(int), np.rint((y + dy - lo[1]) / step).astype(int)
            q = (i >= 0) & (j >= 0) & (i < g.shape[0]) & (j < g.shape[1])
            ok &= q & g[np.clip(i, 0, g.shape[0] - 1), np.clip(j, 0, g.shape[1] - 1)]
    return ok


def sag(X, Y, Z):
    """格子（行, 列）の点の間で、地面が弦よりどれだけへこんでいるか。街区の下の粗い地形を、その分だけ下げる"""
    out = np.zeros(Z.shape)
    for i, j in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a = slice(None, Z.shape[0] - i), slice(max(-j, 0), Z.shape[1] - max(j, 0))
        b = slice(i, None), slice(max(j, 0), Z.shape[1] - max(-j, 0))
        e = (Z[a] + Z[b]) / 2 - tm.height((X[a] + X[b]) / 2, (Y[a] + Y[b]) / 2)
        for k in (a, b):
            out[k] = np.maximum(out[k], e)
    return out


def terrain(T, M, coll, tab, hole, sunk, draft=False):
    """町の外の地面と山。hole(x, y) の所は、別の地面があるので作らない。sunk(x, y)＝低くしておく深さ"""
    k = 1.6 if draft else 1.0
    seg = lambda a, b, s: np.arange(a, b, s * k)
    ax = np.r_[seg(-7000, -3600, 170), seg(-3600, -420, 26), seg(-420, 460, 7), seg(460, 7800, 26), seg(7800, 14000, 170)]
    ay = np.r_[seg(-13000, -6200, 170), seg(-6200, -3500, 60), seg(-3500, -2860, 10), seg(-2860, -520, 26), seg(-520, 560, 7), seg(560, 3400, 26), seg(3400, 9000, 170)]
    X, Y = np.meshgrid(ax, ay)
    Z = tm.height(X, Y)
    for line, *_ in tm.TRAILS.values():
        Z = Z - .9 * (1 - smooth(14, 34, drive.near(line, X, Y, 40.0)[0]))
    for k in tm.WILD_LOTS:
        Q = tm.LOTS[k]
        far = np.max(np.abs(np.stack([X, Y], -1) - Q.mean(0)) - np.ptp(Q, axis=0) / 2, axis=-1)
        Z = Z - .9 * (1 - smooth(14, 34, far))
    Z = Z - (.7 + sag(X, Y, Z)) * is_covered(tab, X, Y, 0.0) - sunk(X, Y)
    c = lambda A: (A[:-1, :-1] + A[1:, 1:] + A[1:, :-1] + A[:-1, 1:]) / 4
    x, y = c(X), c(Y)
    keep = ~hole(x, y)
    i = np.arange(X.size).reshape(X.shape)
    Q = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1)
    gx, gy = np.gradient(Z, ax, axis=1), np.gradient(Z, ay, axis=0)
    slope = c(np.hypot(gx, gy))
    farm = (1 - smooth(.03, .10, slope)) * smooth(-9000, -6000, y) * (1 - smooth(-200, 700, y))
    wood = np.hypot(x, y) < 900                            # 丘の林の地面
    V = np.stack([X, Y, Z], -1).reshape(-1, 3)
    for name, mat, q, t in (("Town_Terrain", T["land"], keep & ~wood, farm), ("Town_Forest_Floor", M["soil_dry"], keep & wood, np.zeros_like(farm))):
        F = Q[q]
        u = np.unique(F)
        n = np.full(len(V), -1)
        n[u] = np.arange(len(u))
        m = Mesh(3)
        t = t[q]
        m.add(V[u], n[F], mat, np.stack([t, t, t], 1), smooth=True)
        m.to_object(name, coll)


def fine(m, mat, X, Y, keep=None, lift=.04, tint=0.0, top=np.inf):
    """細かい地面。X, Y=(行, 列) の点の表。広い地形の目が粗くて、形が出ない所に重ねる。top=これより高くしない"""
    Z = np.minimum(tm.height(X, Y) + lift, top)
    i = np.arange(X.size).reshape(X.shape)
    F = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
    if keep is not None:
        k = keep(X, Y).ravel()
        F = F[k[F].all(1)]
    V = np.stack([X, Y, Z], -1).reshape(-1, 3)
    a, b, c = (V[F[len(F) // 2, j]] for j in (0, 1, 2))   # 上を向くようにそろえる
    if (b - a)[0] * (c - a)[1] < (b - a)[1] * (c - a)[0]:
        F = F[:, ::-1]
    m.add(V, F, mat, np.full((len(F), 3), tint), smooth=True)


# ------------------------------------------------------------------ 街区の地面と道
FLAT = 45.0                                               # 平らな所で、道を区切る長さ


def spacing(blocks, wide):
    """道と敷地の地面を区切る長さ（m）。wide(b)=いちばん長い値。地面が曲がっている所ほど短くして、となりとの段差をなくす"""
    out = np.array([wide(b) for b in blocks], float)
    own = np.repeat(np.arange(len(blocks)), [len(b.P) for b in blocks])
    a = np.vstack([b.P for b in blocks])
    e = np.vstack([np.roll(b.P, -1, 0) for b in blocks]) - a
    p = a[:, None] + e[:, None] * np.linspace(0, 1, 17)[:, None]
    z = tm.height(p[..., 0], p[..., 1])
    c = np.abs(z[:, :-2] - 2 * z[:, 1:-1] + z[:, 2:]).max(1) / np.maximum(np.linalg.norm(e, axis=1) / 16, 1.0) ** 2
    np.minimum.at(out, own, np.maximum(np.sqrt(.3 / np.maximum(c, 1e-6)), 2.5))
    return np.where(out > .75 * FLAT, FLAT, out)


def pave(T, blocks, coll, spans):
    """道・歩道・側溝・敷地の地面・白線。spans=区切る長さ（spacing）"""
    n0 = 0
    A = {k: [] for k in ("asphalt", "walk", "gutter", "curb", "lot", "yard", "land", "line", "line_orange")}
    V = []                                                # 全部の点（x, y, 高さの足し分）

    axis = {}                                             # 中央の線：幹線ごとに (向き x・y、横の位置、道のりのはし2つ、区切る長さ)

    def grid(L, dz, mats, tint, uvw=None):
        """L=[(n,2)...] を順にはった帯"""
        nonlocal n0
        n = len(L[0])
        for q, d in zip(L, dz):
            V.append(np.column_stack([q, np.broadcast_to(d, (n,))]))
        a = np.arange(n - 1)
        for i, mat in enumerate(mats):
            if mat is None:
                continue
            o = n0 + i * n
            F = np.stack([o + a, o + a + 1, o + n + a + 1, o + n + a], 1)
            if uvw is None:
                uv = None
            else:
                s, w = uvw
                uv = np.stack([np.stack([s[a], np.full(n - 1, w[i])], 1), np.stack([s[a + 1], np.full(n - 1, w[i])], 1),
                               np.stack([s[a + 1], np.full(n - 1, w[i + 1])], 1), np.stack([s[a], np.full(n - 1, w[i + 1])], 1)], 1)
            A[mat].append((F, tint, uv))
        n0 += n * len(L)

    for b, seg in zip(blocks, spans):
        if b.use == "rail":
            continue
        k = len(b.P)
        r = tm.rng_at(b.c, 2)
        hill = seg < FLAT
        t0 = r.uniform(.94, 1.05)
        bare = b.use in ("wood", "river")
        if not b.ok:                                      # 細くとがった切れはしは、舗装しておく
            if not bare:
                c = b.P.mean(0)
                for p, q in zip(b.P, np.roll(b.P, -1, 0)):
                    L = p + (q - p) * np.linspace(0, 1, max(2, int(math.ceil(math.dist(p, q) / seg)) + 1))[:, None]
                    f = np.linspace(1, 0, max(2, int(np.linalg.norm(L - c, axis=1).max() / seg) + 1))
                    grid([c + (L - c) * g for g in f], .02 * (1 - f), ["asphalt"] * (len(f) - 1), t0)
            continue
        R = np.minimum(b.R, np.maximum(b.W - .2, 0))
        mid = tm.inset(b.P, b.W - R)
        high = [bool(w > 0 and m and tm.MAIN[m][2]) and b.lot != "school" for w, m in zip(b.W, b.main)]       # 段のある歩道の辺
        top = CURB if any(high) and not b.lot else SLAB   # 敷地の高さ
        for i in range(k):                                # 歩道がとぎれる角の、段の側面
            if high[i] != high[i - 1]:
                q = np.array([mid[i], b.Q[i]])
                grid([q, q], (CURB, -.06), ["curb"], t0, (np.array([0, math.dist(*q)]), (0, .2)))
        for i in range(k):
            j = (i + 1) % k
            if b.W[i] <= 0:
                continue
            main = b.main[i]
            if bare and not main or b.lot == "school" and main:      # 学校の前の道は campus.py が作る
                continue
            if bare:                                      # 林の間の道の、わき道と出会う角
                for p, q, v, o, g in ((b.P[i], b.Q[i], b.P[i - 1], i - 1, -1), (b.P[j], b.Q[j], b.P[(j + 1) % k], j, 1)):
                    if b.W[o] > 0 and not b.main[o]:
                        d = unit(v - p)
                        grid([np.array([p, p + d * ((q - p) @ d + 1.5)])[::g], np.array([q, q + d * 1.5])[::g]], (0, 0), ["asphalt"], t0)
            L = math.dist(b.P[i], b.P[j])
            n = max(2, int(math.ceil(L / seg)) + 1)
            t = np.linspace(0, 1, n)[:, None]
            lerp = lambda q: q[i] + (q[j] - q[i]) * t
            a, c, e = lerp(b.P), lerp(mid), lerp(b.Q)
            s = t[:, 0] * L
            if main and tm.MAIN[main][2]:
                d = unit(np.roll(b.P, -1, 0) - b.P)[i]
                nn = np.array([-d[1], d[0]])
                grid([a, c, c, c + nn * .16, e], (0, 0, CURB, CURB, CURB), ["asphalt", "curb", "curb", "walk"], t0, (s, (0, 0, .15, .31, b.R[i])))
            else:
                grid([a, c, e, e], (0, .0, .02, top), ["asphalt", "gutter", "curb"], t0, (s, (0, 0, .42, .5)))
            # 白線。交差点の中は引かない
            half = b.W[i] - R[i]
            d = (b.P[j] - b.P[i]) / L
            p, q = unit(b.P[i] - b.P[i - 1]), unit(b.P[(j + 1) % k] - b.P[j])
            u0 = b.W[i - 1] / max(abs(p[0] * d[1] - p[1] * d[0]), .35) + .8
            u1 = L - b.W[j] / max(abs(q[0] * d[1] - q[1] * d[0]), .35) - .8
            if u1 - u0 < 4:
                continue
            nn = np.array([-d[1], d[0]])
            n = max(2, int(math.ceil((u1 - u0) / seg)) + 1)
            u = np.linspace(u0, u1, n)[:, None]
            o = b.P[i] + d * u
            if half > 2.2:                                # 路側の線
                q = half - (.55 if main and half > 3 else .30)
                grid([o + nn * (q - .06), o + nn * (q + .06)], (.012, .012), ["line"], 1.0)
            if main and half > 3:                         # 中央の線は、道の両がわの分をつないで、あとで引く
                e = d if d[0] > 1e-9 or abs(d[0]) <= 1e-9 and d[1] > 0 else -d
                axis.setdefault(main, []).append((*e, e[0] * o[0, 1] - e[1] * o[0, 0], *sorted((o[0] @ e, o[-1] @ e)), seg))
        if bare or b.lot:
            continue
        # 敷地の地面
        mat = {"field": "land", "city": "asphalt"}.get(b.use, "lot" if r.random() < .6 else "yard")
        tone = 1.0 if b.use == "field" else r.uniform(.9, 1.06)
        ring = []
        for i in range(k):
            n = max(1, int(math.ceil(math.dist(b.Q[i], b.Q[(i + 1) % k]) / (seg if hill else 60.0))))
            ring.append(b.Q[i] + (b.Q[(i + 1) % k] - b.Q[i]) * (np.arange(n) / n)[:, None])
        ring = np.vstack(ring)
        ring = np.vstack([ring, ring[:1]])
        c = b.Q.mean(0)
        fr = np.linspace(1, 0, max(4, int(np.linalg.norm(ring - c, axis=1).max() / seg / 1.5) + 1)) if hill else (1, 0)
        grid([c + (ring - c) * f for f in fr], [top] * len(fr), [mat] * (len(fr) - 1), tone)
    for main, q in axis.items():                          # 中央の線。同じ直線の上の分を1本につなぐ
        q = np.array(q)
        left = np.ones(len(q), bool)
        while left.any():
            i = int(np.argmax(left))
            same = left & (np.abs(q[:, :2] - q[i, :2]).sum(1) < 1e-5) & (np.abs(q[:, 2] - q[i, 2]) < .05)
            left &= ~same
            runs = []
            for _, _, _, a, b, seg in sorted(q[same].tolist(), key=lambda g: g[3]):
                if runs and a < runs[-1][1] + .5:
                    runs[-1][1:] = max(runs[-1][1], b), min(runs[-1][2], seg)
                else:
                    runs.append([a, b, seg])
            d = q[i, :2]
            nn = np.array([-d[1], d[0]])
            for a, b, seg in runs:
                wide = tm.MAIN[main][1] > 6.5             # 広い道は1本の線、せまい道は5 m おきの点線
                for a, b in ((a, b),) if wide else [(v, v + 5) for v in np.arange(math.ceil(a / 10) * 10, b - 5, 10)]:
                    o = nn * q[i, 2] + d * np.linspace(a, b, max(2, int(math.ceil((b - a) / seg)) + 1))[:, None]
                    grid([o - nn * .075, o + nn * .075], (.012, .012), ["line_orange" if main == "R2" else "line"], 1.0)
    if not V:
        return
    V = np.vstack(V)
    Z = tm.height(V[:, 0], V[:, 1]) + V[:, 2]
    V = np.column_stack([V[:, :2], Z])
    for i, group in enumerate((("asphalt",), ("walk", "gutter", "curb"), ("lot", "yard", "land"), ("line", "line_orange"))):
        got = [(k, x) for k in group for x in A[k]]
        if not got:
            continue
        used = np.unique(np.concatenate([x[0].ravel() for _, x in got]))
        n = np.full(len(V), -1)
        n[used] = np.arange(len(used))
        m = Mesh(5)
        base = None
        for k in group:
            if not A[k]:
                continue
            F = n[np.vstack([x[0] for x in A[k]])]
            tint = np.concatenate([np.full(len(x[0]), x[1]) for x in A[k]])
            uv = None if k.startswith("line") else np.concatenate([np.zeros((len(x[0]), 4, 2)) if x[2] is None else x[2] for x in A[k]])
            if base is None:
                m.add(V[used], F, T[k], tint, uv=uv)
                base = True
            else:
                m.F.append((F, m.mi(T[k]), np.repeat(tint[:, None], 3, 1), False, uv))
        m.to_object("Town_" + ("Asphalt", "Sidewalks", "Blocks", "Road_Lines")[i], coll)


def verge(T, M, blocks, coll, tab):
    """町のはしの、道と野山のさかい目：道のふちから地形の下へもぐる、細い土手"""
    A, B, N, O, H = [], [], [], [], []                    # 線分の両はし、それぞれの外向き、縁の高さ
    for b in blocks:
        if not b.ok or b.use == "rail":
            continue
        bare, ends = b.use in ("wood", "river"), {}
        for i in range(len(b.P)):
            j = (i + 1) % len(b.P)
            if b.W[i] <= 0 or bare != bool(b.main[i]):
                continue
            p, q = (b.Q[i], b.Q[j]) if bare else (b.P[i], b.P[j])
            L = math.dist(p, q)
            if L < .5:
                continue
            n = max(1, int(round(L / 9)))
            t = np.linspace(0, 1, n + 1)[:, None]
            c = p + (q - p) * t
            d = (q - p) / L
            o = np.array([-d[1], d[0]]) * (1 if bare else -1)
            if not bare:
                m = (c[:-1] + c[1:]) / 2 + o * 4.5
                k = ~near_cover(tab, m[:, 0], m[:, 1], 0.0)
            else:
                k = np.ones(n, bool)
            A.append(c[:-1][k])
            B.append(c[1:][k])
            N.append(np.repeat(o[None], k.sum(), 0))
            O.append(N[-1])
            H.append(np.full(k.sum(), CURB if bare else 0.0))
            ends[i] = k[0], k[-1], o
        for i, (first, _, o) in ends.items() if not bare else ():      # 出っぱった角は、おうぎ形でうめる
            _, last, q = ends.get((i - 1) % len(b.P), (0, 0, o))
            g = math.atan2(q[0] * o[1] - q[1] * o[0], q @ o)
            if first and last and g > .05:
                f = math.atan2(q[1], q[0]) + np.linspace(0, g, 2 + int(g / .5))
                f = np.stack([np.cos(f), np.sin(f)], 1)
                m = b.P[i] + unit(f[:-1] + f[1:]) * 4.5
                k = ~near_cover(tab, m[:, 0], m[:, 1], 0.0)
                A.append(np.repeat(b.P[i][None], k.sum(), 0))
                B.append(A[-1])
                N.append(f[:-1][k])
                O.append(f[1:][k])
                H.append(np.zeros(k.sum()))
    if not A or not sum(map(len, A)):
        return
    A, B, N, O, H = np.vstack(A), np.vstack(B), np.vstack(N), np.vstack(O), np.concatenate(H)
    off, z = np.array([-.05, .5, 2.5, 6.0, 10.0]), np.array([-.02, -.06, -.14, -.65, -3.0])
    P = np.stack([np.stack([Q + n * o for o in off], 1) for Q, n in ((A, N), (B, O))], 1)    # (n, 2, 5, 2)
    P[:, :, 0] = np.where((A == B).all(1)[:, None, None], P[:, :, 0].mean(1, keepdims=True), P[:, :, 0])
    Z = tm.height(P[..., 0], P[..., 1]) + z + H[:, None, None] * (off < 1)
    V = np.concatenate([P, Z[..., None]], -1).reshape(-1, 3)
    n = len(A)
    e = (np.arange(n)[:, None] * 10 + np.arange(4)[None]).ravel()
    F = np.stack([e, e + 1, e + 6, e + 5], 1)
    a, b = V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]
    down = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0] < 0      # 面は上を向ける
    F[down] = F[down][:, ::-1]
    far = np.hypot(*(V[F].mean(1)[:, :2]).T) > 900
    m = Mesh(6)
    for mat, k in ((T["land"], far), (M["soil_dry"], ~far)):
        if k.any():
            u, i = np.unique(F[k], return_inverse=True)
            m.add(V[u], i.reshape(-1, 4), mat, np.zeros(3), smooth=False)
    m.to_object("Town_Verge", coll)


# ------------------------------------------------------------------ 敷地
def lots(b, r, front, depth, both=True, edges=None):
    """街区の長い辺にそって敷地を並べる。[(x, y, 向き, 間口, 奥行き)] と、その敷地が面する道"""
    Q = b.Q
    e = np.roll(Q, -1, 0) - Q
    l = np.linalg.norm(e, axis=1)
    out = []
    order = np.argsort(-l) if edges is None else edges
    done = []
    for i in order[: 2 if both and edges is None else None]:
        if l[i] < front * .8:
            continue
        t = e[i] / l[i]
        n = np.array([-t[1], t[0]])
        w = float(((Q - Q[i]) @ n).max())
        if done and edges is None and w <= depth * 1.45:   # うすい街区は、片側だけに並べる
            break
        d = min(depth * 1.12, w / 2 if both and w > depth * 1.45 else w - .3)
        if d < depth * .62:
            continue
        m = max(1, int(round(l[i] / front)))
        f = np.clip(r.normal(1, .11, m), .8, 1.25)
        f = f / f.sum() * l[i]
        u = np.r_[0, np.cumsum(f)]
        for a, g in zip(u[:-1], f):
            c = [Q[i] + t * (a + .1) + n * .02, Q[i] + t * (a + g - .1) + n * .02, Q[i] + t * (a + g - .1) + n * (d - .1), Q[i] + t * (a + .1) + n * (d - .1)]
            if not np.all(tm.within(Q, np.array(c), -.15)):
                continue
            c = np.array(c)
            if any(tm._overlap(c, q) for q in done if q is not None and np.linalg.norm(q.mean(0) - c.mean(0)) < 40) if len(order) > 2 and not both else False:
                continue
            p = Q[i] + t * (a + g / 2)
            out.append((p[0], p[1], math.atan2(t[1], t[0]), g, d, b.main[i] or ""))
            done.append(c)
    return out


def lot_height(A):
    """敷地の高さと、敷地の中の高低差。高さは、四すみと辺の真ん中のうち、いちばん高い地面に合わせる"""
    c, s = np.cos(A[:, 2]), np.sin(A[:, 2])
    z = []
    for a, b in ((-.5, 0), (0, 0), (.5, 0), (-.5, .5), (.5, .5), (-.5, 1), (0, 1), (.5, 1), (0, .5)):
        x, y = a * A[:, 3], b * A[:, 4]
        z.append(tm.height(A[:, 0] + x * c - y * s, A[:, 1] + x * s + y * c))
    return np.max(z, 0) + .17, np.ptp(z, axis=0)


# ------------------------------------------------------------------ 原型
def prototypes(T, M, draft=False):
    """家・ビル・木などの原型をまとめて作る"""
    K = Kit("Town_Homes")
    for i, (k, s) in enumerate(homes.HOUSES):
        K.add("house_%s_%d" % (k, s), lambda m, k=k: homes.house(m, T, M, k), 100 + i)
    for i, (f, n, st, w) in enumerate(((3, 3, "panel", "conc_white"), (4, 3, "alu", "tile"), (3, 3, "alu_dark", "stucco"))):
        K.add("small_flats_%d" % i, lambda m, a=(f, n), st=st, w=w: homes.flats(m, T, *a, style=st, wall=w), 160 + i)
    for i, (f, n, st, w) in enumerate(((4, 5, "panel", "conc_white"), (5, 5, "panel", "conc_white"), (3, 5, "alu", "stucco"), (7, 5, "panel", "tile"))):
        K.add("flats_%d" % i, lambda m, a=(f, n), st=st, w=w: homes.flats(m, T, *a, style=st, wall=w), 170 + i)
    K.add("old_flats", lambda m: homes.old_flats(m, T, M), 180)
    for i in range(10):
        K.add("shop_%d" % i, lambda m, i=i: homes.shop(m, T, M, 2 + (i % 5 == 1) + (i % 4 == 3)), 190 + i)
    face = ("fac_punch", "fac_tile", "fac_flat", "fac_band", "fac_punch", "fac_tile", "fac_flat", "fac_band", "fac_glass", "fac_punch", "fac_flat", "fac_tile", "fac_band")
    crowns = {3: ("#C8342E", "三咲銀行"), 7: ("#2C5FA8", "社木電機"), 4: ("#E9E6DD", "ホテル やしろぎ")}
    for i, (f, n) in enumerate(zip(face, FLOORS)):
        K.add("tower_%d" % i, lambda m, f=f, n=n, i=i: homes.tower(m, T, 17 + i * 1.7 % 5, 15 + i * 2.3 % 7, n, f, step=i % 5 == 3, crown=crowns.get(i)), 210 + i)
    for i, (f, n) in enumerate((("fac_glass", 19), ("fac_band", 16), ("fac_flat", 18), ("fac_punch", 15))):
        K.add("high_%d" % i, lambda m, f=f, n=n: homes.tower(m, T, 20, 18, n, f), 230 + i)
    K.add("parking", lambda m: parking(m, T), 240)
    K.add("vacant", lambda m: vacant(m, T, M), 241)
    K.add("garden", lambda m: garden(m, T, M), 242)
    G = Kit("Town_Greens")                                # 木
    s = 1.35 if draft else 1.0
    n = lambda a: int(a / s ** 2)
    for key, H, R, tr, lv, sz, pal, seed in (("oak", 7.0, 2.5, .28, 5200, .26, "leaf_deep", 301), ("camphor", 8.0, 3.2, .24, 6500, .28, "leaf_green", 302), ("keyaki", 9.0, 3.2, .34, 5200, .27, "leaf_ochre", 303),
                                             ("maple", 5.5, 2.1, .26, 4200, .22, "leaf_orange", 304), ("ginkgo", 9.0, 2.2, .24, 4600, .25, "leaf_autumn", 305), ("shii", 6.5, 2.4, .2, 5200, .25, "leaf_olive", 306)):
        G.mesh(key, broadleaf(M, "Town_Tree_" + key, seed, H, R, tr, n(lv), sz * s, pal, 60, tr=.02 * H, top=.45, tone=.58))
    G.mesh("cedar", conifer(M, "Town_Tree_cedar", 307, 12.0, 2.4, n(5200), .62 * s))
    for i, (pals, seed) in enumerate(((("deep", "olive", "green"), 311), (("deep", "conifer", "olive"), 312), (("ochre", "olive", "rust"), 313), (("olive", "gold", "deep"), 314), (("ochre", "violet", "deep"), 315))):
        G.mesh("clump_%d" % i, clump(M, "Town_Clump_%d" % i, seed, pals, draft))
    return K, G


def clump(M, name, seed, pals, draft):
    """林のかたまり（約 26 m 四方、高さ 9〜14 m）。遠くから見る山に敷きつめる"""
    from .plants import puffs
    m = Mesh(seed)
    r = m.rng
    n = 15
    for i in range(n):
        a, q = i * 2.4, 13.0 * math.sqrt((i + .5) / n)
        x, y = q * math.cos(a) + r.normal(0, .6), q * math.sin(a) + r.normal(0, .6)
        H, R = r.uniform(8, 13.5), r.uniform(2.6, 3.9)
        pal = pals[int(r.choice(3, p=(.5, .3, .2)))]
        cc, cr = np.array([x, y, H * .60]), np.array([R, R, H * .40])
        k = 9
        d = unit(r.normal(size=(k, 3)))
        puffs(m, M["leaf_" + pal], cc + d * cr * .58, R * r.uniform(.42, .62, k), 24 if draft else 44, 1.15 if draft else .86, crown=(cc, cr * 1.08), noise=.12)
        m.tube([(x, y, -2), (x, y, H * .5)], [.22, .12], M["bark_dark"], 5, caps=False)
    return m.to_mesh(name)


def parking(m, T):
    """月極駐車場"""
    from .townkit import CARS, car
    homes.pad(m, T, "asphalt", side="retain")
    r = m.rng
    for i in range(5):
        x = -6 + .4 + i * 2.8
        m.box((x - .05, 9.4, 0), (x + .05, 14.4, .01), T["line"])
        if i < 4 and r.random() < .8:
            k, c = CARS[r.integers(0, len(CARS))]
            car(m, T, k, srgb(c), (x + 1.4, 12.0, 0), 0 if r.random() < .5 else math.pi)
    for i in range(2):
        k, c = CARS[r.integers(0, len(CARS))]
        car(m, T, k, srgb(c), (-3.4 + 5 * i, 4.2, 0), math.pi / 2)
    homes.fence_bar(m, T, (-5.95, 14.9), (5.95, 14.9), 1.2, "alu")
    m.box((-5.6, .3, 0), (-5.5, .4, 1.9), T["steel"])
    m.box((-5.95, .28, 1.2), (-5.15, .33, 1.9), T["paint"], (.92, .92, .9))
    m.text("月極", (-5.55, .27, 1.55), (1, 0, 0), (0, 0, 1), .26, T["paint"], (.1, .2, .5), align=.5)
    m.text("駐車場", (-5.55, .27, 1.28), (1, 0, 0), (0, 0, 1), .22, T["paint"], (.7, .1, .1), align=.5)


def vacant(m, T, M):
    """空き地。枯れ草"""
    from .plants import grass_blades
    homes.pad(m, T, "yard", side="retain")
    r = m.rng
    n = 1500
    P = np.column_stack([r.uniform(-5.8, 5.8, n), r.uniform(.3, 14.7, n), np.zeros(n)])
    grass_blades(m, M["leaf_dry"], P, r.uniform(.2, .75, n), .05, .5, (.2, 1.0), seg=2)
    for _ in range(5):
        m.bush((r.uniform(-5, 5), r.uniform(8, 14), .5), r.uniform(.5, 1.0), M["leaf_olive"], 120, .18, core=T["green"])
    for x in (-5.9, 5.9):
        homes.fence_cb(m, T, (x, .2), (x, 14.9), 1.2)


def garden(m, T, M):
    """小さな緑地・畑"""
    homes.pad(m, T, "yard", side="retain")
    for i in range(7):
        y = 1.5 + i * 1.9
        m.box((-5.2, y - .35, 0), (3.2, y + .35, .16), T["yard"], .8, bevel=.1)
        for x in np.arange(-5, 3.1, .42):
            m.bush((x, y, .26), .22, M["leaf_bush" if i % 3 else "leaf_green"], 9, .16)
    for y in (3, 7, 11):
        m.bush((4.8, y, 1.4), 1.2, M["leaf_deep"], 260, .2, .5, 1.2, T["green"])


# ------------------------------------------------------------------ 街並み
FLOORS = (6, 7, 9, 8, 10, 5, 12, 12, 11, 4, 7, 9, 6)      # ビルの原型の階数


def assign(blocks, K):
    """街区ごとに、敷地と建物の種類を決める。[(x, y, 向き, 間口, 奥行き, 番号, 標準の間口, 標準の奥行き)]"""
    hs = K.family("house_")
    ph = np.array([1.0 if k[0] in ("hip", "kawara", "gable") else .6 for k in homes.HOUSES])
    ph /= ph.sum()
    tw, hi, sh, sf, fl = K.family("tower_"), K.family("high_"), K.family("shop_"), K.family("small_flats"), K.family("flats_")
    out = []

    def put(L, idx, w, d):
        out.append((*L[:5], idx, w, d))

    center = tm.PLACES["station"]
    for b in blocks:
        if not b.ok or b.lot or b.use in ("wood", "river", "rail"):
            continue
        r = tm.rng_at(b.c)
        q = r.random()
        if b.use == "field":
            if q < .30:
                for L in lots(b, r, 12.2, 15.0)[::2]:
                    put(L, r.choice(hs, p=ph), 12, 15)
        elif b.use == "city":                             # ビル街。駅と繁華街に近いほど高く、はしは低い
            d = min(np.hypot(*((b.c - center) / (1500, 1300))), .30 + np.hypot(*((b.c - tm.PLACES["main"]) / (1300, 1000))))
            if d > .5 and q < .06:
                b.use = "green"
                continue
            p = np.exp(-((np.array(FLOORS) - np.interp(d, [0, .45, .9, 1.3], [10.5, 9.0, 6.5, 4.5])) / 2.3) ** 2)
            for L in lots(b, r, 24.0, 27.0):
                u = r.random()
                if u < .05:
                    put(L, K["parking"], 12, 15)
                elif u < .05 + .22 * smooth(.95, .15, d):
                    put(L, r.choice(hi), 24, 27)
                elif u < .05 + .30 * smooth(.6, 1.1, d):
                    put(L, r.choice(sf), 24, 18)
                else:
                    put(L, r.choice(tw, p=p / p.sum()), 24, 27)
        elif b.use == "shop":
            l = np.linalg.norm(np.roll(b.Q, -1, 0) - b.Q, axis=1)
            e = [i for i in np.argsort(-l)[:3] if b.main[i]]
            got = lots(b, r, 8.5, 15.0, both=True, edges=e) if e else []
            for L in got:
                put(L, r.choice(sh), 8.4, 15)
            rest = [i for i in np.argsort(-l)[:2] if i not in e]
            for L in lots(b, r, 11.5, 15.0, both=True, edges=rest) if rest else []:
                u = r.random()
                put(L, r.choice(sh) if u < .25 else r.choice(sf) if u < .33 else r.choice(hs, p=ph), 8.4 if u < .25 else 24 if u < .33 else 12, 18 if .25 <= u < .33 else 15)
        else:
            if q < .055:                                  # 団地・マンション
                for L in lots(b, r, 36.0, 18.0):
                    put(L, r.choice(fl), 36, 18)
                continue
            if q < .075:
                b.use = "green"                           # 小さな公園・社の森
                continue
            row = lots(b, r, 12.2, 15.0)
            if not row:                                   # 家を建てるには細い所は、木を植える
                b.use = "green"
            for L in row:
                u = r.random()
                if u < .022:
                    put(L, K["parking"], 12, 15)
                elif u < .040:
                    put(L, K["vacant"], 12, 15)
                elif u < .055:
                    put(L, K["garden"], 12, 15)
                elif u < .075:
                    put(L, K["old_flats"], 18, 15)
                elif u < .10:
                    put(L, r.choice(sf), 24, 18)
                else:
                    put(L, r.choice(hs, p=ph), 12, 15)
    return np.array(out, float).reshape(-1, 8)


def town(T, blocks, K, coll, avoid=None):
    A = assign(blocks, K)
    if avoid is not None:
        A = A[~avoid(A[:, 0], A[:, 1])]
    z, drop = lot_height(A)
    A, z = A[drop < 6.0], z[drop < 6.0]                   # がけには建てない
    flip = np.where(tm.dice(A[:, 0], A[:, 1], 1) < .5, -1.0, 1.0)
    text = np.isin(A[:, 5], np.r_[K.family("shop_"), K.family("tower_"), K.family("high_"), K["parking"]])      # 文字のある物は裏返さない
    flip[text] = 1
    S = np.column_stack([A[:, 3] / A[:, 6] * flip, A[:, 4] / A[:, 7], np.ones(len(A))])
    strew("Town_Buildings", coll, K.c, np.column_stack([A[:, :2], z]), A[:, 5], A[:, 2], S, .35)
    return A


def trees(blocks, A, G, coll, clear=None):
    """庭や道ばたの木、公園の木、山の林"""
    P, I, H = [], [], []
    ids = np.array([G[k] for k in ("oak", "camphor", "keyaki", "maple", "ginkgo", "shii", "cedar")])
    tall = np.array([7, 8, 9, 5.5, 9, 6.5, 12.0])
    A = A[tm.dice(A[:, 0], A[:, 1], 2) < .22]             # 庭木
    dice = lambda k: tm.dice(A[:, 0], A[:, 1], k)
    c, s = np.cos(A[:, 2]), np.sin(A[:, 2])
    x, y = (dice(3) - .5) * .84 * A[:, 3], np.where(dice(4) < .6, .92, .1) * A[:, 4]
    P.append(np.column_stack([A[:, 0] + x * c - y * s, A[:, 1] + x * s + y * c]))
    I.append(np.searchsorted(np.cumsum((.28, .16, .10, .16, .04, .22)), dice(5)))
    H.append(2.6 + 3.0 * dice(6))
    for b in blocks:                                      # 緑地と、町はずれ
        r = tm.rng_at(b.c, 1)
        if b.use == "green" or (b.use == "field" and r.random() < .3):
            n = max(3, int(tm.area(b.Q) / (70 if b.use == "green" else 260)))
            lo, hi = b.Q.min(0), b.Q.max(0)
            thin = tm.area(b.Q) / np.prod(hi - lo)        # 細長い土地は、多めに打って中の点だけ残す
            p = r.uniform(lo, hi, (n * 2 if thin > .35 else int(3 * n / thin), 2))
            p = p[tm.within(b.Q, p, 1.2)][:n]
            P.append(p)
            I.append(r.choice(7, len(p), p=(.26, .24, .14, .10, .06, .12, .08)))
            H.append(r.uniform(5, 10.5, len(p)))
    P, I, H = np.vstack(P), np.concatenate(I), np.concatenate(H)
    if clear is not None:
        k = ~clear(P[:, 0], P[:, 1])
        P, I, H = P[k], I[k], H[k]
    z = tm.height(P[:, 0], P[:, 1]) + .1
    s = H / tall[I]
    strew("Town_Trees", coll, G.c, np.column_stack([P, z]), ids[I], 6.28 * tm.dice(P[:, 0], P[:, 1], 7), np.column_stack([s * 1.1, s * 1.1, s]), .25)


def woods(M, G, coll, tab, clear=None, draft=False, focus=None):
    """山と林。木のかたまりを、町でも畑でもない斜面に敷きつめる"""
    step = 27.0 if draft else 21.0
    ax, ay = np.arange(-4200, 9300, step), np.arange(-5200, 3900, step)
    if focus:
        ax, ay = (a[np.abs(a - c) < focus[2]] for a, c in zip((ax, ay), focus))
    X, Y = (q.ravel() for q in np.meshgrid(ax, ay))
    X, Y = X + (tm.dice(X, Y, 1) - .5) * .84 * step, Y + (tm.dice(X, Y, 2) - .5) * .84 * step
    Z = tm.height(X, Y)
    e = 9.0
    slope = np.hypot(tm.height(X + e, Y) - Z, tm.height(X, Y + e) - Z) / e
    n = tm.noise(X, Y, 240, 41) + .6 * tm.noise(X, Y, 90, 42)
    px, py = tm.GATE_PX[0] + X / tm.S, tm.GATE_PX[1] - Y / tm.S
    north = np.interp(px, tm.EDGE[:, 0], tm.EDGE[:, 1]) - py          # 町の北のはしからの距離（画素）
    want = smooth(.05, .16, slope) + smooth(-4, 26, north) + .5 * smooth(1880, 1990, px) + .45 * n - .25 * smooth(-3600, -4300, Y) + .7 * (1 - smooth(330, 620, np.hypot(X, Y)))      # 洋館の丘のすそは、どこも林
    river = np.abs(Y - np.interp(X, tm.RIVER[:, 0], tm.RIVER[:, 1]))
    keep = (want > .62) & ~is_covered(tab, X, Y, 9.0) & ~near_cover(tab, X, Y, 13.0) & (river > 62)
    if clear is not None:
        keep &= ~clear(X, Y, 17.0)                        # かたまりの半径の分だけ離す
    X, Y, Z = X[keep], Y[keep], Z[keep]
    dice = lambda k: tm.dice(X, Y, k)
    v = tm.noise(X, Y, 300, 43) + (dice(3) + dice(4) - 1) * .85
    I = np.where(v > .35, 2, np.where(v < -.45, 1, np.where(dice(5) < .5, 0, 3)))
    I = np.where((v > .75), 4, I)
    ids = np.array([G["clump_%d" % i] for i in range(5)])
    k = (.85 + .40 * dice(6)) * step / 21.0
    strew("Town_Woods", coll, G.c, np.column_stack([X, Y, Z - .8]), ids[I], 6.28 * dice(7), np.column_stack([k, k, k * (.8 + .35 * dice(8))]), .2)
    return len(X)


def roadside(G, coll, clear):
    """林の中の道ばたの木。林のかたまりは道から離してあるので、その間を1本ずつの木で埋める（坂道は hillside.wayside）"""
    P, r = [], np.random.default_rng(77)
    for line, half in [(np.asarray(q, float), h) for n, (q, h, _) in tm.TRAILS.items() if n != "amusement"]:
        d = np.linalg.norm(np.diff(line, axis=0), axis=1)
        s = np.r_[0, np.cumsum(d)]
        t = r.uniform(0, s[-1], int(.6 * s[-1] * 1.5))
        i = np.clip(np.searchsorted(s, t) - 1, 0, len(d) - 1)
        e = (line[i + 1] - line[i]) / d[i][:, None]
        o = (half + 2.0 + 18.0 * r.random(len(t))) * r.choice((-1, 1), len(t))
        p = line[i] + e * (t - s[i])[:, None] + np.stack([-e[:, 1], e[:, 0]], 1) * o[:, None]
        p = p[~clear(p[:, 0], p[:, 1], 1.0)]
        got = []
        for q in p:                                       # 近すぎる木をはぶく
            if not got or np.min(np.hypot(*(np.array(got) - q).T)) > 3.6:
                got.append(q)
        P += got
    P = np.array(P)
    keys, tall = ("oak", "camphor", "keyaki", "maple", "shii", "cedar"), np.array([7, 8, 9, 5.5, 6.5, 12.0])
    I, H = r.choice(6, len(P), p=(.24, .20, .20, .10, .16, .10)), r.uniform(6.5, 11.0, len(P))
    z = H / tall[I]
    strew("Town_Roadside_Trees", coll, G.c, np.column_stack([P, tm.height(*P.T) - .12]), np.array([G[k] for k in keys])[I], r.uniform(0, 6.28, len(P)), np.column_stack([z, z, z]), .25)


def near_cover(tab, x, y, reach):
    """街区のすぐそばか"""
    g, lo, step = tab
    hit = np.zeros(np.shape(x), bool)
    for dx in (-reach, 0, reach):
        for dy in (-reach, 0, reach):
            i, j = np.rint((x + dx - lo[0]) / step).astype(int), np.rint((y + dy - lo[1]) / step).astype(int)
            q = (i >= 0) & (j >= 0) & (i < g.shape[0]) & (j < g.shape[1])
            hit |= q & g[np.clip(i, 0, g.shape[0] - 1), np.clip(j, 0, g.shape[1] - 1)]
    return hit


# ------------------------------------------------------------------ 電柱
def poles(T, blocks, coll, skip=None):
    """細い道の片側に電柱を並べ、電線でつなぐ"""
    K = Kit("Town_Poles")
    for i in range(4):
        K.add("pole_%d" % i, lambda m, i=i: pole(m, T, 0, 0, 0, 11.5, 2, i != 3, 0.0, i % 2 == 0), 260 + i)
    K.add("span", lambda m: span(m, T, (0, 0, 0), (1, 0, 0), math.pi / 2, math.pi / 2, sag=.55), 265)
    P, R, W = [], [], []
    for b in blocks:
        if not b.ok or b.lot or b.use not in ("house", "shop", "field", "green"):
            continue
        k = len(b.Q)
        for i in range(k):
            a, c = b.Q[i], b.Q[(i + 1) % k]
            L = math.dist(a, c)
            t = (c - a) / L
            if L < 24 or t[0] * .8 + t[1] < 0 or (b.main[i] and tm.MAIN[b.main[i]][2]):
                continue                                  # 向かい合う2つの街区のうち、片方だけに立てる
            n = max(1, int(round(L / 30)))
            o = np.array([t[1], -t[0]]) * .28
            q = [a + t * (1.0 + (L - 2.0) * j / n) + o for j in range(n + 1)]
            P += q
            R += [math.atan2(t[1], t[0]) + math.pi / 2] * len(q)
            W += list(zip(q[:-1], q[1:]))
    if not P:
        return
    P, R = np.array(P), np.array(R)
    a, c = np.array([w[0] for w in W]), np.array([w[1] for w in W])
    if skip is not None:
        k = ~skip(P[:, 0], P[:, 1])
        P, R = P[k], R[k]
        k = ~(skip(a[:, 0], a[:, 1]) | skip(c[:, 0], c[:, 1]))
        a, c = a[k], c[k]
    z = tm.height(P[:, 0], P[:, 1])
    strew("Town_Pole_Rows", coll, K.c, np.column_stack([P, z]), (4 * tm.dice(P[:, 0], P[:, 1])).astype(int), R, 1.0, .3)
    za, zc = tm.height(a[:, 0], a[:, 1]), tm.height(c[:, 0], c[:, 1])
    d = c - a
    L = np.hypot(d[:, 0], d[:, 1])
    rot = np.column_stack([np.zeros(len(a)), -np.arctan2(zc - za, L), np.arctan2(d[:, 1], d[:, 0])])
    strew("Town_Wires", coll, K.c, np.column_stack([a, za]), K["span"], rot, np.column_stack([np.hypot(L, zc - za), np.ones(len(a)), np.ones(len(a))]), .3)


# ------------------------------------------------------------------ 川と線路
def river(T, coll):
    m = Mesh(7)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(tm.RIVER, axis=0), axis=1))]
    t = np.arange(0, s[-1], 40.0)
    p = np.stack([np.interp(t, s, tm.RIVER[:, i]) for i in (0, 1)], 1)
    k = np.hanning(9)
    p[4:-4] = np.stack([np.convolve(p[:, i], k / k.sum(), "valid") for i in (0, 1)], 1)
    d = unit(np.gradient(p, axis=0))
    n = np.stack([-d[:, 1], d[:, 0]], 1)
    z = float(tm.BASE + .0030 * (-3300 + 800) - 6.0 + 1.6)
    m.grid(np.stack([np.column_stack([p + n * w, np.full(len(p), z)]) for w in (44, 0, -44)], 1), T["water"])
    m.to_object("Town_River", coll)


def rails(T, coll):
    """線路：砂利・まくら木・2組のレール・架線柱"""
    a, b = tm.RAIL
    L = math.dist(a, b)
    d = (b - a) / L
    n = np.array([-d[1], d[0]])
    s = np.arange(0, L, 25.0)
    p = a + d * s[:, None]
    # 線路の高さは、まわりの地面をならした値
    z = tm.height(p[:, 0], p[:, 1])
    k = np.hanning(41)
    z = np.convolve(np.pad(z, 20, mode="edge"), k / k.sum(), "valid") + .5
    m = Mesh(8)
    prof = [(-9.5, -1.6), (-5.6, -.05), (-5.2, .0), (5.2, .0), (5.6, -.05), (9.5, -1.6)]
    m.grid(np.stack([np.column_stack([p + n * w, z + h]) for w, h in prof[::-1]], 1), T["gravel"], .82)
    for c in (-2.0, 2.0):
        for w in (-.5335, .5335):
            q = [(.03, .12), (.03, .28), (-.03, .28), (-.03, .12)]
            m.grid(np.stack([np.column_stack([p + n * (c + w + u), z + h]) for u, h in q], 1), T["rust"], 1.1)
    m.to_object("Town_Railway", coll)
    K = Kit("Town_Rail_Parts")

    def tie(m):
        for c in (-2.0, 2.0):
            for i in range(20):
                m.box((i * .65 + .1, c - 1.05, .02), (i * .65 + .32, c + 1.05, .14), T["conc"], m.jitter(.08))

    def mast(m):
        for w in (-4.4, 4.4):
            m.tube([(0, w, -.4), (0, w, 7.4)], [.16, .13], T["pole"], 8)
        m.beam((0, -4.6, 7.0), (0, 4.6, 7.0), .12, .12, T["steel"])
        m.beam((0, -4.6, 6.4), (0, 4.6, 6.4), .08, .08, T["steel"])
        for w in np.linspace(-4.2, 4.2, 13):
            m.beam((0, w, 6.4), (0, w + .35, 7.0), .05, .05, T["steel"])
        for c in (-2.0, 2.0):
            m.rod((0, c, 5.3), (0, c, 6.4), .03, T["steel"], 5)
            for h in (5.1, 5.9):
                m.rod((0, c, h), (50, c, h - .0), .012, T["black"], 4)
    K.add("tie", tie)
    K.add("mast", mast)
    u = np.arange(0, L, 13.0)
    ang = math.atan2(d[1], d[0])
    strew("Town_Rail_Ties", coll, K.c, np.column_stack([a + d * u[:, None], np.interp(u, s, z)]), 0, ang, 1.0, .1)
    u = np.arange(0, L, 50.0)
    strew("Town_Rail_Masts", coll, K.c, np.column_stack([a + d * u[:, None], np.interp(u, s, z)]), 1, ang, 1.0, .3)
    return lambda x: np.interp((x - a[0]) / d[0], s, z)
