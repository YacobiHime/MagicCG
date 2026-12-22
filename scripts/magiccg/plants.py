# -*- coding: utf-8 -*-
"""木・茂み・草。

広葉樹は、樹冠を「葉のかたまり（房）」の集まりとして作る。房の外側・上側ほど明るい段の色を持たせ、
参考画像の、日向の黄緑と内側の暗がりの塗り分けを再現する。葉は1枚ずつ本物の面で、透過画像は使わない。
"""

import math

import bpy
import numpy as np

from .kit import Mesh, catmull, unit

LEAF_V = np.array([(0, 0, 0), (.30, .07, .46), (0, 0, 1.0), (-.30, .07, .46)])
LEAF_F = np.array([(0, 1, 2, 3)])


def sphere_dirs(r, n):
    return unit(r.normal(size=(n, 3)))


def leaf_quads(m, mat, pos, nrm, size, tone, droop=.35, shade_nrm=None, shape=LEAF_V):
    """葉を並べる。nrm=葉の向き、shade_nrm=陰影に使うなめらかな法線、tone=明るさの段(0〜1)"""
    r = m.rng
    n = len(pos)
    if n == 0:
        return
    d = r.normal(size=(n, 3)) - np.array([0, 0, droop])
    Z = unit(d - nrm * (d * nrm).sum(1, keepdims=True))
    X = np.cross(nrm, Z)
    # 表裏を外向きにそろえる
    m.stamp(shape, LEAF_F, pos - Z * np.reshape(size, (-1, 1)) * .5, X, nrm, Z, size, mat,
            np.stack([np.clip(tone, 0, 1), r.random(n), r.random(n)], 1), smooth=True,
            normals=nrm if shade_nrm is None else shade_nrm)


def puffs(m, mat, C, Rad, per, size, base=.5, lift=.30, crown=None, noise=.10, squash=.75, low=-.55):
    """葉の房をまとめて作る。C:(k,3) 中心  Rad:(k,) 半径  crown=(中心, 半径xyz) なら樹冠の外側ほど明るい"""
    r = m.rng
    C, Rad = np.asarray(C, float), np.asarray(Rad, float)
    k = len(C)
    cnt = np.maximum(3, (per * (Rad / Rad.mean()) ** 2).astype(int))
    i = np.repeat(np.arange(k), cnt)
    n = len(i)
    d = sphere_dirs(r, n)
    flip = d[:, 2] < low
    d[flip, 2] *= -1
    rad = Rad[i] * (1 - .42 * r.random(n) ** 2.2) * r.uniform(.9, 1.12, n)
    p = C[i] + d * rad[:, None] * np.array([1, 1, squash])
    t = base + lift * d[:, 2] + .55 * (rad / Rad[i] - .82) + r.normal(0, noise, n) + r.normal(0, .07, k)[i]
    N = d.copy()
    if crown is not None:
        cc, cr = np.asarray(crown[0], float), np.asarray(crown[1], float)
        q = (p - cc) / cr
        rho = np.linalg.norm(q, axis=1)
        t = t + .75 * (np.clip(rho, 0, 1.05) - .85) + .24 * q[:, 2]
        N = unit(d * .6 + unit(q / cr) * .55)
    t = np.where(r.random(n) < .05, t + .25, t)
    leaf_quads(m, mat, p, unit(N + r.normal(0, .42, (n, 3))), size * r.uniform(.65, 1.35, n), t,
               shade_nrm=unit(N + r.normal(0, .18, (n, 3))))


def sprays(m, mat, C, D, L, W, per, size, base=.5, crown=None, noise=.10, vary=.13, flat=.6, lift=.10, depth=.95):
    """枝先に沿って細長く散る葉の束。C:(k,3) 中心  D:(k,3) 枝の向き  L, W:(k,) 長さと太さ。
    束ごとに明るさを変え、日なたの葉と内側の暗がりがまだらに混ざるようにする"""
    r = m.rng
    C, D = np.asarray(C, float), unit(np.asarray(D, float))
    k = len(C)
    L, W = np.broadcast_to(L, (k,)), np.broadcast_to(W, (k,))
    w = L * W
    cnt = np.maximum(3, (per * w / w.mean()).astype(int))
    i = np.repeat(np.arange(k), cnt)
    n = len(i)
    t = r.uniform(-.5, .5, n)
    o = r.normal(size=(n, 3)) * np.array([1, 1, flat])
    o *= np.minimum(1, 2.0 / np.linalg.norm(o, axis=1))[:, None]
    p = C[i] + D[i] * (t * L[i])[:, None] + o * (W[i] * (1.15 - .7 * np.abs(t)))[:, None]
    p[:, 2] -= .25 * L[i] * np.maximum(t, 0) ** 2
    g = base + r.normal(0, vary, k)[i] + lift * o[:, 2] / flat + r.normal(0, noise, n)
    N = unit(o + D[i] * .4 + np.array([0, 0, .5]))
    if crown is not None:
        cc, cr = np.asarray(crown[0], float), np.asarray(crown[1], float)
        q = (p - cc) / cr
        rho = np.linalg.norm(q, axis=1)
        g = g + depth * (np.clip(rho, 0, 1.05) - .86) + .20 * q[:, 2]
        N = unit(N * .35 + unit(q / cr) * .8)
    leaf_quads(m, mat, p, unit(N + r.normal(0, .5, (n, 3))), size * r.uniform(.6, 1.35, n), g, shade_nrm=unit(N + r.normal(0, .25, (n, 3))))


def limb(m, mat, a, b, r0, r1, sag=.12, n=5, sides=6, tint=None):
    r = m.rng
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = np.linalg.norm(b - a)
    t = np.linspace(0, 1, n)[:, None]
    P = a + (b - a) * t + r.normal(0, sag * L * .28, (n, 3)) * np.sin(np.pi * t)
    P[:, 2] += (np.sin(np.pi * t) * sag * L * .5)[:, 0]
    P = catmull(P, 3)
    m.tube(P, np.linspace(r0, r1, len(P)), mat, sides, tint=tint, caps=False)
    return P


def broadleaf(M, name, seed, H=9.0, R=3.0, trunk=.35, leaves=26000, size=.13, pal="leaf_gold", n_spray=150, bark="bark",
              tr=None, stems=1, top=.42, tone=.5):
    """広葉樹。原点=根元。trunk=枝下の割合。top=上へ行くほどすぼまる強さ"""
    m = Mesh(seed)
    r = m.rng
    tr = tr or .02 * H + .05
    z0 = H * trunk
    cc = np.array([0, 0, (z0 + H) / 2])
    cr = np.array([R, R, (H - z0) / 2])
    d = sphere_dirs(r, n_spray)
    rho = r.uniform(.12, 1.0, n_spray) ** .55
    # 輪郭をなめらかな球にしない：方向ごとに張り出しを変える
    az = np.arctan2(d[:, 1], d[:, 0])
    s1, s2, s3 = r.uniform(0, 6.28, 3)
    bulge = 1 + .13 * np.sin(2 * az + s1 + 2 * d[:, 2]) + .10 * np.sin(3 * az + s2 - 3 * d[:, 2]) + .10 * np.sin(5 * d[:, 2] + s3)
    L = R * r.uniform(.24, .52, n_spray) * (.75 + .35 * rho)
    W = R * r.uniform(.055, .12, n_spray)
    C = cc + d * (rho * bulge)[:, None] * np.maximum(cr - R * .16, .2)
    f = (C[:, 2] - cc[2]) / cr[2]
    C[:, :2] *= np.where(f > 0, 1 - top * np.abs(f) ** 1.6, 1 - .22 * f ** 2)[:, None]
    D = unit(d * np.array([1, 1, .6]) + r.normal(0, .45, d.shape) + np.array([0, 0, .05]))
    sprays(m, M[pal], C, D, L, W, leaves / n_spray, size, base=tone, crown=(cc, cr * 1.06), vary=.20, depth=1.5)
    # 幹 → 主枝 → 葉束へ伸びる小枝
    tops = []
    for s in range(stems):
        a = 2 * math.pi * s / stems + r.uniform(0, 1)
        off = np.array([math.cos(a), math.sin(a), 0]) * (tr * 1.6 if stems > 1 else 0)
        fork = np.array([r.normal(0, .06 * H), r.normal(0, .05 * H), max(z0, .16 * H) * r.uniform(.8, 1.05)]) + off * 4
        P = limb(m, M[bark], off + (0, 0, -.3), fork, tr * (1.25 if stems == 1 else .8), tr * .72, .05, 6, 9)
        tops.append(P[-1])
    mains = []
    nm = 8
    for i in range(nm):
        a = 2 * math.pi * i / nm + r.normal(0, .3)
        up = r.uniform(.0, .75)
        e = cc + np.array([math.cos(a) * R * (.62 - .35 * up), math.sin(a) * R * (.62 - .35 * up), up * cr[2]])
        mains.append(limb(m, M[bark], tops[i % len(tops)], e, tr * .5, tr * .16, .12, 6, 7))
    A = np.vstack(mains)
    for c, dd, l in zip(C, D, L):
        j = int(np.argmin(np.linalg.norm(A - c, axis=1) + np.where(A[:, 2] > c[2], 1.0, 0)))
        P = limb(m, M[bark], A[j], c - dd * l * .3, tr * .13, tr * .05, .15, 4, 4)
        limb(m, M[bark], P[-1], c + dd * l * .45, tr * .05, tr * .012, .1, 3, 3)
    return m.to_mesh(name)


def shrub(M, name, seed, leaves=4200, size=.075, pal="leaf_green"):
    """高さ約1mの低木"""
    m = Mesh(seed)
    r = m.rng
    n = 34
    a, q = r.uniform(0, 6.28, n), r.random(n) ** .6
    C = np.stack([np.cos(a) * q * .55, np.sin(a) * q * .55, .12 + r.uniform(.1, .75, n) * (1 - .55 * q)], 1)
    D = np.stack([np.cos(a) * (.4 + q), np.sin(a) * (.4 + q), r.uniform(.3, 1.3, n)], 1) + r.normal(0, .3, (n, 3))
    L = r.uniform(.4, .8, n)
    sprays(m, M[pal], C, D, L, L * .22, leaves / n, size, base=.52, vary=.16, noise=.12, lift=.16)
    for c, d in zip(C, unit(D)):
        limb(m, M["bark"], (0, 0, -.1), c + d * .15, .012, .004, .2, 4, 3)
    return m.to_mesh(name)


def grow_bare(m, mat, p, d, L, rad, depth, up=.10, bend=.16, keep=1.0, minr=.0025, fork=(2, 3), segs=5, spread=(.35, .85)):
    """裸木の枝分かれ（再帰）"""
    r = m.rng
    P, Q = [np.array(p, float)], [rad]
    d = unit(d)
    side = []
    for i in range(segs):
        d = unit(d + r.normal(0, bend, 3) + np.array([0, 0, up]))
        P.append(P[-1] + d * L / segs)
        Q.append(rad * (1 - .5 * (i + 1) / segs))
        if depth > 0 and i > 0 and r.random() < .55 * keep:
            side.append((P[-1], d.copy(), Q[-1]))
    sides = 9 if rad > .08 else 6 if rad > .03 else 4 if rad > .009 else 3
    m.tube(np.array(P), np.array(Q), mat, sides, tint=m.jitter(.12), caps=False)
    if depth <= 0:
        return
    for (q, dd, rr) in side:
        ax = unit(np.cross(dd, r.normal(size=3)))
        a = r.uniform(*spread) * 1.15
        grow_bare(m, mat, q, dd * math.cos(a) + ax * math.sin(a), L * r.uniform(.45, .75), max(rr * .5, minr), depth - 1, up, bend,
                  keep, minr, fork, segs, spread)
    for _ in range(r.integers(fork[0], fork[1] + 1)):
        ax = unit(np.cross(d, r.normal(size=3)))
        a = r.uniform(*spread) * .8
        grow_bare(m, mat, P[-1], d * math.cos(a) + ax * math.sin(a), L * r.uniform(.6, .85), max(Q[-1] * .78, minr), depth - 1, up,
                  bend, keep, minr, fork, segs, spread)


def bare(M, name, seed, H=11.0, rad=.17, depth=5, bark="bark_dark", lean=.08, keep=.9, first=.30, spread=(.35, .85), up=.10):
    m = Mesh(seed)
    d = np.array([m.rng.normal(0, lean), m.rng.normal(0, lean), 1.0])
    grow_bare(m, M[bark], (0, 0, -.2), d, H * first, rad, depth, up, .13, keep, spread=spread)
    return m.to_mesh(name)


def conifer(M, name, seed, H=16.0, R=2.6, leaves=15000, size=.42, pal="leaf_conifer"):
    """針葉樹：段になった枝が少し垂れる"""
    m = Mesh(seed)
    r = m.rng
    m.tube([(0, 0, -.3), (0, 0, H * .5), (0, 0, H * .97)], [.02 * H, .012 * H, .01], M["bark_dark"], 7)
    nb = 150
    z = H * (.10 + .88 * np.sort(r.random(nb)) ** .92)
    L = R * (1 - (z / H)) ** .8 * r.uniform(.6, 1.12, nb) + .12
    a = r.uniform(0, 2 * np.pi, nb)
    w = L / L.sum()
    i = r.choice(nb, leaves, p=w)
    t = r.random(leaves) ** .75
    u = np.stack([np.cos(a), np.sin(a)], 1)[i]
    v = np.stack([-u[:, 1], u[:, 0]], 1)
    s = r.normal(0, .15, leaves) * L[i] * (1.05 - t * .6)
    p = np.stack([u[:, 0] * L[i] * t + v[:, 0] * s, u[:, 1] * L[i] * t + v[:, 1] * s,
                  z[i] - .34 * L[i] * t ** 1.5 + .12 * L[i] * t ** 3 + r.normal(0, .07, leaves)], 1)
    n = unit(np.stack([u[:, 0] * .6, u[:, 1] * .6, np.full(leaves, .8)], 1) + r.normal(0, .35, (leaves, 3)))
    shape = LEAF_V * np.array([.62, 1, 1])
    k = size * r.uniform(.5, 1.2, leaves) * np.clip(L[i] / R + .35, .35, 1)
    leaf_quads(m, M[pal], p, n, k, .22 + .5 * t + .15 * n[:, 2] + r.normal(0, .12, leaves), droop=.8, shape=shape)
    for j in range(0, nb, 2):
        e = np.array([math.cos(a[j]) * L[j] * .9, math.sin(a[j]) * L[j] * .9, z[j] - .22 * L[j]])
        m.tube([(0, 0, z[j]), e], [.03, .008], M["bark_dark"], 3, caps=False)
    return m.to_mesh(name)


def far_tree(M, name, seed, H=7.0, R=1.75, leaves=850, size=.62, pal="leaf_ochre", cone=False):
    """遠景用の軽い木"""
    m = Mesh(seed)
    r = m.rng
    if cone:
        z = r.random(leaves) ** 1.3
        a = r.uniform(0, 2 * np.pi, leaves)
        q = R * .62 * (1 - z) * r.uniform(.6, 1.05, leaves)
        p = np.stack([q * np.cos(a), q * np.sin(a), H * (.06 + z)], 1)
        n = unit(np.stack([np.cos(a), np.sin(a), np.full(leaves, .7)], 1))
        leaf_quads(m, M[pal], p, unit(n + r.normal(0, .3, n.shape)), size * r.uniform(.5, 1, leaves),
                   .4 + .3 * z + r.normal(0, .13, leaves), shade_nrm=n)
    else:
        k = 12
        cc, cr = np.array([0, 0, H * .58]), np.array([R, R, H * .42])
        C = cc + sphere_dirs(r, k) * cr * .62
        puffs(m, M[pal], C, R * r.uniform(.3, .5, k), leaves / k, size, crown=(cc, cr * 1.1), noise=.13)
    return m.to_mesh(name)


def grass_blades(m, mat, P, h, width=.012, lean=.45, tone=(.25, .95), curve=.6, per=1, seg=3):
    """細長い草の葉。P:(n,3) 根元  h:(n,) 高さ  seg=1枚の分割数（遠くは2で十分）"""
    r = m.rng
    P = np.repeat(np.asarray(P, float), per, axis=0)
    n = len(P)
    if n == 0:
        return
    h = np.repeat(np.broadcast_to(h, (n // per,)), per) * r.uniform(.55, 1.15, n)
    a = r.uniform(0, 2 * np.pi, n)
    d = np.stack([np.cos(a), np.sin(a), np.zeros(n)], 1)
    s = np.stack([-d[:, 1], d[:, 0], np.zeros(n)], 1)
    ln = np.abs(r.normal(0, lean, n))
    ts = np.array([0, .34, .68, 1.0]) if seg == 3 else np.array([0, .5, 1.0])
    ws = np.array([.8, 1.0, .7, .06] if seg == 3 else [.85, .95, .06]) * width
    V = []
    for t, w in zip(ts, ws):
        c = P + d * (h * ln * (t * .35 + curve * t ** 2.4))[:, None]
        c[:, 2] += h * (t - .32 * ln * t ** 2.6)
        V += [c - s * w * h[:, None] ** .3, c + s * w * h[:, None] ** .3]
    V = np.stack(V, 1)                                   # (n, 2(seg+1), 3)
    nv = 2 * seg + 2
    F0 = np.array([(0, 1, 3, 2), (2, 3, 5, 4), (4, 5, 7, 6)])[:seg]
    F = (F0[None] + np.arange(n)[:, None, None] * nv).reshape(-1, 4)
    base = r.uniform(*tone, n)
    T = np.clip(base[:, None] * np.array([.25, .75, 1.08] if seg == 3 else [.42, 1.0]), 0, 1).reshape(-1)
    g = np.repeat(r.random(n), seg)
    nn = np.repeat(unit(np.stack([d[:, 0] * -.3, d[:, 1] * -.3, np.full(n, .9)], 1) + r.normal(0, .2, (n, 3))), nv, axis=0)
    m.add(V.reshape(-1, 3), F, mat, np.stack([T, g, g], 1), True, normals=nn)


def seed_heads(m, mat, P, h, tone=(.6, 1.0)):
    """穂のついた茎"""
    r = m.rng
    n = len(P)
    lean = r.normal(0, .16, (n, 2))
    top = P + np.stack([lean[:, 0] * h, lean[:, 1] * h, h], 1)
    for a, b in zip(P, top):
        m.tube([a, (a + b) / 2 + (0, 0, .02), b], [.004, .003, .002], mat, 3, tint=(.7, .5, .5), caps=False)
    k = 14
    i = np.repeat(np.arange(n), k)
    t = r.uniform(.72, 1.05, n * k)
    q = P[i] + (top - P)[i] * t[:, None] + r.normal(0, .008, (n * k, 3))
    leaf_quads(m, mat, q, sphere_dirs(r, n * k), r.uniform(.025, .05, n * k), r.uniform(*tone, n * k), droop=-1.5)


# ------------------------------------------------------------------ ばらまき（ジオメトリノード）
def scatter_group():
    """点に木を複製するノード。属性 idx=種類 rot=向き scl=大きさ"""
    g = bpy.data.node_groups.get("Scatter_Plants")
    if g:
        return g
    g = bpy.data.node_groups.new("Scatter_Plants", "GeometryNodeTree")
    g.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    c = g.interface.new_socket("Plants", in_out="INPUT", socket_type="NodeSocketCollection")
    g.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = g.nodes, g.links
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
    ci = N.new("GeometryNodeCollectionInfo")
    ci.inputs["Separate Children"].default_value = True
    ci.inputs["Reset Children"].default_value = True
    L.new(gi.outputs[1], ci.inputs[0])
    io = N.new("GeometryNodeInstanceOnPoints")
    io.inputs["Pick Instance"].default_value = True

    def attr(name, kind):
        a = N.new("GeometryNodeInputNamedAttribute")
        a.data_type = kind
        a.inputs[0].default_value = name
        return next(s for s in a.outputs if s.enabled and s.name == "Attribute")
    L.new(gi.outputs[0], io.inputs["Points"])
    L.new(ci.outputs[0], io.inputs["Instance"])
    L.new(attr("idx", "INT"), io.inputs["Instance Index"])
    e = N.new("FunctionNodeEulerToRotation")
    L.new(attr("rot", "FLOAT_VECTOR"), e.inputs[0])
    L.new(e.outputs[0], io.inputs["Rotation"])
    L.new(attr("scl", "FLOAT_VECTOR"), io.inputs["Scale"])
    L.new(io.outputs[0], go.inputs[0])
    return g


def scatter(name, coll, plants, P, idx, rot, scl):
    """P:(n,3)  idx: plants の何番目か  rot: Z回転  scl: 倍率 (n,) か (n,3)"""
    n = len(P)
    me = bpy.data.meshes.new(name)
    me.vertices.add(n)
    me.vertices.foreach_set("co", np.asarray(P, np.float32).ravel())
    me.attributes.new("idx", "INT", "POINT").data.foreach_set("value", np.asarray(idx, np.int32))
    R = np.zeros((n, 3), np.float32)
    R[:, 2] = rot
    me.attributes.new("rot", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", R.ravel())
    S = np.asarray(scl, np.float32)
    S = np.repeat(S[:, None], 3, 1) if S.ndim == 1 else S
    me.attributes.new("scl", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", S.ravel())
    ob = bpy.data.objects.new(name, me)
    coll.objects.link(ob)
    md = ob.modifiers.new("Scatter", "NODES")
    md.node_group = scatter_group()
    sid = next(i.identifier for i in md.node_group.interface.items_tree if i.name == "Plants")
    try:
        md[sid] = plants
    except Exception:
        getattr(md.properties.inputs, sid).value = plants       # Blender 5.2 以降
    return ob


class Library:
    """木の原型。必要になったときに一度だけ作る。色ちがいは同じ形を使い回す"""

    def __init__(self, M, draft=False):
        self.M, self.k = M, (.35 if draft else 1.0)
        self.meshes, self.obs = {}, {}
        self.coll = bpy.data.collections.new("Plant_Library")          # シーンには置かない

    def mesh(self, key):
        if key in self.meshes:
            return self.meshes[key]
        M, k = self.M, self.k
        s = 1 / math.sqrt(k)
        make = {
            "heroL": lambda n: broadleaf(M, n, 201, 8.6, 2.9, .10, int(88000 * k), .090 * s, "leaf_olive", 300, tr=.10, top=.35, tone=.70),
            "heroR": lambda n: broadleaf(M, n, 202, 9.4, 3.1, .08, int(112000 * k), .090 * s, "leaf_gold", 360, tr=.11, top=.45, tone=.73),
            "broadA": lambda n: broadleaf(M, n, 211, 8.0, 2.1, .44, int(26000 * k), .115 * s, "leaf_green", 130, "bark_blue", tr=.085, top=.6, tone=.54),
            "broadB": lambda n: broadleaf(M, n, 212, 8.0, 1.7, .50, int(22000 * k), .115 * s, "leaf_green", 110, "bark_blue", tr=.075, top=.65, tone=.54),
            "broadC": lambda n: broadleaf(M, n, 213, 8.0, 2.4, .36, int(30000 * k), .115 * s, "leaf_green", 150, "bark_blue", tr=.085, top=.5, tone=.54),
            "smallA": lambda n: broadleaf(M, n, 221, 4.0, 1.5, .08, int(12000 * k), .10 * s, "leaf_orange", 90, stems=3, tr=.045, top=.55, tone=.62),
            "smallB": lambda n: broadleaf(M, n, 222, 4.0, 1.25, .08, int(10000 * k), .10 * s, "leaf_orange", 80, stems=3, tr=.045, top=.6, tone=.62),
            "shrubA": lambda n: shrub(M, n, 226, int(4600 * k), .072 * s),
            "shrubB": lambda n: shrub(M, n, 227, int(3600 * k), .085 * s),
            "bareA": lambda n: bare(M, n, 231, 11, .16, 5),
            "bareB": lambda n: bare(M, n, 232, 11, .15, 5, spread=(.3, .7)),
            "bareC": lambda n: bare(M, n, 236, 11, .17, 5, spread=(.4, .95)),
            "twig": lambda n: bare(M, n, 234, 4.0, .035, 4, "twig_white", .2, .9, .28),
            "coniferA": lambda n: conifer(M, n, 241, 16, 4.0, int(30000 * k), .42 * s),
            "coniferB": lambda n: conifer(M, n, 242, 16, 3.3, int(24000 * k), .40 * s),
            "farA": lambda n: far_tree(M, n, 251),
            "farB": lambda n: far_tree(M, n, 252, R=1.45),
            "farC": lambda n: far_tree(M, n, 253, H=8, R=2.0, cone=True),
        }[key]
        self.meshes[key] = make("Proto_" + key)
        return self.meshes[key]

    def proto(self, key, pal=None):
        """原型オブジェクト。pal を渡すと葉の色だけ変えたもの"""
        name = key + ("_" + pal if pal else "")
        if name not in self.obs:
            ob = bpy.data.objects.new("Plant_" + name, self.mesh(key))
            self.coll.objects.link(ob)
            if pal:
                for sl in ob.material_slots:
                    if sl.material.name.startswith("Leaf_"):
                        sl.link = "OBJECT"
                        sl.material = self.M["leaf_" + pal]
            self.obs[name] = ob
        return self.obs[name]

    def put(self, name, coll, key, loc, H=None, rot=0.0, pal=None, wide=1.0, flip=False):
        """1本置く。H=高さ(m)"""
        src = self.proto(key, pal)
        ob = src.copy()                                    # メッシュは共有
        ob.name = name
        h = max(v[2] for v in src.bound_box)
        s = 1.0 if H is None else H / h
        ob.scale = (s * wide * (-1 if flip else 1), s * wide, s)
        ob.location, ob.rotation_euler = loc, (0, 0, rot)
        coll.objects.link(ob)
        return ob

    def group(self, name, items):
        """ばらまき用のまとまり。items=[(key, pal), ...]。高さ1mに直す倍率も返す"""
        c = bpy.data.collections.new(name)
        hs = []
        for i, (key, pal) in enumerate(items):
            src = self.proto(key, pal)
            ob = src.copy()
            ob.name = "%s_%02d" % (name, i)                 # 名前順＝番号順
            c.objects.link(ob)
            hs.append(max(v[2] for v in src.bound_box))
        return c, np.array(hs)
