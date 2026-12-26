# -*- coding: utf-8 -*-
"""丘のまわり：門から町へ下りる道、町を見わたす階段、白犬塚の坂（雨の画像）、坂道の住宅地。

それぞれの場所は townmap.Site の座標（x=右、y=前、z=原点からの高さ）で作る。寸法は参考画像の画素から割り出した。
"""

import math

import bpy
import numpy as np

from . import drive, homes, street
from . import townmap as tm
from .kit import Mesh, catmull, srgb, unit
from .plants import grass_blades, grow_bare, leaf_quads, shrub
from .townkit import car, disc, grate, guardrail, make, manhole, pole, pot, put, school_sign, sign_limit, sign_nopark, sign_post, street_arm, wire
from .world import smooth

RAIN, VISTA, SLOPE = (tm.Site.all[k] for k in ("rain", "vista", "slope"))


# ------------------------------------------------------------------ 共通
def ribbon(m, P, Z, off, lift, mats, tint=1.0, s=None):
    """線 P（n, 2）にそった帯。off=横の位置（左が +）、lift=その高さの足し分、mats=帯ごとの材質"""
    t = unit(np.gradient(P, axis=0))
    n = np.stack([-t[:, 1], t[:, 0]], 1)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))] if s is None else s
    for i, mat in enumerate(mats):
        a, b = off[i], off[i + 1]
        G = np.stack([np.column_stack([P + n * w, Z + h]) for w, h in ((b, lift[i + 1]), (a, lift[i]))], 1)
        m.grid(G, mat, tint if np.ndim(tint) == 0 else tint[i], smooth=False, uv=np.stack([np.column_stack([s, np.full(len(s), w)]) for w in (b, a)], 1))


def fill(w, name, mat="asphalt", lift=.10, tint=None):
    """決まった使い道の土地（townmap.LOTS）の地面"""
    Q = tm.inset(tm.LOTS[name], np.full(len(tm.LOTS[name]), tm.HW_SITE))
    c = Q.mean(0)
    L = np.linalg.norm(np.roll(Q, -1, 0) - Q, axis=1)
    ring = np.vstack([a + (b - a) * (np.arange(k) / k)[:, None] for a, b, k in zip(Q, np.roll(Q, -1, 0), np.maximum(1, (L / 12).astype(int)))])
    ring = np.vstack([ring, ring[:1]])
    n = max(2, int(L.max() / 24))
    G = np.stack([c + (ring - c) * f for f in np.linspace(0, 1, n + 1)], 1)
    z = tm.height(G[..., 0], G[..., 1]) + lift
    m = Mesh(3)
    m.grid(np.concatenate([G, z[..., None]], -1), w.T[mat], tint, smooth=False)
    m.to_object("Town_Lot_" + name, w.c["Ground"])


def keep_out(x, y):
    """決まった建物を置くので、街並みの自動の家をはぶく所"""
    u, v = SLOPE.local(x, y)
    near = (np.abs(u - 1.3) < 21) & (v > -8) & (v < 47) | (u > 8) & (u < 36) & (v > -18) & (v < 28) | (u > 2) & (u < 46) & (v > 60) & (v < 132)
    for a, b, c, d in ((-27, -6, 132, 156), (7, 37, 132, 156), (-44, -5, 237, 260), (1, 14, 164, 182)):       # 向かいの斜面の集合住宅
        near |= (u > a - 3) & (u < b + 3) & (v > c - 5) & (v < d + 3)
    return near


def axis(y):
    """坂道の住宅地の、道の真ん中の x"""
    return np.interp(y, tm.SLOPE_AXIS[:, 1], tm.SLOPE_AXIS[:, 0])


def no_poles(x, y):
    """電柱を手で並べる所"""
    u, v = SLOPE.local(x, y)
    return (np.abs(u - axis(v)) < 5.5) & (v > -20) & (v < 262)


# ------------------------------------------------------------------ 門から町へ下りる道
def patched(x, y):
    """細かい地面（slopes）を別に作るので、広い地形をはぶく所"""
    u, v = VISTA.local(x, y)
    d, s = tm.road_near(x, y, 30.0)
    return (d < 8.0) & (s < tm._bend + 186) | (np.abs(u - 3) < 27) & (v > -1) & (v < 62)


def sunk(x, y):
    """細かい地面のまわりで、広い地形を下げておく深さ。細かい地面のはしと必ず交わって、すきまが出ない"""
    d, s = tm.road_near(x, y, 24.0)
    u, v = VISTA.local(x, y)
    e = np.hypot(np.maximum(np.abs(u - 3) - 27, 0), np.maximum(np.abs(v - 30.5) - 31.5, 0))
    return np.maximum(np.where(s < tm._bend, .7 * (1 - smooth(12, 22, d)), .35 * (1 - smooth(3.6, 10, d))), .8 * (1 - smooth(8, 18, e)))


def slopes(w):
    """道のわきと、眺めの階段のまわりの、細かい地面。外のはしは、広い地形や街区の下へもぐらせる"""
    def put(m, X, Y, keep, lift, top=np.inf):
        deep = lambda x, y, r: street.is_covered(w.tab, x, y, r)
        street.fine(m, w.M["soil_dry"], X, Y, lambda x, y: keep & ~deep(x, y, 5.0), lift - 1.0 * deep(X, Y, 1.0), top=top)

    def fn(m):
        o = np.array([2.6, 3.6, 4.8, 6, 7.5, 9.5, 12, 15, 18, 22, 26])
        for a, b, off, end in ((0, tm._bend + 15, o, 20), (tm._bend, tm._bend + 190, o[:8], 12)):
            s = np.arange(a, b, 2.0)
            P, d = tm.road_at(s)
            N = np.stack([-d[:, 1], d[:, 0]], 1)
            top = np.interp(s, tm.SLOPE_S, tm.SLOPE_Z)[:, None] - .06 + .4 * np.maximum(off - 4.5, 0)      # 路面より上には出さない
            for g in (-1, 1):
                q = P[:, None] + N[:, None] * (off * g)[None, :, None]
                u, v = VISTA.local(q[..., 0], q[..., 1])  # 階段のある所は、下の細かい方にまかせる
                put(m, q[..., 0], q[..., 1], ~((np.abs(u - 3) < 27) & (v > 4) & (off > 9)), -.06 - 1.0 * np.maximum(smooth(end, off[-1], off), smooth(b - 11, b - 2, s)[:, None]), top)
        x, y = np.meshgrid(np.arange(-43, 50, 1.5), np.r_[-1.4, -.6, .1, .8, np.arange(1.6, 82, 1.5)])
        x = np.where(np.abs(x) < 1.5, np.sign(x) * 1.2, x)
        X, Y = VISTA.world(x, y)
        put(m, X, Y, tm.road_near(X, Y, 20.0)[0] > 6.0, -.10 - 1.2 * np.maximum(smooth(39, 46, np.abs(x - 3)), smooth(74, 81, y)))
    make("Town_Slope_Ground", w.c["Ground"], fn, 30)


def approach(w):
    """門の前の土の道の右はしから、丘をまわって坂の上まで下りるアスファルトの道"""
    T, M = w.T, w.M
    s = np.arange(0, tm._bend + 2.0, 2.0)
    P, d = tm.road_at(s)
    Z = np.interp(s, tm.SLOPE_S, tm.SLOPE_Z)
    N = np.stack([-d[:, 1], d[:, 0]], 1)

    def road(m):
        E = Z - .05 * smooth(tm._bend - 8, tm._bend, s)   # 終わりは、町の道と同じ高さにそろえる
        ribbon(m, P, E, (-2.55, 0, 2.55), (.03, .06, .03), (T["asphalt"], T["asphalt"]), 1.0, s)
        ribbon(m, P, E, (-3.0, -2.55), (.03, .03), (T["gutter"],), 1.0, s)
        ribbon(m, P, E, (2.55, 2.56, 2.72, 2.73), (.03, .14, .14, -.1), (T["curb"],) * 3, 1.0, s)
        a, b = P[0] + N[0] * 2.55, P[0] + N[0] * 2.73      # 縁石のはし
        m.quad([(*a, Z[0] - .1), (*b, Z[0] - .1), (*b, Z[0] + .14), (*a, Z[0] + .14)], T["curb"], 1.0)
        t = np.arange(tm._bend, tm._bend + 9, 2.0)         # 町の道の下へもぐる、はしの分
        ribbon(m, tm.road_at(t)[0], np.interp(t, tm.SLOPE_S, tm.SLOPE_Z) - .05, (-3.4, 3.4), (0, 0), (T["asphalt"],), 1.0, t)
        k = (s > 20)
        for o in (-2.3, 2.3):
            ribbon(m, P[k], E[k], (o - .05, o + .05), (.047, .047), (T["line"],), 1.0, s[k])
        # 土の道とのつなぎ目：アスファルトのはしに、土がうすくかぶっている
        t = np.arange(-5.0, 9.0, .5)
        q = P[0] + d[0] * t[:, None]
        z = np.interp(t, [-5, -1.5, 0, 9], [Z[0] - .14, Z[0] - .02, Z[0] + .075, np.interp(9.0, s, Z) + .075])
        e = m.rng.normal(0, .22, (2, len(t))) * np.clip(np.abs(t + .2) / 1.2, 0, 1)
        w0 = np.interp(t, [-5, -1, .2, 2.5, 9], [1.9, 2.7, 2.45, 2.3, .1])
        for g, half in ((1, w0 + e[0]), (-1, w0 * np.interp(t, [0, 9], [1, .7]) + e[1])):
            half = np.clip(half, .05, np.where(t > -.4, 2.5, 3.2))[:, None]
            out = np.where(t < 0, .5, .05)[:, None]       # ふちは、地面やアスファルトの下まで下げる
            G = np.stack([np.column_stack([q - N[0] * .02 * g, z]), np.column_stack([q + N[0] * half * g, z - .012]), np.column_stack([q + N[0] * (half + out) * g, z - np.where(t < 0, .5, .06)])], 1)
            m.grid(G if g < 0 else G[:, ::-1], M["soil"], .92, smooth=False)
    make("Slope_Road", w.c["Ground"], road, 31)

    def shoulder(m):
        k = smooth(0, 12, s)                              # はじまりは、土の道のわきから細く出てくる
        z = Z - .3 * (1 - smooth(0, 6, s))
        for g, a, h in ((1, 2.7, .06), (-1, 3.0, .03)):
            o = np.stack([np.full(len(s), a), a + .15 + .5 * k, a + .4 + 2.0 * k], 1)
            q = P[:, None] + N[:, None] * (o * g)[..., None]
            low = np.minimum(z - .5, tm.height(q[:, 2, 0], q[:, 2, 1]) - .2)       # 外のはしは、地面の下まで下げる
            G = np.concatenate([q, np.stack([z + h, z + .045, low], 1)[..., None]], -1)
            m.grid(G if g < 0 else G[:, ::-1], M["soil"], .8, smooth=False)
    make("Slope_Road_Shoulder", w.c["Ground"], shoulder, 32)

    def rail(m):
        for a, b in ((58, tm.VISTA_S - 3.2), (tm.VISTA_S + 3.4, tm._bend - 2)):
            t = np.arange(a, b, 1.0)
            p, e = tm.road_at(t)
            guardrail(m, T, (p + np.stack([-e[:, 1], e[:, 0]], 1) * 3.05)[::-1], (np.interp(t, tm.SLOPE_S, tm.SLOPE_Z) + .04)[::-1])
    make("Slope_Road_Rail", w.c["Street_Things"], rail, 33)

    def posts(m):
        t = np.arange(14, tm._bend, 33.0)
        p, e = tm.road_at(t)
        q = p + np.stack([e[:, 1], -e[:, 0]], 1) * 3.45
        z = np.interp(t, tm.SLOPE_S, tm.SLOPE_Z)
        a = np.arctan2(e[:, 1], e[:, 0]) + math.pi / 2
        for i in range(len(t)):
            pole(m, T, *q[i], z[i], 10.5, 1, i % 3 == 1, a[i], i % 2 == 0)
            if i:
                street.span(m, T, (*q[i - 1], z[i - 1]), (*q[i], z[i]), a[i - 1], a[i], 10.5, .02, 1)
        i = np.searchsorted(s, 112)                        # カーブの鏡
        c = np.array([*(P[i] + N[i] * 3.6), Z[i]])
        m.tube([c, c + (0, 0, 2.9)], .045, T["paint"], 8, tint=srgb("#E07A24"))
        f = unit(np.array([*(-N[i] - d[i] * .6), 0]))
        disc(m, c + (0, 0, 2.6) + f * .10, f, .44, T["paint"], srgb("#E07A24"))
        disc(m, c + (0, 0, 2.6) + f * .11, f, .38, T["pane"], (.1, .9, .5))
    make("Slope_Road_Poles", w.c["Street_Things"], posts, 34)


# ------------------------------------------------------------------ 町を見わたす階段
def sprig(m, mat, a, d, L, n, size, r, stem=None):
    """細い枝に、先のとがった葉が互いちがいにつく"""
    a, d = np.asarray(a, float), unit(d)
    P = catmull([a, a + d * L * .5 + (0, 0, L * .10), a + d * L - (0, 0, L * .10)], 8)
    m.tube(P, np.linspace(.007, .002, len(P)), stem, 4, caps=False)
    t = np.linspace(.18, 1.0, n)
    q = np.stack([np.interp(t, np.linspace(0, 1, len(P)), P[:, i]) for i in range(3)], 1)
    side = unit(np.cross(d, (0, 0, 1.0)))
    for i in range(n):
        e = unit(d * r.uniform(.5, 1.0) + side * (1 if i % 2 else -1) * r.uniform(.5, .9) + (0, 0, r.uniform(-.75, -.05)))
        k = size * r.uniform(.7, 1.25)
        u = unit(np.cross(e, (r.normal(0, .3), r.normal(0, .3), 1.0)))
        c = q[i]
        V = [c, c + e * k * .35 + u * k * .085, c + e * k - (0, 0, k * .12), c + e * k * .35 - u * k * .085]
        t0 = np.clip(r.uniform(.25, .85), 0, 1)
        m.add(V, [(0, 1, 2, 3)], mat, np.array([(t0, r.random(), .5)]))


def vista(w):
    T, M, S, c = w.T, w.M, VISTA, w.c["Vista"]
    h = tm.VISTA_PROFILE

    def stairs(m):
        m.block((-1.4, -2.3, -.6), (2.6, .22, .0), T["conc"], T["lot"])
        y, z, k = .2, 0.0, 0
        while y < 55.5:
            k += 1
            run = 1.42 if k % 26 == 0 else .27
            z -= .187
            m.block((-1.15, y, z - .5), (1.15, y + run + .02, z), T["conc"], tint=m.jitter(.07))
            m.block((-1.15, y + run - .03, z - .012), (1.15, y + run + .021, z + .004), T["conc"], tint=1.12)
            y += run
        m.block((-1.6, y, z - .8), (1.6, y + 3.0, z), T["conc"], T["asphalt"])
        for x in (-1.24, 1.24):                           # わきの縁
            q = np.array([(x, a, float(h(a)) + .10) for a in np.r_[-.1, np.arange(.4, 56, 4.0)]])
            for a, b in zip(q[:-1], q[1:]):
                m.beam(a, b, .18, .42, T["conc"], .96)
    put("Vista_Stairs", c, S, stairs, 41)

    def rail(m):
        y = np.r_[-1.9, -.9, 0, .22, .5, np.arange(1.5, 55, 1.0)]
        guardrail(m, T, np.column_stack([np.full(len(y), -1.36), y])[::-1], h(y)[::-1] + .02, 1.30, 1.65, white=(1.05, 1.05, 1.06), tall=1.5)
        for x in (1.33,):                                 # 右の手すり
            q = np.array([(x, a, float(h(a)) + .86) for a in np.r_[-1.8, .1, np.arange(1.0, 55, 3.0)]])
            m.tube(q, .024, T["steel"], 8, tint=1.15)
            for a in q[::1]:
                m.rod(a - (0, 0, .9), a, .02, T["steel"], 6, tint=1.1)
    put("Vista_Rail", c, S, rail, 42)

    def near(m):                                          # 右の手前の幹と、たれる葉
        r = m.rng
        p = catmull([(2.16, 1.5, -1.6), (2.11, 1.45, -.18), (2.13, 1.45, .25), (2.22, 1.45, .86), (2.45, 1.45, 1.42), (3.05, 1.5, 2.4), (4.3, 1.7, 4.4)], 6)
        m.tube(p, np.interp(p[:, 2], [-1.6, -.18, .25, .86, 1.42, 2.4, 4.4], [.60, .50, .45, .41, .37, .33, .24]), M["bark_dark"], 16, tint=.7)
        for i in range(52):
            z = r.uniform(-.75, .80)
            a = np.array([np.interp(z, [-.7, .8], [1.62, 1.82]) + r.uniform(-.05, .15), r.uniform(.8, 1.9), z])
            sprig(m, M["leaf_olive" if r.random() < .35 else "leaf_deep"], a, (-r.uniform(.4, 1.0), r.uniform(-.35, .4), r.uniform(-.25, .55)), r.uniform(.35, .80), 12, .17, r, M["bark_dark"])
    put("Vista_Near_Leaves", c, S, near, 43)

    # 斜面の茂み。見晴らしをさえぎらない低い木だけ
    K = w.shrubs
    r = np.random.default_rng(44)
    n = 1500 if w.draft else 3200
    x, y = r.uniform(-75, 75, n), r.uniform(-1.5, 72, n)
    q = (np.abs(x - .2) > 2.1 + .5) & (y > .8)
    X, Y = S.world(x[q], y[q])
    q = (tm.steep_at(X, Y) > .16) & (tm.road_near(X, Y, 20)[0] > 5.0)
    X, Y = X[q], Y[q]
    k = r.uniform(.7, 1.5, len(X)) * np.interp(np.hypot(X - S.o[0], Y - S.o[1]), [0, 14, 50], [.55, .95, 1.7])
    street.strew("Vista_Slope_Shrubs", c, K.c, np.column_stack([X, Y, tm.height(X, Y) - .15]), r.integers(0, len(K.index), len(X)), r.uniform(0, 6.28, len(X)), k)
    # 足もとの集合住宅
    fill(w, "terrace", "lot")
    fill(w, "terrace2")
    for i, (x, y, key) in enumerate(((13.0, 77.6, "small_flats_0"), (-5.0, 78.0, "house_flat_0"), (-17.0, 78.2, "house_hip_2"), (-5.0, 93.0, "house_kawara_2"), (-17.0, 93.0, "house_big_0"), (38.0, 99.5, "flats_0"))):
        z = max(float(S.height(x + a, y + b)) for a in (-6, 6) for b in (0, 9)) + .17
        w.K.copy(key, "Vista_Building_%d" % i, c, S, x, y, z)


def wayside(w, lib, house, clear):
    """門の前の道と坂道の道ばたの林。近くで見る所なので、洋館の林と同じ細かい木を使い、低い木と草も植える。
    house=門の前の道がある時。clear(x, y, pad)=木を植えない所"""
    r = np.random.default_rng(78)
    way = tm.road_at(np.arange(0.0, tm._bend, 1.0))[0]
    if house:
        way = np.vstack([np.stack(tm.from_gate(*drive.LANE.T), 1), way[2:]])
    d = np.linalg.norm(np.diff(way, axis=0), axis=1)
    s = np.r_[0, np.cumsum(d)]

    def beside(n, lo, hi, power=1.0):
        """道からの距離 lo〜hi の点"""
        t = r.uniform(0, s[-1], n)
        i = np.clip(np.searchsorted(s, t) - 1, 0, len(d) - 1)
        e = (way[i + 1] - way[i]) / d[i][:, None]
        o = (lo + (hi - lo) * r.random(n) ** power) * r.choice((-1, 1), n)
        p = way[i] + e * (t - s[i])[:, None] + np.stack([-e[:, 1], e[:, 0]], 1) * o[:, None]
        return p[drive.near(way, *p.T, 40.0)[0] > lo - .1]

    def land(p):
        """地面の高さ。門の前は、洋館側の地面に合わせる"""
        u, v = tm.to_gate(*p.T)
        z = tm.height(*p.T)
        return np.where((np.abs(u) < 124) & (np.abs(v) < 60), drive.ground(u, v), z) if house else z

    got = [np.empty((0, 2))]
    if house:                                             # 洋館の林の木とは重ねない
        for k in ("Drive_Woods_South", "Drive_Woods", "Drive_Slope"):
            me = bpy.data.objects[k].data
            q = np.empty(len(me.vertices) * 3, np.float32)
            me.vertices.foreach_get("co", q)
            got.append(np.stack(tm.from_gate(*q.reshape(-1, 3)[:, :2].T.astype(float)), 1))
    got = np.vstack(got)
    n0 = len(got)
    p = beside(int(s[-1] * 4), 5.2, 30.0)
    u, v = tm.to_gate(*p.T)
    p = p[~clear(*p.T, 1.0) & ~(drive.blocked(u, v, 3.0) & house)]
    for q in p:
        if not len(got) or np.min(np.hypot(*(got - q).T)) > 3.7:
            got = np.vstack([got, q])
    p = got[n0:]
    c, h = lib.group("Town_Wayside_Trees_Set", [("broadA", "olive"), ("broadB", "deep"), ("broadC", "green"), ("broadA", "ochre"), ("broadB", "orange"), ("broadC", "gold"), ("coniferA", None), ("smallA", "rust"), ("smallB", "olive"), ("bareB", None)])
    I = r.choice(10, len(p), p=(.17, .15, .16, .12, .07, .08, .08, .07, .07, .03))
    H = np.where((I == 7) | (I == 8), r.uniform(3.0, 5.0, len(p)), np.where(I == 6, r.uniform(9, 14, len(p)), r.uniform(7.0, 11.5, len(p))))
    k = H / h[I]
    street.strew("Town_Wayside_Trees", w.c["Greens"], c, np.column_stack([p, land(p) - .1]), I, r.uniform(0, 6.28, len(p)), np.column_stack([k * 1.05, k * 1.05, k]), .5)

    p = beside(int(s[-1] * 3.2), 4.4, 13.0, 1.4)           # 低い木は、むらを作って集める
    u, v = tm.to_gate(*p.T)
    p = p[~clear(*p.T, 0.0) & ~(drive.blocked(u, v, 1.0) & house) & (tm.noise(*p.T, 11, 61) + r.normal(0, .25, len(p)) > .05)]
    c, h = lib.group("Town_Wayside_Shrubs_Set", [(a, q) for q in ("deep", "green", "bush", "ochre") for a in ("shrubA", "shrubB")])
    I = r.choice(8, len(p), p=(.17, .17, .16, .16, .10, .10, .07, .07))
    k = r.uniform(.45, 1.25, len(p)) / h[I]
    street.strew("Town_Wayside_Shrubs", w.c["Greens"], c, np.column_stack([p, land(p) - .06]), I, r.uniform(0, 6.28, len(p)), np.column_stack([k * 1.2, k * 1.2, k]), .5)

    K = street.Kit("Town_Tufts")                          # 草むら。1株ずつの原型をばらまく
    for i, (mat, hi, lean) in enumerate((("leaf_dry", .42, .5), ("leaf_olive", .34, .55), ("leaf_bush", .26, .7), ("leaf_dry", .24, .8))):
        def tuft(m, mat=mat, hi=hi, lean=lean):
            q = m.rng.normal(0, .20, (90, 2))
            grass_blades(m, w.M[mat], np.column_stack([q, np.zeros(90)]), hi * np.exp(-(q ** 2).sum(1) * 6) * m.rng.uniform(.5, 1.0, 90), .012, lean, (.3, 1.0), seg=2)
        K.add("tuft_%d" % i, tuft, 90 + i)
    p = beside(int(s[-1] * (9 if w.draft else 26)), 2.95, 13.0, 1.9)
    x, y = VISTA.local(*p.T)                              # 眺めの階段には生やさない
    p = p[~((x > -1.9) & (x < 3.1) & (y > -2.8) & (y < 62))]
    u, v = tm.to_gate(*p.T)
    p = p[~(drive.blocked(u, v, .05) & house) & (tm.noise(*p.T, 7, 62) + r.normal(0, .5, len(p)) > -.45)]
    k = r.uniform(.6, 1.25, len(p))
    street.strew("Town_Wayside_Grass", w.c["Greens"], K.c, np.column_stack([p, land(p) - .03]), r.choice(4, len(p), p=(.30, .28, .17, .25)), r.uniform(0, 6.28, len(p)), k, .3)


def shrubs(M, draft):
    """斜面に植える低い木の原型"""
    K = street.Kit("Town_Shrubs")
    n = 700 if draft else 1500
    for i, pal in enumerate(("leaf_olive", "leaf_deep", "leaf_green", "leaf_ochre", "leaf_rust")):
        K.mesh("shrub_%d" % i, shrub(M, "Town_Shrub_%d" % i, 350 + i, n, .13 if draft else .10, pal))
    return K


# ------------------------------------------------------------------ 白犬塚の坂（雨の画像）
HR = tm.RAIN_PROFILE
RW = 2.75                                                 # アスファルトの半幅


def coping(m, T, x, y0, y1, z, w=.44, mat="kawara", tint=None):
    """塀の上の瓦。y の向きにのびる"""
    m.add([(x - w / 2, y0, z), (x - w / 2, y1, z), (x, y1, z + .15), (x, y0, z + .15)], [(3, 2, 1, 0)], T[mat], tint, uv=[[(0, .24), (y1 - y0, .24), (y1 - y0, 0), (0, 0)]])
    m.add([(x + w / 2, y0, z), (x + w / 2, y1, z), (x, y1, z + .15), (x, y0, z + .15)], [(0, 1, 2, 3)], T[mat], tint, uv=[[(0, 0), (y1 - y0, 0), (y1 - y0, .24), (0, .24)]])
    m.add([(x - w / 2, y0, z), (x + w / 2, y0, z), (x, y0, z + .15)], [(0, 1, 2)], T[mat], tint)
    m.add([(x - w / 2, y1, z), (x + w / 2, y1, z), (x, y1, z + .15)], [(2, 1, 0)], T[mat], tint)
    m.box((x - w / 2 + .03, y0 + .02, z - .05), (x + w / 2 - .03, y1 - .02, z), T["conc"], .8)
    m.tube([(x, y0, z + .16), (x, y1, z + .16)], .055, T[mat], 6, tint=.8)


def stepped(m, T, M, x, items, h, w=.16):
    """道に面した塀。坂に合わせて、上のはしが段々に上がる。items=(y0, y1, 高さ, 種類)"""
    for y0, y1, H, kind in items:
        zb, zt = min(h(y0), h(y1)) - .4, max(h(y0), h(y1)) + H
        a, b = x - w / 2, x + w / 2
        if kind == "tile":                                # 漆喰と瓦
            m.block((a, y0, zb), (b, y1, zt), T["conc_white"], tint=(1.0, 1.02, 1.06))
            m.block((a - .02, y0 - .01, zb), (b + .02, y1 + .01, zb + .65), T["conc"], tint=(.72, .75, .84))
            coping(m, T, x, y0 - .04, y1 + .04, zt)
        elif kind == "plain":
            m.block((a, y0, zb), (b, y1, zt), T["conc_white"], tint=(1.03, 1.05, 1.10))
            m.block((a - .03, y0 - .02, zt), (b + .03, y1 + .02, zt + .05), T["conc"], tint=.7)
        elif kind == "cb":
            m.block((a, y0, zb), (b, y1, zt), T["cb"], tint=1.12)
            m.block((a - .02, y0 - .02, zt), (b + .02, y1 + .02, zt + .06), T["conc"], tint=1.05)
        elif kind == "panel":                             # 白い板の塀と、すきまの暗い筋
            m.block((a, y0, zb), (b, y1, zb + .55), T["conc"], tint=(.8, .83, .9))
            for u in np.arange(y0 + .02, y1 - .05, .92):
                m.block((a + .03, u, zb + .55), (b - .03, min(u + .86, y1), zt), T["white"], tint=np.array([1.02, 1.05, 1.10]) * m.jitter(.03, 0))
        elif kind == "wood":
            m.block((a, y0, zb), (b, y1, zb + .7), T["cb"])
            m.block((a + .04, y0, zb + .7), (b - .04, y1, zt), T["wood_old"], tint=.8)
            m.block((a, y0, zt), (b, y1, zt + .05), T["wood_old"], tint=.6)
        elif kind == "hedge":
            m.block((a - .12, y0, zb), (b + .12, y1, zb + .75), T["cb"])
            m.hedge((x, y0), (x, y1), .55, zb + .75, zt, M["leaf_deep"], 110, .13, .5, T["green"])
        elif kind == "gate":
            m.block((a, y0, zb), (b, y0 + .32, zt), T["tile"], tint=.9)
            m.block((a, y1 - .32, zb), (b, y1, zt), T["tile"], tint=.9)
            for u in np.arange(y0 + .4, y1 - .36, .11):
                m.box((x - .015, u, zb + .5), (x + .015, u + .03, zt - .25), T["alu_dark"])
            m.box((x - .02, y0 + .34, zt - .3), (x + .02, y1 - .34, zt - .22), T["alu_dark"])


def rain(w):
    T, M, S, c, h = w.T, w.M, RAIN, w.c["Rain"], HR
    y = np.r_[np.arange(-22, 24, 1.0), np.arange(24, 40, .5), np.arange(40, 86.1, 1.0)]
    P = np.column_stack([np.zeros(len(y)), y])

    def road(m):
        k = y <= 26.01
        ribbon(m, P[k], h(y[k]), (-.9, 1.2, RW), (.02, .015, 0), (T["asphalt"],) * 2, 1.0, y[k])
        ribbon(m, P[k], h(y[k]), (-RW, -1.9, -.9), (0, .018, .022), (T["asphalt"],) * 2, .55, y[k])      # 右側の、濃い継ぎ足し
        ribbon(m, P[k], h(y[k]), (-.915, -.885), (.024, .024), (T["black"],), 1.0, y[k])
        k = y >= 25.99
        ribbon(m, P[k], h(y[k]), (-RW, 0, RW), (0, .02, 0), (T["asphalt"],) * 2, .92, y[k])
    put("Rain_Road", c, S, road, 51)

    def drains(m):                                        # 側溝のふたと、道のふち
        for side in (-1, 1):
            ribbon(m, P, h(y), sorted((side * (RW - .05), side * (RW + .9))), (-.02, -.02), (T["gutter"],), .8, y)       # 塀の足元まで
            for a in np.arange(-22, 86, 4.0):
                b = min(a + 4.0, 86)
                z = (h(a) + .02, h(b) + .02)
                p = [(side * (RW + .22), a), (side * (RW + .22), b)]
                grate(m, T, *p, z, .42)
    put("Rain_Drains", c, S, drains, 52)

    def marks(m):                                         # ひし形の標示
        for y0, a, b, t in ((17.8, .98, 2.02, .30), (46.8, 1.72, 3.15, .42)):
            q = np.array([(0, -1), (1, 0), (0, 1), (-1, 0)], float)
            for i in range(4):
                e, f = q[i], q[(i + 1) % 4]
                u = np.linspace(0, 1, 9)[:, None]
                o, n_ = e + (f - e) * u, (e + (f - e) * u) * (1 - t)
                G = np.stack([np.column_stack([v[:, 0] * a, y0 + v[:, 1] * b, h(y0 + v[:, 1] * b) + .034]) for v in (n_, o)], 1)
                m.grid(G, T["line_new"], 1.0, smooth=False)
        g = (h(24.0) - h(22.0)) / 2.0
        manhole(m, T, (-.63, 23.1, h(23.1) + .02), .33, unit((0, -g, 1)))
        manhole(m, T, (.5, 62.0, h(62.0) + .02), .33, unit((0, -.16, 1)))
    put("Rain_Marks", c, S, marks, 53)

    xl, xr = -(RW + .62), RW + .62

    def walls(m):
        stepped(m, T, M, xl, [(-22, -17, 1.5, "cb"), (-17, -12, 1.5, "hedge"), (-12, -8.5, 1.6, "gate"), (-8.5, -2, 1.5, "tile"), (-2, 3, 1.5, "tile"), (3, 7, 1.7, "plain"), (7, 11, 1.7, "plain"), (11, 15.4, 1.75, "panel"),
                                 (15.4, 20.2, 1.62, "panel"), (20.2, 22.6, 1.35, "tile"), (22.6, 25.2, 1.35, "tile"), (25.2, 29.5, 1.40, "tile"), (29.5, 32.0, 1.6, "gate"), (32.0, 36, 1.35, "cb"),
                                 (36, 40, 1.35, "cb"), (40, 45, 1.3, "panel"), (45, 49, 1.5, "wood"), (49, 53, 1.5, "wood"), (53, 56, 1.6, "gate"), (56, 61, 1.4, "tile"), (61, 66, 1.4, "tile"), (66, 72, 1.4, "cb"),
                                 (72, 78, 1.4, "hedge"), (78, 86, 1.4, "plain")], h)
        stepped(m, T, M, xr, [(-22, -16, 1.4, "tile"), (-16, -11, 1.4, "cb"), (-11, -8, 1.6, "gate"), (-8, -2, 1.5, "wood"), (-2, 4, 1.5, "hedge"), (4, 9, 1.6, "cb"), (9, 13, 1.6, "cb"), (13, 17.5, 1.3, "cb"),
                                  (17.5, 21, 1.3, "cb"), (21, 24, 1.25, "cb"), (24, 27.5, 1.3, "cb"), (27.5, 30.5, 1.6, "gate"), (30.5, 35, 1.3, "tile"), (35, 40, 1.3, "tile"), (40, 46, 1.3, "panel"), (46, 52, 1.4, "plain"),
                                  (52, 57, 1.4, "plain"), (57, 60, 1.6, "gate"), (60, 66, 1.4, "wood"), (66, 73, 1.4, "tile"), (73, 86, 1.4, "cb")], h)
    put("Rain_Walls", c, S, walls, 54)

    # 塀の奥の家。前の塀は上で作ったので、はぶく
    r = np.random.default_rng(55)
    styles = ["kawara", "hip", "old", "kawara", "gable", "big", "hip", "flat", "kawara"]
    for side in (-1, 1):
        for i in range(9):
            y0 = -16.0 + i * 12.0
            if y0 > 80:
                continue
            k = styles[(i + (3 if side > 0 else 0)) % 9]
            z = h(np.array([y0 - 6, y0 + 6])).max() + .15
            put("Rain_House_%s%d" % ("LR"[side > 0], i), c, S, lambda m, k=k: homes.house(m, T, M, k, front=False), 560 + i + 20 * (side > 0), x=side * (RW + .72), y=y0, z=z, turn=-side * math.pi / 2)
        X = np.array([side * 21.0] * 12) + r.normal(0, 1.0, 12)      # 裏の庭木
        Y = np.linspace(-14, 80, 12)
        p = np.stack(S.world(X, Y), 1)
        street.strew("Rain_Back_Trees_" + "LR"[side > 0], c, w.G.c, np.column_stack([p, tm.height(p[:, 0], p[:, 1])]), [w.G[k] for k in r.choice(["oak", "camphor", "maple", "shii"], 12)], r.uniform(0, 6.28, 12), r.uniform(.7, 1.0, 12))

    def poles(m):
        L = [(-2.98, 5.0), (-2.99, 21.3), (-3.12, 31.0), (-3.18, 58.0), (-3.18, 84.0)]
        R_ = [(3.10, -4.0), (3.10, 28.3), (3.14, 54.0), (3.14, 79.0)]
        for q, tr in ((L, (0, 1, 3)), (R_, (0, 2))):
            for i, (a, b) in enumerate(q):
                pole(m, T, a, b, h(b), 11.0, 2, i in tr, 0.0, i == 1 and a < 0)
                if i:
                    street.span(m, T, (*q[i - 1], h(q[i - 1][1])), (a, b, h(b)), 0, 0, 11.0, .018)
        a, b = L[1], R_[1]
        wire(m, T, (*a, h(a[1]) + 7.0), (*b, h(b[1]) + 7.2), .03, .012)
        wire(m, T, (*L[2], h(31.0) + 6.6), (4.6, 36.0, h(36) + 5.2), .04, .010)
        x, y0 = L[2]                                       # 奥の電柱の標識と、足もとの黄と黒の目じるし
        z = h(y0)
        m.beam((x - .02, y0 - .16, z + 2.52), (x - .32, y0 - .2, z + 2.52), .03, .03, T["steel"])
        for kind, dz in ((sign_limit, 2.56), (sign_nopark, 2.03)):
            kind(m, T, (x - .20, y0 - .23, z + dz), (0, -1, 0), r=.235)
        m.box((x - .37, y0 - .235, z + 1.66), (x - .03, y0 - .225, z + 1.76), T["paint"], (.88, .88, .86))
        m.text("8-20", (x - .20, y0 - .24, z + 1.675), (1, 0, 0), (0, 0, 1), .10, T["paint"], srgb("#2C5FA8"), align=.5)
        for i in range(8):
            m.lathe([(.168, 0), (.166, .16)], T["paint"], (x, y0, z + .55 + i * .16), 12, tint=srgb("#E8B62A") if i % 2 else (.03, .03, .03))
    put("Rain_Poles", c, S, poles, 57)
    put("Rain_Car", c, S, lambda m: car(m, T, "sedan", (.46, .52, .59), (0, 0, 0), 0.0, low=(.38, .43, .50), lamp=(.13, .03, .04), pane=.80), 58, x=-1.54, y=28.0, z=float(h(28.0)) + .01, scale=1.10)

    def pots(m):                                          # 植木鉢
        for i, (a, b, s, leaf) in enumerate([(-2.94, 18.9, 1.35, "leaf_deep"), (-3.02, 19.6, .9, "leaf_olive"), (-2.98, 27.2, 1.0, "leaf_green"), (-3.02, 28.0, .85, "leaf_deep"), (-2.95, 12.4, 1.1, "leaf_rust"),
                                             (2.98, 20.8, 1.05, "leaf_deep"), (3.02, 21.6, .8, "leaf_green"), (3.0, 33.0, 1.0, "leaf_olive"), (3.0, 11.2, 1.0, "leaf_green")]):
            if i in (0, 5):                               # 四角いプランター
                z = h(b) + .03
                m.block((a - .13, b - .30, z), (a + .13, b + .30, z + .26), T["paint"], tint=(.20, .24, .30))
                m.bush((a, b, z + .48), .34 * s, M[leaf], 260, .085, .5, 1.15, T["green"])
            else:
                pot(m, T, M, (a, b, h(b) + .03), .15 * s, .24 * s, leaf, 90, .42 * s, (.16, .19, .25) if i % 2 else (.34, .20, .14))
    put("Rain_Pots", c, S, pots, 59)

    def leaves(m):                                        # ぬれた落ち葉
        r = m.rng
        n = 1500
        side = r.random(n)
        x = np.where(side < .55, RW - np.abs(r.exponential(.42, n)), np.where(side < .8, -RW + np.abs(r.exponential(.30, n)), r.uniform(-RW, RW, n)))
        y = r.uniform(9, 48, n)
        k = np.abs(x) < RW + .3
        p = np.column_stack([x, y, h(y) + .035])[k]
        leaf_quads(m, M["leaf_gold"], p, unit(np.array([0, 0, 1.0]) + r.normal(0, .22, (len(p), 3))), r.uniform(.045, .10, len(p)), r.uniform(.6, 1.0, len(p)))
    put("Rain_Leaves", c, S, leaves, 60)

    def twigs(m):                                         # 左の庭の裸木
        for x, y0, H in ((-4.7, 16.5, 4.6), (-5.0, 24.0, 4.2), (4.9, 34.0, 4.4), (-4.9, 40.0, 4.5)):
            p = np.array([x, y0, h(y0) + .1])
            q = catmull([p, p + (.1, .05, H * .3), p + (.25 if x < 0 else -.25, .1, H * .55)], 5)
            m.tube(q, np.linspace(.10, .06, len(q)), M["bark_dark"], 7)
            for k in range(5):
                a = m.rng.uniform(0, 6.28)
                grow_bare(m, M["bark_dark"], q[-1 - k % 3], (math.cos(a), math.sin(a), .9), H * .38, .035, 4, .12, .2)
    put("Rain_Bare_Trees", c, S, twigs, 61)


def rain_front(w, coll):
    """画像の手前だけにある、ぼけた電柱と看板。町のほかの場面では使わない"""
    T = w.T

    def fn(m):
        x, y = 1.045, 6.2
        z = HR(y)
        m.tube([(x, y, z - .3), (x, y, z + 7)], [.19, .165], T["pole"], 16, tint=(.34, .36, .48))
        for d in (1.55, 2.75, 3.3):
            m.lathe([(.192, 0), (.192, .05)], T["steel_dark"], (x, y, z + d), 16)
        m.box((x - .10, y - .36, z + 1.9), (x + .05, y - .17, z + 2.35), T["steel"], (.5, .52, .66))
        p = np.array([1.145, y - .28, 3.79])              # 駐車禁止の看板
        m.box((p[0] - .165, p[1], p[2] - .95), (p[0] + .165, p[1] + .012, p[2]), T["paint"], (.24, .27, .43))
        disc(m, p + (0, -.004, -.15), (0, -1, 0), .125, T["paint"], srgb("#8E3A52"), inner=.088)
        m.text("駐車禁止", p + (0, -.006, -.33), (1, 0, 0), (0, 0, 1), .15, T["paint"], srgb("#4C5C9C"), vertical=True)
    return put("Rain_Front_Pole", coll, RAIN, fn, 62)


# ------------------------------------------------------------------ 坂道の住宅地
HS = tm.SLOPE_PROFILE


def oriel_house(m, T, M):
    """右の手前：高い石垣の上の家。2階に、板で囲った箱型のベランダ"""
    f = homes
    x0, x1, y0, y1, z0, z1 = 4.46, 12.5, 11.0, 26.0, -.6, 6.6
    f.box_house(m, T, x0, y0, x1, y1, z0, z1, "stucco", (.74, .73, .68))
    f.flat_roof(m, T, x0 - .1, y0 - .1, x1, y1, z1, .3, "stucco", (.74, .73, .68))
    W, F = f.Face((x0, y1), (x0, y0)), f.Face((x0, y0), (x1, y0))        # 道に面した壁（左はしが奥）
    a, b, d = y1 - 23.7, y1 - 19.6, .50                   # ベランダ
    W.box(m, a, b, 1.10, 1.24, 0, d, T["conc"], (.42, .42, .44))
    for u0, u1, o0, o1 in ((a, b, d - .09, d), (a, a + .09, 0, d - .09), (b - .09, b, 0, d - .09)):
        W.box(m, u0, u1, 1.12, 3.55, o0, o1, T["stucco"], (.74, .73, .66))
    for i in range(4):                                    # 上の手すり
        W.box(m, a - .03, b + .03, 3.58 + i * .13, 3.66 + i * .13, d - .07, d + .02, T["alu_dark"], .8)
        W.box(m, b - .06, b + .03, 3.58 + i * .13, 3.66 + i * .13, 0, d, T["alu_dark"], .8)
    f.window(m, T, W, (a + b) / 2, 1.4, 2.6, 2.6, "alu_dark", sill=False)
    f.window(m, T, W, (a + b) / 2 - .3, -.5, 1.7, 1.35, "alu", curtain=.9)
    f.window(m, T, W, b + .55, -.2, .55, .95, "alu_dark", curtain=.7)
    f.window(m, T, W, b + 2.3, 1.5, 1.0, 1.6, "alu_dark")
    f.window(m, T, W, b + 2.2, 3.9, .6, 1.5, "alu_dark")
    f.window(m, T, F, 2.5, 2.4, 1.8, 1.4, "alu_dark")
    m.rod((x0 - .07, 18.9, z0), (x0 - .07, 18.9, z1), .045, T["steel_dark"], 6)
    m.rod((x0 - .07, y1 - .15, z0), (x0 - .07, y1 - .15, z1), .04, T["alu_dark"], 5)


def slope_left_house(m, T, M):
    """左の手前：クリーム色の家の角"""
    f = homes
    col = (.74, .70, .63)
    x0, x1, y0, y1, z0, z1 = -10.0, -2.72, 1.0, 13.25, -3.4, 6.6
    f.box_house(m, T, x0, y0, x1, y1, z0, z1, "stucco", col)
    f.roof(m, T, x0, y0, x1, y1, z1, "hip", .42, .5, "slate", None, "stucco")
    E, B = f.Face((x1, y0), (x1, y1)), f.Face((x1, y1), (x0, y1))        # 道に面した壁（右はしが奥）
    f.window(m, T, E, 10.95, 2.62, 1.15, 1.5, "alu_dark", curtain=.75)
    for u, k in ((10.02, .72), (11.86, .60)):             # よろい戸
        E.box(m, u - .32, u + .32, 2.50, 4.25, .05, .13, T["wood_old"], k)
        for z in np.arange(2.56, 4.2, .075):
            E.box(m, u - .27, u + .27, z, z + .03, .13, .145, T["wood_old"], k * 1.25)
    E.box(m, 10.3, 11.6, 2.50, 2.60, .02, .14, T["wood_old"], .55)
    E.box(m, 5.5, 9.85, 2.02, 2.20, 0, .20, T["stucco"], col)              # ひさし
    E.box(m, 5.4, 9.92, 2.20, 2.26, 0, .24, T["alu_dark"], .7)
    f.window(m, T, E, 9.65, 1.12, .34, .38, "alu_dark")
    f.window(m, T, E, 7.6, .0, 1.2, 1.75, "alu_dark")
    m.rod((x1 + .06, y1 - .10, z0), (x1 + .06, y1 - .10, z1), .045, T["white"], 6, tint=.8)
    f.window(m, T, B, 2.4, 2.4, 1.6, 1.2, "alu_dark")


def slant(m, x0, x1, y0, y1, a, b, deep, mat, cap=None, tint=None, over=.05):
    """上のはしが坂に沿って傾く塀。a, b=手前と奥の、上のはしの高さ"""
    n = max(1, int((y1 - y0) / 2.0))
    for i in range(n):
        p, q = y0 + (y1 - y0) * i / n, y0 + (y1 - y0) * (i + 1) / n
        zp, zq = a + (b - a) * i / n, a + (b - a) * (i + 1) / n
        for x, f in ((x1, 1), (x0, -1)):
            v = [(x, p, zp - deep), (x, q, zq - deep), (x, q, zq), (x, p, zp)]
            m.add(v, [(0, 1, 2, 3)[::f]], mat, tint, uv=[[(p, zp - deep), (q, zq - deep), (q, zq), (p, zp)][::f]])
        m.add([(x0, p, zp), (x1, p, zp), (x1, q, zq), (x0, q, zq)], [(0, 1, 2, 3)], mat, tint, uv=[[(0, p), (x1 - x0, p), (x1 - x0, q), (0, q)]])
    for y, z, f in ((y0, a, 1), (y1, b, -1)):
        m.add([(x0, y, z - deep), (x1, y, z - deep), (x1, y, z), (x0, y, z)], [(0, 1, 2, 3)[::f]], mat, tint, uv=[[(x0, z - deep), (x1, z - deep), (x1, z), (x0, z)][::f]])
    if cap is not None:
        m.beam(((x0 + x1) / 2, y0 - over, a + .04), ((x0 + x1) / 2, y1 + over, b + .04), x1 - x0 + over * 2, .09, cap)


def brick_flats(m, T, M):
    """左：れんがの壁に、白い腰壁の小さなベランダが段ちがいに並ぶ集合住宅"""
    f = homes
    red = (.92, .96, 1.0)
    for y0, y1, zb, n in ((23.6, 29.4, -5.17, 6), (29.4, 36.2, -6.45, 6)):
        x0, x1, h, d = -14.0, -4.33, 2.71, .93
        z1 = zb + n * h + .3
        f.box_house(m, T, x0, y0, x1, y1, zb - 3, z1, "brick", red)
        f.flat_roof(m, T, x0, y0, x1, y1, z1, .6, "conc_white")
        E, S_ = f.Face((x1, y0), (x1, y1)), f.Face((x0, y0), (x1, y0))
        for k in range(1, n):
            z = zb + k * h
            a, b = .45, 2.05
            E.box(m, a, b, z - .16, z, 0, d, T["conc_white"], .92)
            for u0, u1, o0 in ((a, a + .09, 0), (a, b, d - .09)):        # 手前と、道に面した白い腰壁
                E.box(m, u0, u1, z - .16, z + 1.18, o0, d, T["conc_white"], (.74, .73, .69))
                E.box(m, u0 - .015, u1 + .015, z + 1.18, z + 1.22, o0, d + .015, T["alu_dark"], .8)
            E.box(m, b - .06, b, z - .16, z + h - .16, 0, d, T["steel_dark"], .9)              # 奥の仕切り
            E.box(m, a, b, z, z + h - .16, .0, .03, T["steel_dark"], .8)
            E.box(m, a + .02, a + .07, z + 1.2, z + h - .16, d - .07, d - .02, T["alu"])
            for i in range(3):                            # 物干しの金具
                m.rod(E.p(b - .12, z + 1.25, .20 + i * .20), E.p(b - .12, z + 2.25, .32 + i * .20), .018, T["alu"], 6, tint=1.2)
            f.window(m, T, E, 3.4, z + .85, 1.5, 1.25, "alu_dark")
            f.window(m, T, S_, S_.L - 3.2, z + .9, .8, 1.1, "alu_dark")
            f.window(m, T, S_, 2.2, z + .9, 1.5, 1.1, "alu_dark")
        m.rod((x1 + .08, y0 + .25, zb - 2), (x1 + .08, y0 + .25, z1), .045, T["white"], 6, tint=.85)


def slope_houses(m, T, M):
    """右の2軒目：黒い屋根と、手すりのベランダ"""
    f = homes
    x0, x1, y0, y1 = 5.3, 13.0, 31.0, 41.0
    z0 = -3.9
    f.box_house(m, T, x0, y0, x1, y1, z0 - 3, z0 + 6.2, "stucco", (.72, .71, .70))
    f.roof(m, T, x0, y0, x1, y1, z0 + 6.2, "gable", .30, .7, "steel_dark", "y", "stucco", (.72, .71, .70), gutter="steel_dark", tint=1.3)
    W, F = f.Face((x0, y1), (x0, y0)), f.Face((x0, y0), (x1, y0))
    f.balcony(m, T, W, 4.6, 9.6, z0 + 2.95, 1.05, "alu_dark", pole=False)
    f.window(m, T, W, 7.2, z0 + 3.0, 2.6, 2.0, "alu_dark", sill=False)
    f.window(m, T, W, 2.4, z0 + 3.8, 1.5, 1.2, "alu_dark")
    f.balcony(m, T, F, .4, 5.2, z0 + 2.95, 1.1, "alu_dark", pole=False)
    f.window(m, T, F, 2.8, z0 + 3.0, 2.6, 2.0, "alu_dark", sill=False)
    f.window(m, T, F, 2.8, z0 + .4, 2.6, 2.0, "alu_dark")


def slope(w):
    T, M, S, c = w.T, w.M, SLOPE, w.c["Slope"]
    put("Slope_Cream_House", c, S, lambda m: slope_left_house(m, T, M), 71)
    put("Slope_Brick_Flats", c, S, lambda m: brick_flats(m, T, M), 72)
    put("Slope_Oriel_House", c, S, lambda m: oriel_house(m, T, M), 73)
    put("Slope_Dark_House", c, S, lambda m: slope_houses(m, T, M), 74)

    def fronts(m):
        """道に面した塀・門・生け垣・石垣"""
        r = m.rng
        xl, xr = -1.92, 4.52
        g = lambda y, H: float(HS(y)) + H
        # 左
        slant(m, xl - .16, xl + .16, 3.0, 9.25, 1.77, .40, 3.0, T["stucco"], T["conc_white"], (.66, .64, .61))
        for y, z, k in ((6.4, .95, 1.0), (7.3, .80, .9), (8.3, .72, 1.15), (9.2, .35, .8), (10.4, .25, 1.0)):
            m.bush((xl - .40, y, z), (.30, .44 * k, .66 * k), M["leaf_green"], int(560 * k), .075, .55, 1.2, T["green"])
        for a, b, za, zb in ((9.44, 10.5, .66, .42), (11.2, 12.4, .27, .03)):      # 縦の格子の門扉
            top = lambda y: za + (zb - za) * (y - a) / (b - a)
            for y in np.arange(a, b, .125):
                m.box((xl - .02, y, top(y) - 1.7), (xl + .02, y + .045, top(y)), T["wood_old"], (1.75, 1.5, 1.0))
            for q in (-.13, -1.45):
                m.beam((xl - .035, a, top(a) + q), (xl - .035, b, top(b) + q), .04, .06, T["wood_old"], (1.6, 1.4, .95))
            m.block((xl - .10, a - .20, za - 2.8), (xl + .10, a - .03, za + .10), T["wood_old"], tint=.6)
        slant(m, -2.95, xl + .10, 12.55, 23.4, .30, -1.98, 3.4, T["retain"], None, (.62, .64, .72))                # 灰色の石の塀
        for a in np.arange(23.4, 42, 3.1):
            z = g(a, 1.05)
            m.block((xl - .12, a, z - 2.5), (xl + .12, a + 3.1, z), T["cb"], T["conc"])
        for _ in range(30):                               # 集合住宅の前の植え込み
            y = r.uniform(13, 36)
            m.bush((r.uniform(-4.1, -2.6), y, g(y, r.uniform(1.9, 2.9))), r.uniform(.5, .9), M[str(r.choice(["leaf_deep", "leaf_green", "leaf_olive", "leaf_bush"]))], 420, .085, .55, 1.1, T["green"])
        # 右：高い石垣と、その上の植木
        slant(m, 4.28, 4.75, 4.0, 22.2, 4.29, .26, 5.5, T["conc"], None, (.80, .80, .80))
        for y in np.arange(14.0, 21.8, .62):
            z = 4.29 + (y - 4.0) * (.26 - 4.29) / 18.2
            m.bush((4.52, y, z + .36), (.20, .30, .52), M["leaf_deep" if r.random() < .6 else "leaf_green"], 300, .07, .5, 1.3, T["green"])
        m.box((4.20, 16.0, 1.02), (4.30, 16.7, 1.32), T["steel_dark"], 1.4, bevel=.02)
        y0 = 24.3                                         # 門柱と格子の門
        z = g(y0, 0)
        m.block((xr - .05, y0, z - 1), (xr + .45, y0 + .5, z + 2.35), T["tile"], T["conc"], tint=(.30, .30, .34))
        m.box((xr - .065, y0 + .12, z + 1.55), (xr - .05, y0 + .38, z + 1.8), T["paint"], (.8, .8, .78))
        for y in np.arange(y0 + .6, y0 + 3.0, .16):
            m.box((xr + .1, y, z - .9), (xr + .14, y + .035, z + 1.75), T["alu_dark"], .8)
        for q in (z + 1.6, z - .1):
            m.box((xr + .09, y0 + .5, q), (xr + .15, y0 + 3.05, q + .06), T["alu_dark"], .8)
        slant(m, xr, xr + .24, y0 + 3.1, 46.0, g(y0 + 3.1, 3.7), g(46, 3.4), 5.0, T["conc"], None, (.50, .51, .58))
        m.block((xr + .2, 28.0, -12), (13.2, 45.0, -3.95), T["retain"], T["yard"])
        for _ in range(22):
            y = r.uniform(27.6, 44)
            m.bush((xr + r.uniform(.3, .8), y, g(y, r.uniform(3.9, 5.2))), r.uniform(.4, .8), M[str(r.choice(["leaf_deep", "leaf_green", "leaf_olive"]))], 400, .085, .5, 1.1, T["green"])
    put("Slope_Fronts", c, S, fronts, 75)

    def things(m):
        """電柱・電線・標識"""
        n = lambda x, y: (x, y, float(HS(y)))
        L = [(-1.72, 19.5, 1), (-1.78, 48.0, 1), (-1.55, 65.5, 1), (-2.2, 92.0, 0), (-2.75, 122.0, 1), (-3.6, 150.0, 0), (-5.3, 178.0, 1), (-6.7, 206.0, 0), (-6.8, 236.0, 1)]
        R_ = [(4.62, 91.0, 1), (4.05, 121.0, 0), (2.35, 153.0, 1), (-.05, 194.0, 0), (-.35, 228.0, 1)]
        for q in (L, R_):
            for i, (x, y, tr) in enumerate(q):
                pole(m, T, *n(x, y), 11.8, 2, bool(tr), 0.0, i in (0, 1, 4), True)
                if i:
                    street.span(m, T, n(*q[i - 1][:2]), n(x, y), 0, 0, 11.8, .02)
        street_arm(m, T, n(*L[0][:2]), 4.3, (1, -.1), 1.5)
        for a, b, z in ((L[0], (6.4, 39), 9.8), (L[1], R_[0], 10.2), (L[2], R_[0], 10.4), (L[3], R_[0], 9.6), (L[4], R_[1], 10.8), (L[4], R_[1], 9.4), (L[5], R_[2], 10.6), (L[6], R_[3], 10.4)):
            for k in range(2):                            # 道をまたぐ電線
                p, q = n(*a[:2]), n(*b[:2])
                wire(m, T, (p[0], p[1], p[2] + z - k * .5), (q[0], q[1], q[2] + z - 1.2 - k * .5 + (.0 if len(b) == 3 else -1.6)), .035 + .01 * k, .008)
        # 標識。画像の高さに合わせて、柱を長めにした
        sign_post(m, T, n(-1.62, 15.6), (.05, -1, 0), [], 3.2)
        c_ = np.array([-1.62, 15.56, 1.6 - 185 / 2400 * 15.6])
        school_sign(m, T, c_, (0, -1, 0), .205)
        m.box(c_ + (-.13, -.004, -.30), c_ + (.13, .01, -.225), T["paint"], (.88, .88, .86))
        m.text("通学路", c_ + (0, -.006, -.288), (1, 0, 0), (0, 0, 1), .062, T["paint"], (.05, .05, .05), align=.5)
        y = 24.8
        m.tube([n(-1.50, y), np.array(n(-1.50, y)) + (0, 0, 4.0)], .026, T["steel"], 8, tint=1.2)
        for kind, py in ((sign_limit, 560), (sign_nopark, 600)):
            kind(m, T, (-1.50, y - .05, 1.6 - (py - 350) / 2400 * y), (0, -1, 0), r=.19)
    put("Slope_Street_Things", c, S, things, 76)
    # 向かいの斜面の集合住宅
    for i, (x, y, key) in enumerate(((-15.5, 135.5, "small_flats_0"), (22.0, 135.5, "flats_0"), (-24.0, 240.0, "flats_1"), (7.6, 166.0, "small_flats_2"))):
        wide = {"flats_1": 18, "flats_0": 15}.get(key, 12)
        z = max(float(S.height(x + a, y + b)) for a in (-wide, 0, wide) for b in (0, 5)) + .17                # 裏は斜面にもぐる
        k = .55 if i == 3 else 1.0
        w.K.copy(key, "Slope_Flats_%d" % i, c, S, x, y, z, 0.0, (k, 1, 1))

    row = [(4.3, 71.0, "house_kawara_1"), (4.3, 84.0, "house_hip_3"), (4.3, 97.0, "house_flat_0"), (4.3, 110.0, "house_gable_3"), (4.3, 123.0, "house_hip_5")]          # 右の道ぞい（道を向く）
    back = [(26.5, 66, "house_hip_0"), (39.0, 66, "house_kawara_2"), (26.5, 82, "house_flat_1"), (39.0, 82, "house_gable_1"), (26.5, 98.5, "house_big_1"), (39.0, 98.5, "house_hip_2"), (26.5, 115, "house_gable_4"), (39.0, 115, "house_kawara_4")]
    for i, (x, y, key) in enumerate(row + back):
        side = i < len(row)
        at = [(0, 6), (0, -6), (12, 6), (12, -6)] if side else [(-6, 0), (6, 0), (-6, 12), (6, 12)]
        w.K.copy(key, "Slope_House_%d" % i, c, S, x, y, max(float(S.height(x + a, y + b)) for a, b in at) + .17, -math.pi / 2 if side else 0.0)
    # 右の手前の家の裏の集合住宅。手前の家並みは、この建物の陰になる
    w.K.copy("flats_3", "Slope_Flats_Behind", c, S, 12.7, 6.0, .6, -math.pi / 2)

    def surface(m):                                       # 日ざしで白く見える、コンクリート舗装の坂
        y = np.arange(64, 236.1, 2.0)
        P = np.column_stack([axis(y), y])
        ribbon(m, P, HS(y + .06 * axis(y)), (-2.35, 0, 2.35), (.03, .05, .03), (T["asphalt"],) * 2, (1.62, 1.75), y)
    put("Slope_Road_Surface", c, S, surface, 78)

    def patches(m):                                       # 舗装の継ぎはぎとマンホール
        for x, y, a, b, t in ((.9, 88, 1.5, 7, .55), (1.4, 77, 1.1, 3.4, .72), (0.0, 128, 1.6, 6, .8), (-1.4, 160, 1.4, 8, .75)):
            q = np.linspace(-b, b, 7)
            G = np.stack([np.column_stack([np.full(7, axis(y) + x - .6 + s * a), y + q, HS(y + q + .06 * x) + .065]) for s in (-1, 1)], 1)
            m.grid(G[:, ::-1], T["asphalt"], t, smooth=False)
        for x, y in ((-.9, 82), (.7, 90), (1.4, 96), (.1, 130), (-2.0, 158), (-3.2, 199)):
            g_ = float(HS(y + .5) - HS(y - .5))
            manhole(m, T, (axis(y) + x * .7, y, float(HS(y + .06 * x)) + .07), .36, unit((0, -g_, 1)))
    put("Slope_Patches", c, S, patches, 77)
