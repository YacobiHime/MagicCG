# -*- coding: utf-8 -*-
"""絨毯・額の絵・壁紙・布の絵柄。すべて numpy で描いて、.blend に埋め込む（外部の画像は使わない）"""

import math

import bpy
import numpy as np


def hexc(h):
    """'#RRGGBB' → 0〜1（画像の画素にそのまま入れる sRGB の値）"""
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)])


def image(name, rgb):
    """(H, W, 3) の配列（上の行が画像の上）→ 埋め込み画像"""
    H, W = rgb.shape[:2]
    old = bpy.data.images.get(name)
    if old:
        bpy.data.images.remove(old)
    im = bpy.data.images.new(name, W, H)
    px = np.ones((H, W, 4), np.float32)
    px[..., :3] = np.clip(rgb[::-1], 0, 1)
    im.pixels.foreach_set(px.ravel())
    im.pack()
    return im


def fbm(H, W, rng, base=4, octaves=5, gain=.5):
    """なめらかなむら（0〜1）"""
    out, amp, tot = np.zeros((H, W)), 1.0, 0.0
    for o in range(octaves):
        n = base * 2 ** o
        g = rng.random((n + 2, n + 2))
        y, x = np.linspace(0, n, H, endpoint=False), np.linspace(0, n, W, endpoint=False)
        i, j = y.astype(int), x.astype(int)
        fy, fx = (y - i)[:, None], (x - j)[None]
        fy, fx = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx)
        a = g[i][:, j] * (1 - fx) + g[i][:, j + 1] * fx
        b = g[i + 1][:, j] * (1 - fx) + g[i + 1][:, j + 1] * fx
        out += amp * (a * (1 - fy) + b * fy)
        tot += amp
        amp *= gain
    return out / tot


def lerp(a, b, k):
    k = np.asarray(k, np.float32)[..., None]
    return np.asarray(a, np.float32) * (1 - k) + np.asarray(b, np.float32) * k


def wrap(d):
    """繰り返し模様の中での、近い方の距離（-0.5〜0.5）"""
    return (d + .5) % 1 - .5


def step(x, a, b):
    k = np.clip((x - a) / (b - a), 0, 1)
    return k * k * (3 - 2 * k)


def strokes(a, n, size, rng, ang=0.0, amp=.05, asp=2.6, spread=.5):
    """下絵の色を拾って筆を置き、絵の具で描いたようにする"""
    H, W = a.shape[:2]
    out = a.copy()
    for _ in range(n):
        x, y = rng.uniform(0, W), rng.uniform(0, H)
        s = rng.uniform(.5, 1) * size
        t = ang + rng.normal(0, spread)
        c = a[min(int(y), H - 1), min(int(x), W - 1)] * (1 + rng.normal(0, amp)) + rng.normal(0, amp * .3, 3)
        r = int(s * asp) + 1
        x0, x1, y0, y1 = max(0, int(x) - r), min(W, int(x) + r + 1), max(0, int(y) - r), min(H, int(y) + r + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        u = (xx - x) * math.cos(t) + (yy - y) * math.sin(t)
        v = -(xx - x) * math.sin(t) + (yy - y) * math.cos(t)
        k = (u / (s * asp)) ** 2 + (v / s) ** 2 < 1
        q = out[y0:y1, x0:x1]
        q[k] = q[k] * .25 + c * .75
    return out


# ------------------------------------------------------------------ 額の絵
def _hill(W, rng, y, amp, base=3):
    return y + (fbm(1, W, rng, base, 5)[0] - .5) * amp


def landscape(name, W, H, sky, hills, water=None, seed=0, trees=None, house=False):
    """空・山並み・水面の風景。hills=[(高さ, 起伏, 色), ...]（高さは上からの割合）"""
    rng = np.random.default_rng(seed)
    y = np.linspace(0, 1, H)[:, None] * np.ones((1, W))
    a = lerp(hexc(sky[0]), hexc(sky[1]), step(y, 0, .55))
    if len(sky) > 2:                                              # 雲
        a = lerp(a, hexc(sky[2]), step(fbm(H, W, rng, 3), .50, .70) * step(y, .55, .1) * .8)
    for h, amp, col in hills:
        line = _hill(W, rng, h, amp)
        k = step(y - line[None], 0, .006)
        tex = .82 + .36 * fbm(H, W, rng, 12, 4)
        a = a * (1 - k[..., None]) + (hexc(col) * tex[..., None]) * k[..., None]
    if house:                                                    # 水辺の洋館
        x = np.linspace(0, 1, W)[None] * np.ones((H, 1))
        for x0, x1, y0, y1, col in ((.24, .78, .33, .56, "#A98468"), (.36, .52, .24, .56, "#B8937A"), (.62, .74, .27, .56, "#9C7762")):
            k = (x > x0) & (x < x1) & (y > y0) & (y < y1)
            a[k] = hexc(col)
            roof = (y > y0 - .07) & (y <= y0) & (x > x0 - .01 + (y0 - y) * .5) & (x < x1 + .01 - (y0 - y) * .5)
            a[roof] = hexc("#6B5A5E")
            win = k & (np.abs(((x - x0) * 26) % 1 - .5) < .22) & (np.abs(((y - y0) * 13) % 1 - .5) < .30)
            a[win] = hexc("#4C4450")
    if trees:
        yy, xx = np.mgrid[0:H, 0:W]
        rough = 6 * fbm(H, W, rng, 24, 2)
        for _ in range(trees[0]):
            cx, cy, r = rng.uniform(0, W), trees[1] * H + rng.normal(0, .03 * H), rng.uniform(.5, 1) * trees[2] * H
            k = np.hypot((xx - cx) / .8, yy - cy) + rough < r
            a[k] = hexc(trees[3]) * rng.uniform(.65, 1.3)
    if water:
        w0 = int(water[0] * H)
        n = H - w0
        src = a[np.clip(w0 - 1 - (np.arange(n) * .9).astype(int), 0, H - 1)]
        rip = (fbm(n, W, rng, 6, 3) - .5) * 10
        jj = np.clip(np.arange(W)[None] + rip, 0, W - 1).astype(int)
        ref = src[np.arange(n)[:, None], jj]
        a[w0:] = ref * .55 + hexc(water[1]) * .45
        a[w0:] *= 1 + .22 * (fbm(n, W, rng, 9, 2)[..., None] - .5)
    a = strokes(a, 2600, W * .014, rng, 0.0, .07, 2.4, .5)
    a = strokes(a, 2600, W * .006, rng, .3, .10, 2.2, .9)
    return image(name, a * .97)


def still_life(name, W=320, H=480, seed=5):
    """暗い背景に、窓の光と花（廊下の額）"""
    rng = np.random.default_rng(seed)
    y, x = np.linspace(0, 1, H)[:, None] * np.ones((1, W)), np.linspace(0, 1, W)[None] * np.ones((H, 1))
    a = lerp(hexc("#1E2418"), hexc("#7C7A3E"), step(np.hypot(x - .4, (y - .35) * 1.2), .55, .0))
    a = lerp(a, hexc("#3B2A1A"), step(y, .74, .78))
    for _ in range(26):
        cx, cy, r = rng.normal(.5, .15), rng.normal(.46, .10), rng.uniform(.025, .06)
        k = np.hypot(x - cx, (y - cy) * H / W) < r
        a[k] = hexc(rng.choice(["#C9B26A", "#B4623A", "#D9CFA8", "#5F7A3A", "#46602F", "#8E3B2E"])) * rng.uniform(.8, 1.15)
    k = (np.abs(x - .5) < .10 * (1 + .4 * np.sin((y - .6) * 14))) & (y > .58) & (y < .78)
    a[k] = hexc("#5C6E78")
    return image(name, strokes(strokes(a, 2400, 6, rng, .8, .08), 1600, 2.6, rng, 0, .1))


# ------------------------------------------------------------------ 絨毯
def rug(name, aspect, pal, seed=0, px=560):
    """中央に花形の紋、四隅に同じ紋の四半分、花の帯で縁取った絨毯。aspect=縦/横
    pal=(地, 地の柄, 紋, 明るい線, 帯, 帯の柄, 濃い線)"""
    rng = np.random.default_rng(seed)
    c = [hexc(h) for h in pal]
    W, H = px, int(px * aspect)
    X, Y = np.meshgrid(np.linspace(-1, 1, W), np.linspace(-aspect, aspect, H))
    d = np.minimum(1 - np.abs(X), aspect - np.abs(Y))

    def flower(x, y, r, n):
        t, q = np.arctan2(y, x), np.hypot(x, y)
        return q / (r * (.72 + .28 * np.abs(np.cos(n * t / 2))))
    a = np.tile(c[0], (H, W, 1))
    # 地の蔓草と小花
    v = np.sin(17 * X + 2.2 * np.sin(8 * Y)) * np.sin(17 * Y + 2.2 * np.sin(8 * X))
    a = lerp(a, c[1], step(np.abs(v), .10, .02) * .75)
    cell = .20
    gx, gy = (np.abs(X) + cell / 2) % cell - cell / 2, (np.abs(Y) + cell / 2) % cell - cell / 2
    f = flower(gx, gy, .055, 6)
    a = lerp(a, c[3], step(f, 1.02, .92) * .9)
    a = lerp(a, c[2], step(f, .62, .52))
    a = lerp(a, c[1], step(f, .25, .18))
    # 中央と四隅の紋
    ix, iy = 1 - .30, aspect - .30
    for ox, oy, r in ((0, 0, .46), (ix, iy, .40), (-ix, iy, .40), (ix, -iy, .40), (-ix, -iy, .40)):
        f = flower(X - ox, (Y - oy) / 1.15, r, 12)
        for q0, col in ((1.0, c[6]), (.96, c[4]), (.80, c[3]), (.76, c[2]), (.52, c[3]), (.49, c[0]), (.30, c[3]), (.27, c[4]), (.13, c[3])):
            a = lerp(a, col, step(f, q0 + .01, q0 - .01))
        t = np.arctan2((Y - oy) / 1.15, X - ox)
        ring = step(np.abs(f - .66), .07, .05) * step(np.cos(12 * t), .1, .5)
        a = lerp(a, c[1], ring)
        ring = step(np.abs(f - .40), .05, .035) * step(np.cos(12 * t + math.pi), .1, .5)
        a = lerp(a, c[4], ring)
    # 縁の帯
    s = np.where(1 - np.abs(X) < aspect - np.abs(Y), Y, X)
    for q0, q1, col in ((0, .30, c[6]), (.012, .055, c[4]), (.055, .068, c[3]), (.075, .225, c[4]), (.232, .245, c[3]), (.25, .29, c[2])):
        a = lerp(a, col, ((d >= q0) & (d < q1)).astype(float))
    p = .15
    f = flower((s + p / 2) % p - p / 2, d - .15, .058, 8)
    b = (d > .075) & (d < .225)
    a = lerp(a, c[5], step(f, 1.0, .9) * b)
    a = lerp(a, c[3], step(f, .55, .45) * b)
    a = lerp(a, c[0], step(f, .28, .2) * b)
    vine = np.abs(d - .15 - .045 * np.sin(s * 2 * np.pi / p + 1.5))
    a = lerp(a, c[3], step(vine, .008, .003) * b * step(f, 1.0, 1.1) * .8)
    dots = (np.abs((s * 26) % 1 - .5) < .24) & (((d > .02) & (d < .045)) | ((d > .258) & (d < .282)))
    a[dots] = c[3] * .92
    a *= (.86 + .28 * fbm(H, W, rng, 5, 4))[..., None]            # 色あせ
    a *= 1 + .10 * (rng.random((H, W, 1)) - .5)                   # 織り目
    return image(name, a)


def damask(name, px=512, seed=0):
    """リビングの赤い絨毯：入り組んだ唐草のまだら（上下左右につながる）"""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 2 * np.pi, px, endpoint=False)
    X, Y = np.meshgrid(t, t)
    a = np.zeros((px, px))
    for _ in range(48):
        k = rng.integers(-12, 13, 2)
        a += np.cos(k[0] * X + k[1] * Y + rng.uniform(0, 6.28) + 1.6 * np.sin(rng.integers(1, 5) * X + rng.integers(1, 5) * Y + rng.uniform(0, 6)))
    a /= a.std()
    b = np.cos(a * 2.6)
    big = np.zeros((px, px))
    for _ in range(24):
        k = rng.integers(-4, 5, 2)
        big += np.cos(k[0] * X + k[1] * Y + rng.uniform(0, 6.28))
    big /= big.std()
    c = lerp(hexc("#7C3C3E"), hexc("#925250"), step(b, -.2, .5))
    c = lerp(c, hexc("#6A3034"), step(b, -.45, -.8))
    c = lerp(c, hexc("#A87068"), step(b, .75, .98) * .6)
    c *= (1 + .10 * np.clip(big, -2, 2))[..., None]
    c *= 1 + .16 * (rng.random((px, px, 1)) - .5)
    return image(name, c)


# ------------------------------------------------------------------ 壁紙と布
def wallpaper(name, px=400, seed=0):
    """クリーム地に、葉をつないだ楕円の輪（半分ずらしの繰り返し）"""
    rng = np.random.default_rng(seed)
    u = (np.arange(px) + .5) / px
    X, Y = np.meshgrid(u, u)
    a = np.tile(hexc("#F0E2C4"), (px, px, 1))
    line, soft = hexc("#DFC48A"), hexc("#E8D3A4")
    for ox, oy in ((.5, .5), (0, 0)):
        x, y = wrap(X - ox), wrap(Y - oy)
        a = lerp(a, soft, step(np.abs(np.hypot(x / .30, y / .34) - 1), .035, .01) * .8)
        for r0, n, L, w in ((1.0, 26, .050, .017), (.80, 20, .034, .011)):
            for k in range(n):
                t = 2 * np.pi * k / n
                cx, cy = .30 * r0 * math.cos(t), .34 * r0 * math.sin(t)
                g = t + math.pi / 2 + (.7 if k % 2 else -.7)
                p, q = (x - cx) * math.cos(g) + (y - cy) * math.sin(g), -(x - cx) * math.sin(g) + (y - cy) * math.cos(g)
                a = lerp(a, line, step((p / L) ** 2 + (q / w) ** 2, 1.1, .7) * .85)
        t, r = np.arctan2(y, x), np.hypot(x, y)
        a = lerp(a, line, step(r / (.075 * (.65 + .35 * np.abs(np.cos(3 * t)))), 1.05, .9) * .7)
        a = lerp(a, soft, step(r, .03, .02))
    a *= 1 + .025 * (rng.random((px, px, 1)) - .5)
    return image(name, a)


def lattice(name, px=384):
    """ベッド掛け：白地に、黄色い点線の菱格子と小花"""
    u = (np.arange(px) + .5) / px - .5
    X, Y = np.meshgrid(u, u)
    a = np.tile(hexc("#F2EFEC"), (px, px, 1))
    gold, pale = hexc("#BFA23A"), hexc("#D8C47C")
    for s in (1, -1):
        d = np.abs((X - s * Y + .5) % 1 - .5) / math.sqrt(2)      # 斜めの線からの距離
        along = (X + s * Y) * 18
        a = lerp(a, pale, step(d, .026, .016) * (.45 + .55 * step(np.abs(along % 1 - .5), .36, .28)))
    for ox, oy in ((0, 0), (.5, .5)):
        x, y = wrap(X - ox), wrap(Y - oy)
        t, r = np.arctan2(y, x), np.hypot(x, y)
        a = lerp(a, gold, step(r / (.118 * (.35 + .65 * np.abs(np.cos(2 * t)))), 1.05, .9))
        a = lerp(a, hexc("#8E7A2A"), step(r, .026, .018))
    return image(name, a)


def gingham(name, color, px=256, n=8):
    """白地に、色の帯が縦横に重なる格子の布"""
    k = ((np.arange(px) * n * 2 // px) % 2).astype(np.float32)
    a = (k[None] + k[:, None]) / 2 * .86
    return image(name, lerp(hexc("#F1ECE0"), hexc(color), a))


def brocade(name, dark, light, px=384, seed=3):
    """小さな葉と花を織り出した布（上下左右につながる）"""
    rng = np.random.default_rng(seed)
    u = (np.arange(px) + .5) / px
    X, Y = np.meshgrid(u, u)
    a = np.tile(hexc(dark), (px, px, 1))
    hi = hexc(light)
    for ox, oy, f in ((.25, .25, 1), (.75, .75, -1)):
        x, y = wrap(X - ox), wrap(Y - oy)
        t, r = np.arctan2(y, x), np.hypot(x, y)
        a = lerp(a, hi, step(r / (.10 * (.6 + .4 * np.abs(np.cos(2.5 * t)))), 1.05, .92) * .9)
        a = lerp(a, hexc(dark) * .8, step(r, .035, .025))
        for k in range(8):
            g = k * math.pi / 4 + .3 * f
            for q, L, w in ((.17, .062, .022), (.25, .045, .015)):
                p1, p2 = wrap(X - ox - q * math.cos(g + q * f)), wrap(Y - oy - q * math.sin(g + q * f))
                h = g + 1.1 * f
                p, s = p1 * math.cos(h) + p2 * math.sin(h), -p1 * math.sin(h) + p2 * math.cos(h)
                a = lerp(a, hi, step((p / L) ** 2 + (s / w) ** 2, 1.1, .75) * .8)
    rib = .94 + .06 * np.sin(X * px * math.pi / 2)
    a *= rib[..., None] * (1 + .10 * (rng.random((px, px, 1)) - .5))
    return image(name, a)


def stripes(name, ground, band, line, px=384, n=4):
    """縦縞の壁紙：幅の広い帯と、両脇の細い線。帯の中に小さな花の列"""
    rng = np.random.default_rng(n)
    u = (np.arange(px) + .5) / px
    X, Y = np.meshgrid(u, u)
    x = wrap(X * n % 1 - .5)
    a = np.tile(hexc(ground), (px, px, 1))
    a = lerp(a, hexc(band), step(np.abs(x), .24, .22) * .9)
    a = lerp(a, hexc(line), step(np.abs(np.abs(x) - .285), .018, .008))
    y = wrap(Y * n * 1.0 % 1 - .5)
    t, r = np.arctan2(y, x), np.hypot(x, y)
    a = lerp(a, hexc(line), step(r / (.13 * (.55 + .45 * np.abs(np.cos(2.5 * t)))), 1.05, .9) * .75)
    a = lerp(a, hexc(ground), step(r, .035, .025))
    a *= 1 + .03 * (rng.random((px, px, 1)) - .5)
    return image(name, a)


def earth(name, W=768, H=384, seed=4):
    """古い地球儀・壁の地図：海と陸、緯線と経線"""
    rng = np.random.default_rng(seed)
    h = fbm(H, W, rng, 4, 6, .55)
    h = (h - h.mean()) / h.std()
    y = np.abs(np.linspace(-1, 1, H))[:, None]
    h = h + .35 * (1 - y) - .15 + 1.4 * np.clip(y - .86, 0, 1) * 7
    a = lerp(hexc("#A9B7A6"), hexc("#8FA7A2"), step(h, .0, -.9))
    land = lerp(hexc("#CDB27A"), hexc("#B08A52"), step(h, .6, 1.6))
    a = lerp(a, land, step(h, .22, .30))
    a = lerp(a, hexc("#5E4A32"), step(np.abs(h - .25), .06, .02) * .7)
    X, Y = np.meshgrid(np.arange(W) / W * 24, np.arange(H) / H * 12)
    g = np.minimum(np.abs(wrap(X)), np.abs(wrap(Y)))
    a = lerp(a, hexc("#6E5C40"), step(g, .035, .012) * .45)
    a *= .94 + .10 * fbm(H, W, rng, 6, 3)[..., None]
    return image(name, a)


def stars(name, px=768, seed=9):
    """星図：濃い藍の円に、星と星座の線、目盛りの輪"""
    rng = np.random.default_rng(seed)
    u = (np.arange(px) + .5) / px * 2 - 1
    X, Y = np.meshgrid(u, u)
    r, t = np.hypot(X, Y), np.arctan2(Y, X)
    a = np.tile(hexc("#CDBB90"), (px, px, 1))
    a = lerp(a, hexc("#1E2A48"), step(r, .90, .895))
    gold, pale = hexc("#C9AE6A"), hexc("#F2E8C8")
    for q in (.30, .60, .885):
        a = lerp(a, gold, step(np.abs(r - q), .004, .0015) * .8)
    for k in range(12):
        d = np.abs(np.sin(t - k * math.pi / 12)) * r
        a = lerp(a, gold, step(d, .0028, .001) * (r < .885) * .45)
    a = lerp(a, hexc("#6A4E2C"), step(np.abs((t * 36 / math.pi) % 1 - .5), .44, .48) * ((r > .905) & (r < .94)))
    a = lerp(a, hexc("#6A4E2C"), step(np.abs(r - .95), .004, .0015))
    for _ in range(16):                                           # 星座
        c = rng.uniform(-.62, .62, 2)
        P = [c + rng.normal(0, .10, 2)]
        for _ in range(rng.integers(3, 6)):
            P.append(P[-1] + rng.normal(0, .085, 2))
        for p, q in zip(P, P[1:]):
            d = q - p
            k = np.clip(((X - p[0]) * d[0] + (Y - p[1]) * d[1]) / (d @ d + 1e-9), 0, 1)
            a = lerp(a, pale, step(np.hypot(X - p[0] - k * d[0], Y - p[1] - k * d[1]), .0032, .0012) * (r < .88) * .5)
        for p in P:
            a = lerp(a, pale, step(np.hypot(X - p[0], Y - p[1]), rng.uniform(.009, .016), .004) * (r < .88))
    for _ in range(260):
        p = rng.uniform(-.88, .88, 2)
        if math.hypot(*p) < .87:
            i, j = int((p[1] + 1) / 2 * px), int((p[0] + 1) / 2 * px)
            a[i:i + 2, j:j + 2] = pale * rng.uniform(.5, 1)
    return image(name, a)


def ruled(name, W=512, H=384, seed=2):
    """譜面や書きつけ：横の線と、並んだ印"""
    rng = np.random.default_rng(seed)
    a = np.tile(hexc("#E9E0C8"), (H, W, 1))
    ink = hexc("#3A3028")
    for k in range(7):
        y0 = int(H * (.08 + .13 * k))
        for j in range(5):
            a[y0 + j * 5, int(W * .06):int(W * .94)] = lerp(a[y0 + j * 5, int(W * .06):int(W * .94)], ink, np.float32(.55))
        for _ in range(26):
            x, y = int(rng.uniform(.08, .92) * W), y0 + int(rng.integers(0, 9) * 2.5)
            a[max(y - 2, 0):y + 2, x:x + 5] = ink
            a[max(y - 15, 0):y, x + 4:x + 5] = ink
    a *= .95 + .08 * fbm(H, W, rng, 4, 3)[..., None]
    return image(name, a)
