# -*- coding: utf-8 -*-
"""絨毯・額の絵・壁紙・布の絵柄。すべて numpy で描いて、.blend に埋め込む（外部の画像は使わない）"""

import math

import bpy
import numpy as np

from .kit import catmull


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


# ------------------------------------------------------------------ 古い洋館の壁紙・天井・床（合体版だけの部屋）
def dab(F, x, y, r):
    """距離の場 F に、中心 (x, y)・半径 r の丸を足す。上下左右はつながる"""
    px = F.shape[0]
    n = int((r + .02) * px) + 2
    i, j = np.arange(int(y * px) - n, int(y * px) + n + 1), np.arange(int(x * px) - n, int(x * px) + n + 1)
    d = np.hypot(((j + .5) / px - x)[None], ((i + .5) / px - y)[:, None]) - r
    k = np.ix_(i % px, j % px)
    F[k] = np.minimum(F[k], d)


def frond(F, V, p, ang, L, w, bend=0.0):
    """先の細い、反った葉1枚。F=葉の形、V=葉脈"""
    n = max(8, int(L / max(w * .22, .003)))
    x, y = p
    for t in np.linspace(0, 1, n):
        a = ang + bend * t
        r = w * math.sin(math.pi * min(1, .12 + .88 * t)) ** .7 * (1 - .25 * t)
        dab(F, x, y, max(r, .0015))
        if .08 < t < .8:
            dab(V, x, y, w * .10)
        x, y = x + math.cos(a) * L / n, y + math.sin(a) * L / n
    return x, y


def curl(F, p, ang, r, s, w):
    """渦巻き"""
    x, y = p
    for t in np.linspace(0, 1, 60):
        a = ang + s * t * 5.6
        q = r * (1 - .82 * t)
        dab(F, x + math.cos(a) * q, y + math.sin(a) * q, w * (1 - .5 * t))
    dab(F, x, y, w * 1.7)


def emboss(h, k=1.0):
    """高さの場に、左上からの光で陰影を付ける（つながった模様のまま）"""
    gx, gy = h - np.roll(h, 1, 1), h - np.roll(h, 1, 0)
    return np.clip(1 + k * (gx + gy), .45, 1.75)[..., None]


def ogee(px=640, seed=0):
    """ダマスク柄の下絵：玉ねぎ形の枠と、その中のアカンサスの葉飾り。(葉の距離, 葉脈の距離)"""
    F, V = np.full((px, px), 9.0), np.full((px, px), 9.0)
    up = -math.pi / 2                                             # 画像は上の行が上
    for ox, oy in ((0, 0), (.5, .5)):
        for s in (-1, 1):
            A = lambda a: up + s * a                              # 上から s の側へ a だけ倒した向き
            # 中央の葉飾り
            for a, L, w, b in ((.27, .315, .034, .32), (.60, .285, .034, .58), (.96, .245, .031, .90), (1.36, .20, .027, 1.25), (1.86, .15, .022, 1.5)):
                frond(F, V, (ox + s * .008, oy + .075), A(a), L, w, s * b)
            curl(F, (ox + s * .112, oy + .185), A(-1.2), .056, s, .0115)
            frond(F, V, (ox + s * .018, oy + .165), A(2.2), .17, .021, -s * .9)
            frond(F, V, (ox + s * .012, oy + .26), A(2.75), .13, .018, s * .7)
            # 枠：葉を連ねた帯
            for t in np.arange(0, 1, 1 / 26):
                y = oy - .5 + t
                x = ox + s * (.25 + .165 * math.cos(2 * math.pi * (y - oy)))
                dx = -s * .165 * 2 * math.pi * math.sin(2 * math.pi * (y - oy))
                g = math.atan2(-1, -dx)
                for q in np.linspace(0, 1 / 26, 6):
                    dab(F, x + dx * q, y + q, .0042)
                e = 1 if int(round(t * 26)) % 2 else -1
                frond(F, V, (x, y), g + e * .75, .062, .0105, -e * .6)
            dab(F, ox + s * .415, oy, .017)
        frond(F, V, (ox, oy + .10), up, .385, .038)
        for a in np.arange(6) * math.pi / 3:
            dab(F, ox + math.cos(a) * .027, oy + .125 + math.sin(a) * .027, .019)
    return F, V


def acanthus(name, ground, light, vein=None, edge=None, px=640, relief=0.0, seed=0, wear=.05, grain=.03):
    """19世紀風のダマスク壁紙。edge=輪郭の色、relief=型押しの深さ（リンクラスタや金唐革紙）"""
    F, V = ogee(px)
    rng = np.random.default_rng(seed)
    e = 1.6 / px
    a = np.tile(hexc(ground), (px, px, 1)).astype(np.float32)
    if edge:
        a = lerp(a, hexc(edge), step(F, .0065 + e, .0065 - e) * .9)
    k = step(F, e, -e)
    a = lerp(a, hexc(light), k)
    if vein:
        a = lerp(a, hexc(vein), step(V, e, -e) * k * .75)
    if relief:
        h = np.clip(-F / .012, 0, 1) ** .6 - .35 * step(V, e, -e) * k
        a = a * emboss(h, relief)
        a = a * (1 - .28 * step(F, .014, .0)[..., None] * (1 - k[..., None]))      # 浮き出しのきわの影
    else:
        a = a * (.965 + .05 * np.sin(np.arange(px) * math.pi / 1.5))[None, :, None]      # 織り目
    n = fbm(px, px, rng, 4, 4)
    n = (n + n[::-1] + n[:, ::-1] + n[::-1, ::-1]) / 4            # 端でも段がつかないように
    a = a * (1 + wear * 4 * (n - .5))[..., None] * (1 + grain * (rng.random((px, px, 1)) - .5) * 2)
    return image(name, a)


def bough(name, ground, stem, leaves, flowers, back=None, px=720, seed=3, n=2):
    """枝と葉がうねって重なる壁紙（19世紀末の英国の木版壁紙風）。leaves=葉の色の並び、flowers=[(花びら, 芯), ...]"""
    rng = np.random.default_rng(seed)
    a = np.tile(hexc(ground), (px, px, 1)).astype(np.float32)

    def stamp(x, y, ang, L, w, col, line, serr=0.0, bend=.0):
        m = int(L * px * 1.15) + 3
        cx, cy = x + math.cos(ang) * L / 2, y + math.sin(ang) * L / 2
        i, j = np.arange(int(cy * px) - m, int(cy * px) + m), np.arange(int(cx * px) - m, int(cx * px) + m)
        dx, dy = ((j + .5) / px - x)[None], ((i + .5) / px - y)[:, None]
        p, s = (dx * math.cos(ang) + dy * math.sin(ang)) / L, (-dx * math.sin(ang) + dy * math.cos(ang)) / w
        s = s - bend * (p * (1 - p)) * 4
        t = np.clip(p, 0, 1)
        half = np.sin(math.pi * t ** .8) ** .85 * (1 + serr * np.abs(np.sin(p * 9 * math.pi)))
        d = np.abs(s) - half
        ins = (p > 0) & (p < 1)
        k = np.ix_(i % px, j % px)
        q = a[k]
        e = .045 / w * .055
        body = step(d, .02, -.10) * ins
        out = step(d, .16 + e, .06) * ((p > -.04) & (p < 1.04))
        c = hexc(col) * (1 + .16 * np.clip(-s, -1, 1) - .10 * (np.abs((np.abs(s) * .9 + p * 7) % 1 - .5) < .12))[..., None]
        q = lerp(q, hexc(line), out * .85)
        q = q * (1 - body[..., None]) + c * body[..., None]
        q = lerp(q, hexc(line), step(np.abs(s), .10, .04) * ins * (p < .92) * .8)
        a[k] = q

    dark = hexc(ground) * .55
    line = "#%02X%02X%02X" % tuple(int(v * 255) for v in dark)
    if back:                                                      # 奥の細かい葉
        for _ in range(170):
            stamp(rng.random(), rng.random(), rng.uniform(0, 6.3), rng.uniform(.045, .075), .010, back, back)
    J = []
    for c in range(n):                                            # うねる枝。n 本で横に1周する
        x0, sg = (c + .25) / n, 1 if c % 2 else -1
        f = lambda y: x0 + .30 / n * math.sin(2 * math.pi * y) * sg
        for y in np.linspace(0, 1, px * 2, endpoint=False):
            F = np.full((1, 1), 0)
            i, j = int(y * px) % px, f(y) * px
            for t in range(-4, 5):
                jj = int(j) + t
                r = abs(jj + .5 - j) / px
                if r < .0052:
                    a[i, jj % px] = hexc(stem) * (1.15 if t < 0 else .85)
                elif r < .0075:
                    a[i, jj % px] = dark
        m = 9
        for k in range(m):
            y = (k + .5 * c / n) / m
            sl = 2 * math.pi * .30 / n * math.cos(2 * math.pi * y) * sg
            g = math.atan2(-1, -sl)
            for o in (-1, 1):
                J.append((f(y), y, g + o * rng.uniform(.65, .95), rng.uniform(.165, .235), rng.uniform(.036, .050), o))
    order = rng.permutation(len(J))
    for i in order:
        x, y, g, L, w, o = J[i]
        stamp(x, y, g, L * 1.0, w, leaves[i % len(leaves)], line, .16, o * rng.uniform(.2, .8))
    for c in range(n):                                            # 花
        for x, y in (((c + .75) / n, .25 + .5 * (c % 2)), ((c + .25) / n, .02 + .5 * (c % 2))):       # 枝の寄る所に大きな花、その間に小さな花
            big = 1.0 if y % .5 == .25 else .62
            col, core = flowers[0 if big == 1 else 1]
            for ring, (m, L, w) in enumerate(((9, .115 * big, .034 * big), (7, .076 * big, .026 * big))):
                for q in range(m):
                    stamp(x, y, 2 * math.pi * (q + .5 * ring) / m, L, w, col, line)
            F = np.full((px, px), 9.0)
            dab(F, x, y, .024 * big)
            a = lerp(a, hexc(core), step(F, .002, -.002)).astype(np.float32)
    a *= 1 + .05 * (rng.random((px, px, 1)) - .5)
    return image(name, a)


def quarry(name, field, inlay, dot, band, px=512, seed=0, star=False):
    """象嵌タイルの床：八角形の間に、角を立てた小さな四角。2×2 で1周。field=八角、inlay=その中の模様、dot=四角、band=模様のすきま"""
    rng = np.random.default_rng(seed)
    u = (np.arange(px) + .5) / px * 2
    X, Y = np.meshgrid(u, u)
    ix, iy = X.astype(int), Y.astype(int)
    x, y = X % 1 - .5, Y % 1 - .5
    ax, ay = np.abs(x), np.abs(y)
    e = 3.0 / px
    o = np.maximum(np.maximum(ax, ay) - .492, (ax + ay - .70) / math.sqrt(2))      # 八角形の外側が正
    a = np.tile(hexc(dot), (px, px, 1)).astype(np.float32)
    cx, cy = (X + .5).astype(int) % 2, (Y + .5).astype(int) % 2
    a = a * (.92 + .16 * rng.random((2, 2))[cy, cx])[..., None]
    inn = step(o, -.004, -.004 - e)
    tone = (.90 + .20 * rng.random((2, 2)))[iy, ix][..., None]
    a = a * (1 - inn[..., None]) + hexc(field) * tone * inn[..., None]
    r, t = np.hypot(x, y), np.arctan2(y, x)
    F = np.minimum(np.abs(r - .335) - .012, np.abs(r - .30) - .005)
    if star:                                                      # 八つの先の星
        F = np.minimum(F, r - .26 * (.62 + .38 * np.abs(np.cos(4 * t)) ** .7))
        F = np.maximum(F, -(np.abs(r - .10) - .012))
    else:                                                         # 四つ葉と、角の百合
        F = np.minimum(F, r - .235 * (.35 + .65 * np.abs(np.cos(2 * t)) ** .8))
        F = np.maximum(F, -(r - .235 * (.35 + .65 * np.abs(np.cos(2 * t)) ** .8) * .55 - .0))
        F = np.minimum(F, np.hypot(ax - .165, ay - .165) - .030)
        F = np.minimum(F, r - .035)
    a = lerp(a, hexc(inlay), step(F, e * .7, -e * .7) * inn)
    a = lerp(a, hexc(band), step(np.abs(o + .022), .006, .003) * .9)
    a = lerp(a, hexc("#4A443E"), step(np.abs(o), .007, .003) * .85)              # 目地
    n = fbm(px, px, rng, 8, 3)
    a = a * (.90 + .20 * n)[..., None]
    return image(name, a)


def pressed(name, base, px=512, seed=0, k=1.0):
    """型押しの天井：円花飾りと葉の格間。1周が格間1つ"""
    u = (np.arange(px) + .5) / px - .5
    X, Y = np.meshgrid(u, u)
    ax, ay = np.abs(X), np.abs(Y)
    m, r, t = np.maximum(ax, ay), np.hypot(X, Y), np.arctan2(Y, X)
    h = np.zeros((px, px))
    h += .9 * step(m, .462, .488)                                # 縁
    h += .55 * step(np.abs(m - .435), .014, .004)
    b = (ax * (ax > ay) + ay * (ay >= ax))
    s = np.where(ax > ay, Y, X)
    h += .5 * step(np.abs(b - .400), .020, .006) * step(np.abs(wrap(s * 22)), .40, .22)       # 卵形の列
    h += .75 * step(r - .205 * (.60 + .40 * np.abs(np.cos(4 * t)) ** .6), .008, -.012) * (1 - .45 * step(np.abs(np.sin(4 * t)), .10, .02))
    h += .45 * step(np.abs(r - .235), .012, .004)
    h += .5 * step(r, .058, .030)
    q = np.arctan2(ay - .31, ax - .31)                            # 角の葉
    d = np.hypot(ax - .31, ay - .31)
    h += .6 * step(d - .075 * (.55 + .45 * np.abs(np.cos(1.5 * q + .39))), .008, -.010)
    a = np.tile(hexc(base), (px, px, 1)) * emboss(h, 2.2 * k)
    g = (np.roll(h, 6, 0) + np.roll(h, 6, 1) - 2 * h).clip(0, 1)
    a = a * (1 - .22 * g)[..., None]
    return image(name, a)


def patchwork(name, cols, px=512, n=8, seed=4):
    """端切れをはいだベッド掛け"""
    rng = np.random.default_rng(seed)
    u = (np.arange(px) + .5) / px * n
    X, Y = np.meshgrid(u, u)
    i, j = X.astype(int) % n, Y.astype(int) % n
    x, y = X % 1, Y % 1
    half = (x > y) ^ ((i + j) % 2 == 0)
    P = rng.integers(0, len(cols), (n, n, 2))
    C = np.array([hexc(c) for c in cols])
    a = C[P[j, i, half.astype(int)]].astype(np.float32)
    f = P[j, i, half.astype(int)]
    dots = (np.hypot(wrap(X * 5), wrap(Y * 5)) < .22) & (f % 3 == 0)
    a[dots] = a[dots] * .5 + .45
    st = (np.abs(wrap(X * 6)) < .12) & (f % 3 == 1)
    a[st] *= .72
    seam = np.minimum(np.minimum(np.abs(x - .0), np.abs(1 - x)), np.minimum(np.abs(y), np.abs(1 - y)))
    seam = np.minimum(seam, np.minimum(np.abs(x - y), np.abs(x + y - 1) * 9))
    a *= (1 - .30 * step(seam, .05, .0))[..., None]
    return image(name, a * (1 + .06 * (rng.random((px, px, 1)) - .5)))


def chessboard(name, light, dark, px=512, seed=1):
    """8×8 の盤面"""
    rng = np.random.default_rng(seed)
    u = (np.arange(px) + .5) / px
    k = ((u * 8).astype(int)[None] + (u * 8).astype(int)[:, None]) % 2
    a = lerp(hexc(light), hexc(dark), k) * (.85 + .3 * fbm(px, px, rng, 3, 5))[..., None]
    return image(name, a)


def zodiac(name, ground, gold, px=768, seed=2):
    """星図：同心の環・十二の仕切り・目盛り・星座の線（天文の部屋の天井と掛け図）"""
    rng = np.random.default_rng(seed)
    u = (np.arange(px) + .5) / px - .5
    X, Y = np.meshgrid(u, u)
    r, t = np.hypot(X, Y), np.arctan2(Y, X)
    e = 1.5 / px
    a = np.tile(hexc(ground), (px, px, 1)) * (.86 + .28 * fbm(px, px, rng, 3, 5))[..., None]
    F = np.full((px, px), 9.0)
    for q, w in ((.485, .0035), (.470, .0012), (.405, .0025), (.395, .0010), (.300, .0010), (.195, .0010), (.095, .0020)):
        F = np.minimum(F, np.abs(r - q) - w)
    tick = np.abs(wrap(t / (2 * math.pi) * 72)) * r * 2 * math.pi / 72
    F = np.minimum(F, np.where((r > .455) & (r < .470), tick - .0010, 9))
    div = np.abs(wrap(t / (2 * math.pi) * 12)) * r * 2 * math.pi / 12
    F = np.minimum(F, np.where((r > .095) & (r < .470), div - .0009, 9))
    F = np.minimum(F, r - .060 * (.45 + .55 * np.abs(np.cos(4 * t)) ** 3))      # 中央の太陽
    S = np.full((px, px), 9.0)
    for k in range(12):
        c = (k + .5) * math.pi / 6
        p = [(.40 * 0 + rng.uniform(.13, .38), c + rng.uniform(-.20, .20)) for _ in range(5)]
        p = [(q * math.cos(g), q * math.sin(g)) for q, g in sorted(p)]
        for (x0, y0), (x1, y1) in zip(p, p[1:]):
            dx, dy = x1 - x0, y1 - y0
            s = np.clip(((X - x0) * dx + (Y - y0) * dy) / (dx * dx + dy * dy + 1e-9), 0, 1)
            F = np.minimum(F, np.hypot(X - x0 - s * dx, Y - y0 - s * dy) - .0008)
        for x0, y0 in p:
            S = np.minimum(S, np.hypot(X - x0, Y - y0) - rng.uniform(.003, .0055))
        g = c                                                      # 環の中の記号のかわりの小さな飾り
        x0, y0 = .432 * math.cos(g), .432 * math.sin(g)
        q, h = np.hypot(X - x0, Y - y0), np.arctan2(Y - y0, X - x0)
        F = np.minimum(F, q - .017 * (.45 + .55 * np.abs(np.cos((2 + k % 3) * h / (1 if k % 2 else 1)))))
    for _ in range(260):
        q, g = .47 * math.sqrt(rng.random()), rng.uniform(0, 6.3)
        S = np.minimum(S, np.hypot(X - q * math.cos(g), Y - q * math.sin(g)) - rng.uniform(.0006, .0018))
    a = lerp(a, hexc(gold), step(F, e, -e) * .85)
    a = lerp(a, hexc("#F2E6BE"), step(S, e, -e))
    return image(name, a)


def portrait(name, hair, dress, collar, seed=0, W=300, H=390, bun=True, skin="#D9B596"):
    """古い肖像画：暗い背景に、窓の光を受けた半身。顔だちは筆の跡でぼかす"""
    rng = np.random.default_rng(seed)
    X, Y = np.meshgrid(np.linspace(0, 1, W), np.linspace(0, 1, H))
    y = Y * H / W
    a = lerp(hexc("#1E1710"), hexc("#5A4630"), step(np.hypot(X - .30, y - .45), .75, .05))
    e = lambda cx, cy, rx, ry, s=.08: step(np.hypot((X - cx) / rx, (y - cy) / ry), 1 + s, 1 - s)
    light = np.clip(1.12 - .9 * (X - .30), .45, 1.25)[..., None]
    body = np.maximum(e(.50, 1.30, .45, .60), e(.50, .82, .150, .16)) * (y > .69)
    fold = .82 + .36 * fbm(H, W, rng, 7, 3)[..., None]
    a = a * (1 - body[..., None]) + hexc(dress) * light * fold * body[..., None]
    if bun:
        a = lerp(a, hexc(hair) * .8, np.maximum(e(.51, .44, .180, .215), e(.60, .32, .10, .09)))
    else:                                                        # 紳士：上着の襟と白いシャツ、蝶結びのタイ
        a = lerp(a, hexc(hair) * .8, e(.50, .45, .155, .19))
        v = (y > .74) & (np.abs(X - .5) < np.clip(1.10 - y, 0, .3) * .34)
        a = lerp(a, hexc(collar) * .88, v * 1.0)
        a = lerp(a, hexc(dress) * .55, np.maximum(e(.455, .800, .045, .024), e(.545, .800, .045, .024)))
    neck = e(.50, .71, .078, .12) * ((y < .77) | bun)
    a = a * (1 - neck[..., None]) + hexc(skin) * .74 * light * neck[..., None]
    f = e(.490, .515, .120, .160, .05)
    sh = 1.08 - .55 * step(X, .50, .61) - .10 * step(y, .58, .68)
    a = a * (1 - f[..., None]) + hexc(skin) * sh[..., None] * f[..., None]
    for k, x in enumerate((.440, .530)):                         # 目もと・鼻すじ・口もと
        a = lerp(a, hexc(skin) * .66, e(x, .507, .032, .022, .5) * .55)
        a = lerp(a, hexc("#2A1C14"), e(x, .512, .020, .0085, .4) * .85)
        a = lerp(a, hexc("#EFE6D2"), e(x + .012, .512, .006, .005, .5) * .5)
        a = lerp(a, hexc(hair) * .6, e(x, .478, .032, .007, .5) * .70)
        a = lerp(a, hexc("#C0604A"), e(x + (-.018, .014)[k], .572, .028, .024, .9) * .30)
    a = lerp(a, hexc(skin) * .60, e(.507, .545, .008, .040, .8) * .50)
    a = lerp(a, hexc(skin) * .50, e(.490, .583, .020, .007, .7) * .55)
    if bun:
        a = lerp(a, hexc("#8A3A32"), e(.488, .622, .027, .009, .5) * .80)
        c = step(np.abs(y - .795 - .10 * np.cos((X - .5) * 9)), .030, .018) * (np.abs(X - .5) < .155)
        a = lerp(a, hexc(collar) * .92, c)
        a = lerp(a, hexc("#C9A24A"), e(.50, .885, .016, .020))
    else:                                                        # ひげ
        a = lerp(a, hexc(hair) * .85, np.maximum(e(.490, .645, .095, .055, .15) * (y > .600), e(.490, .605, .050, .013, .4)) * .95)
        a = lerp(a, hexc("#7A3A32"), e(.488, .626, .020, .006, .6) * .70)
    top = (np.abs(np.hypot((X - .49) / .150, (y - .53) / .215) - 1) < .16) | (y < .415 + .10 * np.abs(X - .49)) & (e(.490, .515, .125, .165, .05) > .5)
    a = lerp(a, hexc(hair) * .9, (top & (y < (.50 if bun else .47))) * 1.0)
    a = strokes(a, 1500, W * .008, rng, .9, .035, 2.2, .5)
    a = strokes(a, 2600, W * .0045, rng, .4, .045, 2.0, .9)
    a = (a * 2 + sum(np.roll(a, v, k) for v in (-1, 1) for k in (0, 1))) / 6      # 古い絵の具の、なじんだ境目
    crack = np.abs(fbm(H, W, rng, 14, 4) - .5) < .0035
    a[crack] *= .72
    return image(name, a * np.array([1.0, .95, .84]))


def silhouette(name, seed=0, W=220, H=280):
    """切り絵の横顔"""
    rng = np.random.default_rng(seed)
    X, Y = np.meshgrid(np.linspace(0, 1, W), np.linspace(0, H / W, H))
    a = np.tile(hexc("#D8C8A0"), (H, W, 1)) * (.90 + .2 * fbm(H, W, rng, 3, 5))[..., None]
    P = np.array([(.36, .30), (.33, .40), (.335, .47), (.30, .55), (.335, .575), (.33, .605), (.345, .625), (.335, .65), (.36, .70), (.43, .715), (.44, .80), (.36, .90), (.24, 1.02), (.80, 1.02), (.72, .90),
                  (.61, .80), (.60, .70), (.70, .60), (.74, .46), (.80, .40), (.79, .30), (.70, .27), (.64, .22), (.52, .18), (.42, .22)])
    P = catmull(np.c_[P, np.zeros(len(P))], 6, True)[:, :2]
    k = np.zeros((H, W), bool)
    for (x0, y0), (x1, y1) in zip(P, np.roll(P, -1, 0)):         # 多角形の内外
        c = (y0 > Y) != (y1 > Y)
        with np.errstate(divide="ignore", invalid="ignore"):
            k ^= c & (X < (x1 - x0) * (Y - y0) / (y1 - y0) + x0)
    a[k] = hexc("#1C1814")
    return image(name, a)


def herbal(name, seed=0, W=240, H=330, leafc="#6E7A46", petal="#9A4A3A"):
    """古い植物図譜の1枚：黄ばんだ紙に、茎と葉と花の淡彩"""
    rng = np.random.default_rng(seed)
    a = np.tile(hexc("#DCCBA0"), (H, W, 1)) * (.88 + .24 * fbm(H, W, rng, 3, 5))[..., None]
    X, Y = np.meshgrid(np.arange(W), np.arange(H))

    def leaf(x, y, g, L, w, col):
        dx, dy = X - x, Y - y
        p, s = (dx * math.cos(g) + dy * math.sin(g)) / L, (-dx * math.sin(g) + dy * math.cos(g)) / w
        d = np.abs(s) - np.sin(math.pi * np.clip(p, 0, 1)) ** .8
        k = (p > 0) & (p < 1)
        a[k & (d < .14)] = hexc("#4A3E28")
        q = k & (d < -.05)
        a[q] = hexc(col) * (1.05 - .22 * (s[q] > 0))[:, None]
        a[k & (np.abs(s) < .07)] = hexc("#4A3E28")

    f = lambda t: (W * (.50 + .07 * math.sin(t * 4 + seed)), H * (.90 - .66 * t))
    for t in np.linspace(0, 1, 500):
        x, y = f(t)
        a[int(y), int(x) - 1:int(x) + 2] = hexc("#5A5A34")
    for k in range(7):
        t = .10 + k * .115
        o = 1 if k % 2 else -1
        leaf(*f(t), -math.pi / 2 + o * rng.uniform(.75, 1.05), W * rng.uniform(.26, .36) * (1.1 - .5 * t), W * .062 * (1.2 - .5 * t), leafc)
    x, y = f(1)
    for k in range(9):
        leaf(x, y, k * 2 * math.pi / 9 + .2, W * .15, W * .045, petal)
    a[np.hypot(X - x, Y - y) < W * .032] = hexc("#B8903C")
    for k in range(3):                                            # 下の書き込み
        n = int(W * (.36 - .09 * k))
        yy = int(H * (.935 + .018 * k))
        a[yy, W // 2 - n // 2:W // 2 + n // 2] = np.where(rng.random((n // 2 * 2, 1)) < .75, hexc("#5E4E34"), a[yy, W // 2 - n // 2:W // 2 - n // 2 + n // 2 * 2])
    return image(name, a)
