# -*- coding: utf-8 -*-
"""
ポスター構図「森の丘の洋館と鉄門（昼）」 Blender シーン自動生成スクリプト
==========================================================================

使い方
  1. Blender を開き、上部タブ「Scripting」を選ぶ
  2. テキストエディタで「開く」からこのファイルを読み込む（または貼り付け）
  3. ▶（スクリプト実行）を押す → シーンが丸ごと作られます
  4. テンキー0（またはビュー > カメラ）でカメラ視点、F12 でレンダリング

前提（仕様書どおり）
  - 単位メートル / Z が上 / 原点 = 鉄門の中心・地面の高さ
  - カメラ側が -Y、洋館のある奥が +Y、右手が +X
  - トゥーン調（3階調）、レンダラーは EEVEE
  - 動作確認: Blender 4.2 以降（4.2〜5.x）

注意
  - RESET_SCENE = True のとき、実行すると今のシーンのオブジェクトは全部消えます
  - 少女は Girl_Placeholder 1個だけなので、選んで Delete すれば消せます
  - ポスターの文字（タイトル・日付・縦書き文）は作りません
"""

import bpy
import bmesh
import math
import random
from mathutils import Vector, Matrix

# ============================================================
# 調整用パラメータ（ここを変えれば全体が変わる）
# ============================================================
SEED = 1120                 # 乱数の種。変えると木や蔦の配置が変わる
RESET_SCENE = True          # True: 実行時に既存オブジェクトを全削除
PATCH_ONLY = False          # True: 今開いているシーンの「道・地形・木」だけを差し替える
                            #       （門・門柱・ランプ・鉄門・少女・洋館には触れない）
ADD_GIRL = False            # True にすると少女（Girl_Placeholder）を作る
LAMP_GLOW = False           # True: ランプのガラスを弱い暖色で光らせる

SITE_H = 1.0                # 洋館の敷地の高さ（門より約1 m高いだけ。ほぼ平ら）
MANSION_FRONT_Y = 31.0      # 洋館本体の正面の壁のY（門の奥約30 m）
MANSION_SCALE = 1.8         # 洋館の大きさの倍率

PAVE_HALF_W = 3.5           # 石畳の横幅の半分（7 m）
PAVE_Y0 = -4.0              # 石畳の手前端（約4 m）

# カメラ（参考画像の構図）：門の正面16 m・高さ1.5 m、水平に向けてレンズシフトで上を写す
#   → 門柱が縦にまっすぐ写り、門が画面の下半分、洋館が上端に覗く
# 門一式の縮尺。参考画像の少女（163 cm）から測った寸法：扉 幅約1.75 m × 高さ約2.3 m、門柱 約2.4 m
GATE_SCALE = 0.495
CAM_HEIGHT = 3.7 * GATE_SCALE   # 視点の高さ（門と同じ比率。約1.8 m）
CAM_LOC = (0.0, -10.0 * GATE_SCALE, CAM_HEIGHT)  # 門の正面約5 m。近い広角で手前の木ほど大きく写る
GATE_FRAME_HALF_W = 3.1 * GATE_SCALE   # 門の位置で、画面の左右端までの幅（門柱が画面端にかかる）
FRAME_BOTTOM_Z = -0.17 * GATE_SCALE    # 門の位置で、画面の下端の高さ（石畳が細く見える）
RES_X, RES_Y = 1080, 1620   # 2:3 の縦長

# トゥーンの階調。ライトの明るさ → 0〜1 に縮めて、3段に区切る
SUN_STRENGTH = 3.0
AMBIENT = 0.30              # 空からの環境光の強さ（影の部分の明るさ）
TOON_LIGHT_SCALE = 1.0 / 3.0
TOON_T1 = 0.12              # これより暗い → 影色
TOON_T2 = 0.50              # これより明るい → ハイライト（=指定色そのまま）
TONE_SHADOW = (0.50, 0.54, 0.68)   # 影は少し青寄りにするとアニメっぽい
TONE_MID = (0.80, 0.82, 0.88)
TONE_LIGHT = (1.0, 1.0, 1.0)

# ============================================================
# 色（仕様書 10章の色の目安）
# ============================================================
HEX = {
    "stone":        "#DCD3BE",
    "stone_c":      "#C9BDA3",
    "old_a":        "#C9C0AA",
    "old_b":        "#B9AF98",
    "old_c":        "#A9A08A",
    "old_mortar":   "#8F887A",
    "ivy_d":        "#36592C",
    "stone_b":      "#CDBFA4",
    "mortar":       "#B8B0A0",
    "iron":         "#1A1E24",
    "pave":         "#B8B8B4",
    "pave_b":       "#ADADA8",
    "grout":        "#6E6E6A",
    "leaf_dark":    "#2E5D33",
    "leaf_mid":     "#56803F",
    "leaf_light":   "#7FA653",
    "autumn_or":    "#C97B3D",
    "autumn_red":   "#A85B2A",
    "trunk":        "#4A3826",
    "roof":         "#48534D",
    "chimney":      "#B08A68",
    "wall":         "#E3DACA",
    "win_frame":    "#F4F2EC",
    "win_glass":    "#4A5D6C",
    "sky":          "#A8C8E0",
    "cloud":        "#FFFFFF",
    "grass":        "#3F5F32",
    "soil":         "#5B4A36",
    "path":         "#B4B0A6",
    "ivy_stem":     "#4A5A2A",
    "lamp_glass":   "#D9DED6",
    "jacket":       "#B89A6A",
    "skirt":        "#4A3428",
    "ribbon":       "#B03030",
    "shirt":        "#F4F4F2",
    "skin":         "#F1D9C6",
    "hair":         "#6B4A32",
    "socks":        "#1E1E22",
    "shoes":        "#6B4A2E",
    "bag":          "#1C1C1E",
    # 修正第1回で追加
    "path_stone":   "#8A7F72",
    "moss":         "#4E6B35",
    "keyaki":       "#6E8C37",
    "shirakashi":   "#3F5E30",
    "leaf_yellow":  "#A5A843",
    "ivy_a":        "#9DB852",
    "ivy_b":        "#6E9A42",
    "ivy_c":        "#4A7534",
    "bulb":         "#FFF4D6",
    "timber":       "#4E3C2C",
    "dirt":         "#9C8668",
    "dirt_b":       "#86704F",
    "mist":         "#A9C2C4",
    "far_a":        "#7E9160",
    "far_b":        "#93915F",
    "far_c":        "#8A7558",
    "far_d":        "#6F8B78",
    "L0":           "#30432A",
    "L1":           "#4B6631",
    "L2":           "#6F8C3C",
    "L3":           "#98AC48",
    "L4":           "#C2C35E",
    "A0":           "#7E4422",
    "A1":           "#AE602B",
    "A2":           "#D08838",
    "A3":           "#DFAE4E",
    "T0":           "#1E3823",
    "T1":           "#2D5131",
    "T2":           "#557F4B",
    "brick":        "#8E4E3B",
    "broadleaf":    "#4F8040",
    "broadleaf_b":  "#78A352",
    "sugi":         "#33543A",
    "momiji":       "#C2703A",
    "tsubaki":      "#2A4D2E",
    "fern":         "#3D6631",
}


def srgb_to_lin(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def col(name):
    """HEX(sRGB) → Blender内部で使うリニアRGB"""
    h = HEX[name].lstrip("#")
    return tuple(srgb_to_lin(int(h[i:i + 2], 16) / 255.0) for i in (0, 2, 4))


rng = random.Random(SEED)

# ============================================================
# シーン初期化・コレクション
# ============================================================


def reset_scene():
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    for coll in list(bpy.data.collections):
        bpy.data.collections.remove(coll)
    for blocks in (bpy.data.meshes, bpy.data.materials, bpy.data.cameras,
                   bpy.data.lights):
        for b in list(blocks):
            if b.users == 0:
                blocks.remove(b)


def get_collection(name):
    coll = bpy.data.collections.get(name)
    if coll is None:
        coll = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(coll)
    return coll


# ============================================================
# トゥーンマテリアル
#   Diffuse → Shader to RGB → 明るさ → ColorRamp(CONSTANT 3段)
#   → 指定色を掛ける → Emission
# ============================================================


def _set_blend(mat):
    if hasattr(mat, "surface_render_method"):      # EEVEE Next (4.2+)
        mat.surface_render_method = "BLENDED"
    if hasattr(mat, "blend_method"):
        try:
            mat.blend_method = "BLEND"
        except Exception:
            pass


def toon_material(name, base, tex=None, tones=None, alpha=None, strength=1.0):
    old = bpy.data.materials.get(name)
    if old:
        if PATCH_ONLY:
            return old          # 差し替えモードでは既存のマテリアルをそのまま使う
        bpy.data.materials.remove(old)
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    N, L = nt.nodes, nt.links
    N.clear()

    out = N.new("ShaderNodeOutputMaterial"); out.location = (1100, 0)
    diff = N.new("ShaderNodeBsdfDiffuse"); diff.location = (-600, 200)
    diff.inputs["Color"].default_value = (1, 1, 1, 1)
    s2r = N.new("ShaderNodeShaderToRGB"); s2r.location = (-400, 200)
    L.new(diff.outputs["BSDF"], s2r.inputs["Shader"])
    bw = N.new("ShaderNodeRGBToBW"); bw.location = (-200, 200)
    L.new(s2r.outputs["Color"], bw.inputs["Color"])
    sc = N.new("ShaderNodeMath"); sc.location = (0, 200)
    sc.operation = "MULTIPLY"
    sc.inputs[1].default_value = TOON_LIGHT_SCALE
    L.new(bw.outputs["Val"], sc.inputs[0])

    ramp = N.new("ShaderNodeValToRGB"); ramp.location = (200, 200)
    cr = ramp.color_ramp
    cr.interpolation = "CONSTANT"
    t = tones or (TONE_SHADOW, TONE_MID, TONE_LIGHT)
    cr.elements[0].position = 0.0
    cr.elements[0].color = (*t[0], 1)
    cr.elements[1].position = TOON_T1
    cr.elements[1].color = (*t[1], 1)
    e = cr.elements.new(TOON_T2)
    e.color = (*t[2], 1)
    L.new(sc.outputs[0], ramp.inputs["Fac"])

    if tex is not None:
        base_sock = tex(nt, base)
    else:
        rgb = N.new("ShaderNodeRGB"); rgb.location = (200, -150)
        rgb.outputs[0].default_value = (*base, 1)
        base_sock = rgb.outputs[0]

    mul = N.new("ShaderNodeVectorMath"); mul.location = (550, 100)
    mul.operation = "MULTIPLY"
    L.new(ramp.outputs["Color"], mul.inputs[0])
    L.new(base_sock, mul.inputs[1])

    em = N.new("ShaderNodeEmission"); em.location = (750, 100)
    em.inputs["Strength"].default_value = strength
    L.new(mul.outputs["Vector"], em.inputs["Color"])
    shader = em.outputs["Emission"]

    if alpha is not None:
        tr = N.new("ShaderNodeBsdfTransparent"); tr.location = (750, -100)
        mix = N.new("ShaderNodeMixShader"); mix.location = (920, 0)
        mix.inputs[0].default_value = alpha
        L.new(tr.outputs[0], mix.inputs[1])
        L.new(shader, mix.inputs[2])
        shader = mix.outputs[0]
        _set_blend(mat)

    L.new(shader, out.inputs["Surface"])
    mat.diffuse_color = (*base, 1.0 if alpha is None else alpha)  # ソリッド表示用
    return mat


def tex_variation(strength=0.06, scale=6.0):
    """石などの軽いムラ"""
    def build(nt, base):
        N, L = nt.nodes, nt.links
        tc = N.new("ShaderNodeTexCoord"); tc.location = (-500, -300)
        nz = N.new("ShaderNodeTexNoise"); nz.location = (-300, -300)
        nz.inputs["Scale"].default_value = scale
        L.new(tc.outputs["Object"], nz.inputs["Vector"])
        r = N.new("ShaderNodeValToRGB"); r.location = (-100, -300)
        r.color_ramp.elements[0].position = 0.35
        r.color_ramp.elements[1].position = 0.65
        r.color_ramp.elements[0].color = (*[c * (1 - strength) for c in base], 1)
        r.color_ramp.elements[1].color = (*[min(1.0, c * (1 + strength)) for c in base], 1)
        L.new(nz.outputs["Fac"], r.inputs["Fac"])
        return r.outputs["Color"]
    return build


def tex_dapple(base_b=None, mix_scale=0.12, spot_scale=0.55, spot_gain=0.35):
    """地面・小道用：(土と草のまだら) + 木漏れ日の明るい斑点"""
    def build(nt, base):
        N, L = nt.nodes, nt.links
        tc = N.new("ShaderNodeTexCoord"); tc.location = (-700, -300)
        if base_b is not None:
            n1 = N.new("ShaderNodeTexNoise"); n1.location = (-500, -200)
            n1.inputs["Scale"].default_value = mix_scale
            L.new(tc.outputs["Object"], n1.inputs["Vector"])
            r1 = N.new("ShaderNodeValToRGB"); r1.location = (-300, -200)
            r1.color_ramp.interpolation = "CONSTANT"
            r1.color_ramp.elements[0].color = (*base, 1)
            r1.color_ramp.elements[1].position = 0.55
            r1.color_ramp.elements[1].color = (*base_b, 1)
            L.new(n1.outputs["Fac"], r1.inputs["Fac"])
            base_sock = r1.outputs["Color"]
        else:
            rgb = N.new("ShaderNodeRGB"); rgb.location = (-300, -200)
            rgb.outputs[0].default_value = (*base, 1)
            base_sock = rgb.outputs[0]
        n2 = N.new("ShaderNodeTexNoise"); n2.location = (-500, -450)
        n2.inputs["Scale"].default_value = spot_scale
        n2.inputs["Detail"].default_value = 3.0
        L.new(tc.outputs["Object"], n2.inputs["Vector"])
        r2 = N.new("ShaderNodeValToRGB"); r2.location = (-300, -450)
        r2.color_ramp.interpolation = "CONSTANT"
        r2.color_ramp.elements[0].color = (0, 0, 0, 1)
        r2.color_ramp.elements[1].position = 0.62
        r2.color_ramp.elements[1].color = (1, 1, 1, 1)
        L.new(n2.outputs["Fac"], r2.inputs["Fac"])
        bwn = N.new("ShaderNodeRGBToBW"); bwn.location = (-100, -450)
        L.new(r2.outputs["Color"], bwn.inputs["Color"])
        m = N.new("ShaderNodeMath"); m.location = (60, -450)
        m.operation = "MULTIPLY_ADD"
        m.inputs[1].default_value = spot_gain
        m.inputs[2].default_value = 1.0
        L.new(bwn.outputs["Val"], m.inputs[0])
        s = N.new("ShaderNodeVectorMath"); s.location = (240, -300)
        s.operation = "SCALE"
        L.new(base_sock, s.inputs[0])
        L.new(m.outputs[0], s.inputs["Scale"])
        return s.outputs["Vector"]
    return build


def mist_material(name, color, alpha_max=0.13):
    """霧：中央下ほど濃く、端へ行くほど透明になる板"""
    old = bpy.data.materials.get(name)
    if old:
        if PATCH_ONLY:
            return old
        bpy.data.materials.remove(old)
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    N, L = nt.nodes, nt.links
    N.clear()
    out = N.new("ShaderNodeOutputMaterial")
    tc = N.new("ShaderNodeTexCoord")
    sep = N.new("ShaderNodeSeparateXYZ")
    L.new(tc.outputs["Generated"], sep.inputs[0])

    def m(op, a, b=None, v=None):
        n = N.new("ShaderNodeMath"); n.operation = op
        if isinstance(a, float):
            n.inputs[0].default_value = a
        else:
            L.new(a, n.inputs[0])
        if b is not None:
            if isinstance(b, float):
                n.inputs[1].default_value = b
            else:
                L.new(b, n.inputs[1])
        return n.outputs[0]
    dx = m("MULTIPLY", m("SUBTRACT", sep.outputs[0], 0.5), 2.0)
    dz = m("MULTIPLY", m("SUBTRACT", sep.outputs[2], 0.25), 1.5)
    dist = m("SQRT", m("ADD", m("MULTIPLY", dx, dx), m("MULTIPLY", dz, dz)))
    fac = m("MULTIPLY", m("MAXIMUM", m("SUBTRACT", 1.0, dist), 0.0), alpha_max)
    em = N.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color, 1)
    tr = N.new("ShaderNodeBsdfTransparent")
    mix = N.new("ShaderNodeMixShader")
    L.new(fac, mix.inputs[0])
    L.new(tr.outputs[0], mix.inputs[1])
    L.new(em.outputs[0], mix.inputs[2])
    L.new(mix.outputs[0], out.inputs["Surface"])
    _set_blend(mat)
    mat.diffuse_color = (*color, 0.3)
    return mat


def tex_aged(strength=0.32):
    """古びた石：雨だれの縦筋と、黒ずみ・苔色のしみ"""
    def build(nt, base):
        N, L = nt.nodes, nt.links
        tc = N.new("ShaderNodeTexCoord")
        mp = N.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (3.0, 3.0, 0.22)          # 縦に伸ばした模様＝雨だれ
        L.new(tc.outputs["Object"], mp.inputs["Vector"])
        n1 = N.new("ShaderNodeTexNoise"); n1.inputs["Scale"].default_value = 2.5
        n1.inputs["Detail"].default_value = 4.0
        L.new(mp.outputs["Vector"], n1.inputs["Vector"])
        r1 = N.new("ShaderNodeValToRGB")
        r1.color_ramp.elements[0].position = 0.45
        r1.color_ramp.elements[0].color = (1, 1, 1, 1)
        r1.color_ramp.elements[1].position = 0.7
        k = 1 - strength
        r1.color_ramp.elements[1].color = (k * 0.95, k, k * 0.92, 1)
        L.new(n1.outputs["Fac"], r1.inputs["Fac"])
        n2 = N.new("ShaderNodeTexNoise"); n2.inputs["Scale"].default_value = 0.7
        n2.inputs["Detail"].default_value = 3.0
        L.new(tc.outputs["Object"], n2.inputs["Vector"])
        r2 = N.new("ShaderNodeValToRGB")
        r2.color_ramp.elements[0].position = 0.5
        r2.color_ramp.elements[0].color = (1, 1, 1, 1)
        r2.color_ramp.elements[1].position = 0.72
        r2.color_ramp.elements[1].color = (0.72, 0.8, 0.62, 1)       # 苔っぽい緑の黒ずみ
        L.new(n2.outputs["Fac"], r2.inputs["Fac"])
        m1 = N.new("ShaderNodeVectorMath"); m1.operation = "MULTIPLY"
        rgb = N.new("ShaderNodeRGB"); rgb.outputs[0].default_value = (*base, 1)
        L.new(rgb.outputs[0], m1.inputs[0]); L.new(r1.outputs["Color"], m1.inputs[1])
        m2 = N.new("ShaderNodeVectorMath"); m2.operation = "MULTIPLY"
        L.new(m1.outputs["Vector"], m2.inputs[0]); L.new(r2.outputs["Color"], m2.inputs[1])
        return m2.outputs["Vector"]
    return build


def build_materials():
    M = {}
    M["stone"] = toon_material("Stone_Pillar", col("stone"), tex_variation(0.05, 5))
    M["stone_b"] = toon_material("Stone_Pillar_B", col("stone_b"), tex_variation(0.05, 5))
    M["stone_c"] = toon_material("Stone_Pillar_C", col("stone_c"), tex_variation(0.05, 5))
    M["old"] = [toon_material("Stone_Wall_Old_%s" % k[-1].upper(), col(k), tex_aged())
                for k in ("old_a", "old_b", "old_c")]
    M["old_mortar"] = toon_material("Stone_Wall_Mortar", col("old_mortar"), tex_aged(0.25))
    M["mortar"] = toon_material("Stone_Mortar", col("mortar"))
    M["iron"] = toon_material("Iron_Black", col("iron"),
                              tones=((0.6, 0.65, 0.8), (0.9, 0.92, 1.0), (1.6, 1.65, 1.8)))
    M["pave"] = toon_material("Pavement_Stone", col("pave"), tex_variation(0.06, 3))
    M["pave_b"] = toon_material("Pavement_Stone_B", col("pave_b"), tex_variation(0.06, 3))
    M["grout"] = toon_material("Pavement_Grout", col("grout"))
    M["leaf_dark"] = toon_material("Leaf_Dark", col("leaf_dark"))
    M["leaf_mid"] = toon_material("Leaf_Mid", col("leaf_mid"))
    M["leaf_light"] = toon_material("Leaf_Light", col("leaf_light"))
    M["autumn_or"] = toon_material("Leaf_Autumn_Orange", col("autumn_or"))
    M["autumn_red"] = toon_material("Leaf_Autumn_Red", col("autumn_red"))
    M["trunk"] = toon_material("Tree_Trunk", col("trunk"))
    M["roof"] = toon_material("Mansion_Roof_Slate", col("roof"), tex_variation(0.1, 9))
    M["chimney"] = toon_material("Mansion_Brick", col("chimney"))
    M["wall"] = toon_material("Mansion_Wall_Cream", col("wall"), tex_aged(0.16))
    M["win_frame"] = toon_material("Window_Frame_White", col("win_frame"))
    M["win_glass"] = toon_material("Window_Glass", col("win_glass"))
    M["dark"] = toon_material("Opening_Dark", (0.02, 0.02, 0.02))
    M["ground"] = toon_material("Ground_Grass_Soil", col("grass"),
                                tex_dapple(base_b=col("soil"), spot_gain=0.45))
    M["path"] = toon_material("Path_Stone", col("path"),
                              tex_dapple(base_b=None, spot_gain=0.30))
    M["ivy_stem"] = toon_material("Ivy_Stem", col("ivy_stem"))
    M["cloud"] = toon_material("Cloud_White", col("cloud"),
                               tones=((0.82, 0.87, 0.96), (0.94, 0.96, 0.99), (1, 1, 1)))
    glass_strength = 1.6 if LAMP_GLOW else 1.0
    M["lamp_glass"] = toon_material("Lamp_Glass", col("lamp_glass"),
                                    alpha=0.55, strength=glass_strength)
    # 道の石：茶灰色を中心に明暗と色味の幅を持たせた5種類
    base = col("path_stone")
    M["path_stones"] = []
    for i, (k, tint) in enumerate(((0.78, (1.0, 0.98, 0.95)), (0.9, (1.03, 1.0, 0.95)),
                                   (1.0, (1.0, 1.0, 1.0)), (1.1, (0.97, 0.99, 1.02)),
                                   (1.22, (1.02, 1.0, 0.96)))):
        c = tuple(min(1.0, base[j] * k * tint[j]) for j in range(3))
        M["path_stones"].append(toon_material("Path_Stone_%d" % (i + 1), c,
                                              tex_variation(0.08, 7)))
    M["moss"] = toon_material("Moss", col("moss"))
    M["keyaki_leaf"] = toon_material("Leaf_Keyaki", col("keyaki"))
    M["shira_leaf"] = toon_material("Leaf_Shirakashi", col("shirakashi"))
    M["sugi_leaf"] = toon_material("Leaf_Sugi", col("sugi"))
    M["momiji_leaf"] = toon_material("Leaf_Momiji", col("momiji"))
    M["tsubaki_leaf"] = toon_material("Leaf_Tsubaki", col("tsubaki"),
                                      tones=(TONE_SHADOW, TONE_MID, (1.35, 1.38, 1.4)))
    M["fern"] = toon_material("Leaf_Fern", col("fern"))
    M["leaf_yellow"] = toon_material("Leaf_YellowGreen", col("leaf_yellow"))
    for k in ("ivy_a", "ivy_b", "ivy_c", "ivy_d"):
        M[k] = toon_material("Ivy_" + k[-1].upper(), col(k))
    M["lamp_bulb"] = toon_material("Lamp_Bulb", col("bulb"),
                                   tones=((0.9, 0.9, 0.9), (1, 1, 1), (1, 1, 1)), strength=1.3)
    M["timber"] = toon_material("Mansion_Timber", col("timber"))
    M["dirt"] = toon_material("Path_Dirt", col("dirt"),
                              tex_dapple(base_b=col("dirt_b"), mix_scale=1.2, spot_scale=0.9,
                                         spot_gain=0.55))
    far_tones = ((0.72, 0.78, 0.88), (0.88, 0.9, 0.95), (1.0, 1.0, 1.0))   # 遠景は影を薄く
    M["far"] = [toon_material("Leaf_Far_%s" % k[-1].upper(), col(k), tones=far_tones)
                for k in ("far_a", "far_b", "far_c", "far_d")]
    # 葉カード用の色（暗→明）
    M["L"] = [toon_material("Leaf_G%d" % i, col("L%d" % i)) for i in range(5)]
    M["A"] = [toon_material("Leaf_Autumn%d" % i, col("A%d" % i)) for i in range(4)]
    M["T"] = [toon_material("Leaf_Camellia%d" % i, col("T%d" % i),
                            tones=(TONE_SHADOW, TONE_MID, (1.3, 1.32, 1.35))) for i in range(3)]
    M["brick"] = toon_material("Mansion_Brick_Red", col("brick"), tex_variation(0.12, 14))
    M["broadleaf"] = toon_material("Leaf_Broad", col("broadleaf"))
    M["broadleaf_b"] = toon_material("Leaf_Broad_B", col("broadleaf_b"))
    M["mist"] = mist_material("Mist", col("mist"))
    build_leafcard_materials(M)
    for k in ("jacket", "skirt", "ribbon", "shirt", "skin", "hair", "socks",
              "shoes", "bag"):
        M[k] = toon_material("Girl_" + k.capitalize(), col(k))
    return M


# ============================================================
# メッシュ組み立て用の小さな道具
# ============================================================


class MeshBuilder:
    """bmesh に箱・円柱・球・チューブを足していき、最後に1つのオブジェクトにする"""

    def __init__(self):
        self.bm = bmesh.new()
        self.mats = []
        self.vnormals = {}      # 葉カード用：頂点ごとの法線（樹冠の中心から外向き）

    def _mi(self, mat):
        if mat not in self.mats:
            self.mats.append(mat)
        return self.mats.index(mat)

    def _assign(self, verts, mat, smooth=False):
        idx = self._mi(mat)
        faces = {f for v in verts for f in v.link_faces}
        for f in faces:
            f.material_index = idx
            f.smooth = smooth

    def box(self, center, size, mat, rot=None):
        M = Matrix.Translation(Vector(center))
        if rot is not None:
            M = M @ rot
        M = M @ Matrix.Diagonal((size[0], size[1], size[2], 1.0))
        r = bmesh.ops.create_cube(self.bm, size=1.0, matrix=M)
        self._assign(r["verts"], mat)
        return r["verts"]

    def box_mm(self, mn, mx, mat):
        c = [(mn[i] + mx[i]) / 2 for i in range(3)]
        s = [abs(mx[i] - mn[i]) for i in range(3)]
        return self.box(c, s, mat)

    def cyl(self, center, r1, r2, depth, mat, seg=8, rot=None, scale=(1, 1, 1),
            smooth=False):
        M = Matrix.Translation(Vector(center))
        if rot is not None:
            M = M @ rot
        M = M @ Matrix.Diagonal((scale[0], scale[1], scale[2], 1.0))
        r = bmesh.ops.create_cone(self.bm, cap_ends=True, cap_tris=False,
                                  segments=seg, radius1=r1, radius2=r2,
                                  depth=depth, matrix=M)
        self._assign(r["verts"], mat, smooth)
        return r["verts"]

    def ico(self, center, scale, mat, subdiv=2, jitter=0.0, rot_z=0.0,
            smooth=True):
        M = (Matrix.Translation(Vector(center)) @ Matrix.Rotation(rot_z, 4, "Z")
             @ Matrix.Diagonal((scale[0], scale[1], scale[2], 1.0)))
        r = bmesh.ops.create_icosphere(self.bm, subdivisions=subdiv, radius=1.0,
                                       matrix=M)
        if jitter > 0:
            for v in r["verts"]:
                v.co += Vector((rng.gauss(0, jitter), rng.gauss(0, jitter),
                                rng.gauss(0, jitter)))
        self._assign(r["verts"], mat, smooth)
        return r["verts"]

    def poly(self, coords, mat, smooth=False):
        vs = [self.bm.verts.new(Vector(c)) for c in coords]
        f = self.bm.faces.new(vs)
        f.material_index = self._mi(mat)
        f.smooth = smooth
        return f

    def tube(self, pts, radius, mat, sides=6, smooth=True):
        """折れ線に沿った細い管（鉄の渦巻き・蔦の茎・腕など）"""
        P = [Vector(p) for p in pts]
        clean = [P[0]]
        for p in P[1:]:
            if (p - clean[-1]).length > 1e-5:
                clean.append(p)
        P = clean
        if len(P) < 2:
            return
        rings = []
        for i, p in enumerate(P):
            a = P[max(i - 1, 0)]
            b = P[min(i + 1, len(P) - 1)]
            t = (b - a).normalized()
            ref = Vector((0, 1, 0)) if abs(t.y) < 0.9 else Vector((1, 0, 0))
            n1 = t.cross(ref).normalized()
            n2 = t.cross(n1).normalized()
            ring = []
            for k in range(sides):
                ang = 2 * math.pi * k / sides
                ring.append(self.bm.verts.new(
                    p + radius * (math.cos(ang) * n1 + math.sin(ang) * n2)))
            rings.append(ring)
        idx = self._mi(mat)
        for r0, r1 in zip(rings[:-1], rings[1:]):
            for k in range(sides):
                f = self.bm.faces.new((r0[k], r0[(k + 1) % sides],
                                       r1[(k + 1) % sides], r1[k]))
                f.material_index = idx
                f.smooth = smooth
        for ring in (rings[0], rings[-1]):
            f = self.bm.faces.new(ring)
            f.material_index = idx

    def to_object(self, name, collection, location=(0, 0, 0), origin=None):
        old = bpy.data.objects.get(name)
        if old:
            bpy.data.objects.remove(old, do_unlink=True)
        if origin is not None:      # 世界座標で作った形を、origin を原点に移す
            bmesh.ops.translate(self.bm, verts=self.bm.verts[:], vec=-Vector(origin))
            location = origin
        me = bpy.data.meshes.new(name)
        if not self.vnormals:
            bmesh.ops.recalc_face_normals(self.bm, faces=self.bm.faces[:])
        self.bm.normal_update()
        self.bm.verts.index_update()
        custom = None
        if self.vnormals:
            custom = [tuple(self.vnormals.get(v, v.normal)) for v in self.bm.verts]
        self.bm.to_mesh(me)
        self.bm.free()
        if custom is not None:
            try:
                me.normals_split_custom_set_from_vertices(custom)
            except Exception:
                pass
        for m in self.mats:
            me.materials.append(m)
        ob = bpy.data.objects.new(name, me)
        ob.location = location
        collection.objects.link(ob)
        return ob


# ============================================================
# 地形と道（修正第1回：S字に曲がって登る石段＋踊り場）
# ============================================================
# 道の中心線（上から見た経路）。この点を通る滑らかな曲線にする
PATH_CTRL = [(0.0, 0.0), (0.15, 5.0), (-0.25, 10.0), (0.2, 15.0), (0.0, 19.0),
             (0.0, MANSION_FRONT_Y)]   # 洋館までほぼまっすぐの土の小道   # 急な丘を登るので、少し大きく蛇行させる
PATH_W = 1.4            # 道の幅（一定）
STEP_TREAD = 0.28       # 1段の奥行（急な丘なので少し狭く）
SLOPE_A, SLOPE_B = 1.0, 3.0      # 斜面の上り始め：門のすぐ奥から洋館まで一定の勾配で上る
DIRT_LEN = 7.0          # 門から見える手前の区間は土の小道（この先から石段）
DIRT_RISE = None        # 土の小道で上る高さ（None＝斜面に合わせて自動）
CANOPY_H = 9.5          # 門から洋館までの間の木の高さ（ほぼそろえる。梢の線の上に洋館の屋根と塔が覗く高さ）
SLOPE_C, SLOPE_D = 34.0, 37.0    # 斜面の上り終わり（洋館の敷地へ）


def smoothstep(e0, e1, x):
    t = min(max((x - e0) / (e1 - e0), 0.0), 1.0)
    return t * t * (3 - 2 * t)


FLAT_END = 3.0          # 門の奥はここまで平ら（土の小道の区間）
RAMP = 1.5              # 平らな所から斜面へ移る長さ
BANK_Y0 = 35.0          # （未使用）以前の擁壁の位置


def slope_k():
    """斜面の勾配：同じ高さの木の梢の線が、カメラからの視線と平行になる角度。
    こうすると、手前から奥まで同じ高さの木でも、梢の線の上に洋館が覗く"""
    return (CANOPY_H + 0.3 - CAM_LOC[2]) / (FLAT_END - CAM_LOC[1])


SLOPE_TOP = MANSION_FRONT_Y - 3.0   # ゆるい上りの終わり（ここから洋館の敷地）


def _slope_profile(y):
    """門の奥はしばらく平ら → 洋館の敷地まで一定の勾配で地続きに上る（段差なし）。
    上り始めと上り終わりだけ丸める"""
    a, b = FLAT_END, FLAT_END + RAMP
    d = SLOPE_TOP
    c = d - 2.5
    total = (b - a) / 2 + (c - b) + (d - c) / 2
    m = SITE_H / total
    if y <= a:
        return 0.0
    if y <= b:
        return m * (y - a) ** 2 / (2 * (b - a))
    if y <= c:
        return m * ((b - a) / 2 + (y - b))
    if y <= d:
        u = y - c
        return m * ((b - a) / 2 + (c - b) + u - u * u / (2 * (d - c)))
    return SITE_H


class PathCurve:
    """制御点を通るセントリペタル Catmull-Rom 曲線。弧長 s で位置と向きを引ける"""

    def __init__(self, ctrl, ds=0.05):
        P = [Vector(p) for p in ctrl]
        ext = [2 * P[0] - P[1]] + P + [2 * P[-1] - P[-2]]
        dense = []
        for i in range(len(P) - 1):
            p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
            t0 = 0.0
            t1 = t0 + (p1 - p0).length ** 0.5
            t2 = t1 + (p2 - p1).length ** 0.5
            t3 = t2 + (p3 - p2).length ** 0.5
            n = 80
            for j in range(n):
                t = t1 + (t2 - t1) * j / n
                a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
                a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
                a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
                b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
                b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
                dense.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
        dense.append(P[-1].copy())
        # 弧長で等間隔に取り直す
        acc = [0.0]
        for a, b in zip(dense[:-1], dense[1:]):
            acc.append(acc[-1] + (b - a).length)
        self.length = acc[-1]
        self.P, self.S = [], []
        k = 0
        s = 0.0
        while s <= self.length:
            while k < len(acc) - 2 and acc[k + 1] < s:
                k += 1
            seg = acc[k + 1] - acc[k]
            f = 0.0 if seg < 1e-9 else (s - acc[k]) / seg
            self.P.append(dense[k].lerp(dense[k + 1], f))
            self.S.append(s)
            s += ds
        self.ds = ds
        self.T = []
        for i in range(len(self.P)):
            a = self.P[max(i - 1, 0)]
            b = self.P[min(i + 1, len(self.P) - 1)]
            self.T.append((b - a).normalized())
        from mathutils.kdtree import KDTree
        self.kd = KDTree(len(self.P))
        for i, p in enumerate(self.P):
            self.kd.insert((p.x, p.y, 0.0), i)
        self.kd.balance()

    def at(self, s):
        i = min(max(int(s / self.ds), 0), len(self.P) - 2)
        f = min(max((s - self.S[i]) / self.ds, 0.0), 1.0)
        p = self.P[i].lerp(self.P[i + 1], f)
        t = self.T[i].lerp(self.T[i + 1], f).normalized()
        return p, t

    def nearest(self, x, y):
        _co, i, d = self.kd.find((x, y, 0.0))
        return d, self.S[i]

    def s_at_y(self, y):
        for p, s in zip(self.P, self.S):
            if p.y >= y:
                return s
        return self.length


class PathProfile:
    """道の高さ：5〜8段の石段 → 2〜3 m の踊り場 を繰り返して丘を登る"""

    def __init__(self, curve, r):
        self.s_start = curve.s_at_y(0.45)               # 石畳の奥端から
        self.s_end = curve.s_at_y(MANSION_FRONT_Y - 0.6)
        z0 = 0.03
        if SITE_H < 2.0:
            # ほぼ平らな敷地：石段は作らず、門から洋館まで土の小道だけ
            self.riser = 0.0
            self.treads = []
            self.landings = [(self.s_start, curve.length, SITE_H)]
            self.dirt = (self.s_start, curve.length, z0, SITE_H)
            self.top_z = SITE_H
            self._gs = [0.0, self.s_start, curve.length]
            self._gz = [-0.06, -0.04, SITE_H - 0.06]
            return
        f0, f_end = DIRT_LEN, 1.2
        if DIRT_RISE is None:
            p_end, _t = curve.at(self.s_start + f0)
            z0 = max(z0, _slope_profile(p_end.y) - 0.05)
        else:
            z0 = z0 + DIRT_RISE
        rise = SITE_H + 0.05 - z0
        N = round(rise / 0.24)
        self.riser = rise / N
        avail = self.s_end - self.s_start - N * STEP_TREAD - f0 - f_end
        best = None
        for nf in range(5, 30):
            if not (5 * nf <= N <= 10 * nf):
                continue
            land = avail / (nf - 1)
            score = abs(land - 2.5)
            if best is None or score < best[0]:
                best = (score, nf, land)
        _, nf, land = best
        flights = [5] * nf
        extra = N - 5 * nf
        while extra > 0:
            i = r.randrange(nf)
            if flights[i] < 10:
                flights[i] += 1
                extra -= 1
        lands = [r.uniform(0.8, 1.2) for _ in range(nf - 1)]
        sc = avail / sum(lands)
        lands = [l * sc for l in lands]
        self.treads, self.landings = [], []
        s, z = self.s_start, z0
        self.landings.append((s, s + f0, z))
        s += f0
        for fi, k in enumerate(flights):
            for _ in range(k):
                z += self.riser
                self.treads.append((s, s + STEP_TREAD, z))
                s += STEP_TREAD
            if fi < nf - 1:
                self.landings.append((s, s + lands[fi], z))
                s += lands[fi]
        self.landings.append((s, curve.length, z))
        self.top_z = z
        # 道の下の地面の高さ（段の少し下）
        pts = [(0.0, -0.06), (self.s_start, -0.04), (self.s_start + f0, z0 - 0.07)]
        self.dirt = (self.s_start, self.s_start + f0, 0.03, z0)
        for a, b, zz in self.landings[1:]:
            pts += [(a, zz - 0.07), (b, zz - 0.07)]
        for a, b, zz in self.treads:
            pts.append(((a + b) / 2, zz - 0.12))
        pts.sort()
        self._gs = [p[0] for p in pts]
        self._gz = [p[1] for p in pts]

    def ground_under(self, s):
        import bisect
        i = bisect.bisect_right(self._gs, s)
        if i <= 0:
            return self._gz[0]
        if i >= len(self._gs):
            return self._gz[-1]
        s0, s1 = self._gs[i - 1], self._gs[i]
        f = 0.0 if s1 == s0 else (s - s0) / (s1 - s0)
        return self._gz[i - 1] + (self._gz[i] - self._gz[i - 1]) * f


PATH_CURVE = None
PATH_PROFILE = None


def init_path():
    global PATH_CURVE, PATH_PROFILE
    PATH_CURVE = PathCurve(PATH_CTRL)
    PATH_PROFILE = PathProfile(PATH_CURVE, random.Random(SEED + 101))


def ground_nat(x, y):
    """道の影響を入れない自然の斜面"""
    if y < 0.5:
        return 0.0
    base = _slope_profile(y)
    fade_in = min(1.0, (y - 0.5) / 2.0)
    wob = 0.45 * math.sin(x * 0.35 + y * 0.21) + 0.3 * math.sin(x * 0.13 - y * 0.37)
    flat_top = 1.0 - smoothstep(SLOPE_TOP - 3, SLOPE_TOP + 1, y) * 0.8
    # 洋館の後ろの山（右ほど高い）
    hill = smoothstep(MANSION_FRONT_Y + 26, 110, y) * (16 + 40 * smoothstep(-25, 30, x))
    hill += smoothstep(MANSION_FRONT_Y + 9, 80, y) * 2.5 * math.sin(x * 0.18 + y * 0.07)
    return base + wob * fade_in * flat_top + hill


def ground_h(x, y):
    """地面の高さ。道の近くでは石段の高さに沿わせる（道だけが浮かないように）"""
    h = ground_nat(x, y)
    if y < 0.5 or PATH_CURVE is None:
        return h
    d, s = PATH_CURVE.nearest(x, y)
    if s > PATH_PROFILE.s_end + 2.0 and y > SLOPE_D:
        return h
    w = 1.0 - smoothstep(PATH_W / 2 + 0.2, 3.2, d)
    w *= smoothstep(0.5, 1.6, y)
    if w <= 0:
        return h
    return h + (PATH_PROFILE.ground_under(s) - h) * w


def build_ground(M, coll):
    mb = MeshBuilder()

    def axis(c0, f0, f1, c1, coarse, fine):
        vals, v = [], c0
        while v < f0:
            vals.append(v); v += coarse
        v = f0
        while v < f1:
            vals.append(v); v += fine
        v = f1
        while v <= c1 + 1e-6:
            vals.append(v); v += coarse
        return vals

    xs = axis(-50.0, -8.0, 8.0, 50.0, 1.0, 0.35)
    ys = axis(-18.0, -1.0, 41.0, 130.0, 1.0, 0.35)
    xs = axis(-70.0, -8.0, 8.0, 70.0, 1.5, 0.35)
    grid = []
    for y in ys:
        grid.append([mb.bm.verts.new((x, y, ground_h(x, y))) for x in xs])
    idx = mb._mi(M["ground"])
    for j in range(len(ys) - 1):
        for i in range(len(xs) - 1):
            f = mb.bm.faces.new((grid[j][i], grid[j][i + 1],
                                 grid[j + 1][i + 1], grid[j + 1][i]))
            f.material_index = idx
            f.smooth = True
    return mb.to_object("Ground_Slope", coll)


def build_pavement(M, coll):
    """門の手前の石畳（0.8 × 0.5 m の石板を格子状に。目地は暗い灰色）"""
    mb = MeshBuilder()
    y_end = 0.45
    mb.box_mm((-PAVE_HALF_W, PAVE_Y0, -0.03), (PAVE_HALF_W, y_end, 0.008), M["grout"])
    sw, sd, gap = 0.8, 0.5, 0.035
    ncol = int(math.ceil(PAVE_HALF_W * 2 / sw)) + 1
    x_start = -(ncol * sw) / 2
    y = PAVE_Y0
    while y < y_end - 0.05:
        y1 = min(y + sd, y_end)
        for c in range(ncol):
            x0 = x_start + c * sw
            x1 = x0 + sw
            x0c, x1c = max(x0, -PAVE_HALF_W), min(x1, PAVE_HALF_W)
            if x1c - x0c < 0.1:
                continue
            top = 0.03 + rng.uniform(-0.004, 0.004)
            mat = M["pave"] if rng.random() < 0.6 else M["pave_b"]
            mb.box_mm((x0c + gap / 2, y + gap / 2, 0.0),
                      (x1c - gap / 2, y1 - gap / 2, top), mat)
        y += sd
    return mb.to_object("Pavement_Front", coll)


def build_path(M, coll):
    """石段＋踊り場の道。1段＝幅1.4 m×奥行0.35 m、石ごとに凹凸と色幅"""
    r = random.Random(SEED + 202)
    C, PR = PATH_CURVE, PATH_PROFILE
    mb = MeshBuilder()
    moss = MeshBuilder()
    stones = M["path_stones"]
    hw = PATH_W / 2

    def frame(s):
        p, t = C.at(s)
        ang = math.atan2(t.y, t.x) - math.pi / 2     # ローカルY＝進行方向
        n = Vector((math.cos(ang), math.sin(ang)))    # ローカルX＝横方向
        return p, t, n, ang

    def stone(s_mid, depth, a, b, top, sink=0.55, jit=0.03):
        p, t, n, ang = frame(s_mid)
        c = (a + b) / 2
        w = (b - a) - 0.02
        ztop = top + r.uniform(-jit, jit)
        zbot = top - sink
        xy = p + n * c
        rot = Matrix.Rotation(ang + math.radians(r.uniform(-2.5, 2.5)), 4, "Z")
        mb.box((xy.x, xy.y, (ztop + zbot) / 2), (w, depth, ztop - zbot),
               r.choice(stones), rot)
        return ztop

    def split_width(nmin, nmax):
        k = r.randint(nmin, nmax)
        cuts = sorted(r.uniform(-hw + 0.25, hw - 0.25) for _ in range(k - 1))
        edges = [-hw + r.uniform(-0.04, 0.04)] + cuts + [hw + r.uniform(-0.04, 0.04)]
        return list(zip(edges[:-1], edges[1:]))

    def moss_patch(s, across, z, sx, sy):
        p, t, n, ang = frame(s)
        xy = p + n * across
        moss.ico((xy.x, xy.y, z + 0.005), (sx, sy, 0.025), M["moss"], subdiv=1,
                 rot_z=ang + r.uniform(-0.5, 0.5), smooth=True)

    # 石段
    for (s0, s1, top) in PR.treads:
        sm = (s0 + s1) / 2
        shift = r.uniform(-0.04, 0.04)
        for a, b in split_width(2, 3):
            stone(sm, (s1 - s0) + 0.03, a + shift, b + shift, top)
        # 段の縁の苔
        for side in (-1, 1):
            if r.random() < 0.55:
                moss_patch(s0 + 0.04, side * r.uniform(hw - 0.25, hw - 0.05), top,
                           r.uniform(0.12, 0.25), r.uniform(0.05, 0.09))
        if r.random() < 0.25:
            moss_patch(s0 + 0.03, r.uniform(-0.4, 0.4), top, r.uniform(0.1, 0.2), 0.04)
    # 踊り場（石畳）
    for (s0, s1, z) in PR.landings[1:]:          # 先頭（土の小道の区間）は石を敷かない
        s = s0
        while s < s1 - 0.1:
            dl = min(r.uniform(0.42, 0.62), s1 - s)
            for a, b in split_width(2, 3):
                stone(s + dl / 2, dl - 0.02, a, b, z, sink=0.35, jit=0.015)
            s += dl
        # 隅の苔
        for (ss, side) in ((s0 + 0.25, -1), (s0 + 0.25, 1), (s1 - 0.25, -1), (s1 - 0.25, 1)):
            if r.random() < 0.8:
                for _ in range(r.randint(1, 3)):
                    moss_patch(ss + r.uniform(-0.2, 0.2),
                               side * r.uniform(hw - 0.35, hw - 0.05), z,
                               r.uniform(0.15, 0.32), r.uniform(0.1, 0.22))
    # 道の端：半分埋もれた石を不規則に置き、輪郭をぼかす
    s = PR.dirt[1] + 0.3
    while s < PR.s_end:
        for side in (-1, 1):
            if r.random() < 0.45:
                p, t, n, ang = frame(s)
                off = side * r.uniform(hw + 0.02, hw + 0.3)
                xy = p + n * off
                g = ground_h(xy.x, xy.y)
                sz = r.uniform(0.18, 0.35)
                mb.box((xy.x, xy.y, g - 0.05), (sz, sz * r.uniform(0.7, 1.3), 0.18),
                       r.choice(stones),
                       Matrix.Rotation(r.uniform(0, math.pi), 4, "Z"))
        s += r.uniform(0.6, 1.2)
    ob = mb.to_object("Steps_Path", coll)
    moss.to_object("Path_Moss", coll)
    build_dirt_path(M, coll)
    return ob


def build_dirt_path(M, coll):
    """門の格子越しに見える、木漏れ日の当たる土の小道（輪郭は不規則）"""
    C, PR = PATH_CURVE, PATH_PROFILE
    mb = MeshBuilder()
    s0, s1 = PR.s_start - 0.05, min(PR.dirt[1] + 0.4, C.length)
    cols = 9
    rows = []
    s = s0
    while s <= s1 + 1e-6:
        p, t = C.at(s)
        n = Vector((t.y, -t.x))
        hl = 0.8 + 0.1 * math.sin(s * 2.1) + 0.06 * math.sin(s * 5.3 + 1.0)
        hr = 0.8 + 0.1 * math.sin(s * 1.7 + 2.0) + 0.06 * math.sin(s * 4.6)
        row = []
        for j in range(cols):
            f = j / (cols - 1)
            off = -hl + (hl + hr) * f
            q = p + n * off
            crown = 0.012 * math.sin(math.pi * f)
            row.append(mb.bm.verts.new((q.x, q.y, ground_h(q.x, q.y) + 0.03 + crown)))
        rows.append(row)
        s += 0.2
    idx = mb._mi(M["dirt"])
    for r0, r1 in zip(rows[:-1], rows[1:]):
        for j in range(cols - 1):
            f = mb.bm.faces.new((r0[j], r1[j], r1[j + 1], r0[j + 1]))
            f.material_index = idx
            f.smooth = True
    return mb.to_object("Path_Dirt", coll)


def fern(mb, M, base, size, r, mats=None):
    """シダ状の低い緑の塊（放射状に垂れる葉）"""
    mats = mats or [M["fern"], M["leaf_dark"]]
    base = Vector(base)
    nb = r.randint(6, 10)
    a0 = r.uniform(0, 2 * math.pi)
    for i in range(nb):
        az = a0 + 2 * math.pi * i / nb + r.uniform(-0.3, 0.3)
        L = size * r.uniform(0.7, 1.05)
        el = r.uniform(0.55, 1.1)
        droop = r.uniform(0.35, 0.7)
        d = Vector((math.cos(az), math.sin(az), 0))
        side = Vector((-d.y, d.x, 0))
        W = L * r.uniform(0.13, 0.2)
        pts = []
        for k in range(6):
            t = k / 5
            h = L * t * math.cos(el)
            v = L * t * math.sin(el) - droop * L * t * t
            pts.append((base + d * h + Vector((0, 0, v)), t))
        mat = r.choice(mats)
        for (p0, t0), (p1, t1) in zip(pts[:-1], pts[1:]):
            w0 = W * math.sin(math.pi * min(max(t0, 0.08), 0.95))
            w1 = W * math.sin(math.pi * min(max(t1, 0.08), 0.95))
            mb.poly((p0 - side * w0 / 2, p0 + side * w0 / 2,
                     p1 + side * w1 / 2, p1 - side * w1 / 2), mat, smooth=True)


# ============================================================
# 門柱・ランプ・低い塀・蔦（参考画像版：レンガ積みの高い門柱）
# ============================================================
PILLAR_X = 2.22            # 門柱の中心（縮尺前。扉の幅÷高さ＝約0.76＝参考画像と同じ）
PILLAR_HALF = 0.45
PILLAR_H = 4.45             # 笠石の下まで
CAP_TOP = PILLAR_H + 0.45   # 笠石の上面


def build_pillar(M, coll, side):
    """side = -1(左) / +1(右)。原点 = 柱の中心・地面。小さな石を互い違いに積む"""
    mb = MeshBuilder()
    a = PILLAR_HALF
    t = 0.2           # 外側の石の厚み
    g = 0.007         # 目地
    stones = [M["stone"], M["stone_b"], M["stone_c"]]
    mb.box_mm((-a + 0.02, -a + 0.02, 0), (a - 0.02, a - 0.02, PILLAR_H), M["mortar"])
    mb.box_mm((-a - 0.04, -a - 0.04, 0), (a + 0.04, a + 0.04, 0.26), M["stone_c"])   # 台石
    ch = 0.21
    z = 0.26
    k = 0
    while z < PILLAR_H - 0.03:
        z1 = min(z + ch, PILLAR_H)
        even = (k % 2 == 0)
        cuts_a = [0.0] if even else [-0.22, 0.22]
        cuts_b = [-0.2, 0.2] if even else [0.0]

        def run(lo, hi, cuts):
            xs = [lo] + [c for c in cuts if lo + 0.05 < c < hi - 0.05] + [hi]
            return list(zip(xs[:-1], xs[1:]))

        # 前後の面（偶数段は角まで、奇数段は内側）
        lo, hi = (-a, a) if even else (-a + t, a - t)
        for x0, x1 in run(lo, hi, cuts_a):
            for (y0, y1) in ((-a, -a + t), (a - t, a)):
                mb.box_mm((x0 + g, y0 + (g if y0 > -a else 0), z + g),
                          (x1 - g, y1 - (g if y1 < a else 0), z1 - g), rng.choice(stones))
        # 左右の面（奇数段は角まで、偶数段は内側）
        lo, hi = (-a, a) if not even else (-a + t, a - t)
        for y0, y1 in run(lo, hi, cuts_b):
            for (x0, x1) in ((-a, -a + t), (a - t, a)):
                mb.box_mm((x0 + (g if x0 > -a else 0), y0 + g, z + g),
                          (x1 - (g if x1 < a else 0), y1 - g, z1 - g), rng.choice(stones))
        z = z1
        k += 1
    # 笠石（下の段→張り出した板→上の薄い板）
    mb.box_mm((-a - 0.06, -a - 0.06, PILLAR_H), (a + 0.06, a + 0.06, PILLAR_H + 0.2), M["stone"])
    mb.box_mm((-a - 0.17, -a - 0.17, PILLAR_H + 0.2), (a + 0.17, a + 0.17, PILLAR_H + 0.36), M["stone"])
    mb.box_mm((-a - 0.12, -a - 0.12, PILLAR_H + 0.36), (a + 0.12, a + 0.12, CAP_TOP), M["stone_b"])
    name = "Gate_Pillar_L" if side < 0 else "Gate_Pillar_R"
    ob = mb.to_object(name, coll, (side * PILLAR_X * GATE_SCALE, 0, 0))
    ob.scale = (GATE_SCALE,) * 3          # ランプ・扉・蔦は門柱の子なので一緒に縮む
    return ob


def build_lamp(M, coll, pillar, side):
    """上に向かって広がる角形の外灯（高さ約0.85 m）。中に丸い電球。原点 = 笠石の上面"""
    mb = MeshBuilder()
    iron = M["iron"]
    q = Matrix.Rotation(math.radians(45), 4, "Z")
    s2 = math.sqrt(2)
    mb.box_mm((-0.13, -0.13, 0.0), (0.13, 0.13, 0.07), iron)        # 台座
    mb.box_mm((-0.09, -0.09, 0.07), (0.09, 0.09, 0.12), iron)
    mb.cyl((0, 0, 0.16), 0.05, 0.07, 0.08, iron, seg=8)
    mb.box_mm((-0.12, -0.12, 0.2), (0.12, 0.12, 0.23), iron)        # 下の板
    mb.cyl((0, 0, 0.39), 0.105 * s2, 0.15 * s2, 0.32, M["lamp_glass"], seg=4, rot=q)
    mb.ico((0, 0, 0.36), (0.055, 0.055, 0.065), M["lamp_bulb"], subdiv=2)
    for sx in (-1, 1):
        for sy in (-1, 1):
            mb.tube([(sx * 0.11, sy * 0.11, 0.23), (sx * 0.155, sy * 0.155, 0.55)], 0.012, iron,
                    sides=4, smooth=False)
    mb.box_mm((-0.17, -0.17, 0.55), (0.17, 0.17, 0.58), iron)       # 上の板
    mb.cyl((0, 0, 0.65), 0.235 * s2, 0.05 * s2, 0.14, iron, seg=4, rot=q)   # 広がった屋根
    mb.cyl((0, 0, 0.745), 0.04, 0.04, 0.05, iron, seg=8)
    mb.ico((0, 0, 0.79), (0.032, 0.032, 0.032), iron, subdiv=1)
    mb.cyl((0, 0, 0.835), 0.01, 0.0, 0.06, iron, seg=4)
    name = "Lamp_L" if side < 0 else "Lamp_R"
    ob = mb.to_object(name, coll, (0, 0, CAP_TOP))
    ob.parent = pillar
    return ob


WALL_H = 4.48 * GATE_SCALE  # 塀の高さ。門柱の約95%（門柱の笠石の板の少し下）
WALL_T = 0.45               # 塀の厚み
PIER_EVERY = 4.6            # 控え柱の間隔
ESTATE_X = 35.5             # 敷地を囲む塀の左右の位置（±）
ESTATE_Y1 = 78.0            # 奥の塀の位置


def build_low_walls(M, coll):
    """門柱から左右に続く石塀（推測）。門柱と同じ石積みで、控え柱と球の飾り付き。
    正面は門の左右へまっすぐ伸び、角で曲がって斜面を登り、丘の奥で閉じて敷地を囲む"""
    r = random.Random(SEED + 808)
    mb = MeshBuilder()
    ivy = MeshBuilder()
    moss = MeshBuilder()
    stones = M["old"]
    a = WALL_T / 2

    def pier(x, y, gz):
        s = 0.28
        mb.box_mm((x - s - 0.04, y - s - 0.04, gz - 0.5), (x + s + 0.04, y + s + 0.04, gz + 0.3),
                  M["stone_c"])
        top = gz + WALL_H + 0.28                       # 控え柱は塀より少しだけ高い
        mb.box_mm((x - s, y - s, gz + 0.3), (x + s, y + s, top), r.choice(stones))
        mb.box_mm((x - s - 0.08, y - s - 0.08, top), (x + s + 0.08, y + s + 0.08, top + 0.13), M["stone"])
        mb.cyl((x, y, top + 0.2), 0.1, 0.13, 0.14, M["stone_b"], seg=10)
        mb.ico((x, y, top + 0.4), (0.16, 0.16, 0.16), M["stone"], subdiv=2)

    def face_courses(x0, x1, y_face, gz, normal):
        """正面（-Y）の石積み：0.21 m の段、長さ約0.42 m の石を互い違いに"""
        z = gz + 0.3
        k = 0
        while z < gz + WALL_H - 0.05:
            z1 = min(z + 0.21, gz + WALL_H)
            xx = x0 + (0.21 if k % 2 else 0.0)
            pieces = [x0] + [v for v in [xx + 0.42 * i for i in range(1, 400)] if v < x1 - 0.1] + [x1]
            for u0, u1 in zip(pieces[:-1], pieces[1:]):
                if r.random() < 0.025:
                    continue                              # 欠けて抜け落ちた石
                j = r.uniform(-0.018, 0.012)              # 石ごとの出入り（古びた不揃い）
                yy0, yy1 = (y_face - 0.05 + j, y_face + 0.02) if normal < 0 else (y_face - 0.02, y_face + 0.05 - j)
                mb.box_mm((u0 + 0.008, yy0, z + 0.008), (u1 - 0.008, yy1, z1 - 0.008), r.choice(stones))
            z = z1
            k += 1

    def segment(p0, p1, detailed):
        """p0→p1 の塀の1区間（地形に合わせて段々に）"""
        p0, p1 = Vector(p0), Vector(p1)
        d = p1 - p0
        L = d.length
        ang = math.atan2(d.y, d.x)
        mid = (p0 + p1) / 2
        g0, g1, gm = ground_h(p0.x, p0.y), ground_h(p1.x, p1.y), ground_h(mid.x, mid.y)
        gtop = max(g0, g1, gm)
        gbot = min(g0, g1, gm) - 0.5
        rot = Matrix.Rotation(ang, 4, "Z")
        hgt = gtop + WALL_H - gbot
        mb.box((mid.x, mid.y, gbot + hgt / 2), (L, WALL_T, hgt), M["old_mortar"] if detailed else r.choice(stones), rot)
        mb.box((mid.x, mid.y, gbot + 0.4 + (gtop - gbot) / 2 - 0.1), (L, WALL_T + 0.08, (gtop - gbot) + 0.4),
               M["old"][2], rot)                                     # 台石
        mb.box((mid.x, mid.y, gtop + WALL_H + 0.06), (L + 0.02, WALL_T + 0.16, 0.12), M["old"][0], rot)  # 笠石
        # 笠石の上と足元の苔
        dd = Vector((math.cos(ang), math.sin(ang), 0.0))
        nn = Vector((-dd.y, dd.x, 0.0))
        for _ in range(int(L * 1.6)):
            u = r.uniform(-L / 2, L / 2)
            c = Vector((mid.x, mid.y, 0)) + dd * u + nn * r.uniform(-a, a)
            moss.ico((c.x, c.y, gtop + WALL_H + 0.13), (r.uniform(0.15, 0.4), r.uniform(0.1, 0.25), 0.04),
                     M["moss"], subdiv=1, rot_z=ang)
        for sg in (-1, 1):
            for _ in range(int(L * 1.2)):
                u = r.uniform(-L / 2, L / 2)
                c = Vector((mid.x, mid.y, 0)) + dd * u + nn * (sg * (a + 0.05))
                moss.ico((c.x, c.y, ground_h(c.x, c.y) + 0.12), (r.uniform(0.15, 0.45), 0.08,
                         r.uniform(0.08, 0.22)), M["moss"], subdiv=1, rot_z=ang)
        return gtop

    def wall_line(pts, detailed=False, ivy_on=False):
        for p0, p1 in zip(pts[:-1], pts[1:]):
            L = (Vector(p1) - Vector(p0)).length
            n = max(1, round(L / PIER_EVERY))
            for i in range(n):
                q0 = Vector(p0).lerp(Vector(p1), i / n)
                q1 = Vector(p0).lerp(Vector(p1), (i + 1) / n)
                gtop = segment(q0, q1, detailed)
                if detailed and abs(q0.y - q1.y) < 1e-6:
                    x0, x1 = sorted((q0.x, q1.x))
                    face_courses(x0, x1, q0.y - a, gtop, -1)
                if i > 0 or p0 != pts[0]:
                    pier(q0.x, q0.y, ground_h(q0.x, q0.y))
                if ivy_on and r.random() < 0.55:
                    hang_ivy(q0.lerp(q1, r.uniform(0.2, 0.8)), q0, q1, gtop)
                for sg, cover in ((-1, 1.0 if detailed else 0.3), (1, 0.6 if detailed else 0.22)):
                    climb_ivy(q0, q1, gtop, sg, cover)
            pier(p1[0], p1[1], ground_h(p1[0], p1[1]))

    shape = [(0, 0), (0.42, 0.12), (0.56, 0.45), (0.36, 0.8), (0, 1.0),
             (-0.36, 0.8), (-0.56, 0.45), (-0.42, 0.12)]
    ivy_mats = [M["ivy_a"], M["ivy_b"], M["ivy_b"], M["ivy_c"]]

    def hang_ivy(p, q0, q1, gtop):
        """塀の笠石から垂れる蔦（正面側）"""
        d2 = (Vector(q1) - Vector(q0)).normalized()
        d = Vector((d2.x, d2.y, 0.0))
        nrm = Vector((d.y, -d.x, 0))            # 進行方向の右＝外側（正面の塀では -Y）
        if nrm.y > 0:
            nrm = -nrm
        for _ in range(r.randint(3, 7)):
            u = r.uniform(-0.8, 0.8)
            base = Vector((p.x, p.y, 0)) + d * u + nrm * (a + 0.02)
            z = gtop + WALL_H - 0.05
            length = r.uniform(0.5, WALL_H * 0.8)
            flip = 1
            while z > gtop + WALL_H - length:
                flip = -flip
                c = base + d * (flip * r.uniform(0.02, 0.06)) + Vector((0, 0, z))
                s = r.uniform(0.08, 0.14)
                th = math.pi + flip * r.uniform(0.3, 1.0)
                up = Vector((0, 0, 1))
                ax = math.cos(th) * up + math.sin(th) * d
                bx = -math.sin(th) * up + math.cos(th) * d
                ivy.poly([c + ax * (aa * s) + bx * (bb * s) + nrm * (0.03 * s) for (bb, aa) in shape],
                         r.choice(ivy_mats))
                z -= r.uniform(0.06, 0.09)

    def climb_ivy(q0, q1, gtop, sg, cover):
        """塀の面を下から這い上がる蔦の群れ。ところどころ笠石を越える"""
        q0 = Vector((q0[0], q0[1], 0.0))
        q1 = Vector((q1[0], q1[1], 0.0))
        d = (q1 - q0)
        L = d.length
        d.normalize()
        nrm = Vector((-d.y, d.x, 0.0)) * sg
        top = gtop + WALL_H + 0.12
        ncol = sum(1 for _ in range(4) if r.random() < cover * 0.85)
        for _ in range(ncol):
            uc = r.uniform(0.3, L - 0.3)
            w = r.uniform(1.8, 5.0)
            hmax = r.uniform(2.0, WALL_H + 0.8)
            for _v in range(int(w * (6 if cover > 0.5 else 3.5))):
                u = uc + r.uniform(-w / 2, w / 2)
                if not (0.05 < u < L - 0.05):
                    continue
                env = max(0.0, 1 - ((u - uc) / (w / 2)) ** 2) ** 0.5
                vh = hmax * env * r.uniform(0.6, 1.05)
                p = q0 + d * u
                z = ground_h(p.x, p.y)
                zt = z + vh
                flip = 1
                while z < zt:
                    u += r.gauss(0, 0.02)
                    if not (0.03 < u < L - 0.03):
                        break
                    p = q0 + d * u
                    zz = min(z, top - 0.02)
                    for _k in range(2):
                        flip = -flip
                        c = p + nrm * (a + r.uniform(0.02, 0.12)) + d * (flip * r.uniform(0.02, 0.16))
                        c = Vector((c.x, c.y, zz + r.uniform(-0.05, 0.05)))
                        sz = r.uniform(0.09, 0.17)
                        th = flip * r.uniform(0.2, 1.3) + (0.0 if r.random() < 0.7 else math.pi)
                        up = Vector((0, 0, 1))
                        ax = math.cos(th) * up + math.sin(th) * d
                        bx = -math.sin(th) * up + math.cos(th) * d
                        ivy.poly([c + ax * (aa * sz) + bx * (bb * sz) + nrm * (0.04 * sz)
                                  for (bb, aa) in shape6], r.choice(ivy_mats_old))
                    if z >= top - 0.05:
                        # 笠石の上を越えて少し広がる
                        for _k in range(r.randint(2, 6)):
                            c = p + nrm * r.uniform(-a, a + 0.05) + d * r.uniform(-0.15, 0.15)
                            sz = r.uniform(0.08, 0.14)
                            ivy.poly([Vector((c.x, c.y, top + 0.02)) + Vector((bb * sz, aa * sz - 0.5 * sz, 0))
                                      for (bb, aa) in shape6], r.choice(ivy_mats_old))
                        break
                    z += r.uniform(0.08, 0.12)

    shape6 = [(0, 0), (0.5, 0.25), (0.42, 0.75), (0, 1.0), (-0.42, 0.75), (-0.5, 0.25)]
    ivy_mats_old = [M["ivy_a"], M["ivy_b"], M["ivy_b"], M["ivy_c"], M["ivy_d"], M["ivy_d"]]

    X, Y1 = ESTATE_X, ESTATE_Y1
    xin = (PILLAR_X + PILLAR_HALF - 0.05) * GATE_SCALE
    for sgn in (-1, 1):
        # 正面：門柱から角まで（石積みを細かく、蔦あり）
        wall_line([(sgn * xin, 0.0), (sgn * X, 0.0)], detailed=True, ivy_on=True)
        # 横：角から丘の奥へ（地形に合わせて段々に）
        wall_line([(sgn * X, 0.0), (sgn * X, Y1)])
    # 奥：丘の上で閉じる
    wall_line([(-X, Y1), (X, Y1)])
    ob = mb.to_object("Wall_Estate", coll)
    ivy.to_object("Wall_Ivy", coll)
    moss.to_object("Wall_Moss", coll)
    return ob


def build_ivy(M, coll, pillar, side):
    """門柱の蔦（参考画像どおり、笠石の下から外側の面と前面の外寄りに垂れ下がる）"""
    mb = MeshBuilder()
    a = PILLAR_HALF
    outer = side      # 左柱なら -X 側が外
    off = 0.015

    def surface(u, z):
        """u: 0=前面の内側の角 → 0.9=前面の外側の角 → 1.8=外側の面の奥"""
        if u <= 0.9:
            x = outer * (-a + u)
            return Vector((x, -a - off, z)), Vector((0, -1, 0)), Vector((outer, 0, 0))
        y = -a + (u - 0.9)
        return Vector((outer * (a + off), y, z)), Vector((outer, 0, 0)), Vector((0, 1, 0))

    shape = [(0, 0), (0.42, 0.12), (0.56, 0.45), (0.36, 0.8), (0, 1.0),
             (-0.36, 0.8), (-0.56, 0.45), (-0.42, 0.12)]

    def leaf(c, n, e, s, th, mat):
        """ハート形の葉。th は葉先の向き（0=上、π=下）"""
        up = Vector((0, 0, 1))
        ax = math.cos(th) * up + math.sin(th) * e
        bx = -math.sin(th) * up + math.cos(th) * e
        pts = []
        for (b, a_) in shape:
            bulge = 0.25 * s * math.sin(math.pi * a_) * (1 - abs(b))
            pts.append(c + ax * (a_ * s) + bx * (b * s) + n * (bulge + 0.05 * s))
        mb.poly(pts, mat, smooth=False)

    mats = [M["ivy_a"], M["ivy_b"], M["ivy_b"], M["ivy_c"]]
    for _ in range(26):
        if rng.random() < 0.65:
            u = min(max(rng.gauss(0.95, 0.25), 0.25), 1.78)
        else:
            u = rng.uniform(0.3, 1.75)
        length = rng.uniform(1.2, PILLAR_H - 0.7) if rng.random() < 0.6 else rng.uniform(0.5, 1.6)
        z = PILLAR_H - 0.02
        stem = []
        flip = 1
        while z > PILLAR_H - length:
            u += rng.gauss(0, 0.014)
            u = min(max(u, 0.05), 1.78)
            p, n, e = surface(u, z)
            stem.append(p)
            flip = -flip
            uu = min(max(u + flip * rng.uniform(0.02, 0.06), 0.0), 1.8)
            pp, nn, ee = surface(uu, z)
            s = rng.uniform(0.075, 0.14)
            leaf(pp, nn, ee, s, math.pi + flip * rng.uniform(0.3, 1.1), rng.choice(mats))
            if rng.random() < 0.4:
                pp, nn, ee = surface(min(max(u + rng.gauss(0, 0.06), 0), 1.8), z - 0.03)
                leaf(pp, nn, ee, rng.uniform(0.06, 0.11), rng.uniform(-2.5, 2.5), rng.choice(mats))
            z -= rng.uniform(0.06, 0.09)
        if len(stem) > 2:
            mb.tube(stem[::2], 0.007, M["ivy_stem"], sides=4)
    # 笠石の前と外側に掛かる葉
    for _ in range(70):
        u = min(max(rng.gauss(1.0, 0.35), 0.1), 1.8)
        p, n, e = surface(u, PILLAR_H + rng.uniform(0.0, 0.3))
        p = p + n * 0.12
        leaf(p, n, e, rng.uniform(0.08, 0.13), rng.uniform(-3.1, 3.1), rng.choice(mats))
    name = "Ivy_Pillar_L" if side < 0 else "Ivy_Pillar_R"
    ob = mb.to_object(name, coll)
    ob.parent = pillar
    return ob


# ============================================================
# 鉄門（閉じた両開き。参考画像版：高さ約4.65 m）
# ============================================================
DOOR_W = PILLAR_X - PILLAR_HALF       # 1.75 m（片扉）
GATE_TOP = 4.65                      # 中央の槍先の先端


def spiral(cx, cz, r0, r1, a0, turns, d, n=None):
    n = n or max(10, int(30 * turns) + 4)
    pts = []
    for i in range(n + 1):
        t = i / n
        ang = a0 + d * 2 * math.pi * turns * t
        r = r0 + (r1 - r0) * t
        pts.append((cx + r * math.cos(ang), cz + r * math.sin(ang)))
    return pts


def s_scroll(c1, c2, R1, R2, turns=1.2):
    """S字の渦巻き。c1(左下)の渦→c2(右上)の渦"""
    p1 = spiral(c1[0], c1[1], R1 * 0.15, R1, math.pi / 2 + 2 * math.pi * turns, turns, -1)
    p2 = spiral(c2[0], c2[1], R2, R2 * 0.15, -math.pi / 2, turns, +1)
    return p1 + p2


def c_scroll(c1, c2, R1, R2, turns=1.2):
    """C字の渦巻き（∩形。両端が内側下向きに巻く）"""
    p1 = spiral(c1[0], c1[1], R1 * 0.15, R1, math.pi / 2 + 2 * math.pi * turns, turns, -1)
    p2 = spiral(c2[0], c2[1], R2, R2 * 0.15, math.pi / 2, turns, -1)
    return p1 + p2


def flip_x(pts, cx):
    return [(2 * cx - x, z) for x, z in pts]


def flip_z(pts, cz):
    return [(x, 2 * cz - z) for x, z in pts]


def ring(cx, cz, r, n=16):
    return [(cx + r * math.cos(2 * math.pi * i / n), cz + r * math.sin(2 * math.pi * i / n))
            for i in range(n + 1)]


def build_door(M, coll, pillar, side):
    """片扉。原点 = 門柱側の縦辺（蝶番）。ローカル u=0(蝶番)→u=W(中央)
    下から：四つ葉のパネル → 竪琴形の縦格子 → 菱形の帯 → 渦巻きの欄間 → アーチの上枠と槍先"""
    mb = MeshBuilder()
    iron = M["iron"]
    W = DOOR_W
    sx = -side

    def P(u, z, y=0.0):
        return (u * sx, y, z)

    def vbox(u, z0, z1, w=0.022, d=0.022):
        mb.box(P(u, (z0 + z1) / 2), (w, d, z1 - z0), iron)

    def hbox(u0, u1, z, h=0.035, d=0.03):
        mb.box(P((u0 + u1) / 2, z), (abs(u1 - u0), d, h), iron)

    def rod(u, z0, z1, r=0.011):
        mb.cyl(P(u, (z0 + z1) / 2), r, r, z1 - z0, iron, seg=6)

    def line(pts2d, r=0.0085, sides=6):
        mb.tube([P(u, z) for u, z in pts2d], r, iron, sides=sides)

    def arc_z(u):                                   # 片扉ごとに中央がたわむアーチ
        return 4.02 + 0.26 * (2 * u / W - 1) ** 2

    U0, UM, U1 = 0.03, W * 0.49, W - 0.025
    panels = [(U0 + 0.03, UM - 0.025), (UM + 0.025, U1 - 0.03)]

    # --- 縦枠 ---
    vbox(U0, 0.03, arc_z(U0) + 0.03, w=0.06, d=0.05)
    vbox(UM, 0.03, arc_z(UM) + 0.03, w=0.045, d=0.045)
    vbox(U1, 0.03, arc_z(U1) + 0.03, w=0.05, d=0.05)
    # --- 横枠 ---
    for z, h in ((0.06, 0.05), (0.13, 0.03), (0.92, 0.035), (0.99, 0.025),
                 (2.78, 0.03), (2.98, 0.03), (3.25, 0.035)):
        hbox(U0, U1, z, h=h)
    # --- アーチの上枠（2本）---
    us = [U0 + (U1 - U0) * i / 32 for i in range(33)]
    line([(u, arc_z(u)) for u in us], r=0.022)
    line([(u, arc_z(u) - 0.13) for u in us], r=0.013)
    # 2本のアーチの間：小さな輪の列
    u = U0 + 0.08
    while u < U1 - 0.05:
        if abs(u - UM) > 0.05:
            line(ring(u, arc_z(u) - 0.065, 0.045), r=0.006)
        u += 0.11

    # --- 下部パネル（0.13〜0.92）：四つ葉の連続 ---
    for (pa, pb) in panels:
        n = 3
        cw = (pb - pa) / n
        for i in range(n):
            cu = pa + cw * (i + 0.5)
            for (du, dz) in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                line(ring(cu + du * 0.07, 0.525 + dz * 0.07, 0.07), r=0.007)
            line([(cu - 0.13, 0.525), (cu, 0.84), (cu + 0.13, 0.525), (cu, 0.21), (cu - 0.13, 0.525)],
                 r=0.008)
            if i > 0:
                vbox(pa + cw * i, 0.13, 0.92, w=0.02, d=0.02)

    # --- 縦格子（0.99〜3.25）と節（カラー）---
    bars = []
    for (pa, pb) in panels:
        u = pa + 0.055
        while u < pb - 0.03:
            bars.append(u)
            rod(u, 0.99, 3.25)
            for zc in (1.5, 2.55, 3.1):
                mb.box(P(u, zc), (0.034, 0.03, 0.03), iron)
            u += 0.105
    # 竪琴形（S字の対）を一つおきの隙間に
    for a_, b_ in zip(bars[:-1], bars[1:]):
        if b_ - a_ > 0.15:
            continue
        if bars.index(a_) % 2:
            continue
        cx = (a_ + b_) / 2
        for sgn in (-1, 1):
            pts = []
            for k in range(25):
                t = k / 24
                pts.append((cx + sgn * (0.008 + 0.034 * abs(math.sin(2 * math.pi * t))),
                            1.64 + 1.06 * t))
            line(pts, r=0.006, sides=5)
    # --- 菱形の帯（2.78〜2.98）---
    u = U0 + 0.1
    while u < U1 - 0.06:
        if abs(u - UM) > 0.06:
            line([(u - 0.06, 2.88), (u, 2.955), (u + 0.06, 2.88), (u, 2.805), (u - 0.06, 2.88)], r=0.007)
            line(ring(u, 2.88, 0.022, 10), r=0.005)
        u += 0.145
    # --- 渦巻きの欄間（3.25〜アーチ下）---
    for (pa, pb) in panels:
        pc = (pa + pb) / 2
        hw = (pb - pa) / 2
        top = arc_z(pc) - 0.16
        s1 = s_scroll((pc - hw * 0.78, 3.37), (pc - hw * 0.3, 3.56), 0.075, 0.075)
        line(s1); line(flip_x(s1, pc))
        line(c_scroll((pc - hw * 0.3, top - 0.08), (pc + hw * 0.3, top - 0.08), 0.07, 0.07))
        sp = spiral(pc - hw * 0.8, top - 0.06, 0.01, 0.06, 0.0, 1.3, +1)
        line(sp); line(flip_x(sp, pc))
        line(flip_z(c_scroll((pc - hw * 0.22, 3.45), (pc + hw * 0.22, 3.45), 0.06, 0.06), 3.42))
        vbox(pc, 3.25, top + 0.02, w=0.018, d=0.018)
    # --- アーチの上：寝かせたS字の飾り ---
    for (pa, pb) in panels:
        u1, u2 = pa + 0.13, pb - 0.13
        z1, z2 = arc_z(u1) + 0.085, arc_z(u2) + 0.085
        line(spiral(u1, z1, 0.012, 0.065, math.pi * 1.5, 1.2, -1))
        line(spiral(u2, z2, 0.012, 0.065, math.pi * 1.5, 1.2, +1))
        line([(u1, z1 + 0.065)] + [(u, arc_z(u) + 0.04 + 0.03 * math.sin(math.pi * (u - u1) / (u2 - u1)))
                                   for u in [u1 + (u2 - u1) * i / 12 for i in range(1, 12)]]
             + [(u2, z2 + 0.065)], r=0.008)

    # --- 槍先 ---
    def spear(u, base, tip, big=True):
        r = 0.034 if big else 0.026
        rod(u, base, tip - 0.12, r=0.012 if big else 0.01)
        mb.ico(P(u, tip - 0.13), (r * 0.8, r * 0.8, r * 0.6), iron, subdiv=1)
        mb.cyl(P(u, tip - 0.055), r, 0.0, 0.11, iron, seg=4)
        if big:
            mb.box(P(u, tip - 0.2), (0.05, 0.04, 0.025), iron)

    spear(U0, arc_z(U0), arc_z(U0) + 0.33)
    spear(UM, arc_z(UM), arc_z(UM) + 0.42)
    spear(U1, arc_z(U1), GATE_TOP)
    for uu in (W * 0.25, W * 0.745):
        spear(uu, arc_z(uu), arc_z(uu) + 0.22, big=False)

    # --- 中央の閂（かんぬき）の板 ---
    mb.box(P(W - 0.17, 2.5), (0.3, 0.035, 0.05), iron)
    mb.box(P(W - 0.06, 2.5), (0.05, 0.035, 0.2), iron)
    # --- 蝶番 ---
    for z in (0.5, 2.2, 3.9):
        mb.cyl(P(-0.01, z), 0.028, 0.028, 0.14, iron, seg=8)
        mb.box(P(0.1, z), (0.2, 0.035, 0.04), iron)

    name = "Gate_Door_L" if side < 0 else "Gate_Door_R"
    ob = mb.to_object(name, coll)
    ob.parent = pillar
    ob.location = (sx * PILLAR_HALF, 0, 0)
    return ob


# ============================================================
# 樹木（修正第1回：樹種別。ケヤキ／シラカシ／スギ／イロハモミジ／ツバキ）
# ============================================================
CAM_Y, CAM_Z = CAM_LOC[1], CAM_LOC[2]
CORRIDOR = 0.115     # 洋館が見える視線の「窓」の幅（tan角）。参考画像どおり両脇は木が掛かる


def canopy_top(y, z_occ, y_target=MANSION_FRONT_Y - 1.0):
    """カメラ→洋館正面の高さ z_occ を結ぶ視線の、奥行き y での高さ"""
    return CAM_Z + (y - CAM_Y) / (y_target - CAM_Y) * (z_occ - CAM_Z)


def corridor(x):
    """窓の幅は左右で違う（右の塔の屋根まで見せる）"""
    return CORRIDOR * 1.22 if x > 0 else CORRIDOR * 0.9


PATH_CLEAR = 2.0            # 道の両側この幅は、高い木の樹冠をかけない（洋館が見える抜け）
PATH_OPEN_Y = 14.0          # 道の上を開けておくのはここまで。これより奥は、洋館の1階が隠れる高さの木を置く


def in_corridor(x, y):
    """道の真上の細い帯（ここには高い木を置かない）"""
    if y > MANSION_FRONT_Y - 1.0 or PATH_CURVE is None:
        return False
    return PATH_CURVE.nearest(x, y)[0] < PATH_CLEAR


def window_limit(y):
    """洋館の窓をふさがない高さの上限（この高さより下なら道の上に被さってよい）"""
    # 梢の線（カメラからの視線と平行）より上には、画面中央の木を伸ばさない
    # カメラから洋館の軒あたりへの視線。道の上（窓の中）ではこの線より高い木を置かない
    return canopy_top(y, SITE_H + 6.4 * MANSION_SCALE * 0.7)


def keep_view_open(c, r, zs=0.75):
    """洋館が見える「窓」に樹冠がかかるなら、外側（左右）へずらす"""
    x, y, z = c
    if z + r * zs <= window_limit(y) or y > MANSION_FRONT_Y - 1.0:
        return c
    if y >= PATH_OPEN_Y:                  # 奥では、窓の線の下まで下げる
        return (x, y, window_limit(y) - r * zs)
    d, s_ = PATH_CURVE.nearest(x, y)
    need = PATH_CLEAR + r * 0.8
    if d < need:                          # 道の真上から横へずらす
        p, _t = PATH_CURVE.at(s_)
        v = Vector((x - p.x, y - p.y))
        if v.length < 1e-3:
            v = Vector((1.0 if rng.random() < 0.5 else -1.0, 0.0))
        v.normalize()
        x, y = p.x + v.x * need, p.y + v.y * need
    return (x, y, z)


def leaf_mat(M, x, y, z):
    """背景の樹冠の色。緑が主体、紅葉は画面上部の端・遠方だけ少し"""
    d = max(y - CAM_Y, 0.1)
    el = math.degrees(math.atan2(z - CAM_Z, d))
    ha = math.degrees(math.atan2(abs(x), d))
    if y > 26 and rng.random() < (0.22 if el > 12 else 0.1):
        return M["autumn_or"] if rng.random() < 0.5 else M["autumn_red"]
    r = rng.random()
    if r < 0.35:
        return M["shira_leaf"]
    if r < 0.7:
        return M["keyaki_leaf"]
    if r < 0.88:
        return M["leaf_yellow"]
    return M["leaf_light"]


SUN_DIR = Vector((-0.44, -0.63, 0.64)).normalized()   # 太陽の来る向き
USE_REAL_TREES = True      # True: 枝分かれする骨格＋透過葉カードのリアルな木／False: 以前の塊の木
LEAF_DETAIL = 0.75         # 葉カードの量（重いときは 0.5 などに下げる）


def _palette(M, mat):
    """塊の指定色 → 葉カードの色の組（暗→明）と、基準の重み"""
    n = mat.name if mat is not None else ""
    if n.startswith(("Leaf_Autumn", "Leaf_Momiji")) or mat in (M.get("autumn_or"), M.get("autumn_red")):
        return M["A"], (0.15, 0.35, 0.35, 0.15)
    if n.startswith(("Leaf_Tsubaki", "Leaf_Camellia")):
        return M["T"], (0.35, 0.45, 0.2)
    table = {
        "Leaf_Shirakashi": (0.28, 0.36, 0.26, 0.1, 0.0),
        "Leaf_Keyaki": (0.08, 0.24, 0.36, 0.24, 0.08),
        "Leaf_YellowGreen": (0.0, 0.1, 0.3, 0.38, 0.22),
        "Leaf_Light": (0.0, 0.06, 0.26, 0.4, 0.28),
        "Leaf_Dark": (0.4, 0.4, 0.2, 0.0, 0.0),
        "Leaf_Mid": (0.14, 0.34, 0.36, 0.16, 0.0),
        "Leaf_Fern": (0.3, 0.4, 0.25, 0.05, 0.0),
        "Leaf_Sugi": (0.45, 0.4, 0.15, 0.0, 0.0),
    }
    return M["L"], table.get(n, (0.12, 0.3, 0.34, 0.18, 0.06))


def leaf_cluster(mb, M, c, r, zs, mat, density=1.0, core=True):
    """小さな葉のかたまり（カード）を楕円体の殻に散らした樹冠。
    法線は樹冠の中心から外向きにして、塊としての陰影がつくようにする"""
    if mat in M.get("far", []):
        pal, w = M["far"], (0.3, 0.3, 0.2, 0.2)
    else:
        pal, w = _palette(M, mat)
    c = Vector(c)
    sx, sy = r * rng.uniform(0.9, 1.1), r * rng.uniform(0.9, 1.1)
    sz = r * zs
    if core:   # 暗い芯（葉の隙間から見える奥の影）
        mb.ico(c, (sx * 0.72, sy * 0.72, sz * 0.72), pal[0], subdiv=1, jitter=0.06 * r)
    n = int(70 * density * LEAF_DETAIL * (r / 1.3) ** 2)
    n = min(max(n, 10), 170)
    card = min(max(r * 0.2, 0.13), 0.4)
    for _ in range(n):
        # 殻の上の点（上側を少し多めに）
        while True:
            d = Vector((rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1)))
            if d.length > 1e-3:
                break
        d.normalize()
        if d.z < -0.3 and rng.random() < 0.4:
            d.z = -d.z
        k = rng.uniform(0.82, 1.06)
        p = c + Vector((d.x * sx, d.y * sy, d.z * sz)) * k
        nrm = Vector((d.x / sx, d.y / sy, d.z / sz)).normalized()
        # 色：基準の重み＋上側・日向ほど明るく
        x = rng.random()
        acc, idx = 0.0, 0
        for i, wi in enumerate(w):
            acc += wi
            if x < acc:
                idx = i
                break
        bias = 0.9 * d.z + 0.9 * nrm.dot(SUN_DIR) + rng.uniform(-0.5, 0.5)
        idx = min(max(int(round(idx + bias)), 0), len(pal) - 1)
        # カードの向き：外向き法線のまわりにばらつかせる
        fn = (nrm + Vector((rng.gauss(0, 0.45), rng.gauss(0, 0.45), rng.gauss(0, 0.45)))).normalized()
        t = fn.cross(Vector((0, 0, 1)))
        if t.length < 1e-3:
            t = Vector((1, 0, 0))
        t.normalize()
        ang = rng.uniform(0, 2 * math.pi)
        t = (t * math.cos(ang) + fn.cross(t) * math.sin(ang)).normalized()
        b = fn.cross(t).normalized()
        s = card * rng.uniform(0.7, 1.25)
        pts = (p - t * (0.55 * s), p - b * (0.32 * s) + t * (0.05 * s),
               p + t * (0.6 * s) + fn * (0.08 * s), p + b * (0.32 * s) + t * (0.05 * s))
        f = mb.poly(pts, pal[idx], smooth=True)
        for v in f.verts:
            mb.vnormals[v] = nrm


def cluster(mb, M, c, r, zs=0.75, subdiv=2, mat=None, guard=True, density=1.0):
    if guard:
        c = keep_view_open(c, r, zs)
    mat = mat or leaf_mat(M, *c)
    if mat in M.get("far", []):          # 遠景：淡い色の葉カードを少なめに
        density *= 0.3
    leaf_cluster(mb, M, c, r, zs, mat, density=density)


def tree(mb, M, x, y, height, trunk_r, crown_r, n_cl, start=0.55, subdiv=2):
    """背景用の汎用の木"""
    g = ground_h(x, y)
    top = g + height
    th = height * 0.88
    mb.cyl((x, y, g + th / 2 - 0.3), trunk_r, trunk_r * 0.5, th + 0.6, M["trunk"], seg=7)
    for _ in range(n_cl):
        r = crown_r * rng.uniform(0.7, 1.1)
        cx = x + rng.gauss(0, crown_r * 0.45)
        cy = y + rng.gauss(0, crown_r * 0.45)
        cz = g + height * rng.uniform(start, 1.0)
        cz = min(cz, top - r * 0.75)
        cz = max(cz, g + 1.0)
        cx, cy, cz = keep_view_open((cx, cy, cz), r)
        cluster(mb, M, (cx, cy, cz), r, subdiv=subdiv, guard=False)
        if math.hypot(cx - x, cy - y) > 0.5:
            mb.tube([(x, y, cz - r * 0.9), (cx, cy, cz - r * 0.2)],
                    max(0.03, trunk_r * 0.25), M["trunk"], sides=5, smooth=False)


def frame_ok(x, y, margin=3.0):
    """カメラの画角に入りそうな範囲だけ作る（重くしない）"""
    return abs(x) < (y - CAM_Y) * (GATE_FRAME_HALF_W / -CAM_LOC[1] + 0.02) + margin


# ---------- 樹種ごとの木（1本ずつ別オブジェクト。原点＝根元） ----------


def _pick(r, table):
    x = r.random()
    acc = 0.0
    for mat, w in table:
        acc += w
        if x < acc:
            return mat
    return table[-1][0]


def _limb(mb, M, a, b, rad):
    a, b = Vector(a), Vector(b)
    mid = a.lerp(b, 0.5) + Vector((0, 0, (b - a).length * 0.12))
    mb.tube([a, mid, b], rad, M["trunk"], sides=6, smooth=False)


def _fit_below_window(c, r, zs, zmin):
    """窓の中なら、窓の下の線まで下げる。下げきれなければ None"""
    x, y, z = c
    if not in_corridor(x, y) and not in_corridor(abs(x) - r, y):
        return c
    lim = window_limit(y)
    if z + r * zs <= lim:
        return c
    z2 = lim - r * zs
    return (x, y, z2) if z2 >= zmin else None


def build_tsubaki(M, coll, name, x, y, h, r):
    """ツバキ（低木）：光沢のある濃緑の密な小さな丸い塊"""
    g = ground_h(x, y)
    mb = MeshBuilder()
    w = h * r.uniform(0.7, 1.0)
    for _ in range(r.randint(5, 8)):
        ang = r.uniform(0, 2 * math.pi)
        rr = w * 0.35 * math.sqrt(r.random())
        cr = w * r.uniform(0.32, 0.45)
        zc = g + r.uniform(cr * 0.7, h - cr * 0.8)
        cluster(mb, M, (x + math.cos(ang) * rr, y + math.sin(ang) * rr, zc), cr, zs=0.85,
                mat=M["tsubaki_leaf"], guard=False)
    return mb.to_object(name, coll, origin=(x, y, g))


def _push_off_path(x, y, min_d):
    d, s = PATH_CURVE.nearest(x, y)
    if d >= min_d:
        return x, y
    p, _t = PATH_CURVE.at(s)
    v = Vector((x - p.x, y - p.y))
    if v.length < 1e-3:
        v = Vector((1, 0))
    v.normalize()
    return p.x + v.x * min_d, p.y + v.y * min_d


# ---------- 森（中くらいの木を数百本。画面外も含めて斜面全体に） ----------
FOREST_X = 34.0             # 森を作る左右の範囲（±m）
FOREST_Y1 = 76.0            # 森を作る奥行きの終わり（ここから先は遠景の森）

# 洋館の敷地（回転前のローカル座標の外形）。木を生やさない範囲に使う
# MANSION_FOOT / MANSION_PIVOT は洋館の節で定義（関数の中でだけ使う）


def mansion_root_transform():
    """洋館を回したあとの Mansion_Root の位置（前端 Y-1.0、左右の中心 x=0）"""
    a = math.radians(MANSION_ROT_DEG)
    rot = Matrix.Rotation(a, 4, "Z")
    x0, x1, y0, y1 = MANSION_FOOT
    k = MANSION_SCALE
    rc = [k * (rot @ (Vector((x, y, 0)) - MANSION_PIVOT)) for x in (x0, x1) for y in (y0, y1)]
    dx = -(min(p.x for p in rc) + max(p.x for p in rc)) / 2
    dy = (MANSION_FRONT_Y - 1.0) - min(p.y for p in rc)
    return Vector((dx, dy, SITE_H * (1 - k))), a


def in_mansion_site(x, y, margin=2.0):
    loc, a = mansion_root_transform()
    q = Vector((x - loc.x, y - loc.y, 0.0)) / MANSION_SCALE
    p = Matrix.Rotation(-a, 4, "Z") @ q + MANSION_PIVOT
    x0, x1, y0, y1 = MANSION_FOOT
    return x0 - margin < p.x < x1 + margin and y0 - margin < p.y < y1 + margin


SPECIES = {
    # 高さ(m)  幹の太さ係数  枝下の割合  樹冠の半径/高さ  塊の数  縦つぶれ  葉の色（塊ごとに選ぶ）
    "keyaki": dict(h=(8, 12.5), tr=0.11, clear=(0.42, 0.52), R=(0.22, 0.28), n=(5, 8), zs=0.7,
                   leaves=(("keyaki_leaf", 0.5), ("leaf_yellow", 0.32), ("leaf_light", 0.18))),
    "shira": dict(h=(7.5, 11.5), tr=0.13, clear=(0.3, 0.4), R=(0.24, 0.3), n=(6, 9), zs=0.8,
                  leaves=(("shira_leaf", 0.65), ("keyaki_leaf", 0.35))),
    "young": dict(h=(3.5, 6.5), tr=0.06, clear=(0.35, 0.5), R=(0.26, 0.34), n=(2, 4), zs=0.75,
                  leaves=(("leaf_mid", 0.4), ("keyaki_leaf", 0.35), ("leaf_yellow", 0.25))),
    "momiji": dict(h=(4.5, 7.0), tr=0.07, clear=(0.4, 0.5), R=(0.32, 0.4), n=(4, 6), zs=0.45,
                   leaves=(("momiji_leaf", 0.6), ("autumn_red", 0.25), ("autumn_or", 0.15))),
}


def _choose(r, table):
    x = r.random()
    acc = 0.0
    for k, w in table:
        acc += w
        if x < acc:
            return k
    return table[-1][0]


# ---------- リアルな木：枝分かれする骨格（Weber–Penn 方式に近い）＋筆タッチの透過葉カード ----------
# 参考：アニメ背景の葉の作り方（葉の板＋透過マスク＋法線転写＋セル陰影）


def make_leaf_image(name, kind="broad", size=256, seed=0):
    """葉の塊のマスク画像をスクリプトで描く（.blend に埋め込む）。
    broad＝広葉樹の小さな葉の重なり／needle＝スギの細い葉の房／maple＝モミジの手のひら形"""
    import numpy as np
    old = bpy.data.images.get(name)
    if old:
        if PATCH_ONLY:
            return old
        bpy.data.images.remove(old)
    rr = random.Random(seed)
    H = W = size
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rgb = np.zeros((H, W), np.float32)
    alpha = np.zeros((H, W), np.float32)
    cx = cy = size / 2
    if kind == "needle":
        n = 26
    elif kind == "maple":
        n = 14
    else:
        n = 30
    for i in range(n):
        if kind == "needle":
            # 中心の小枝から左右に伸びる細い葉
            t = rr.uniform(0.1, 0.9)
            px, py = cx + (t - 0.5) * size * 0.8, cy + rr.gauss(0, 4)
            ang = math.radians(rr.choice((-1, 1)) * rr.uniform(35, 65))
            L, Wd = size * rr.uniform(0.18, 0.3), size * 0.035
        else:
            rad = size * 0.36 * math.sqrt(rr.random())
            th = rr.uniform(0, 2 * math.pi)
            px, py = cx + math.cos(th) * rad, cy + math.sin(th) * rad
            ang = th + rr.uniform(-0.9, 0.9)
            L = size * rr.uniform(0.17, 0.27)
            Wd = L * (0.75 if kind == "maple" else 0.45)
        ca, sa = math.cos(ang), math.sin(ang)
        u = (xx - px) * ca + (yy - py) * sa            # 葉の軸方向
        v = -(xx - px) * sa + (yy - py) * ca           # 横方向
        tt = u / L + 0.5
        inside_t = (tt > 0) & (tt < 1)
        hw = (Wd / 2) * np.clip(np.sin(np.pi * np.clip(tt, 0, 1)), 0, 1) ** 0.8
        if kind == "maple":                          # 縁にぎざぎざ
            hw = hw * (0.75 + 0.25 * np.abs(np.sin(tt * 18)))
        m = inside_t & (np.abs(v) < hw)
        shade = rr.uniform(0.72, 1.0) * (0.85 + 0.15 * np.clip(tt, 0, 1))
        rib = np.abs(v) < (Wd * 0.05)
        val = np.where(rib, shade * 0.82, shade)
        rgb = np.where(m, val, rgb)
        alpha = np.where(m, 1.0, alpha)
    img = bpy.data.images.new(name, W, H, alpha=True)
    px = np.zeros((H, W, 4), np.float32)
    px[..., 0] = rgb
    px[..., 1] = rgb
    px[..., 2] = rgb
    px[..., 3] = alpha
    img.pixels.foreach_set(px.ravel())
    img.pack()
    return img


def leaf_card_material(name, base, image):
    """葉カード用のトゥーン材質：画像の濃淡で色に幅を出し、アルファで葉の形に抜く"""
    holder = {}

    def tex(nt, b):
        N, L = nt.nodes, nt.links
        tc = N.new("ShaderNodeTexCoord")
        it = N.new("ShaderNodeTexImage")
        it.image = image
        it.interpolation = "Linear"
        L.new(tc.outputs["UV"], it.inputs["Vector"])
        rgb = N.new("ShaderNodeRGB")
        rgb.outputs[0].default_value = (*b, 1)
        mul = N.new("ShaderNodeVectorMath")
        mul.operation = "MULTIPLY"
        L.new(rgb.outputs[0], mul.inputs[0])
        L.new(it.outputs["Color"], mul.inputs[1])
        holder["img"] = it
        return mul.outputs["Vector"]

    mat = toon_material(name, base, tex)
    if PATCH_ONLY and "img" not in holder:
        return mat
    nt = mat.node_tree
    N, L = nt.nodes, nt.links
    out = next(n for n in N if n.type == "OUTPUT_MATERIAL")
    em_link = out.inputs["Surface"].links[0]
    shader = em_link.from_socket
    tr = N.new("ShaderNodeBsdfTransparent")
    mix = N.new("ShaderNodeMixShader")
    L.new(holder["img"].outputs["Alpha"], mix.inputs[0])
    L.new(tr.outputs[0], mix.inputs[1])
    L.new(shader, mix.inputs[2])
    L.new(mix.outputs[0], out.inputs["Surface"])
    if hasattr(mat, "use_transparent_shadow"):
        mat.use_transparent_shadow = True
    if hasattr(mat, "shadow_method"):
        try:
            mat.shadow_method = "CLIP"
        except Exception:
            pass
    if hasattr(mat, "blend_method"):
        try:
            mat.blend_method = "CLIP"
        except Exception:
            pass
    return mat


def build_leafcard_materials(M):
    img_b = make_leaf_image("LeafClump_Broad", "broad", seed=11)
    img_n = make_leaf_image("LeafClump_Needle", "needle", seed=12)
    img_m = make_leaf_image("LeafClump_Maple", "maple", seed=13)
    M["LC"] = [leaf_card_material("LeafCard_G%d" % i, col("L%d" % i), img_b) for i in range(5)]
    M["AC"] = [leaf_card_material("LeafCard_Autumn%d" % i, col("A%d" % i), img_m) for i in range(4)]
    sugi = col("sugi")
    M["SC"] = [leaf_card_material("LeafCard_Sugi%d" % i, tuple(c * k for c in sugi), img_n)
               for i, k in enumerate((0.7, 1.0, 1.3))]


def tube_tapered(mb, pts, radii, mat, sides=6):
    """太さが変わる管（幹・枝）"""
    P = [Vector(p) for p in pts]
    rings = []
    for i, p in enumerate(P):
        a = P[max(i - 1, 0)]
        b = P[min(i + 1, len(P) - 1)]
        t = (b - a).normalized()
        ref = Vector((0, 0, 1)) if abs(t.z) < 0.9 else Vector((1, 0, 0))
        n1 = t.cross(ref).normalized()
        n2 = t.cross(n1).normalized()
        ring = [mb.bm.verts.new(p + radii[i] * (math.cos(2 * math.pi * k / sides) * n1 +
                                                 math.sin(2 * math.pi * k / sides) * n2))
                for k in range(sides)]
        rings.append(ring)
    idx = mb._mi(mat)
    for r0, r1 in zip(rings[:-1], rings[1:]):
        for k in range(sides):
            f = mb.bm.faces.new((r0[k], r0[(k + 1) % sides], r1[(k + 1) % sides], r1[k]))
            f.material_index = idx
            f.smooth = True


def grow_branch(start, d, length, r0, r1, segs, up, rnd, wobble=0.12):
    """枝の点列：少しずつ上（up>0）か下（up<0）へ曲がりながら伸びる"""
    pts, radii = [Vector(start)], [r0]
    p = Vector(start)
    d = Vector(d).normalized()
    for i in range(1, segs + 1):
        d = (d + Vector((rnd.gauss(0, wobble), rnd.gauss(0, wobble), up))).normalized()
        p = p + d * (length / segs)
        pts.append(p.copy())
        radii.append(r0 + (r1 - r0) * i / segs)
    return pts, radii, d


def leaf_cards(mb, M, c, rc, pal, w, crown_c, crown_s, rnd, n=8, card=1.0, flat=0.0):
    """葉の塊：透過マスク付きの葉カードを何枚か重ねる。法線は樹冠の中心から外向き"""
    uv = mb.bm.loops.layers.uv.verify()
    c = Vector(c)
    for _ in range(n):
        q = c + Vector((rnd.gauss(0, 0.5), rnd.gauss(0, 0.5), rnd.gauss(0, 0.4))) * rc
        rel = q - crown_c
        nrm = Vector((rel.x / crown_s.x, rel.y / crown_s.y, rel.z / crown_s.z))
        if nrm.length < 1e-4:
            nrm = Vector((0, 0, 1))
        nrm.normalize()
        inner = (rel.length / max(crown_s.length / 1.7, 0.1))
        fn = (nrm + Vector((rnd.gauss(0, 0.5), rnd.gauss(0, 0.5), rnd.gauss(0, 0.5) + flat))).normalized()
        t = fn.cross(Vector((0, 0, 1)))
        if t.length < 1e-3:
            t = Vector((1, 0, 0))
        t.normalize()
        a = rnd.uniform(0, 2 * math.pi)
        t = (t * math.cos(a) + fn.cross(t) * math.sin(a)).normalized()
        b = fn.cross(t).normalized()
        s = card * rnd.uniform(0.75, 1.25) / 2
        corners = (q - t * s - b * s, q + t * s - b * s, q + t * s + b * s, q - t * s + b * s)
        # 色：基準の重み＋上側・日向ほど明るく、内側ほど暗く
        x = rnd.random()
        acc, idx = 0.0, 0
        for i, wi in enumerate(w):
            acc += wi
            if x < acc:
                idx = i
                break
        bias = 0.8 * nrm.z + 0.9 * nrm.dot(SUN_DIR) - 0.8 * max(0.0, 0.8 - inner) + rnd.uniform(-0.5, 0.5)
        idx = min(max(int(round(idx + bias)), 0), len(pal) - 1)
        f = mb.poly(corners, pal[idx], smooth=True)
        for loop, (uu, vv) in zip(f.loops, ((0, 0), (1, 0), (1, 1), (0, 1))):
            loop[uv].uv = (uu, vv)
        for v in f.verts:
            mb.vnormals[v] = nrm


REAL = {
    # 枝下の割合、主枝の数、主枝の開き(度)、主枝の長さ/樹高、小枝の数、小枝の開き、葉の塊の大きさ/樹高、カードの大きさ/樹高
    "keyaki": dict(clear=(0.32, 0.42), limbs=(4, 6), la=(28, 48), ll=(0.75, 0.95), br=(7, 10),
                   ba=(50, 78), rc=0.1, card=0.12, ncard=9, up=0.08),
    "shira": dict(clear=(0.22, 0.3), limbs=(5, 7), la=(40, 62), ll=(0.65, 0.8), br=(7, 10),
                  ba=(55, 85), rc=0.11, card=0.13, ncard=11, up=0.04),
    "young": dict(clear=(0.35, 0.5), limbs=(2, 3), la=(20, 35), ll=(0.5, 0.65), br=(3, 5),
                  ba=(40, 65), rc=0.11, card=0.13, ncard=6, up=0.12),
    "momiji": dict(clear=(0.12, 0.2), limbs=(3, 5), la=(18, 32), ll=(0.6, 0.75), br=(4, 6),
                   ba=(70, 92), rc=0.12, card=0.15, ncard=6, up=-0.02),
}


def grow_real_tree(mb, M, kind, x, y, g, h, rnd, leaf_tab, local, autumn_ok):
    """幹 → 主枝 → 小枝 と枝分かれさせ、小枝に葉の塊を付ける"""
    sp = REAL[kind]
    tr = SPECIES[kind]["tr"] + 0.012 * h
    base = Vector((x, y, g - 0.2))
    clear = h * rnd.uniform(*sp["clear"])
    lean = Vector((rnd.gauss(0, 0.06), rnd.gauss(0, 0.06), 1.0)).normalized()
    stems = 1
    if kind == "momiji":
        stems = rnd.randint(3, 4)                       # 株立ち
    clusters = []                                      # (中心, 半径)
    branch_tubes = []
    for st in range(stems):
        sdir = lean if stems == 1 else Vector((rnd.gauss(0, 0.25), rnd.gauss(0, 0.25), 1.0)).normalized()
        sb = base + (Vector((rnd.gauss(0, 0.15), rnd.gauss(0, 0.15), 0)) if stems > 1 else Vector())
        tpts, trad, tdir = grow_branch(sb, sdir, clear + 0.2, tr * (0.7 if stems > 1 else 1.0) * 1.15,
                                       tr * 0.75 * (0.7 if stems > 1 else 1.0), 4, 0.02, rnd, 0.05)
        tube_tapered(mb, tpts, trad, M["trunk"], sides=8)
        top = tpts[-1]
        nl = rnd.randint(*sp["limbs"])
        a0 = rnd.uniform(0, 2 * math.pi)
        for i in range(nl):
            az = a0 + 2 * math.pi * i / nl + rnd.uniform(-0.4, 0.4)
            el = math.radians(rnd.uniform(*sp["la"]))
            d = Vector((math.sin(el) * math.cos(az), math.sin(el) * math.sin(az), math.cos(el)))
            L = (h - clear) * rnd.uniform(*sp["ll"])
            lpts, lrad, ldir = grow_branch(top, d, L, trad[-1] * 0.8, 0.035, 5, sp["up"], rnd)
            branch_tubes.append((lpts, lrad, 6))
            nb = rnd.randint(*sp["br"])
            for j in range(nb):
                t = rnd.uniform(0.3, 1.0)
                k = min(int(t * (len(lpts) - 1)), len(lpts) - 2)
                p0 = lpts[k].lerp(lpts[k + 1], rnd.random())
                baz = az + rnd.uniform(-1.4, 1.4)
                bel = math.radians(rnd.uniform(*sp["ba"]))
                bd = Vector((math.sin(bel) * math.cos(baz), math.sin(bel) * math.sin(baz), math.cos(bel)))
                bl = L * rnd.uniform(0.3, 0.5) * (1.15 - 0.5 * t)
                bpts, brad, _ = grow_branch(p0, bd, bl, max(0.02, lrad[k] * 0.5), 0.012, 3,
                                            sp["up"] * 0.7, rnd, 0.15)
                branch_tubes.append((bpts, brad, 4))
                # 小枝の外側半分と先端に葉の塊
                for f in (0.55, 0.8, 1.0):
                    kk = min(int(f * (len(bpts) - 1)), len(bpts) - 1)
                    clusters.append((bpts[kk] + Vector((0, 0, h * 0.01)), h * sp["rc"] * rnd.uniform(0.8, 1.2)))
            clusters.append((lpts[-1], h * sp["rc"] * 1.2))
    # 洋館の窓・門柱の前には葉を出さない
    kept = []
    for (c, rc) in clusters:
        if not local:
            if c.z + rc * 0.7 > window_limit(c.y) and c.y < MANSION_FRONT_Y - 1.0 \
                    and PATH_CURVE.nearest(c.x, c.y)[0] < PATH_CLEAR + rc * 0.6:
                continue
            if c.y - rc < 0.6 and abs(c.x) < 3.0:
                continue
        if c.z > g + h + 0.6:
            c = Vector((c.x, c.y, g + h + 0.6 - rnd.uniform(0, 0.5)))
        kept.append((c, rc))
    for (pts, rad, sides) in branch_tubes:
        tube_tapered(mb, pts, rad, M["trunk"], sides=sides)
    if not kept:
        return
    cc = sum((c for c, _ in kept), Vector()) / len(kept)
    ext = Vector((max(abs(c.x - cc.x) for c, _ in kept) + 0.5,
                  max(abs(c.y - cc.y) for c, _ in kept) + 0.5,
                  max(abs(c.z - cc.z) for c, _ in kept) + 0.5))
    for (c, rc) in kept:
        mat_key = _choose(rnd, leaf_tab)
        if kind == "momiji" or mat_key.startswith("autumn") or mat_key == "momiji_leaf":
            pal, w = M["AC"], (0.15, 0.35, 0.35, 0.15)
        elif autumn_ok and rnd.random() < 0.08:
            pal, w = M["AC"], (0.2, 0.4, 0.3, 0.1)
        else:
            pal, w = M["LC"], _palette(M, M[mat_key])[1]
        leaf_cards(mb, M, c, rc, pal, w, cc, ext, rnd,
                   n=max(3, int(REAL[kind]["ncard"] * (0.55 if local else 1.0))),
                   card=h * REAL[kind]["card"], flat=(0.8 if kind == "momiji" else 0.0))


def grow_real_sugi(mb, M, x, y, g, h, rnd):
    """スギ：まっすぐな幹、段ごとに放射状の枝、その枝に細い葉の房のカード"""
    tube_tapered(mb, [Vector((x, y, g - 0.2)), Vector((x, y, g + h * 0.5)), Vector((x, y, g + h))],
                 [0.14 + 0.01 * h, 0.09, 0.02], M["trunk"], sides=8)
    z = g + h * 0.28
    cc = Vector((x, y, g + h * 0.62))
    ext = Vector((1.8, 1.8, h * 0.4))
    while z < g + h - 0.3:
        f = (z - g) / h
        L = max(0.4, 2.3 * (1 - f) ** 0.85)
        n = rnd.randint(7, 9)
        a0 = rnd.uniform(0, 2 * math.pi)
        for i in range(n):
            az = a0 + 2 * math.pi * i / n + rnd.uniform(-0.3, 0.3)
            d = Vector((math.cos(az), math.sin(az), rnd.uniform(-0.25, 0.05)))
            p0 = Vector((x, y, z))
            p1 = p0 + d.normalized() * L
            if L > 0.6:
                tube_tapered(mb, [p0, p1], [0.03, 0.01], M["trunk"], sides=4)
            for k in range(3 if L > 1.0 else 2):
                q = p0.lerp(p1, 0.35 + 0.3 * k)
                leaf_cards(mb, M, q, L * 0.3, M["SC"], (0.3, 0.45, 0.25), cc, ext, rnd, n=3,
                           card=max(0.7, L * 0.8), flat=0.3)
        z += rnd.uniform(0.35, 0.45)
    leaf_cards(mb, M, Vector((x, y, g + h - 0.2)), 0.3, M["SC"], (0.3, 0.45, 0.25), cc, ext, rnd,
               n=3, card=0.6)


def grow_tree(mbs, M, kind, x, y, r, h=None, leaves=None, local=False):
    """1本の木を、樹種ごとの MeshBuilder に足す。洋館の窓をふさがない高さに抑える。
    local=True のときは原点に、制約なしで作る（インスタンスの元の形用）"""
    if kind == "sugi":
        return grow_sugi(mbs["sugi"], M, x, y, r, h, local=local)
    sp = SPECIES[kind]
    g = 0.0 if local else ground_h(x, y)
    h = h or r.uniform(*sp["h"])
    R = h * r.uniform(*sp["R"])
    capped = False
    if not local and in_corridor(x, y):
        lim = window_limit(y) - g - 0.2
        if h > lim:
            if y < PATH_OPEN_Y or lim < 3.0:   # 門に近い道の上：高い木を置かず、茂みだけ
                return grow_bush(mbs["young"], M, x, y, r)
            h = lim                            # 奥の道の上：洋館の1階が隠れる高さで止める
            R = min(R * 1.15, 3.0)
    mb = mbs[kind]
    leaf_tab = leaves or sp["leaves"]
    if USE_REAL_TREES:
        grow_real_tree(mb, M, kind, x, y, g, h, r, leaf_tab, local,
                       autumn_ok=(kind in ("keyaki", "shira") and (local or y > 22)))
        return kind
    top = g + h
    clear = h * r.uniform(*sp["clear"]) * (0.8 if capped else 1.0)
    tr = sp["tr"] + 0.012 * h
    mb.cyl((x, y, g + clear * 0.55 - 0.2), tr, tr * 0.7, clear * 1.1 + 0.4, M["trunk"], seg=7)
    cz0 = g + clear + (h - clear) * 0.5
    for _ in range(r.randint(*sp["n"])):
        ang = r.uniform(0, 2 * math.pi)
        rad = R * 0.55 * math.sqrt(r.random())
        cr = R * r.uniform(0.45, 0.7)
        cz = cz0 + r.uniform(-0.35, 0.45) * (h - clear)
        cz = min(cz, top - cr * sp["zs"])
        cz = max(cz, g + clear + cr * sp["zs"] * 0.5)
        c = (x + math.cos(ang) * rad, y + math.sin(ang) * rad, cz)
        if not local:
            c = keep_view_open(c, cr, sp["zs"])
        if not local and y < 6:                           # 門柱・ランプより手前に出さない
            c = (c[0], max(c[1], 0.7 + cr), c[2])
        if math.hypot(c[0] - x, c[1] - y) > R * 2.2:
            continue
        mat_key = _choose(r, leaf_tab)
        if kind in ("keyaki", "shira") and (local or y > 22) and r.random() < 0.08:
            mat_key = "autumn_or" if r.random() < 0.5 else "autumn_red"   # 奥の森に少しだけ秋色
        _limb(mb, M, (x, y, g + clear - 0.1), (c[0], c[1], c[2] - cr * 0.3), tr * 0.45)
        cluster(mb, M, c, cr, zs=sp["zs"], mat=M[mat_key], guard=False)
    return kind


def grow_sugi(mb, M, x, y, r, h=None, local=False):
    """スギ：まっすぐな幹のまわりに、下ほど大きい葉の層を重ねた円錐形"""
    g = 0.0 if local else ground_h(x, y)
    h = h or r.uniform(13, 19)
    if not local and in_corridor(x, y) and g + h > window_limit(y):
        return None
    if USE_REAL_TREES:
        grow_real_sugi(mb, M, x, y, g, h, r)
        return "sugi"
    mb.cyl((x, y, g + h * 0.46), 0.12 + 0.012 * h, 0.05, h * 0.92, M["trunk"], seg=7)
    tiers = r.randint(10, 12)
    base_r = r.uniform(1.5, 1.9)
    z0, z1 = g + h * 0.28, g + h - 0.5
    for i in range(tiers):
        f = i / (tiers - 1)
        rad = base_r * (1 - f) ** 0.75 + 0.35
        zc = z0 + (z1 - z0) * f
        for k in range(1 if rad < 0.9 else 2):     # 下の層は枝ごとに数個の塊
            a_ = r.uniform(0, 2 * math.pi)
            off = 0.0 if k == 0 else rad * 0.45
            cluster(mb, M, (x + math.cos(a_) * off, y + math.sin(a_) * off, zc),
                    rad * (1.0 if k == 0 else 0.7), zs=0.55, mat=M["sugi_leaf"], guard=False,
                    density=0.6)
    return "sugi"


def grow_bush(mb, M, x, y, r):
    g = ground_h(x, y)
    for _ in range(r.randint(1, 3)):
        cr = r.uniform(0.5, 1.0)
        cluster(mb, M, (x + r.uniform(-0.6, 0.6), y + r.uniform(-0.6, 0.6), g + cr * 0.55), cr,
                zs=0.7, mat=r.choice([M["leaf_dark"], M["leaf_mid"], M["keyaki_leaf"]]), guard=False,
                density=0.6)
    return "bush"


def in_between_zone(x, y):
    """門と洋館の間（画面の中央に見える帯）。ここの木は高さをほぼそろえる"""
    return 2.5 < y < MANSION_FRONT_Y - 0.5 and abs(x) < 4.5 + 0.2 * y


def build_forest(M, coll):
    """斜面全体の森。樹種の混ざった中くらいの木を不規則に配置（画面の外も作る）"""
    r = random.Random(SEED + 606)
    mbs = {k: MeshBuilder() for k in ("keyaki", "shira", "young", "momiji", "sugi")}
    pts = []
    cell = 2.0
    grid = {}

    def free(x, y, dmin, strict=True):
        gx, gy = int(x // cell), int(y // cell)
        for i in range(gx - 3, gx + 4):
            for j in range(gy - 3, gy + 4):
                for (px, py, pd) in grid.get((i, j), ()):
                    if math.hypot(px - x, py - y) < (max(dmin, pd) if strict else dmin):
                        return False
        return True

    def add(x, y, d):
        grid.setdefault((int(x // cell), int(y // cell)), []).append((x, y, d))

    counts = {}

    def plant(x, y, kind, d, **kw):
        add(x, y, d)
        k = grow_tree(mbs, M, kind, x, y, r, **kw)
        counts[k] = counts.get(k, 0) + 1

    # 門の両脇の奥：画面の左右上を覆う木（参考画像の大きな黄緑の塊）
    yellow = (("leaf_yellow", 0.5), ("leaf_light", 0.25), ("keyaki_leaf", 0.25))
    plant(-3.4, 2.6, "keyaki", 3.0, h=CANOPY_H * 1.03)
    plant(-5.4, 4.6, "shira", 3.0, h=CANOPY_H * 0.97)
    plant(-3.0, 6.8, "keyaki", 3.0, h=CANOPY_H)
    plant(3.5, 2.8, "keyaki", 3.0, h=CANOPY_H * 1.05, leaves=yellow)
    plant(5.3, 5.0, "keyaki", 3.0, h=CANOPY_H, leaves=yellow)
    plant(4.3, 7.2, "momiji", 2.5, h=6.5)          # 右端の紅葉
    # 斜面全体（ダーツ投げで不規則に）
    tries = 0
    while tries < 26000:
        tries += 1
        x = r.uniform(-FOREST_X, FOREST_X)
        y = r.uniform(1.6, FOREST_Y1)
        if y < 2.2 and abs(x) < 3.0:
            continue
        if PATH_CURVE.nearest(x, y)[0] < 1.55:
            continue
        if in_mansion_site(x, y, 1.5):
            continue
        if y < MANSION_FRONT_Y - 2:
            kind = _choose(r, (("keyaki", 0.46), ("shira", 0.3), ("young", 0.2), ("momiji", 0.04)))
        else:
            kind = _choose(r, (("sugi", 0.34), ("shira", 0.26), ("keyaki", 0.26), ("momiji", 0.06),
                               ("young", 0.08)))
        if kind == "momiji" and y < 15:
            kind = "keyaki"                       # 紅葉は奥と上の方だけ
        kw = {}
        if y < SLOPE_TOP and kind in ("keyaki", "shira"):   # 門から洋館まで：同じくらいの高さ
            kw["h"] = CANOPY_H * r.uniform(0.9, 1.1)
        if in_between_zone(x, y):                 # 門と洋館の間：ほぼ同じ高さの木
            kind = _choose(r, (("keyaki", 0.55), ("shira", 0.35), ("young", 0.1)))
            kw["h"] = r.uniform(3.0, 4.5) if kind == "young" else CANOPY_H * r.uniform(0.93, 1.07)
        dmin = {"young": 2.3, "momiji": 2.8, "sugi": 2.8}.get(kind, 3.4)
        if not free(x, y, dmin):
            continue
        plant(x, y, kind, dmin, **kw)
    # 洋館の前：樹冠の帯を密に（洋館の1階を隠し、屋根と塔が上に覗く）
    tries = 0
    while tries < 12000:
        tries += 1
        y = r.uniform(3.0, MANSION_FRONT_Y - 0.5)
        x = r.uniform(-1, 1) * (corridor(1) * (y - CAM_Y) + 4.5)
        clear = 1.35 if y < 15 else 1.0          # 奥では道のすぐ脇まで木を寄せ、道の上を樹冠で覆う
        if PATH_CURVE.nearest(x, y)[0] < clear or in_mansion_site(x, y, 0.8):
            continue
        if not free(x, y, 2.2, strict=(y > 20)):
            continue
        kind = _choose(r, (("keyaki", 0.5), ("shira", 0.35), ("young", 0.15)))
        hh = r.uniform(3.0, 4.5) if kind == "young" else CANOPY_H * r.uniform(0.93, 1.07)
        plant(x, y, kind, 2.2, h=hh)
    # 洋館の手前の下層：若木と茂みを密に（幹の間から洋館の1階が透けないように）
    tries = 0
    while tries < 5000:
        tries += 1
        y = r.uniform(20.0, MANSION_FRONT_Y - 0.3)
        x = r.uniform(-1, 1) * (corridor(1) * (y - CAM_Y) + 1.5)
        if PATH_CURVE.nearest(x, y)[0] < 0.9 or in_mansion_site(x, y, 0.3):
            continue
        if not free(x, y, 1.5, strict=False):
            continue
        if r.random() < 0.55:
            plant(x, y, "young", 1.5, h=r.uniform(2.6, 4.2))
        else:
            add(x, y, 1.5)
            grow_bush(mbs["young"], M, x, y, r)
    names = {"keyaki": "Forest_Keyaki", "shira": "Forest_Shirakashi", "young": "Forest_Young",
             "momiji": "Forest_Momiji", "sugi": "Forest_Sugi"}
    for k, mb in mbs.items():
        mb.to_object(names[k], coll)
    print("森の本数:", counts)

    # ツバキ 8株：門柱の脇、道の縁
    C = PATH_CURVE
    ts = [(-3.15, 0.8), (3.2, 0.85)]
    for sv, sd in ((4.4, 1), (9.5, -1), (15.5, 1), (2.2, -1), (12.5, 1), (19.0, -1)):
        p, t = C.at(PATH_PROFILE.s_start + sv)
        n = Vector((t.y, -t.x))
        q = p + n * (sd * r.uniform(1.15, 1.45))
        ts.append((q.x, q.y))
    for i, (x, y) in enumerate(ts):
        x, y = _push_off_path(x, y, 1.05)
        hh = r.uniform(1.6, 2.0) if i < 2 else r.uniform(1.0, 1.8)
        build_tsubaki(M, coll, "Shrub_Tsubaki_%02d" % (i + 1), x, y, hh, r)

    # 下草：道の縁（輪郭をぼかす）と斜面全体のシダ
    mb = MeshBuilder()
    PR = PATH_PROFILE
    s = PR.s_start + 0.3
    while s < PR.s_end:
        for sd in (-1, 1):
            if r.random() < 0.8:
                p, t = C.at(s)
                n = Vector((t.y, -t.x))
                q = p + n * (sd * r.uniform(0.62, 1.15))
                fern(mb, M, (q.x, q.y, ground_h(q.x, q.y) - 0.03), r.uniform(0.35, 0.65), r)
        s += r.uniform(0.45, 0.85)
    n = 0
    while n < 800:
        x = r.uniform(-FOREST_X, FOREST_X)
        y = r.uniform(0.8, FOREST_Y1)
        if C.nearest(x, y)[0] < 1.0 or in_mansion_site(x, y, 0.3):
            continue
        n += 1
        fern(mb, M, (x, y, ground_h(x, y) - 0.03), r.uniform(0.3, 0.75), r)
    mb.to_object("Ferns_Ground", coll)


def build_foreground_plants(M, coll):
    """画面下の左右の角に入る、手前の大きな広葉（参考画像の門柱の足元の葉）"""
    mb = MeshBuilder()
    for s in (-1, 1):
        base = Vector((s * ((PILLAR_X + PILLAR_HALF) * GATE_SCALE + 0.15), -0.55, 0.0))
        for k in range(34):
            L = rng.uniform(0.45, 0.8) * 0.6            # 葉の長さ（門の縮尺に合わせて小さめ）
            stem_len = rng.uniform(0.2, 1.5) * 0.6
            az = math.radians(rng.uniform(-70, 70)) + (math.pi if s > 0 else 0.0)
            az += math.radians(rng.uniform(-25, 25))
            d = Vector((math.cos(az) * 0.55, -0.6 + rng.uniform(-0.25, 0.25), rng.uniform(0.5, 1.0)))
            d.normalize()
            p0 = base + Vector((rng.uniform(-0.25, 0.25), rng.uniform(-0.2, 0.2), 0))
            tip_of_stem = p0 + d * stem_len
            mb.tube([p0, tip_of_stem], 0.008, M["leaf_dark"], sides=4, smooth=False)
            # 葉身：茎の先から、外向き・少し下向きに
            ax = Vector((d.x * 1.2, d.y - 0.4, d.z * 0.3 - 0.25))
            ax.normalize()
            side = ax.cross(Vector((0, 0, 1)))
            if side.length < 0.1:
                side = Vector((1, 0, 0))
            side.normalize()
            up = side.cross(ax).normalized()
            W = L * rng.uniform(0.45, 0.6)
            mat = M["broadleaf"] if rng.random() < 0.6 else M["broadleaf_b"]
            prev = None
            for i in range(7):
                t = i / 6
                w = W * (math.sin(math.pi * min(t, 0.97)) ** 0.8) * (1.0 if t < 0.95 else 0.2)
                c = tip_of_stem + ax * (L * t) - Vector((0, 0, 0.12 * L * t * t))
                mid = c + up * (0.06 * W)                 # 中央の葉脈で少し折れる
                lft, rgt = c - side * (w / 2), c + side * (w / 2)
                if prev:
                    pl, pm, pr = prev
                    mb.poly((pl, pm, mid, lft), mat, smooth=True)
                    mb.poly((pm, pr, rgt, mid), mat, smooth=True)
                prev = (lft, mid, rgt)
    return mb.to_object("Plants_Foreground", coll)


def build_bushes_low(M, coll):
    """門の奥の両側の茂み（参考画像の格子越しの緑）"""
    r = random.Random(SEED + 404)
    mb = MeshBuilder()
    for _ in range(90):
        y = r.uniform(0.8, 9.0)
        x = r.uniform(-4.5, 4.8)
        if PATH_CURVE.nearest(x, y)[0] < 1.1:
            continue
        cr = r.uniform(0.45, 0.95)
        g = ground_h(x, y)
        cluster(mb, M, (x, y, g + cr * 0.5), cr, zs=0.7, subdiv=2, guard=False,
                mat=r.choice([M["leaf_dark"], M["leaf_mid"], M["keyaki_leaf"], M["fern"]]))
    return mb.to_object("Bushes_Low", coll)


def build_mist(M, coll):
    """森の奥の青白い霧（奥へ行くほど大きく）"""
    mb = MeshBuilder()
    for (x, y, w, h) in ((0.0, 8.0, 6.0, 5.0), (0.0, 13.0, 8.0, 6.0), (0.0, 18.0, 10.0, 6.5)):
        g = ground_h(x, y) - 0.5
        h = min(h, window_limit(y) - g - 0.5)      # 洋館には掛けない
        f = mb.poly(((x - w / 2, y, g), (x + w / 2, y, g), (x + w / 2, y, g + h), (x - w / 2, y, g + h)),
                    M["mist"])
    ob = mb.to_object("Mist_Cards", coll)
    if hasattr(ob, "visible_shadow"):
        ob.visible_shadow = False
    return ob


def build_forest_outer(M, coll):
    """森の外側（丘の両側と丘の向こう）も、幹と枝と葉のあるちゃんとした木で埋める。
    樹種ごとに数種類の木を作り、それを使い回して（インスタンス）軽くする"""
    r = random.Random(SEED + 707)
    sub = bpy.data.collections.get("03_Trees_Outer")
    if sub is None:
        sub = bpy.data.collections.new("03_Trees_Outer")
        coll.children.link(sub)
    for ob in list(sub.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    protos = {}
    for kind in ("keyaki", "shira", "sugi", "momiji", "young"):
        protos[kind] = []
        for v in range(4):
            mbs = {k: MeshBuilder() for k in ("keyaki", "shira", "young", "momiji", "sugi")}
            grow_tree(mbs, M, kind, 0.0, 0.0, r, local=True)
            tmp = mbs[kind].to_object("Proto_%s_%d" % (kind, v + 1), sub)
            me = tmp.data
            me.name = "TreeProto_%s_%d" % (kind, v + 1)
            bpy.data.objects.remove(tmp, do_unlink=True)
            protos[kind].append(me)
    pts = {}
    cell = 4.0

    def free(x, y, d):
        gx, gy = int(x // cell), int(y // cell)
        for i in range(gx - 2, gx + 3):
            for j in range(gy - 2, gy + 3):
                for (px, py) in pts.get((i, j), ()):
                    if math.hypot(px - x, py - y) < d:
                        return False
        return True

    n = 0
    tries = 0
    while tries < 40000:
        tries += 1
        if r.random() < 0.35:                  # 森の左右の外側
            x = r.choice((-1, 1)) * r.uniform(FOREST_X + 1.5, 70)
            y = r.uniform(1.5, FOREST_Y1)
        else:                                  # 丘の向こう
            x = r.uniform(-70, 70)
            y = r.uniform(FOREST_Y1 + 1.0, 130)
        if in_mansion_site(x, y, 2.0):
            continue
        if abs(abs(x) - ESTATE_X) < 1.6 or abs(y - ESTATE_Y1) < 1.6:   # 塀の上に木を立てない
            continue
        if not free(x, y, 3.8):
            continue
        pts.setdefault((int(x // cell), int(y // cell)), []).append((x, y))
        kind = _choose(r, (("sugi", 0.38), ("keyaki", 0.29), ("shira", 0.24), ("momiji", 0.03),
                           ("young", 0.06)))
        ob = bpy.data.objects.new("OuterTree_%04d" % n, r.choice(protos[kind]))
        sc = r.uniform(0.85, 1.2)
        ob.scale = (sc, sc, sc * r.uniform(0.92, 1.08))
        ob.rotation_euler = (0, 0, r.uniform(0, 2 * math.pi))
        ob.location = (x, y, ground_h(x, y) - 0.15)
        sub.objects.link(ob)
        n += 1
    print("外側の木:", n, "本（インスタンス）")
    return sub


def build_far_forest(M, coll):
    """洋館の後ろの山を覆う遠景の森（色を淡くして空気遠近を出す）"""
    r = random.Random(SEED + 505)
    mb = MeshBuilder()
    n = 0
    while n < 2000:
        if n < 1300:                          # 丘の向こう
            y = r.uniform(FOREST_Y1 - 2, 125)
            x = r.uniform(-65, 65)
        else:                                 # 森の左右の外側（画面外の補完）
            y = r.uniform(2.0, FOREST_Y1)
            x = r.choice((-1, 1)) * r.uniform(FOREST_X - 1, 65)
        n += 1
        cr = r.uniform(1.8, 3.2) * (0.8 + y / 160)
        g = ground_h(x, y)
        mat = M["far"][0] if r.random() < 0.4 else r.choice(M["far"])
        cluster(mb, M, (x, y, g + cr * 0.5), cr, zs=0.75, subdiv=1, mat=mat, guard=False)
    # 尾根のスギ（縦長のシルエット）
    for _ in range(0):          # 尾根の針葉樹（必要なら本数を増やす）
        y = r.uniform(70, 115)
        x = r.uniform(-20, 40)
        if not frame_ok(x, y, 4.0):
            continue
        g = ground_h(x, y)
        h = r.uniform(12, 20)
        for i in range(6):
            f = i / 6
            cluster(mb, M, (x, y, g + h * (0.3 + 0.65 * f)), 2.2 * (1 - f) + 0.5, zs=0.55,
                    mat=M["far"][3], guard=False)
    return mb.to_object("Forest_Far", coll)


# ============================================================
# 洋館（丘の上・上部だけ見える。参考画像版：中央に木骨の切妻、左に高い煙突）
# ============================================================


def gable_roof(mb, x0, x1, y0, y1, z_eave, rise, axis, mat, ov=0.35, t=0.16):
    """切妻屋根。axis='X' なら棟がX方向、'Y' なら棟がY方向"""
    if axis == "X":
        half = (y1 - y0) / 2
        mid = (y0 + y1) / 2
        span = (x1 - x0) + 2 * ov
    else:
        half = (x1 - x0) / 2
        mid = (x0 + x1) / 2
        span = (y1 - y0) + 2 * ov
    a = math.atan2(rise, half)
    Lh = math.hypot(half, rise) + ov
    for s in (-1, 1):
        e = (mid + s * (half + ov * math.cos(a)), z_eave - ov * math.sin(a))
        r = (mid, z_eave + rise)
        c2 = ((e[0] + r[0]) / 2, (e[1] + r[1]) / 2)
        n = (s * math.sin(a), math.cos(a))
        c2 = (c2[0] + n[0] * t / 2, c2[1] + n[1] * t / 2)
        if axis == "X":
            center = ((x0 + x1) / 2, c2[0], c2[1])
            rot = Matrix.Rotation(-s * a, 4, "X")
            mb.box(center, (span, Lh, t), mat, rot)
        else:
            center = (c2[0], (y0 + y1) / 2, c2[1])
            rot = Matrix.Rotation(s * a, 4, "Y")
            mb.box(center, (Lh, span, t), mat, rot)
    if axis == "X":
        mb.box(((x0 + x1) / 2, mid, z_eave + rise + t * 0.6), (span, 0.18, 0.12), mat)
    else:
        mb.box((mid, (y0 + y1) / 2, z_eave + rise + t * 0.6), (0.18, span, 0.12), mat)


def gable_wall_x(mb, x, y0, y1, z_eave, rise, mat):
    ym = (y0 + y1) / 2
    mb.poly(((x, y0, z_eave), (x, y1, z_eave), (x, ym, z_eave + rise)), mat)


def gable_wall_y(mb, y, x0, x1, z_eave, rise, mat):
    xm = (x0 + x1) / 2
    mb.poly(((x0, y, z_eave), (x1, y, z_eave), (xm, y, z_eave + rise)), mat)


def window(mb, M, cx, y_face, z0, z1, w):
    """正面(-Y向き)の白枠の窓。十字の桟つき"""
    fr, gl = M["win_frame"], M["win_glass"]
    mb.box_mm((cx - w / 2, y_face - 0.03, z0), (cx + w / 2, y_face + 0.02, z1), gl)
    t = 0.07
    mb.box_mm((cx - w / 2 - t, y_face - 0.08, z0 - t), (cx + w / 2 + t, y_face - 0.01, z0), fr)
    mb.box_mm((cx - w / 2 - t, y_face - 0.08, z1), (cx + w / 2 + t, y_face - 0.01, z1 + t), fr)
    mb.box_mm((cx - w / 2 - t, y_face - 0.08, z0), (cx - w / 2, y_face - 0.01, z1), fr)
    mb.box_mm((cx + w / 2, y_face - 0.08, z0), (cx + w / 2 + t, y_face - 0.01, z1), fr)
    mb.box_mm((cx - 0.025, y_face - 0.06, z0), (cx + 0.025, y_face - 0.01, z1), fr)
    zm = z0 + (z1 - z0) * 0.62
    mb.box_mm((cx - w / 2, y_face - 0.06, zm - 0.025), (cx + w / 2, y_face - 0.01, zm + 0.025), fr)


def timber_gable(mb, M, x0, x1, y, z_eave, rise, wall_h):
    """木骨（ハーフティンバー）：妻壁と2階の壁に焦げ茶の梁と筋交い"""
    tm = M["timber"]
    t = 0.13
    yy = y - 0.05
    xm = (x0 + x1) / 2
    mb.box_mm((x0, yy - 0.04, z_eave - 0.12), (x1, yy + 0.03, z_eave + 0.02), tm)
    for xp in (x0 + 0.07, x0 + (x1 - x0) * 0.3, x0 + (x1 - x0) * 0.7, x1 - 0.07):
        mb.box_mm((xp - t / 2, yy - 0.04, z_eave - wall_h), (xp + t / 2, yy + 0.03, z_eave), tm)
    mb.box_mm((x0, yy - 0.04, z_eave - wall_h), (x1, yy + 0.03, z_eave - wall_h + 0.12), tm)
    mb.box_mm((xm - t / 2, yy - 0.04, z_eave), (xm + t / 2, yy + 0.03, z_eave + rise - 0.2), tm)
    mb.box_mm((x0 + (x1 - x0) * 0.18, yy - 0.04, z_eave + rise * 0.42),
              (x1 - (x1 - x0) * 0.18, yy + 0.03, z_eave + rise * 0.42 + 0.11), tm)
    for s in (-1, 1):
        p0 = (xm + s * (x1 - x0) * 0.4, z_eave + 0.05)
        p1 = (xm + s * 0.08, z_eave + rise * 0.62)
        L = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
        mb.box(((p0[0] + p1[0]) / 2, yy - 0.005, (p0[1] + p1[1]) / 2), (L, 0.07, t * 0.9), tm,
               Matrix.Rotation(-ang, 4, "Y"))
        # 2階の壁の筋交い
        q0 = (xm + s * (x1 - x0) * 0.2, z_eave - wall_h + 0.12)
        q1 = (xm + s * (x1 - x0) * 0.43, z_eave - 0.12)
        L = math.hypot(q1[0] - q0[0], q1[1] - q0[1])
        ang = math.atan2(q1[1] - q0[1], q1[0] - q0[0])
        mb.box(((q0[0] + q1[0]) / 2, yy - 0.005, (q0[1] + q1[1]) / 2), (L, 0.07, t * 0.8), tm,
               Matrix.Rotation(-ang, 4, "Y"))


MANSION_ROT_DEG = -60.0     # 洋館の向き。上から見て時計回りに60°（反時計回りにするなら +60）


def hip_roof(mb, x0, x1, y0, y1, z_eave, rise, mat, ov=0.3):
    """寄棟の低い屋根（サンルーム用）"""
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    hx, hy = (x1 - x0) / 2 + ov, (y1 - y0) / 2 + ov
    ridge = max(hx - hy, 0.0)
    v = [(cx - hx, cy - hy, z_eave), (cx + hx, cy - hy, z_eave), (cx + hx, cy + hy, z_eave),
         (cx - hx, cy + hy, z_eave)]
    r0 = (cx - ridge, cy, z_eave + rise)
    r1 = (cx + ridge, cy, z_eave + rise)
    mb.poly((v[0], v[1], r1, r0), mat)
    mb.poly((v[2], v[3], r0, r1), mat)
    mb.poly((v[1], v[2], r1), mat)
    mb.poly((v[3], v[0], r0), mat)
    mb.box_mm((cx - hx, cy - hy, z_eave - 0.15), (cx + hx, cy + hy, z_eave), mat)


def window_grid(mb, M, cx, y_face, z0, z1, w, cols=3, rows=2):
    """サンルームの格子窓"""
    fr, gl = M["timber"], M["win_glass"]
    mb.box_mm((cx - w / 2, y_face - 0.03, z0), (cx + w / 2, y_face + 0.02, z1), gl)
    t = 0.06
    for i in range(cols + 1):
        x = cx - w / 2 + w * i / cols
        mb.box_mm((x - t / 2, y_face - 0.07, z0), (x + t / 2, y_face - 0.01, z1), fr)
    for j in range(rows + 1):
        z = z0 + (z1 - z0) * j / rows
        mb.box_mm((cx - w / 2, y_face - 0.07, z - t / 2), (cx + w / 2, y_face - 0.01, z + t / 2), fr)


def brick_chimney(mb, M, x0, x1, y0, y1, zb, zt):
    mb.box_mm((x0, y0, zb), (x1, y1, zt), M["brick"])
    mb.box_mm((x0 - 0.1, y0 - 0.1, zt - 0.5), (x1 + 0.1, y1 + 0.1, zt - 0.38), M["brick"])
    mb.box_mm((x0 - 0.12, y0 - 0.12, zt), (x1 + 0.12, y1 + 0.12, zt + 0.22), M["brick"])
    mb.cyl(((x0 + x1) / 2, (y0 + y1) / 2, zt + 0.6), 0.11, 0.11, 0.8, M["iron"], seg=8)
    mb.cyl(((x0 + x1) / 2, (y0 + y1) / 2, zt + 1.03), 0.17, 0.12, 0.08, M["iron"], seg=8)


def _xbox(mb, xf, u0, u1, o0, o1, z0, z1, mat, sgn=1):
    """±X向きの壁（x=xf）に貼る箱。u=Y方向、o=壁から外への距離、sgn=+1で+X向き/-1で-X向き"""
    a_, b_ = xf + sgn * o0, xf + sgn * o1
    mb.box_mm((min(a_, b_), u0, z0), (max(a_, b_), u1, z1), mat)


def window_xface(mb, M, xf, cu, z0, z1, w, sgn=1):
    fr, gl = M["win_frame"], M["win_glass"]
    _xbox(mb, xf, cu - w / 2, cu + w / 2, -0.02, 0.03, z0, z1, gl, sgn)
    t = 0.07
    _xbox(mb, xf, cu - w / 2 - t, cu + w / 2 + t, 0.01, 0.08, z0 - t, z0, fr, sgn)
    _xbox(mb, xf, cu - w / 2 - t, cu + w / 2 + t, 0.01, 0.08, z1, z1 + t, fr, sgn)
    _xbox(mb, xf, cu - w / 2 - t, cu - w / 2, 0.01, 0.08, z0, z1, fr, sgn)
    _xbox(mb, xf, cu + w / 2, cu + w / 2 + t, 0.01, 0.08, z0, z1, fr, sgn)
    _xbox(mb, xf, cu - 0.025, cu + 0.025, 0.01, 0.06, z0, z1, fr, sgn)
    zm = z0 + (z1 - z0) * 0.62
    _xbox(mb, xf, cu - w / 2, cu + w / 2, 0.01, 0.06, zm - 0.025, zm + 0.025, fr, sgn)


def timber_xface(mb, M, xf, u0, u1, z_eave, rise, wall_h, sgn=1):
    """±X向きの妻壁の木骨"""
    tm = M["timber"]
    t = 0.13
    um = (u0 + u1) / 2
    _xbox(mb, xf, u0, u1, 0.0, 0.07, z_eave - 0.12, z_eave + 0.02, tm, sgn)
    _xbox(mb, xf, u0, u1, 0.0, 0.07, z_eave - wall_h, z_eave - wall_h + 0.12, tm, sgn)
    for up in (u0 + 0.07, u0 + (u1 - u0) * 0.3, u0 + (u1 - u0) * 0.7, u1 - 0.07):
        _xbox(mb, xf, up - t / 2, up + t / 2, 0.0, 0.07, z_eave - wall_h, z_eave, tm, sgn)
    _xbox(mb, xf, um - t / 2, um + t / 2, 0.0, 0.07, z_eave, z_eave + rise - 0.2, tm, sgn)
    _xbox(mb, xf, u0 + (u1 - u0) * 0.2, u1 - (u1 - u0) * 0.2, 0.0, 0.07,
          z_eave + rise * 0.4, z_eave + rise * 0.4 + 0.11, tm, sgn)
    for s_ in (-1, 1):
        p0 = (um + s_ * (u1 - u0) * 0.4, z_eave + 0.05)
        p1 = (um + s_ * 0.08, z_eave + rise * 0.6)
        L = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
        mb.box((xf + sgn * 0.035, (p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2), (0.07, L, t * 0.9), tm,
               Matrix.Rotation(ang, 4, "X"))


def stepped_chimney(mb, M, cx, cy, wx, wy, zb, zt):
    """外壁に付く背の高いレンガ煙突：下が太く、肩で段になって細くなる"""
    br = M["brick"]
    z1 = zb + (zt - zb) * 0.45
    mb.box_mm((cx - wx * 0.8, cy - wy * 0.75, zb), (cx + wx * 0.8, cy + wy * 0.75, z1), br)
    for k in range(3):                                    # 段になった肩
        f = 0.8 - 0.1 * (k + 1)
        mb.box_mm((cx - wx * f, cy - wy * (0.75 - 0.08 * (k + 1)), z1 + 0.25 * k),
                  (cx + wx * f, cy + wy * (0.75 - 0.08 * (k + 1)), z1 + 0.25 * (k + 1)), br)
    mb.box_mm((cx - wx * 0.5, cy - wy * 0.5, z1 + 0.75), (cx + wx * 0.5, cy + wy * 0.5, zt), br)
    for zz in (zt - 1.4, zt - 0.2):                       # 張り出した帯
        mb.box_mm((cx - wx * 0.58, cy - wy * 0.58, zz), (cx + wx * 0.58, cy + wy * 0.58, zz + 0.14), br)
    for dx in (-0.18, 0.18):                              # 煙突の筒
        mb.cyl((cx + dx * wx / 0.9, cy, zt + 0.35), 0.1, 0.1, 0.7, M["iron"], seg=8)


MANSION_FOOT = (-10.8, 12.6, MANSION_FRONT_Y - 5.9, MANSION_FRONT_Y + 8.5)
MANSION_PIVOT = Vector((0.9, MANSION_FRONT_Y + 1.3, 0.0))


def build_mansion(M, coll):
    """参考画像の洋館（Tudor風）。正面(-Y)向きで作り、Mansion_Root で回転させる。
    左から：レンガの外煙突と妻壁・白い柱のポーチ → 縦長窓の大きな木骨の切妻 → 塔（四角錐屋根）
    → 中央の小さな木骨の切妻 → 大屋根のドーマー3つ・2本目の煙突 → 寄棟の右棟と下のベイ。
    前には石積みの擁壁と階段のテラス"""
    S = SITE_H
    Y = MANSION_FRONT_Y
    E = S + 6.4                                   # 軒（1階3.4 m＋2階3.0 m）
    RISE = 5.0
    BX0, BX1, BY1 = -7.5, 7.5, Y + 8.5
    BG = (-6.8, -2.0, Y - 2.0, 4.4)               # 大きな切妻 x0, x1, 前面y, 屋根の高さ
    CG = (-0.6, 3.6, Y - 1.3, 3.2)                # 中央の切妻
    RW = (7.5, 12.0, Y - 0.6, Y + 8.0)            # 右棟
    LB = (8.0, 11.6, Y - 2.8)                     # 右棟の下のベイ（前へ張り出す）
    TER = S + 0.9                                 # テラスの高さ
    ter_y = Y - 4.2

    w = MeshBuilder()
    wall, tm = M["wall"], M["timber"]
    # --- 本体 ---
    w.box_mm((BX0, Y, S - 0.5), (BX1, BY1, E), wall)
    gable_wall_x(w, BX0, Y, BY1, E, RISE, wall)
    gable_wall_x(w, BX1, Y, BY1, E, RISE, wall)
    w.box_mm((BX0, Y - 0.06, S + 3.3), (BX1, Y + 0.02, S + 3.45), tm)          # 1階と2階の境の横木
    timber_xface(w, M, BX0, Y, BY1, E, RISE, 3.0, sgn=-1)                    # 左の妻壁（煙突側）
    for cu in (Y + 1.4, Y + 7.1):
        window_xface(w, M, BX0, cu, S + 4.0, S + 5.6, 0.8, sgn=-1)
    window_xface(w, M, BX0, Y + 4.25, E + 1.0, E + 2.4, 0.6, sgn=-1)
    # --- 大きな切妻（縦長窓がずらりと並ぶ） ---
    for (x0, x1, yf, rise) in (BG, CG):
        w.box_mm((x0, yf, S - 0.5), (x1, Y + 0.1, E), wall)
        gable_wall_y(w, yf, x0, x1, E, rise, wall)
        timber_gable(w, M, x0, x1, yf, E, rise, 3.0)
        w.box_mm((x0, yf - 0.06, S + 3.3), (x1, yf + 0.02, S + 3.45), tm)
    bgx = (BG[0] + BG[1]) / 2
    window_grid(w, M, bgx, BG[2], S + 3.65, S + 6.1, 4.2, cols=6, rows=2)
    window_grid(w, M, bgx, BG[2], S + 1.0, S + 3.1, 4.2, cols=5, rows=2)
    window(w, M, bgx, BG[2], E + 1.1, E + 2.3, 0.55)
    # 大きな切妻の横の面にも縦長窓
    for xf, sg in ((BG[0], -1), (BG[1], 1)):
        window_xface(w, M, xf, BG[2] + 1.0, S + 3.7, S + 6.0, 1.0, sgn=sg)
    # --- 中央の切妻 ---
    cgx = (CG[0] + CG[1]) / 2
    for dx in (-0.95, 0.95):
        window(w, M, cgx + dx, CG[2], S + 4.0, S + 5.6, 0.85)
    window_grid(w, M, cgx, CG[2], S + 1.0, S + 3.1, 3.8, cols=4, rows=2)
    # --- 切妻の間と右側の窓 ---
    window_grid(w, M, -1.3, Y, S + 1.0, S + 3.1, 1.1, cols=1, rows=2)
    window_grid(w, M, 5.55, Y, S + 1.0, S + 3.1, 3.3, cols=4, rows=2)
    window(w, M, 5.55, Y, S + 4.0, S + 5.5, 0.8)
    # --- ドーマー3つ ---
    for dx in (4.3, 5.5, 6.7):
        z0 = E + 0.95
        w.box_mm((dx - 0.42, Y + 0.7, z0 - 0.7), (dx + 0.42, Y + 2.3, z0 + 0.85), wall)
        gable_wall_y(w, Y + 0.7, dx - 0.42, dx + 0.42, z0 + 0.85, 0.55, wall)
        window(w, M, dx, Y + 0.7, z0 - 0.1, z0 + 0.7, 0.45)
    # --- 右棟とベイ ---
    w.box_mm((RW[0], RW[2], S - 0.5), (RW[1], RW[3], E - 0.4), wall)
    w.box_mm((RW[0], RW[2] - 0.06, S + 3.3), (RW[1], RW[2] + 0.02, S + 3.45), tm)
    for cx in (8.6, 10.9):
        window_grid(w, M, cx, RW[2], S + 3.75, S + 5.6, 1.8, cols=3, rows=2)
    for cu in (Y + 1.5, Y + 4.0, Y + 6.5):
        window_xface(w, M, RW[1], cu, S + 4.0, S + 5.5, 0.9)
    w.box_mm((LB[0], LB[2], S - 0.5), (LB[1], RW[2] + 0.1, S + 3.4), wall)
    window_grid(w, M, (LB[0] + LB[1]) / 2, LB[2], S + 1.0, S + 3.1, 3.3, cols=4, rows=2)
    for xf, sg in ((LB[0], -1), (LB[1], 1)):
        window_xface(w, M, xf, (LB[2] + RW[2]) / 2, S + 1.0, S + 3.1, 1.6, sgn=sg)
    # --- ポーチ（左端、白い柱と平らな屋根） ---
    trim = M["win_frame"]
    px0, py0, py1 = -10.3, Y + 0.5, Y + 6.5
    w.box_mm((px0, py0, S - 0.5), (BX0, py1, TER), M["old"][1])                 # 床
    w.box_mm((px0 - 0.15, py0 - 0.15, S + 4.0), (BX0, py1 + 0.15, S + 4.3), trim)  # 屋根
    w.box_mm((px0 - 0.1, py0 - 0.1, S + 4.3), (BX0, py1 + 0.1, S + 4.38), M["roof"])
    for (cx, cy) in ((px0 + 0.15, py0 + 0.15), (px0 + 0.15, (py0 + py1) / 2), (px0 + 0.15, py1 - 0.15),
                     (-8.9, py0 + 0.15)):
        w.box_mm((cx - 0.15, cy - 0.15, TER), (cx + 0.15, cy + 0.15, S + 4.0), trim)
        w.box_mm((cx - 0.22, cy - 0.22, TER), (cx + 0.22, cy + 0.22, TER + 0.25), trim)
    # --- テラス：石積みの擁壁と階段 ---
    old = M["old"]
    w.box_mm((-10.6, ter_y, S - 0.6), (12.4, Y + 0.5, TER), old[1])              # テラスの床
    w.box_mm((-10.6, ter_y - 0.5, S - 0.6), (12.4, ter_y, TER + 0.05), old[2])    # 擁壁
    w.box_mm((-10.7, ter_y - 0.6, TER + 0.05), (12.5, ter_y + 0.1, TER + 0.18), old[0])  # 笠石
    sx0, sx1 = -2.3, 0.1
    for k in range(5):                                                        # 階段
        z = TER - 0.18 * k
        w.box_mm((sx0, ter_y - 0.5 - 0.32 * (k + 1), S - 0.6), (sx1, ter_y - 0.5 - 0.32 * k, z), old[k % 3])
    w.to_object("Mansion_Wall", coll)

    # --- 屋根 ---
    r = MeshBuilder()
    gable_roof(r, BX0, BX1, Y, BY1, E, RISE, "X", M["roof"], ov=0.45)
    for (x0, x1, yf, rise) in (BG, CG):
        gable_roof(r, x0, x1, yf, Y + 3.6, E, rise, "Y", M["roof"], ov=0.45)
    for dx in (4.3, 5.5, 6.7):
        gable_roof(r, dx - 0.42, dx + 0.42, Y + 0.7, Y + 2.5, E + 1.8, 0.55, "Y", M["roof"],
                   ov=0.12, t=0.07)
    hip_roof(r, RW[0], RW[1], RW[2], RW[3], E - 0.4, 3.2, M["roof"], ov=0.45)
    hip_roof(r, LB[0], LB[1], LB[2], RW[2] + 0.6, S + 3.4, 1.0, M["roof"], ov=0.35)
    r.to_object("Mansion_Roof", coll)

    # --- 塔（大きな切妻と中央の切妻の間の奥。四角錐の屋根） ---
    t = MeshBuilder()
    tx0, tx1, ty0, ty1 = -2.6, 0.8, Y + 1.2, Y + 4.6
    tz1 = E + 4.6                                       # 大屋根の棟より少し上まで立ち上げる
    t.box_mm((tx0, ty0, S - 0.5), (tx1, ty1, tz1), wall)
    t.box_mm((tx0 - 0.12, ty0 - 0.12, tz1 - 1.9), (tx1 + 0.12, ty1 + 0.12, tz1 - 1.78), tm)
    t.box_mm((tx0 - 0.15, ty0 - 0.15, tz1 - 0.2), (tx1 + 0.15, ty1 + 0.15, tz1), tm)
    for cx in (tx0 + 0.9, tx1 - 0.9):
        window(t, M, cx, ty0, tz1 - 1.55, tz1 - 0.45, 0.55)
    for xf, sg in ((tx0, -1), (tx1, 1)):
        for cu in (ty0 + 0.9, ty1 - 0.9):
            window_xface(t, M, xf, cu, tz1 - 1.55, tz1 - 0.45, 0.55, sgn=sg)
    tcx, tcy = (tx0 + tx1) / 2, (ty0 + ty1) / 2
    half_diag = (tx1 - tx0) / 2 * math.sqrt(2) + 0.55
    t.cyl((tcx, tcy, tz1 + 1.9), half_diag, 0.0, 3.8, M["roof"], seg=4,
          rot=Matrix.Rotation(math.radians(45), 4, "Z"))
    t.ico((tcx, tcy, tz1 + 3.85), (0.09, 0.09, 0.09), M["iron"], subdiv=1)
    t.cyl((tcx, tcy, tz1 + 4.15), 0.02, 0.0, 0.5, M["iron"], seg=4)
    t.to_object("Mansion_Tower", coll)

    # --- 煙突2本 ---
    c = MeshBuilder()
    stepped_chimney(c, M, BX0 - 0.55, Y + 4.25, 1.1, 1.2, S - 0.5, E + RISE + 3.0)
    brick_chimney(c, M, 5.0, 5.95, Y + 4.7, Y + 5.6, E, E + RISE + 1.8)
    c.to_object("Mansion_Chimney", coll)

    # --- 回転：Mansion_Root を親にして、上から見て時計回りに回す ---
    root = bpy.data.objects.get("Mansion_Root")
    if root:
        bpy.data.objects.remove(root, do_unlink=True)
    root = bpy.data.objects.new("Mansion_Root", None)
    root.empty_display_type = "ARROWS"
    root.empty_display_size = 3
    coll.objects.link(root)
    pivot = MANSION_PIVOT
    loc, a = mansion_root_transform()
    root.location = loc
    root.rotation_euler = (0.0, 0.0, a)
    root.scale = (MANSION_SCALE,) * 3
    for name in ("Mansion_Wall", "Mansion_Roof", "Mansion_Tower", "Mansion_Chimney"):
        ob = bpy.data.objects[name]
        ob.data.transform(Matrix.Translation(-pivot))
        ob.parent = root
        ob.location = (0, 0, 0)
    return root


# ============================================================
# 空・雲
# ============================================================


def build_clouds(M, coll):
    mb = MeshBuilder()
    for _ in range(7):
        cx = rng.uniform(-45, 45)
        cy = rng.uniform(150, 185)
        cz = rng.uniform(70, 86)
        for _k in range(rng.randint(4, 7)):
            r = rng.uniform(4, 8)
            mb.ico((cx + rng.uniform(-9, 9), cy + rng.uniform(-3, 3), cz + rng.uniform(-1, 1.5)),
                   (r * 1.6, r, r * 0.45), M["cloud"], subdiv=2, jitter=0.05 * r)
    ob = mb.to_object("Clouds", coll)
    if hasattr(ob, "visible_shadow"):
        ob.visible_shadow = False
    return ob


def setup_world():
    scene = bpy.context.scene
    world = scene.world or bpy.data.worlds.new("World")
    scene.world = world
    world.use_nodes = True
    world.color = col("sky")
    nt = world.node_tree
    N, L = nt.nodes, nt.links
    N.clear()
    out = N.new("ShaderNodeOutputWorld"); out.location = (400, 0)
    lp = N.new("ShaderNodeLightPath"); lp.location = (-300, 200)
    bg_cam = N.new("ShaderNodeBackground"); bg_cam.location = (-100, -50)
    bg_cam.inputs["Color"].default_value = (*col("sky"), 1)
    bg_cam.inputs["Strength"].default_value = 1.0
    bg_amb = N.new("ShaderNodeBackground"); bg_amb.location = (-100, -200)
    bg_amb.inputs["Color"].default_value = (*col("sky"), 1)
    bg_amb.inputs["Strength"].default_value = AMBIENT
    mix = N.new("ShaderNodeMixShader"); mix.location = (150, 0)
    L.new(lp.outputs["Is Camera Ray"], mix.inputs[0])
    L.new(bg_amb.outputs[0], mix.inputs[1])     # カメラ以外（照明として）は弱く
    L.new(bg_cam.outputs[0], mix.inputs[2])     # カメラに映る空はそのままの色
    L.new(mix.outputs[0], out.inputs["Surface"])


# ============================================================
# 少女（削除可能なプレースホルダー）
# ============================================================


def build_girl(M, coll):
    """正面(-Y)を向いて直立。身長約1.6 m。左手(画面右=+X)に黒い鞄"""
    mb = MeshBuilder()
    for s in (-1, 1):
        x = s * 0.07
        mb.box((x, -0.03, 0.035), (0.085, 0.22, 0.07), M["shoes"])                 # ローファー
        mb.cyl((x, 0, 0.26), 0.045, 0.048, 0.38, M["socks"], seg=10, smooth=True)  # ハイソックス
        mb.cyl((x, 0, 0.55), 0.05, 0.055, 0.22, M["skin"], seg=10, smooth=True)    # 膝
    mb.cyl((0, 0, 0.71), 0.25, 0.155, 0.27, M["skirt"], seg=16)                   # プリーツスカート
    for k in range(16):                                                           # プリーツの溝
        a = 2 * math.pi * k / 16
        mb.box((0.2 * math.cos(a), 0.2 * math.sin(a), 0.71), (0.012, 0.012, 0.26), M["skirt"],
               rot=Matrix.Rotation(a, 4, "Z"))
    mb.cyl((0, 0, 1.05), 0.17, 0.165, 0.5, M["jacket"], seg=14, scale=(1, 0.72, 1),
           smooth=True)                                                           # ジャケット
    mb.box((0, -0.115, 1.2), (0.09, 0.02, 0.17), M["shirt"])                      # シャツ（V部分）
    mb.box((-0.025, -0.13, 1.255), (0.05, 0.02, 0.04), M["ribbon"],
           rot=Matrix.Rotation(math.radians(20), 4, "Y"))                         # 赤いリボン
    mb.box((0.025, -0.13, 1.255), (0.05, 0.02, 0.04), M["ribbon"],
           rot=Matrix.Rotation(math.radians(-20), 4, "Y"))
    mb.box((0, -0.135, 1.215), (0.02, 0.02, 0.07), M["ribbon"])
    mb.cyl((0, 0, 1.33), 0.04, 0.04, 0.1, M["skin"], seg=8, smooth=True)          # 首
    mb.ico((0, 0, 1.46), (0.1, 0.105, 0.115), M["skin"], subdiv=2)                # 頭
    mb.ico((0, 0.012, 1.49), (0.112, 0.112, 0.112), M["hair"], subdiv=2)          # 髪（頭頂）
    mb.ico((0, -0.07, 1.53), (0.095, 0.04, 0.045), M["hair"], subdiv=2)           # 前髪
    mb.ico((0, 0.075, 1.18), (0.15, 0.055, 0.34), M["hair"], subdiv=2)            # 後ろ髪（腰近く）
    for s in (-1, 1):                                                             # 両脇の髪
        mb.ico((s * 0.105, 0.0, 1.3), (0.035, 0.05, 0.2), M["hair"], subdiv=2)
    for s in (-1, 1):                                                             # 腕（袖）と手
        sh = (s * 0.185, 0, 1.25)
        hd = (s * 0.215, -0.01, 0.86)
        mb.tube([sh, ((sh[0] + hd[0]) / 2 + s * 0.01, 0, 1.06), hd], 0.042, M["jacket"], sides=8)
        mb.ico((hd[0], hd[1], 0.83), (0.035, 0.03, 0.04), M["skin"], subdiv=1)
    # 鞄（左手＝+X 側）
    mb.box((0.29, -0.02, 0.62), (0.30, 0.09, 0.24), M["bag"])
    mb.tube([(0.22, -0.02, 0.74), (0.215, -0.02, 0.83), (0.25, -0.02, 0.80)], 0.01, M["bag"],
            sides=5)
    return mb.to_object("Girl_Placeholder", coll, (0.0, -0.9, 0.03))


# ============================================================
# カメラ・ライト・レンダー設定
# ============================================================


def setup_camera_light(coll):
    scene = bpy.context.scene
    cam_data = bpy.data.cameras.new("Camera_Poster")
    cam_data.sensor_fit = "VERTICAL"
    cam_data.sensor_height = 24.0
    D = -CAM_LOC[1]
    half_h = GATE_FRAME_HALF_W * RES_Y / RES_X          # 門の位置での画面の上下の半分
    z_top = FRAME_BOTTOM_Z + 2 * half_h
    cam_data.lens = (cam_data.sensor_height / 2) / (half_h / D)
    cam_data.shift_y = ((z_top + FRAME_BOTTOM_Z) / 2 - CAM_LOC[2]) / (2 * half_h)
    cam_data.clip_start = 0.1
    cam_data.clip_end = 800
    cam = bpy.data.objects.new("Camera_Poster", cam_data)
    cam.location = CAM_LOC
    cam.rotation_euler = (math.radians(90), 0, 0)       # 水平（縦の線がまっすぐ写る）
    coll.objects.link(cam)
    scene.camera = cam

    sun_data = bpy.data.lights.new("Sun_Day", type="SUN")
    sun_data.energy = SUN_STRENGTH
    sun_data.angle = math.radians(3.0)
    sun_data.color = (1.0, 0.97, 0.92)
    sun = bpy.data.objects.new("Sun_Day", sun_data)
    sun.location = (-12, -15, 25)
    sun.rotation_euler = (math.radians(50), 0, math.radians(-35))   # 左上〜正面寄りから
    coll.objects.link(sun)

    r = scene.render
    for eng in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
        try:
            r.engine = eng
            break
        except TypeError:
            continue
    r.resolution_x, r.resolution_y = RES_X, RES_Y
    r.resolution_percentage = 100
    try:
        scene.view_settings.view_transform = "Standard"   # 指定色がそのまま出るように
        scene.view_settings.look = "None"
    except Exception:
        pass
    return cam, sun


# ============================================================
# メイン
# ============================================================


PATCH_TARGETS = ("Wall_Estate", "Wall_Ivy", "Wall_Moss", "Wall_Low", "Ground_Slope", "Steps_Path", "Path_Moss", "Path_Dirt", "Trees_Front",
                 "Trees_Mid", "Trees_Back", "Undergrowth", "Ferns_Ground", "Bushes_Low",
                 "Forest_Far", "Mist_Cards", "Forest_Keyaki", "Forest_Shirakashi",
                 "Forest_Young", "Forest_Momiji", "Forest_Sugi")
PATCH_PREFIXES = ("Tree_Keyaki_", "Tree_Shirakashi_", "Tree_Sugi_", "Tree_Momiji_",
                  "Shrub_Tsubaki_")


def remove_patch_targets():
    sub = bpy.data.collections.get("03_Trees_Outer")
    if sub:
        for ob in list(sub.objects):
            bpy.data.objects.remove(ob, do_unlink=True)
    for ob in list(bpy.data.objects):
        if ob.name in PATCH_TARGETS or ob.name.startswith(PATCH_PREFIXES):
            bpy.data.objects.remove(ob, do_unlink=True)
    for me in list(bpy.data.meshes):
        if me.users == 0:
            bpy.data.meshes.remove(me)


def build_path_and_trees(M, c_ground, c_trees):
    build_ground(M, c_ground)
    build_path(M, c_ground)
    build_forest(M, c_trees)
    build_bushes_low(M, c_trees)
    build_forest_outer(M, c_trees)
    build_mist(M, get_collection("05_Sky"))


def main():
    init_path()
    c_ground = get_collection("01_Ground")
    c_trees = get_collection("03_Trees")

    if PATCH_ONLY:
        # 今のシーンの「道・地形・木」だけを差し替える
        remove_patch_targets()
        M = build_materials()
        build_path_and_trees(M, c_ground, c_trees)
        print("道・地形・木を差し替えました（門・門柱・ランプ・鉄門・少女・洋館はそのまま）")
        return

    if RESET_SCENE:
        reset_scene()
    M = build_materials()
    c_ground = get_collection("01_Ground")
    c_gate = get_collection("02_Gate")
    c_trees = get_collection("03_Trees")
    c_mansion = get_collection("04_Mansion")
    c_sky = get_collection("05_Sky")
    c_char = get_collection("06_Character")
    c_cam = get_collection("00_Camera_Light")

    build_ground(M, c_ground)
    build_pavement(M, c_ground)
    build_path(M, c_ground)

    for side in (-1, 1):
        p = build_pillar(M, c_gate, side)
        build_lamp(M, c_gate, p, side)
        build_door(M, c_gate, p, side)
        build_ivy(M, c_gate, p, side)
    build_low_walls(M, c_gate)

    build_forest(M, c_trees)
    build_bushes_low(M, c_trees)
    build_foreground_plants(M, c_trees)
    build_forest_outer(M, c_trees)
    build_mist(M, c_sky)

    build_mansion(M, c_mansion)
    build_clouds(M, c_sky)
    setup_world()

    if ADD_GIRL:
        build_girl(M, c_char)

    setup_camera_light(c_cam)
    print("ポスターシーンを生成しました。テンキー0でカメラ視点、F12でレンダリング。")


main()
