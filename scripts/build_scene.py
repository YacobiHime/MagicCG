# -*- coding: utf-8 -*-
"""参考画像の「門の構図」と「洋館の前庭の構図」を組み立てる。

使い方（Blender）
  Scripting タブでこのファイルを開いて ▶ を押す。Scene が2つできる：
    Gate_View     … 門の正面から、丘の上の洋館を見上げる構図（参考画像1・3）
    Mansion_View  … 前庭から洋館を見る構図（参考画像2）
使い方（コマンドライン）
  blender -b -P scripts/build_scene.py -- --save render_out/scene_v2.blend
  オプション: --style toon  --only gate|mansion  --render 出力先フォルダ  --percent 50  --samples 32
注意: 実行すると、いま開いているファイルの中身はすべて消える。
"""

import argparse
import importlib
import os
import sys
import time

import bpy


STYLE = "paint"        # "paint"＝参考画像に寄せた塗り / "toon"＝明るさを3段に区切るトゥーン調


def find_package():
    """magiccg フォルダのある場所を探す（コマンドライン・テキストエディタのどちらからでも動くように）"""
    files = [globals().get("__file__", "")] + [bpy.path.abspath(t.filepath) for t in bpy.data.texts if t.filepath]
    if bpy.data.filepath:
        files += [os.path.join(os.path.dirname(bpy.data.filepath), d, "x") for d in ("scripts", os.path.join("..", "scripts"))]
    for f in files:
        d = os.path.dirname(os.path.abspath(f)) if f else ""
        if d and os.path.isdir(os.path.join(d, "magiccg")):
            return d
    raise RuntimeError("magiccg フォルダが見つかりません。scripts/build_scene.py を「開く」で読み込んでから実行してください。")


_p = find_package()
if _p not in sys.path:
    sys.path.insert(0, _p)

import magiccg                                                       # noqa: E402
from magiccg import kit, materials, scene, gate, mansion, plants, world  # noqa: E402

for _m in (kit, materials, scene, gate, mansion, plants, world):
    importlib.reload(_m)


def clear():
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    for c in list(bpy.data.collections):
        bpy.data.collections.remove(c)
    for blocks in (bpy.data.meshes, bpy.data.materials, bpy.data.cameras, bpy.data.lights, bpy.data.node_groups,
                   bpy.data.images, bpy.data.worlds):
        for b in list(blocks):
            blocks.remove(b)


def forget_paths():
    """ファイル一覧画面が覚えている個人フォルダの場所を、.blend に残さない"""
    for sc in bpy.data.screens:
        for area in sc.areas:
            for sp in area.spaces:
                if sp.type == "FILE_BROWSER" and sp.params:
                    sp.params.directory = b"/" * 1000              # 前の文字列が後ろに残らないよう、全体を上書きする
                    sp.params.directory = b"//"


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=("gate", "mansion"))
    ap.add_argument("--style", choices=("paint", "toon"), default=STYLE)
    ap.add_argument("--save")
    ap.add_argument("--render")
    ap.add_argument("--percent", type=int, default=100)
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--draft", action="store_true", help="木や葉を減らして早く確かめる")
    a = ap.parse_args(argv)
    t0 = time.time()
    clear()
    materials.SHADING = a.style
    M = materials.build()
    lib = plants.Library(M, draft=a.draft)
    done = []
    if a.only != "mansion":
        done.append(world.gate_view(M, lib, a.draft))
    if a.only != "gate":
        done.append(world.mansion_view(M, lib, a.draft))
    if getattr(bpy.context, "window", None):
        bpy.context.window.scene = done[0]
    for s in list(bpy.data.scenes):
        if s not in done:
            bpy.data.scenes.remove(s)
    print("組み立て %.1f 秒" % (time.time() - t0))
    if a.save:
        os.makedirs(os.path.dirname(os.path.abspath(a.save)), exist_ok=True)
        forget_paths()
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a.save), compress=True)
    for s in done if a.render else []:
        scene.render_settings(s, a.samples)
        s.render.resolution_percentage = a.percent
        s.render.filepath = os.path.join(os.path.abspath(a.render), s.name.lower() + ".png")
        bpy.ops.render.render(write_still=True, scene=s.name)
        print("描画", s.render.filepath, "%.1f 秒" % (time.time() - t0))


main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
