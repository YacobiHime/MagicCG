# -*- coding: utf-8 -*-
"""シーン設定：カメラ・光・霧・レンダリング"""

import math

import bpy
import numpy as np


def clear():
    """開いているファイルの中身をすべて消す"""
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


def new_scene(name):
    s = bpy.data.scenes.get(name) or bpy.data.scenes.new(name)
    return s


def haze(scene, color, density, start, amount):
    for k, v in (("haze_color", [float(c) for c in color]), ("haze_density", float(density)),
                 ("haze_start", float(start)), ("haze_max", float(amount))):
        scene[k] = v


def camera(scene, coll, name, loc, view_dir, f_px, size, center_px):
    """水平に向けたカメラ。縦線をまっすぐ写すため、傾けずにレンズシフトで上下を合わせる。
    f_px=焦点距離（px） size=(幅,高さ) center_px=消失の中心（主点x, 地平線y）"""
    W, H = size
    cd = bpy.data.cameras.new(name)
    cd.sensor_fit = "HORIZONTAL"
    cd.sensor_width = 36.0
    cd.lens = 36.0 * f_px / W
    cd.shift_x = (W / 2 - center_px[0]) / W
    cd.shift_y = (center_px[1] - H / 2) / W
    cd.clip_start, cd.clip_end = 0.1, 3000
    ob = bpy.data.objects.new(name, cd)
    ob.location = loc
    ob.rotation_euler = (math.radians(90), 0, math.atan2(view_dir[1], view_dir[0]) - math.pi / 2)
    coll.objects.link(ob)
    scene.camera = ob
    scene.render.resolution_x, scene.render.resolution_y = W, H
    return ob


def sun(coll, name, direction, strength, color, angle=1.5):
    """direction = 太陽のある方向"""
    from mathutils import Vector
    ld = bpy.data.lights.new(name, "SUN")
    ld.energy, ld.color, ld.angle = strength, color, math.radians(angle)
    ob = bpy.data.objects.new(name, ld)
    ob.rotation_euler = Vector(direction).to_track_quat("Z", "Y").to_euler()
    ob.location = np.array(direction) / np.linalg.norm(direction) * 40
    coll.objects.link(ob)
    return ob


def area(coll, name, loc, target, size, power, color):
    from mathutils import Vector
    ld = bpy.data.lights.new(name, "AREA")
    ld.energy, ld.color, ld.size = power, [float(c) for c in color], size
    ob = bpy.data.objects.new(name, ld)
    ob.location = loc
    ob.rotation_euler = (Vector(loc) - Vector(target)).to_track_quat("Z", "Y").to_euler()
    coll.objects.link(ob)
    return ob


def render_settings(scene, samples=64):
    r = scene.render
    for e in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
        try:
            r.engine = e
            break
        except TypeError:
            pass
    r.resolution_percentage = 100
    r.image_settings.file_format = "PNG"
    r.use_stamp_filename = False                             # 画像に .blend の保存場所を埋め込まない
    ev = scene.eevee
    for k, v in (("taa_render_samples", samples), ("taa_samples", 16), ("use_shadows", True), ("shadow_ray_count", 2),
                 ("shadow_step_count", 4), ("shadow_resolution_scale", 1.0), ("use_fast_gi", True),
                 ("fast_gi_distance", 1.2), ("shadow_pool_size", "1024")):
        try:
            setattr(ev, k, v)
        except Exception:
            pass
    vs = scene.view_settings
    vs.view_transform, vs.look, vs.exposure, vs.gamma = "Standard", "None", 0.0, 1.0
