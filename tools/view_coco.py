#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import json
from pathlib import Path

import cv2
import numpy as np
import typer

# 类别调色板 (BGR), 相邻类别色差尽量拉大
PALETTE = [
    (255, 0, 0),  # 蓝
    (0, 215, 255),  # 黄
    (0, 128, 255),  # 橙
    (60, 180, 75),  # 绿
    (128, 0, 128),  # 紫
    (203, 192, 255),  # 粉
    (0, 0, 255),  # 红
    (200, 160, 0),  # 青
]

# 自动缩放窗口上限
MAX_WINDOW_WIDTH = 1280
MAX_WINDOW_HEIGHT = 960

cli = typer.Typer(rich_markup_mode="rich", help="实时预览 COCO 标注 (det/seg/pose)")


def load_coco(json_path: Path):
    """读取 COCO json, 返回 (categories, images, anns_by_image)。

    categories   : {category_id: {"name", "keypoints"?, "skeleton"?}}
    images       : [{id, file_name, width, height}]
    anns_by_image: {image_id: [annotation...]}
    """
    data = json.loads(json_path.read_text(encoding="utf-8"))
    categories = {}
    for c in data.get("categories", []):
        cat = {"name": c["name"]}
        if "keypoints" in c:
            cat["keypoints"] = c["keypoints"]
        if "skeleton" in c:
            cat["skeleton"] = c["skeleton"]
        categories[c["id"]] = cat

    anns_by_image = {}
    for ann in data.get("annotations", []):
        anns_by_image.setdefault(ann["image_id"], []).append(ann)
    return categories, data.get("images", []), anns_by_image


def find_image_file(img_dir, file_name):
    """定位图片: 优先 <img_dir>/<file_name>, 再按 basename 在图片目录内匹配。

    兼容 COCO file_name 带目录前缀的情况(如 "sub/a.jpg" 或反斜杠路径)。
    """
    if img_dir is None:
        p = Path(file_name)
        return p if p.exists() else None
    direct = img_dir / file_name
    if direct.exists():
        return direct
    base = Path(file_name).name
    for f in img_dir.iterdir():
        if f.is_file() and f.name == base:
            return f
    return None


def segmentation_to_polygons(seg):
    """把 COCO segmentation 转成多边形点列。

    仅支持 polygon(扁平 [[x1,y1,x2,y2,...]]); 遇到 RLE(dict) 无法绘制返回 None。
    """
    if not isinstance(seg, list) or not seg:
        return None
    polys = []
    for poly in seg:
        if isinstance(poly, dict):
            return None  # RLE 掩膜, 需 pycocotools 解码, 这里不支持
        if isinstance(poly, list) and len(poly) >= 6:
            polys.append([(poly[i], poly[i + 1]) for i in range(0, len(poly), 2)])
    return polys or None


def draw_annotation(img, ann, category, color):
    """在一张图上绘制一条 COCO annotation (bbox + segmentation + keypoints)。"""
    # --- bbox [x, y, w, h] ---
    x, y, w, h = ann.get("bbox", [0, 0, 0, 0])
    x1, y1, x2, y2 = int(x), int(y), int(x + w), int(y + h)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    cv2.putText(
        img,
        category["name"],
        (x1, max(y1 - 6, 15)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        color,
        2,
    )

    # --- segmentation (polygon 半透明填充) ---
    seg = ann.get("segmentation")
    if seg:
        polys = segmentation_to_polygons(seg)
        if polys is None and any(isinstance(p, dict) for p in seg):
            print("[warn] 检测到 RLE 掩膜 segmentation, 跳过(仅支持 polygon)")
        elif polys:
            overlay = img.copy()
            for pts in polys:
                cv2.fillPoly(overlay, [np.array(pts, dtype=np.int32)], color)
            cv2.addWeighted(overlay, 0.35, img, 0.65, 0, img)

    # --- keypoints (关节 + 骨架) ---
    kps = ann.get("keypoints")
    if kps:
        kp_names = category.get("keypoints", [])
        pts = [(kps[i], kps[i + 1], kps[i + 2]) for i in range(0, len(kps), 3)]
        # 骨架连线(只连可见点, skeleton 为 1-based 序号)
        for a, b in category.get("skeleton", []):
            pa, pb = pts[a - 1], pts[b - 1]
            if pa[2] > 0 and pb[2] > 0:
                cv2.line(
                    img, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), color, 1
                )
        for i, (px, py, v) in enumerate(pts):
            cx, cy = int(px), int(py)
            if v <= 0:
                # 缺失点: 灰色小叉
                cv2.drawMarker(img, (cx, cy), (180, 180, 180), cv2.MARKER_CROSS, 14, 2)
                continue
            # 已标注: 实心圆 + 外圈 + 名称
            cv2.circle(img, (cx, cy), 5, color, -1)
            cv2.circle(img, (cx, cy), 9, color, 1)
            name = kp_names[i] if i < len(kp_names) else str(i + 1)
            cv2.putText(
                img, name, (cx + 9, cy - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3
            )
            cv2.putText(
                img,
                name,
                (cx + 9, cy - 7),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )


def render_one(img_file, categories, anns):
    """读取单张图片并绘制标注, 看一张绘制一张。"""
    img = cv2.imread(str(img_file))
    if img is None:
        return None
    for ann in anns:
        category = categories.get(ann["category_id"], {"name": str(ann["category_id"])})
        color = PALETTE[ann["category_id"] % len(PALETTE)]
        draw_annotation(img, ann, category, color)
    return img


@cli.command()
def view_coco(
    coco: Path = typer.Argument(..., help="COCO json 路径"),
    images: Path = typer.Argument(..., help="图片目录"),
    scale: float = typer.Option(
        0.0, "--scale", help="显示缩放比例, 如 0.5 缩小一半 (默认自动适配窗口)"
    ),
):
    """
    实时预览 COCO 标注: 把 bbox / segmentation / keypoints 画到图片上逐张查看

    按键操作:
        a / ←   上一张
        d / →   下一张
        Esc / q 退出

    说明:
        1. 看一张绘制一张, 不预加载不保存
        2. bbox 画矩形+类别名; segmentation 画半透明多边形; keypoints 画关节+骨架
        3. 关键点可见性 v: v>0 画实心圆+名称, v=0 画灰色小叉; skeleton 只连可见点
        4. 每个类别一个颜色, 图片自动缩放适配窗口
        5. segmentation 仅支持 polygon(扁平数组); RLE 掩膜无法绘制会提示跳过
        6. 显示基于 OpenCV 弹窗; 若报 "function is not implemented" 说明是 headless 版
           OpenCV(无 GUI), 需换带 GUI 的 opencv-python 环境

    使用示例:
        1. 【基本查看】coco json 与图片目录都是必填位置参数
            python view_coco.py ./coco.json ./images

        2. 【手动缩放预览】
            python view_coco.py ./coco.json ./images --scale 0.5
    """
    if not coco.is_file():
        raise typer.BadParameter(f"COCO json 不存在: {coco}")
    if images is None or not images.is_dir():
        raise typer.BadParameter(f"图片目录不存在: {images}")

    categories, images_meta, anns_by_image = load_coco(coco)
    if not images_meta:
        raise typer.BadParameter(f"json 中没有 images 字段: {coco}")

    # 预定位每张图
    entries = []
    for im in images_meta:
        img_file = find_image_file(images, im.get("file_name", ""))
        if img_file is not None:
            entries.append((img_file, anns_by_image.get(im["id"], [])))
    if not entries:
        raise typer.BadParameter("没有找到任何图片, 请检查图片目录")

    total = len(entries)
    print(
        f"共 {total} 张图(其中 {len(anns_by_image)} 张带标注), 按 a/← 上一张, d/→ 下一张, Esc/q 退出"
    )

    idx = 0
    window = "COCO Viewer"
    while True:
        img_file, anns = entries[idx]
        img = render_one(img_file, categories, anns)

        if img is None:
            print(f"跳过无法读取的图片: {img_file.name}")
            idx = (idx + 1) % total
            continue

        disp = img
        # 手动或自动缩放
        if scale > 0:
            s = scale
        else:
            h, w = img.shape[:2]
            s = min(1.0, MAX_WINDOW_WIDTH / w, MAX_WINDOW_HEIGHT / h)
        if s < 1.0:
            disp = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)))

        cv2.imshow(window, disp)
        cv2.setWindowTitle(window, f"{idx + 1}/{total} {img_file.name}")
        key = cv2.waitKey(0) & 0xFF

        if key in (ord("a"), 37):  # a 或 ←
            idx = (idx - 1) % total
        elif key in (ord("d"), 39):  # d 或 →
            idx = (idx + 1) % total
        elif key in (27, ord("q")):  # Esc 或 q
            break

    cv2.destroyAllWindows()
    print("预览结束")


if __name__ == "__main__":
    cli()
