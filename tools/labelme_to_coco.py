#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""将 labelme 标注 (det / seg / pose) 转换为 COCO 格式。"""

import json
import random
from collections import defaultdict
from itertools import count
from pathlib import Path

import typer
from rich.progress import track

cli = typer.Typer(
    rich_markup_mode="rich", help="LabelMe 标签转 COCO 格式 (det/seg/pose)"
)


# ---------------------------------------------------------------------------
# 基础几何
# ---------------------------------------------------------------------------


def points_bbox(points):
    """任意点集的外接矩形 -> COCO bbox [x, y, w, h]。

    rectangle 的两点、polygon 顶点、关键点集共用这一个函数。用 min/max 归一,
    既能容忍两点顺序颠倒, 也能容忍退化(全同点 -> w/h=0), 不会出现负宽高。
    """
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    return [x_min, y_min, x_max - x_min, y_max - y_min]


def polygon_area(points):
    """鞋带公式求多边形面积(浮点), 坐标顺序按 labelme 给出。"""
    area = 0.0
    n = len(points)
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


# ---------------------------------------------------------------------------
# categories 解析
# ---------------------------------------------------------------------------


def load_classes(path: Path) -> list[str]:
    """读取 classes 文件(每行一个类名), 去空行、去空白。"""
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def order_by_classes(names, classes_ordered):
    """优先按 classes.txt 中的出现顺序排列; 不在 classes 里的名字按原顺序追加。"""
    if not classes_ordered:
        return names
    ordered = [n for n in classes_ordered if n in names]
    rest = [n for n in names if n not in ordered]
    return ordered + rest


def build_categories_from_config(config):
    """从 config 的 categories 构建 {name: category_dict}。

    config.categories 每项至少含 name; supercategory/keypoints/skeleton/shape_types 可选。
    """
    cats = {}
    for i, c in enumerate(config.get("categories", []), start=1):
        name = c["name"]
        cats[name] = {
            "id": i,
            "name": name,
            "supercategory": c.get("supercategory", "none"),
        }
        for field in ("keypoints", "skeleton", "shape_types"):
            if field in c:
                cats[name][field] = c[field]
    return cats


def analyze_pose_targets(all_shapes):
    """判断哪些"目标类别 label"(rectangle/polygon 的 label) 绑定了 point,
    即存在一个 group_id 组内同时有该 label 的框和点。

    返回: (target_labels, point_labels, pose_labels)
        target_labels : 所有 rectangle/polygon 的 label(去重, 首次出现序)
        point_labels  : 所有 point 的 label(去重, 首次出现序)
        pose_labels   : 绑定了关键点的目标类别 label 集合
    """
    target_labels, point_labels = [], []
    for s in all_shapes:
        lab = s["label"]
        if s["shape_type"] in ("rectangle", "polygon"):
            if lab not in target_labels:
                target_labels.append(lab)
        elif s["shape_type"] == "point" and lab not in point_labels:
            point_labels.append(lab)

    # 统计每个 (group_id) 组内是否 目标框 与 point 共存
    group_kind = defaultdict(lambda: {"target": set(), "point": False})
    for s in all_shapes:
        gid = s.get("group_id")
        key = (s.get("image_id"), gid)  # image_id 区分跨图
        if s["shape_type"] in ("rectangle", "polygon"):
            group_kind[key]["target"].add(s["label"])
        elif s["shape_type"] == "point":
            group_kind[key]["point"] = True

    pose_labels = set()
    for kind in group_kind.values():
        if kind["point"] and kind["target"]:
            pose_labels |= kind["target"]
    return target_labels, point_labels, pose_labels


def build_categories(config, all_shapes, classes_ordered):
    """构建 categories 列表(COCO categories 结构)。

    有 config  -> 以 config 为权威, 但只保留数据中实际出现的目标类别(去重、按序)。
    无 config  -> 自动推导。
    返回: (categories_list, name_to_id, kpt_names, kpt_index)
    """
    if config:
        cat_map = build_categories_from_config(config)
        rect_poly_labels = list(
            dict.fromkeys(
                s["label"]
                for s in all_shapes
                if s["shape_type"] in ("rectangle", "polygon")
            )
        )
        present = [n for n in rect_poly_labels if n in cat_map]
        missing = [n for n in rect_poly_labels if n not in cat_map]
        if missing:
            typer.echo(f"[warn] config 中未定义的类别(数据中出现): {missing}", err=True)
        cats_list = [cat_map[n] for n in present]
        name_to_id = {c["name"]: c["id"] for c in cats_list}
        # 关节名取 config 中第一个带 keypoints 的类目的 keypoints 顺序
        kpt_names = next((c["keypoints"] for c in cats_list if "keypoints" in c), [])
        kpt_index = {name: i for i, name in enumerate(kpt_names)}
        return cats_list, name_to_id, kpt_names, kpt_index

    # --- 无 config: 自动推导 ---
    target_labels, point_labels, pose_labels = analyze_pose_targets(all_shapes)
    target_labels = order_by_classes(target_labels, classes_ordered)
    point_labels = order_by_classes(point_labels, classes_ordered)
    kpt_names = point_labels
    kpt_index = {name: i for i, name in enumerate(kpt_names)}

    cats_list, name_to_id = [], {}
    for i, lab in enumerate(target_labels, start=1):
        # 纯 det/seg 类目: 超类默认 "none"
        cat = {"id": i, "name": lab, "supercategory": "none"}
        # 绑定了关键点的目标类别 -> pose 类目:
        #   supercategory = 自身类名(与 COCO 官方 person/person 惯例一致), 带 keypoints/skeleton
        if lab in pose_labels and kpt_names:
            cat["supercategory"] = lab
            cat["keypoints"] = kpt_names
            cat["skeleton"] = [[j, j + 1] for j in range(1, len(kpt_names))]
        cats_list.append(cat)
        name_to_id[lab] = i
    return cats_list, name_to_id, kpt_names, kpt_index


# ---------------------------------------------------------------------------
# 单张图 -> annotations
# ---------------------------------------------------------------------------


def convert_shapes_to_annotations(
    shapes, image_id, ann_id, name_to_id, kpt_names, kpt_index
):
    """将一张图的 shapes 转成 COCO annotations。

    约定(与 datahelper 的 labelme_to_yolo_pose 一致):
    - 每个 rectangle/polygon shape 对应一个实例(不再按组折叠, 未分组的多框各自成条)
    - 关键点按 group_id 挂到同组实例上; group_id 为 None 的 shape 归入 "__default__"
    - rectangle 直接作为 bbox; polygon 提供 segmentation; 有关键点的 polygon
      用关键点外接矩形兜底 bbox(RF-DETR / YOLO 需要)
    - 组内只有 point 而无任何框 -> 警告并跳过
    - 缺失的关键点补 [0, 0, 0] (v=0); 已标注 v=2; num_keypoints = v>0 的个数
    """
    # 关键点按 group_id 归类
    point_groups = defaultdict(list)
    for s in shapes:
        if s["shape_type"] == "point":
            gid = s.get("group_id")
            point_groups[gid if gid is not None else "__default__"].append(s)

    target_keys = set()
    for s in shapes:
        if s["shape_type"] in ("rectangle", "polygon"):
            gid = s.get("group_id")
            target_keys.add(gid if gid is not None else "__default__")

    # 警告: 只有关键点、没有对应框的组
    for key, kpts in point_groups.items():
        if key not in target_keys:
            names = [k["label"] for k in kpts]
            typer.echo(
                f"[warn] 图 {image_id}: 关键点无对应框(group={key}), 跳过: {names}",
                err=True,
            )

    anns = []
    for s in shapes:
        if s["shape_type"] not in ("rectangle", "polygon"):
            continue
        gid = s.get("group_id")
        kpts = point_groups.get(gid if gid is not None else "__default__", [])

        label = s["label"]
        if label not in name_to_id:
            typer.echo(
                f"[warn] 图 {image_id}: 类别 '{label}' 未在 categories 中, 跳过",
                err=True,
            )
            continue
        cat_id = name_to_id[label]

        # bbox: rectangle 直接用; polygon 有关键点则用关键点外接矩形兜底
        if s["shape_type"] == "rectangle":
            bbox = points_bbox(s["points"])
            area = bbox[2] * bbox[3]
            segmentation = None
        else:  # polygon
            bbox = (
                points_bbox([k["points"][0] for k in kpts if k.get("points")])
                if kpts
                else points_bbox(s["points"])
            )
            segmentation = [[float(c) for p in s["points"] for c in p]]
            area = polygon_area(s["points"])

        ann = {
            "id": next(ann_id),
            "image_id": image_id,
            "category_id": cat_id,
            "bbox": [round(v, 2) for v in bbox],
            "area": round(area, 2),
            "iscrowd": 0,
        }
        if segmentation:
            ann["segmentation"] = segmentation

        # keypoints(仅当该实例存在 point 时生成)
        if kpts:
            kp = [0.0, 0.0, 0] * len(kpt_names)
            for k in kpts:
                idx = kpt_index.get(k.get("label"))
                if idx is None:
                    typer.echo(
                        f"[warn] 图 {image_id}: 关节 '{k.get('label')}' 未在 keypoints 列表中, 忽略",
                        err=True,
                    )
                    continue
                if not k.get("points"):
                    continue  # 缺坐标的关键点按缺失处理(v=0)
                x, y = k["points"][0]
                kp[3 * idx : 3 * idx + 3] = [float(x), float(y), 2]  # v=2 可见
            num_kp = sum(1 for i in range(0, len(kp), 3) if kp[i + 2] > 0)
            ann["keypoints"] = [
                round(v, 2) if i % 3 != 2 else int(v) for i, v in enumerate(kp)
            ]
            ann["num_keypoints"] = num_kp

        anns.append(ann)
    return anns


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


@cli.command()
def labelme_to_coco(
    labelme_dir: Path = typer.Argument(..., help="标注目录 (json)"),
    classes: Path = typer.Argument(..., help="classes.txt, 每行一个类别, 控制类别顺序"),
    output: Path = typer.Option(
        None,
        "--output",
        "-o",
        help="输出 COCO json 路径, 默认 <标注目录同级>/annotations.coco.json",
    ),
    config: Path = typer.Option(
        None, "--config", "-C", help="coco_cfg.json, 提供 categories 元信息"
    ),
    ratio: float = typer.Option(
        None, "--ratio", "-r", help="验证集占比(0<r<1), 开启后输出 train/val 两个 json"
    ),
    seed: int = typer.Option(
        None, "--seed", help="划分随机种子, 固定后结果可复现(不传则随机)"
    ),
):
    """将 LabelMe 标注转换为 COCO 格式 (det/seg/pose)
    coco-sample.json:
        {
          "categories": [
            {
              "name": "circle",
              "supercategory": "none"
            },
            {
              "name": "engine",
              "supercategory": "engine",
              "keypoints": ["point-1", "point-2", "point-3"],
              "skeleton": [[1, 2], [2, 3]]
            }
          ]
        }

    说明:
        1. det: rectangle -> bbox; seg: polygon -> segmentation; pose: point -> keypoints
        2. 关键点与框通过 group_id 绑定为同一实例; 未设置 group_id 的 shape 归入 "__default__"
        3. pose 关键点实例必须带 bbox: 同组有 rectangle 用之, 否则用关键点外接矩形兜底
        4. categories 生成: 传 --config 以 config 为权威, 不传则从数据自动推导
           (目标类别 = rectangle/polygon 的 label, 关节名 = point 的 label)
        5. keypoints 缺失补 [0,0,0](v=0), 已标注 v=2; num_keypoints = v>0 的个数
        6. 组内只有关键点、没有任何框 -> 警告并跳过(RF-DETR 需要 bbox)
        7. split: 传 --ratio 按比例随机划分 train/val, 输出 train_annotations.coco.json /
           val_annotations.coco.json

    使用示例:
        1. 【基本转换】classes 必填; annotations.coco.json 默认写到标注目录同级
            python labelme2coco.py ./annotations ./classes.txt

        2. 【指定输出路径】
            python labelme2coco.py ./annotations ./classes.txt -o ./coco.json

        3. 【用 config 指定 categories 元信息(含 keypoints/skeleton)】
            python labelme2coco.py ./annotations ./classes.txt -o ./coco.json -C ./coco_cfg.json

        4. 【划分 train/val】验证集占 10%, 输出 train_annotations.coco.json / val_annotations.coco.json
            python labelme2coco.py ./annotations ./classes.txt --ratio 0.1 --seed 42
    """
    if not labelme_dir.is_dir():
        typer.echo(
            f"[red]错误: 标注目录不存在或不是目录: {labelme_dir}[/red]", err=True
        )
        raise typer.Exit(code=1)

    # 未指定输出时, 默认写到标注目录同级的 annotations.coco.json(COCO 正式命名)
    output = output or (labelme_dir.resolve().parent / "annotations.coco.json")
    classes_ordered = load_classes(classes)

    # 1) 读取全部 labelme json(缓存, 供 categories 分析与 annotations 复用)
    images, all_shapes, data_by_id = [], [], {}
    for json_file in track(
        sorted(labelme_dir.glob("*.json")), description="Reading LabelMe..."
    ):
        try:
            data = json.loads(json_file.read_text(encoding="utf-8"))
        except Exception as e:
            typer.echo(f"[warn] 读取失败 {json_file}: {e}", err=True)
            continue
        # 只认"含 shapes 字段"的 labelme 标注, 避免把已生成的 COCO 输出误扫进来
        if "shapes" not in data:
            typer.echo(
                f"[warn] 跳过非 labelme 文件(缺少 shapes 字段): {json_file}", err=True
            )
            continue
        img_id = len(images) + 1
        data_by_id[img_id] = data
        images.append(
            {
                "id": img_id,
                "file_name": data.get("imagePath", json_file.stem + ".jpg"),
                "width": int(data.get("imageWidth", 0)),
                "height": int(data.get("imageHeight", 0)),
            }
        )
        for s in data.get("shapes", []):
            s = dict(s)
            s["image_id"] = img_id
            all_shapes.append(s)

    # 2) 构建 categories
    cfg = json.loads(config.read_text(encoding="utf-8")) if config is not None else None
    cats_list, name_to_id, kpt_names, kpt_index = build_categories(
        cfg, all_shapes, classes_ordered
    )

    # 3) 生成 annotations(逐图处理)
    annotations = []
    next_ann_id = count(1)
    for img in track(images, description="Converting to COCO..."):
        annotations.extend(
            convert_shapes_to_annotations(
                data_by_id[img["id"]].get("shapes", []),
                img["id"],
                next_ann_id,
                name_to_id,
                kpt_names,
                kpt_index,
            )
        )

    # 4) 汇总输出
    if not images:
        typer.echo("[warn] 未找到任何 .json 标注文件, 输出的 COCO 为空", err=True)

    def make_coco(sub_images, sub_annotations):
        return {
            "info": {
                "description": f"labelme2coco from {labelme_dir}",
                "version": "1.0",
            },
            "licenses": [],
            "images": sub_images,
            "annotations": sub_annotations,
            "categories": cats_list,
        }

    def write_json(path, obj):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

    outputs = []
    if ratio is not None:
        # 划分 train/val: 随机打乱, 前 ratio 部分为 val, 其余为 train
        if not 0 < ratio < 1:
            raise typer.BadParameter("ratio 必须在 0 到 1 之间")
        if seed is not None:
            random.seed(seed)
        image_ids = [im["id"] for im in images]
        random.shuffle(image_ids)
        n_val = int(len(image_ids) * ratio)
        val_ids, train_ids = set(image_ids[:n_val]), set(image_ids[n_val:])

        for name, ids in (("train", train_ids), ("val", val_ids)):
            sub = make_coco(
                [im for im in images if im["id"] in ids],
                [a for a in annotations if a["image_id"] in ids],
            )
            path = output.with_name(f"{name}_annotations.coco.json")
            write_json(path, sub)
            outputs.append((name, len(sub["images"]), len(sub["annotations"]), path))
    else:
        write_json(output, make_coco(images, annotations))
        outputs.append(("all", len(images), len(annotations), output))

    typer.echo(f"categories  : {len(cats_list)}")
    for c in cats_list:
        extra = f"  keypoints={len(c.get('keypoints', []))}" if "keypoints" in c else ""
        typer.echo(
            f"  - id={c['id']} name={c['name']} supercategory={c['supercategory']}{extra}"
        )
    for name, n_img, n_ann, path in outputs:
        typer.echo(f"{name:5s}: images={n_img:<5d} annotations={n_ann:<5d} -> {path}")


if __name__ == "__main__":
    cli()
