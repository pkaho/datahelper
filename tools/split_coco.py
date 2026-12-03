#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""根据 train/val 两个 COCO json, 参照 COCO2017 组织方式分割图片数据集。"""

import json
import shutil
from pathlib import Path

import typer
from rich.progress import track

cli = typer.Typer(rich_markup_mode="rich", help="按两个 COCO json 组织数据集 (参照 COCO2017)")


def create_output_directory(output_dir, source_path, folder_name) -> Path:
    output_dir = output_dir or source_path.resolve().parent / folder_name
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def load_file_names(json_path: Path) -> list[str]:
    """读取 COCO json 里所有 images[].file_name。"""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    return [im.get("file_name", "") for im in data.get("images", [])]


@cli.command()
def split_coco(
    train_json: Path = typer.Argument(..., help="train 的 COCO json"),
    val_json: Path = typer.Argument(..., help="val 的 COCO json"),
    images_dir: Path = typer.Argument(..., help="图片源目录"),
    output_path: Path = typer.Option(
        None, "--output_path", "-o", help="输出根目录(默认 <图片源目录同级>/splitcoco)"
    ),
):
    """
    按 train/val 两个 COCO json, 参照 COCO2017 组织方式把数据集分好

    输出结构 (通用命名, json 保留原名):
        <root>/
            annotations/
                <train_json 原名>.json    # 两个 json 原样拷入, 不改名
                <val_json 原名>.json
            train/                         # train 图片
                <file_name>.jpg
            val/                           # val 图片
                <file_name>.jpg

    说明:
        1. 两个 json 原样复制到 annotations/ (保留原始文件名)
        2. 图片按 json 的 images[].file_name 拷贝到 train/ 与 val/
        3. file_name 兼容带子目录前缀(如 "sub/a.jpg"), 自动按 basename 匹配
        4. 找不到的图片仅提示跳过, 不影响其余

    使用示例:
        1. 【基本】输出到 <图片源目录同级>/splitcoco
            python split_coco.py ./train_annotations.coco.json ./val_annotations.coco.json ./images

        2. 【自定义输出根目录】
            python split_coco.py ./train_annotations.coco.json ./val_annotations.coco.json ./images -o ./split
    """
    train_names = load_file_names(train_json)
    val_names = load_file_names(val_json)

    root = create_output_directory(output_path, images_dir, "splitcoco")
    ann_dir = Path(root, "annotations")
    train_dir = Path(root, "train")
    val_dir = Path(root, "val")
    for d in (ann_dir, train_dir, val_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 两个 json 原样拷入 annotations/ (保留原名)
    shutil.copy(train_json, Path(ann_dir, train_json.name))
    shutil.copy(val_json, Path(ann_dir, val_json.name))

    def copy_files(names, dest_dir, description):
        missing = 0
        for name in track(names, description=description):
            if not name:
                missing += 1
                continue
            src = images_dir / name
            if not src.exists():  # 兼容 file_name 带目录前缀
                src = images_dir / Path(name).name
            if src.is_file():
                shutil.copy(src, dest_dir)
            else:
                missing += 1
        return missing

    train_missing = copy_files(train_names, train_dir, "SplitTrain...")
    val_missing = copy_files(val_names, val_dir, "SplitVal...")

    typer.echo(
        f"Finished! train: {len(train_names) - train_missing}, "
        f"val: {len(val_names) - val_missing} images, root: {root}"
    )
    if train_missing or val_missing:
        typer.echo(
            f"[warn] 跳过未找到图片: train {train_missing}, val {val_missing}", err=True
        )


if __name__ == "__main__":
    cli()
