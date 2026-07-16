from __future__ import annotations

import argparse
from pathlib import Path

import yaml

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def resolve_split(root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else root / path


def label_path(image: Path, image_dir: Path, label_dir: Path) -> Path:
    return label_dir / image.relative_to(image_dir).with_suffix(".txt")


def validate_label(path: Path, class_count: int) -> list[str]:
    errors: list[str] = []
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) != 5:
            errors.append(f"{path}:{number}: 应有 5 列，实际 {len(fields)} 列")
            continue
        try:
            class_id = int(fields[0])
            coords = [float(v) for v in fields[1:]]
        except ValueError:
            errors.append(f"{path}:{number}: 含非数字字段")
            continue
        if not 0 <= class_id < class_count:
            errors.append(f"{path}:{number}: class_id={class_id} 超出 0..{class_count - 1}")
        if any(not 0 <= value <= 1 for value in coords):
            errors.append(f"{path}:{number}: 坐标必须在 0..1")
        if coords[2] <= 0 or coords[3] <= 0:
            errors.append(f"{path}:{number}: width/height 必须大于 0")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="检查 YOLO 格式检测数据集")
    parser.add_argument("--data", required=True, type=Path)
    args = parser.parse_args()

    config_path = args.data.resolve()
    if not config_path.is_file():
        print(f"[FAIL] 配置不存在: {config_path}")
        return 1
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    names = config.get("names")
    if not isinstance(names, (dict, list)) or not names:
        print("[FAIL] names 必须是非空字典或列表")
        return 1

    root_value = config.get("path", ".")
    root = Path(root_value).expanduser()
    if not root.is_absolute():
        root = (config_path.parent / root).resolve()

    errors: list[str] = []
    total_images = 0
    total_labels = 0
    for split in ("train", "val"):
        value = config.get(split)
        if not isinstance(value, str):
            errors.append(f"配置缺少字符串字段: {split}")
            continue
        image_dir = resolve_split(root, value)
        if not image_dir.is_dir():
            errors.append(f"图片目录不存在: {image_dir}")
            continue
        # 标准 YOLO 目录约定：images/... 与 labels/... 镜像。
        parts = list(image_dir.parts)
        if "images" not in parts:
            errors.append(f"图片路径必须包含 images 目录: {image_dir}")
            continue
        index = len(parts) - 1 - parts[::-1].index("images")
        label_dir = Path(*parts[:index], "labels", *parts[index + 1 :])
        images = [p for p in image_dir.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES]
        if not images:
            errors.append(f"未找到图片: {image_dir}")
            continue
        total_images += len(images)
        for image in images:
            label = label_path(image, image_dir, label_dir)
            if not label.is_file():
                errors.append(f"缺少标签: {label}")
                continue
            total_labels += 1
            errors.extend(validate_label(label, len(names)))

    print(f"扫描完成: {total_images} 张图片, {total_labels} 个标签文件, {len(errors)} 个错误")
    for error in errors[:50]:
        print(f"[FAIL] {error}")
    if len(errors) > 50:
        print(f"... 另有 {len(errors) - 50} 个错误未显示")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())

