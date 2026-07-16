from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="在单张 GPU 上微调 RT-DETR（不使用 DDP/torchrun）"
    )
    parser.add_argument("--data", type=Path, help="Ultralytics 数据集 YAML")
    parser.add_argument("--model", default="rtdetr-l.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--name", default="train")
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=Path, help="last.pt 路径；设置后忽略其他训练参数")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from ultralytics import RTDETR

    if args.resume:
        RTDETR(str(args.resume)).train(resume=True)
        return
    if args.data is None:
        raise SystemExit("首次训练必须提供 --data configs/dataset.yaml")
    if "," in args.device or args.device.lower() in {"-1", "auto"}:
        raise SystemExit(
            "本项目是单卡训练模板，请使用 --device 0；不要填写 0,1 或使用 torchrun。"
        )
    RTDETR(args.model).train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        project="runs/rtdetr",
        name=args.name,
        patience=args.patience,
        seed=args.seed,
        deterministic=True,
        amp=True,
        cache=False,
    )


if __name__ == "__main__":
    main()
