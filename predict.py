from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="使用 RT-DETR 预测图片、目录或视频")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    from ultralytics import RTDETR

    RTDETR(args.weights).predict(source=args.source, imgsz=args.imgsz, conf=args.conf, device=args.device, save=True)


if __name__ == "__main__":
    main()

