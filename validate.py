from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="验证 RT-DETR 权重")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    from ultralytics import RTDETR

    RTDETR(args.weights).val(data=args.data, imgsz=args.imgsz, batch=args.batch, device=args.device)


if __name__ == "__main__":
    main()

