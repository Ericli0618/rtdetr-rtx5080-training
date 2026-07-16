from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="导出 RT-DETR 模型")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--format", choices=("onnx", "engine", "openvino", "torchscript"), default="onnx")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--half", action="store_true")
    args = parser.parse_args()
    from ultralytics import RTDETR

    RTDETR(args.weights).export(format=args.format, imgsz=args.imgsz, device=args.device, half=args.half, simplify=True)


if __name__ == "__main__":
    main()

