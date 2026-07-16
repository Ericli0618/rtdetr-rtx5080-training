from __future__ import annotations

import platform
import sys


def main() -> int:
    try:
        import torch
    except ImportError:
        print("[FAIL] 未安装 PyTorch，请先运行 setup 脚本。")
        return 1

    print(f"Python: {sys.version.split()[0]} ({platform.system()})")
    print(f"PyTorch: {torch.__version__}")
    print(f"PyTorch CUDA runtime: {torch.version.cuda}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        print("[FAIL] PyTorch 未检测到 CUDA GPU。请检查 NVIDIA 驱动和 PyTorch CUDA 版本。")
        return 1

    props = torch.cuda.get_device_properties(0)
    capability = torch.cuda.get_device_capability(0)
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Compute capability: sm_{capability[0]}{capability[1]}")
    print(f"VRAM: {props.total_memory / 1024**3:.1f} GB")

    if capability < (12, 0):
        print("[WARN] 当前 GPU 不是 RTX 50 系列 Blackwell，但仍可训练。")
    else:
        print("[OK] PyTorch 已识别 Blackwell GPU。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

