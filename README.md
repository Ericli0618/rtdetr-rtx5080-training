# RT-DETR 训练模板（RTX 5080）

一个可直接交给团队使用的目标检测训练仓库，基于 [Ultralytics RT-DETR](https://docs.ultralytics.com/models/rtdetr/)。默认使用 COCO 预训练的 `rtdetr-l.pt` 微调，并针对 RTX 5080 使用支持 Blackwell 的 PyTorch CUDA 13.0 构建。

## 这个项目适合什么机器

本项目默认按 **单张 RTX 5080（16 GB）** 设计，不使用 DDP、`torchrun`、多进程分布式训练或多机通信。训练脚本始终把任务交给 `device=0`，团队成员不需要配置 `MASTER_ADDR`、`RANK`、`WORLD_SIZE` 等分布式参数。

如果虚拟环境已经安装完成，可以完全跳过下面的“安装”章节，先执行：

```bash
python scripts/check_env.py
```

确认输出包含 `CUDA available: True`、`RTX 5080` 和 `sm_120` 后，直接准备数据并训练即可。

## 1. 环境要求

- Windows 11 或 Linux
- Python 3.10–3.12（推荐 3.11）
- 较新的 NVIDIA 驱动（先用 `nvidia-smi` 确认显卡可见）
- RTX 5080（16 GB 显存）

> 不需要单独安装完整 CUDA Toolkit；PyTorch wheel 自带训练所需的 CUDA 运行库。系统仍需安装兼容的 NVIDIA 驱动。

## 2. 安装

### Windows PowerShell

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\setup_windows.ps1
.\.venv\Scripts\Activate.ps1
python scripts/check_env.py
```

### Linux

```bash
chmod +x scripts/setup_linux.sh
./scripts/setup_linux.sh
source .venv/bin/activate
python scripts/check_env.py
```

脚本会安装 PyTorch 2.11 / CUDA 13.0 和项目依赖。CUDA 13.0 支持 RTX 5080 的 Blackwell 架构。如团队环境只能使用 CUDA 12.8，可把安装脚本中的 `cu130` 改为 `cu128`，并使用 PyTorch 官方仍提供的对应历史版本。

## 3. 准备数据

数据采用 YOLO 检测格式：

```text
datasets/my_dataset/
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
```

每张图片对应一个同名 `.txt` 标签文件，每行格式为：

```text
class_id x_center y_center width height
```

坐标和宽高必须归一化到 `0–1`，`class_id` 从 `0` 开始。复制并修改配置：

```powershell
Copy-Item configs/dataset.example.yaml configs/dataset.yaml
```

在 `configs/dataset.yaml` 中设置数据集绝对路径和类别名称，然后检查：

```bash
python scripts/check_dataset.py --data configs/dataset.yaml
```

## 4. 训练

```bash
python train.py --data configs/dataset.yaml
```

默认参数按单张 RTX 5080 16 GB 设置：`imgsz=640`、`batch=8`、AMP 开启。显存不足时先改用 `--batch 4`；显存充足可尝试 `--batch 12` 或更大的输入尺寸。

针对这台机器建议从以下配置开始：

| 使用场景 | 模型 | 分辨率 | batch | 说明 |
|---|---:|---:|---:|---|
| 推荐起点 | `rtdetr-l.pt` | 640 | 8 | 精度、速度和显存较均衡 |
| 显存不足 | `rtdetr-l.pt` | 640 | 4 | 最稳妥，训练时间稍长 |
| 小目标较多 | `rtdetr-l.pt` | 800 | 4 | 更容易看清小目标，但更慢 |
| 追求更高精度 | `rtdetr-x.pt` | 640 | 2–4 | 模型更大，建议先小 batch 试跑 |

先用 5 个 epoch 做一次冒烟测试，确认数据和显存没有问题：

```bash
python train.py --data configs/dataset.yaml --epochs 5 --batch 8 --name smoke_test
```

确认正常后再开始正式训练：

```bash
python train.py --data configs/dataset.yaml --epochs 100 --batch 8 --name experiment_01
```

如果出现 `CUDA out of memory`，把 `--batch 8` 改成 `--batch 4` 或 `--batch 2`，无需改成分布式训练。

常用示例：

```bash
# 指定轮数和批大小
python train.py --data configs/dataset.yaml --epochs 150 --batch 8

# 从上次中断处恢复
python train.py --resume runs/rtdetr/train/weights/last.pt

# 使用更大的 rtdetr-x（更吃显存）
python train.py --data configs/dataset.yaml --model rtdetr-x.pt --batch 4
```

训练结果保存在 `runs/rtdetr/<name>/`，其中：

- `weights/best.pt`：验证集指标最佳权重
- `weights/last.pt`：最后一轮权重，可用于断点续训
- `results.csv`、曲线图和混淆矩阵：训练记录

## 5. 验证、预测与导出

```bash
python validate.py --weights runs/rtdetr/train/weights/best.pt --data configs/dataset.yaml
python predict.py --weights runs/rtdetr/train/weights/best.pt --source path/to/image_or_video
python export.py --weights runs/rtdetr/train/weights/best.pt --format onnx
```

TensorRT 导出（必须在带 NVIDIA GPU 的目标机器上执行）：

```bash
python export.py --weights runs/rtdetr/train/weights/best.pt --format engine --half
```

## 6. 团队协作建议

- 不要提交 `datasets/`、`runs/`、模型权重和虚拟环境；它们已在 `.gitignore` 中排除。
- 提交 `configs/dataset.example.yaml`，但含本机绝对路径的 `configs/dataset.yaml` 不提交。
- 记录每次训练的 Git commit、数据版本和命令；不要只通过聊天传超参数。
- Ultralytics 使用 AGPL-3.0 和企业授权双许可。若要闭源商用部署，请先确认许可要求。

## 参考

- [Ultralytics RT-DETR 文档](https://docs.ultralytics.com/models/rtdetr/)
- [PyTorch 安装说明](https://pytorch.org/get-started/locally/)
- [PyTorch 历史版本与 CUDA wheel](https://pytorch.org/get-started/previous-versions/)
