# NERO7 · 传送带动态抓取与少样本工件识别

[![Offline checks](https://github.com/ily025/nero7-conveyor_sjtu/actions/workflows/offline.yml/badge.svg)](https://github.com/ily025/nero7-conveyor_sjtu/actions/workflows/offline.yml)
[English](README.en.md) · [少样本训练与推理](recognition/README.md) · [动态抓取](docs/planning.md) · [实验记录](docs/benchmarks/README.md) · [演示视频](docs/media/nero7.mp4)

当工件沿传送带运动时，机械臂应该在哪里闭爪？当新工件只有十张参考照片时，系统如何识别它？本项目把这两个问题拆开处理。深度几何给出抓取中心与闭爪方向，带速和曝光时间决定截获位置，腕部 RGB 图像提供类别证据。

![NERO7 连续抓取两件运动工件并放入料框的 MuJoCo 录像](docs/media/nero7.gif)

*MuJoCo 录像节选。下方真机统计来自独立的实体传送带实验。*

| 实验 | 结果 | 可核对的内容 |
|---|---|---|
| 真机动态抓取 | **724 / 737，98.24%** | [三档带速、失败数与节拍](docs/planning.md) |
| 腕部少样本识别 | **16 类，每类 10 张训练图、1 张留出图** | [176 张裁剪图](data/wrist16.zip) · [DINOv3 + LoRA](recognition/train.py) |
| 离线规划回放 | 平均 135.45 → 96.28 ms | [21 组配对计时](docs/media/planning.svg) |
| MuJoCo 动态抓放 | 1 m/s，三组各 15/15 | [同批来料的逐件结果与成功判据](docs/benchmarks/README.md) |

## 腕部相机看到了什么

| 01 | 03 | 04 | 08 | 10 | 12 | 15 | 16 |
|---|---|---|---|---|---|---|---|
| ![01](docs/media/part-01.jpg) | ![03](docs/media/part-03.jpg) | ![04](docs/media/part-04.jpg) | ![08](docs/media/part-08.jpg) | ![10](docs/media/part-10.jpg) | ![12](docs/media/part-12.jpg) | ![15](docs/media/part-15.jpg) | ![16](docs/media/part-16.jpg) |

识别器用 LoRA 微调 DINOv3 的最后两层注意力，再把分类头与参考图库的匹配分数融合。对于外形接近的零件，局部特征还能比较孔位和台阶的空间布局。[训练指南](recognition/README.md)包含增加类别、训练、验证、加载适配器和单图预测的命令。

| 腕部相机采集 | 少样本训练与验证 |
|---|---|
| [![采集第 16 类](docs/media/capture.png)](docs/media/capture.png) | [![原实验训练记录](docs/media/finetune.png)](docs/media/finetune.png) |

原平台一次 ViT-L/16 验证记录的 Top-1 为 **100%**，每类只有一张留出图。该结果的样本量有限。公开训练器使用独立实现和手工标注的裁剪区域，尚未使用原始大模型权重复测。上图展示原实验，仓库提供命令行入口。

## 快速体验

使用 Python 3.12。下面的示例在 CPU 上运行，不需要机械臂、相机或模型权重。

```bash
git clone https://github.com/ily025/nero7-conveyor_sjtu.git
cd nero7-conveyor_sjtu
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt pytest
python scripts/demo.py
python recognition/wrist_data.py
python recognition/baseline.py --output runs/baseline.json
./scripts/test_offline.sh
```

默认示例在合成点云上求出两种对称抓姿。工件以 0.25 m/s 运动，1.20 s 后到达 0.30 m 处的截获线，继续跟随 100 ms 又移动 25 mm。调大 `--age` 可以观察曝光延迟何时耗尽规划时间。`baseline.py` 是梯度特征对照实验，DINOv3 入口见[识别模块](recognition/README.md)。

## 真机与仿真

| NERO7 真机实验 | UR5e 双框仿真实验 |
|---|---|
| [![真机抓取与视觉观测](docs/media/workcell.png)](docs/media/workcell.png) | [![仿真双框分拣](docs/media/two-bins.png)](docs/media/two-bins.png) |

双框截图来自另一次分拣演示。首页 15 件实验按单框留框计分，抓取成功率、类别准确率和分框准确率分别统计。

- [点云与 OBB](src/yidong_grasping/yidong_grasping/cell/two_second/grasp.py)　拟合平面短轴，用带面和可见顶面估计高度。
- [截获时序](src/yidong_grasping/yidong_grasping/cell/two_second/reference.py)　按曝光时间外推，计算到达时间和剩余规划窗口。
- [识别与分框](src/yidong_grasping/yidong_grasping/cell/two_second/recognition_route.py)　检查工件身份、帧号与模型版本，避免上一件工件的结果影响当前分框。
- [评测脚本](scripts/sim_report.py)　从逐件记录复算接触、抬升和最终留框数。

公开范围包括离线算法、识别训练器、工件图、实验媒体和统计脚本。完整物理仿真场景、真机控制程序、现场标定、厂商 SDK 和模型权重均未随仓库分发。[来源与许可说明](NOTICE.md)
