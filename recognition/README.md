# 腕部相机少样本工件识别

[项目首页](../README.md) · [实物数据](../data/wrist16.zip) · [训练与单图推理](train.py) · [匹配打分](multiview.py) · [多帧投票](wrist_five.py)

**任务**　只给每种工件 10 张腕部图，识别一张留出的照片。外观相近的零件常常只差一圈台阶或几个小孔。这里用两个分数回答不同的问题。分类头根据训练样本学习决策边界，参考图检索检查当前工件的轮廓和局部结构。

| 01 | 03 | 04 | 08 |
|---|---|---|---|
| ![01](../docs/media/part-01.jpg) | ![03](../docs/media/part-03.jpg) | ![04](../docs/media/part-04.jpg) | ![08](../docs/media/part-08.jpg) |
| **10** | **12** | **15** | **16** |
| ![10](../docs/media/part-10.jpg) | ![12](../docs/media/part-12.jpg) | ![15](../docs/media/part-15.jpg) | ![16](../docs/media/part-16.jpg) |

上图直接取自训练集。编号是腕部相机数据的类别标签，与 T-LESS 的物体编号独立。

## 1　离线查看数据和对照结果

从仓库根目录执行。建议 Python 3.12。已安装仿真依赖时可跳过安装步骤。

```bash
python -m pip install numpy==1.26.4 opencv-python-headless==4.11.0.86
python recognition/wrist_data.py
python recognition/baseline.py --output runs/baseline.json
```

[数据包](../data/wrist16.zip)中每类有 10 张训练图、1 张验证图，共 176 张 224 × 224 RGB 裁剪图。保留原始划分，先分组再做任何增强。`sources.json` 保存原图的 SHA-256，读取时检查原图和裁剪文件是否重复。相邻视频帧仍可能相似，当前划分无法测量跨批次或跨工位的泛化能力。

[CPU 对照](baseline.py)把训练图每隔 15° 旋转一次，提取 Sobel 梯度幅值并归一化，按每类最佳余弦相似度排序。验证图不旋转。[逐图预测](../docs/benchmarks/cpu.json)中 Top-1 为 3/16，Top-3 为 7/16。这个对照只依赖 OpenCV 和 NumPy，适合核对数据路径及评测流程。

## 2　训练 DINOv3 + LoRA

准备一个自己有权使用的 [DINOv3 ViT-L/16 Transformers 模型目录](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)，包含 `config.json` 和 safetensors 权重。程序从本地读取，仓库不分发预训练模型或现场适配器。CPU 环境可先按 [CI 配置](../.github/workflows/offline.yml) 安装 CPU 版 PyTorch。

```bash
python -m pip install -r recognition/requirements.txt
BASE=/path/to/local/dinov3-vitl16
python recognition/train.py --base "$BASE" --output runs/wrist \
  --epochs 8 --batch-size 4 --lr 0.0005 --rotate
python recognition/train.py --base "$BASE" --output runs/check \
  --evaluate runs/wrist/adapter.pt
```

- **训练**　冻结主干，在最后两个 Transformer 块的 Q、V 投影上添加低秩更新，rank 为 4，α 为 8。使用 AdamW 和交叉熵共同学习适配器与线性分类头。`--rotate` 将每张训练图扩展为原图及 ±30°、±60°，共 800 个训练输入。实际拍摄仍是 160 张。
- **检索**　只用训练原图建立参考库。L2 归一化后的 CLS 余弦占 58%，前景特征余弦占 42%。对入围类别的前两张参考图再比较局部 patch、空间布局及覆盖率。单图流程不使用深度几何分数。
- **评估**　`validation.json` 记录每张图的真值与排名。`head_top1`、`fused_top1` 和 `fused_top3` 是命中数，分母见 `validation`。`adapter.pt` 只保存增量参数、分类头、标签表、数据指纹及训练设置。重载时沿用同一底座和数据包。

## 3　预测新工件

给 `--image` 一张单个工件的裁剪图。下面用训练集示例演示命令，不计入验证成绩。

```bash
python recognition/train.py --base "$BASE" --output runs/query \
  --evaluate runs/wrist/adapter.pt --image docs/media/part-16.jpg
```

输出 `prediction.json` 包含分类头与融合结果的前三名及分数。分数用于当前类别集内排序。独立的[多帧选择与投票](wrist_five.py)在闭爪前选择最多五帧，按 70% 首选票占比和 30% 质量加权分融合。单图评估不调用这条多帧路径。

## 4　添加类别或重建裁剪图

准备 ZIP，根目录为 `train/<数字类别>/<文件名>.jpg` 与 `validation/<数字类别>/<文件名>.jpg`。新类别也必须同时提供训练和留出样本。目标路径应为新文件。使用自己的数据时去掉 `--regions`，脚本会尝试根据绿色背景定位工件，训练前需抽查反光和导轨附近的裁剪。

```bash
python recognition/wrist_data.py --source originals.zip \
  --regions data/regions.json --data runs/rebuilt.zip
```

本项目的 [176 个手工框](../data/regions.json) 采用 120 × 68 预览坐标，依次为中心 x、中心 y、正方形边长。越界部分先截断，再用灰色补成正方形。训练和评估时通过 `--data runs/rebuilt.zip` 指向新包。增加类别后重新训练分类头和适配器。

## 5　结果适用范围

[原实验平台](../docs/media/finetune.png)记录的一次 ViT-L/16 训练任务显示 Top-1 为 100%，平均推理 24.84 ms，含自检的任务耗时 354.4 s。每类仅一张留出图，未知类拒识未测。公开训练器重新实现了独立的训练与推理入口，裁剪、模型权重和训练环境可能与原平台不同，不能据此承诺相同精度。

[单元测试](../tests/test_wrist_training.py)在 CPU 上随机初始化小型 DINOv3，真实执行梯度更新、导出、重载和单图预测，检验代码一致性。该测试无需下载权重，也不评估预训练模型精度。
