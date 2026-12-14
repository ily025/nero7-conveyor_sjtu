# NERO7 conveyor picking and few-shot recognition

[中文](README.md) · [Training and inference](recognition/README.md) · [Picking experiments](docs/planning.md) · [Simulation records](docs/benchmarks/README.md)

![NERO7 simulation](docs/media/nero7.gif)

The pipeline separates **where and when to grasp** from **which part is moving**. A belt-aligned oriented bounding box estimates the closing direction. The exposure timestamp and conveyor speed determine the available interception window. Wrist images support part classification and retrieval.

| Experiment | Observations |
|---|---|
| Physical conveyor | 724 successful picks in 737 attempts across 17, 20 and 26 cm/s. The reported mean cycle time was 8.62 s over 736 timed samples. |
| Wrist recognition | 16 classes, 10 training crops and one held-out crop per class. A historical ViT-L/16 run reported 100% Top-1 on this small validation set. The independent training code has not been benchmarked with those weights. |
| Simulation | Three configurations each placed 15/15 parts at 1 m/s using the same sequence. These are paired simulations, not 45 independent physical trials. |

## CPU quick start

Run from the project root with Python 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt pytest
python scripts/demo.py
python recognition/wrist_data.py
python recognition/baseline.py --output runs/baseline.json
python scripts/sim_report.py docs/benchmarks/*hz.json
./scripts/test_offline.sh
```

The demo fits a synthetic point cloud and predicts a moving contact. The CPU baseline compares rotated gradient descriptors. It does not load DINOv3.

## Few-shot training

Use a local DINOv3 ViT Transformers checkpoint containing safetensors weights. The trainer freezes the backbone and adapts the query and value projections in the last two blocks. It evaluates the classifier alone and fused with global, foreground and local reference matches.

```bash
python -m pip install -r recognition/requirements.txt
BASE=/path/to/local/dinov3-vitl16
python recognition/train.py --base "$BASE" --rotate --output runs/wrist
python recognition/train.py --base "$BASE" --evaluate runs/wrist/adapter.pt --output runs/eval
python recognition/train.py --base "$BASE" --evaluate runs/wrist/adapter.pt \
  --image docs/media/part-16.jpg --output runs/query
```

The example query is a training image for checking the interface. The validation report uses only held-out images. Pretrained weights, device SDKs, site parameters, the physical control stack and the full simulation scene are excluded. See [attribution and licensing](NOTICE.md).
