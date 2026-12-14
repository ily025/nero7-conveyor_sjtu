"""DINOv3 wrist classifier. Uses a local Transformers checkpoint, no device SDK."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from transformers import DINOv3ViTModel

from multiview import Encoder, PREPROCESSING, Reference, View, belt_foreground, score_features, top_three
from wrist_data import DEFAULT_DATA, load


class LoRALinear(nn.Module):
    """W x + alpha / rank * B A x. The initial residual is exactly zero."""
    def __init__(self, base, rank=4, alpha=8):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + self.scale * self.up(self.down(x))


class WristClassifier(nn.Module):
    def __init__(self, backbone, labels):
        super().__init__()
        self.labels = labels
        self.backbone = backbone.requires_grad_(False)
        for block in self.backbone.layer[-2:]:
            attn = block.attention
            attn.q_proj = LoRALinear(attn.q_proj)
            attn.v_proj = LoRALinear(attn.v_proj)
        self.head = nn.Linear(backbone.config.hidden_size, len(labels))

    def forward(self, images):
        return self.head(self.backbone(pixel_values=images).pooler_output)

    def adapter(self):
        return {key: value.detach().cpu() for key, value in self.named_parameters() if value.requires_grad}


def tensors(rows, labels, rotate):
    """Create variants from training exposures after the split."""
    mean = np.asarray(PREPROCESSING["mean"], dtype=np.float32)
    std = np.asarray(PREPROCESSING["std"], dtype=np.float32)
    for _, label, image in rows:
        for angle in ((0, -30, 30, -60, 60) if rotate else (0,)):
            rgb = image
            if angle:
                # Fit the full rotated image inside the input square.
                theta = math.radians(angle)
                scale = 1 / (abs(math.sin(theta)) + abs(math.cos(theta)))
                matrix = cv2.getRotationMatrix2D((111.5, 111.5), angle, scale)
                rgb = cv2.warpAffine(image, matrix, (224, 224), borderValue=(128, 128, 128))
            array = (rgb.astype(np.float32) / 255 - mean) / std
            yield torch.from_numpy(array.transpose(2, 0, 1).copy()), labels.index(label)


def fit(model, rows, args):
    examples = list(tensors(rows, model.labels, args.rotate))
    loader = torch.utils.data.DataLoader(examples, batch_size=args.batch_size, shuffle=True)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    model.train()
    for epoch in range(args.epochs):
        total = 0.0
        for images, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(images.to(args.device))
            loss = nn.functional.cross_entropy(logits, labels.to(args.device))
            loss.backward()
            optimizer.step()
            total += loss.item() * len(labels)
        print(f"epoch={epoch+1}  loss={total / len(examples):.4f}", flush=True)
    return len(examples)


def evaluate(model, records, device, image_path=None):
    """Compare the classifier alone with reference fusion on identical held-out images."""
    classes = [dict(id=label) for label in model.labels]
    names = {label: label for label in model.labels}
    encoder = Encoder(model.backbone, device, head=model.head, classes=classes)

    def encode(rgb):
        return encoder.encode(View(rgb, belt_foreground(rgb)), size=224)

    catalog = [Reference(label, label, encode(rgb)) for _, label, rgb in records["train"]]
    if image_path is not None:
        bgr = cv2.imread(str(image_path))
        if bgr is None:
            raise ValueError(f"Cannot decode {image_path}")
        h, w = bgr.shape[:2]
        edge = max(h, w)
        square = np.full((edge, edge, 3), 128, dtype=np.uint8)
        y, x = (edge-h)//2, (edge-w)//2
        square[y:y+h, x:x+w] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        query = encode(cv2.resize(square, (224, 224), interpolation=cv2.INTER_AREA))
        return dict(image=image_path.name, head=top_three(query.head, names),
                    fused=top_three(score_features(query, catalog, geometry=False), names))
    predictions = []
    for path, label, rgb in records["validation"]:
        query = encode(rgb)
        ranking = top_three(score_features(query, catalog, geometry=False), names)
        predictions.append(dict(image=path, expected=label, head=max(query.head, key=query.head.get),
                                fused=[entry['class_id'] for entry in ranking]))
    return dict(validation=len(predictions), head_top1=sum(r['expected'] == r['head'] for r in predictions),
                fused_top1=sum(r['expected'] == r['fused'][0] for r in predictions),
                fused_top3=sum(r['expected'] in r['fused'] for r in predictions), predictions=predictions)


def run(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    cv2.setNumThreads(1)
    records = load(args.data)
    labels = sorted({label for _, label, _ in records['train']}, key=int)
    digest = sha256(args.data.read_bytes()).hexdigest()
    backbone = DINOv3ViTModel.from_pretrained(args.base, local_files_only=True, use_safetensors=True)
    model = WristClassifier(backbone, labels).to(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.evaluate:
        saved = torch.load(args.evaluate, map_location="cpu", weights_only=True)
        if saved["labels"] != labels or saved["dataset_sha256"] != digest:
            raise ValueError("Adapter labels or dataset differ from this run")
        state = model.state_dict()
        if set(saved['adapter']) != set(model.adapter()):
            raise ValueError("Incompatible adapter keys")
        state.update(saved['adapter'])
        model.load_state_dict(state)
        training = saved['training']
    else:
        count = fit(model, records["train"], args)
        training = dict(epochs=args.epochs, learning_rate=args.lr, batch_size=args.batch_size,
                        seed=args.seed, rotate=args.rotate, inputs=count)
        torch.save(dict(adapter=model.adapter(), labels=labels, dataset_sha256=digest,
                        training=training), args.output / "adapter.pt")
    if args.image is not None:
        result = evaluate(model.eval(), records, args.device, args.image)
        (args.output / "prediction.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))
        return result
    report = dict(dataset_sha256=digest, train=len(records["train"]), classes=labels, training=training,
                  **evaluate(model.eval(), records, args.device))
    (args.output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print({k: report[k] for k in ("validation", "head_top1", "fused_top1", "fused_top3")})
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=.0005)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--rotate", action="store_true", help="Use five variants per training image")
    parser.add_argument("--evaluate", type=Path, help="Load adapter.pt and skip optimization")
    parser.add_argument("--image", type=Path, help="Classify one cropped workpiece with --evaluate")
    args = parser.parse_args()
    if args.image and not args.evaluate:
        parser.error("--image requires --evaluate")
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        parser.error("epochs, batch size and learning rate must be positive")
    run(args)
