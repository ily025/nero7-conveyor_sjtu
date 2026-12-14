"""Rotation-aware nearest reference on grayscale gradients, CPU only."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from wrist_data import DEFAULT_DATA, load


def describe(rgb, angles):
    image = cv2.cvtColor(cv2.resize(rgb, (96, 96), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    vectors = []
    for angle in angles:
        matrix = cv2.getRotationMatrix2D((47.5, 47.5), angle, 1)
        rotated = cv2.warpAffine(image, matrix, (96, 96), borderValue=128)
        smooth = cv2.GaussianBlur(rotated, (5, 5), 1)
        dx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0)
        dy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
        hist = cv2.resize(cv2.magnitude(dx, dy), (16, 16), interpolation=cv2.INTER_AREA)
        feature = np.sqrt(hist).ravel()
        feature -= feature.mean()
        vectors.append(feature / max(np.linalg.norm(feature), 1e-8))
    return np.stack(vectors)


def run(data):
    reference = np.concatenate([describe(rgb, range(0, 360, 15)) for _, _, rgb in data["train"]])
    labels = [label for _, label, _ in data["train"]]
    output = []
    for path, label, rgb in data["validation"]:
        scores = (reference @ describe(rgb, [0])[0]).reshape(len(labels), -1).max(axis=1)
        best = {}
        for cls, score in zip(labels, scores):
            best[cls] = max(float(score), best.get(cls, -1.0))
        top = sorted(best, key=best.get, reverse=True)[:3]
        output.append(dict(image=path, expected=label, top3=top))
    return dict(method="gradient_cosine", train=len(labels), validation=len(output),
                top1=sum(row["expected"] == row["top3"][0] for row in output),
                top3=sum(row["expected"] in row["top3"] for row in output), predictions=output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    report = run(load(args.data))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(f"Top-1 {report['top1']}/{report['validation']}   Top-3 {report['top3']}/{report['validation']}")
