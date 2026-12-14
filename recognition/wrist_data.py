"""Build a portable crop set from a train/<id>/ and validation/<id>/ capture."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import ZipFile, ZipInfo

import cv2
import numpy as np

from wrist_selection import candidates


DEFAULT_DATA = Path(__file__).resolve().parents[1] / "data/wrist16.zip"


def crop(frame, region=None):
    """Retain color and holes. Handle boundary parts missing a closed contour."""
    height, width = frame.shape[:2]
    parts = candidates(frame, 0, (0, 0, 1, 1)) if region is None else []
    if region is not None:
        # Manual square in a 120 x 68 preview. Use it only for annotated inputs.
        cx, cy, size = region
        radius = round(size * width / 240)
        cx, cy = round(cx * width / 120), round(cy * height / 68)
        x, y, u, v = cx-radius, cy-radius, cx+radius, cy+radius
    elif parts:
        x, y, u, v = max(parts, key=lambda part: part.area).crop
    else:
        small = cv2.resize(frame, (512, round(height * 512 / width)), interpolation=cv2.INTER_AREA)
        hue, sat, val = cv2.split(cv2.cvtColor(small, cv2.COLOR_BGR2HSV))
        mask = ((hue < 28) | (hue > 99) | (sat < 22)) & (val > 48)
        fg = cv2.morphologyEx(mask.astype('uint8'), cv2.MORPH_OPEN, np.ones((5, 5), 'uint8'))
        _, _, stats, centers = cv2.connectedComponentsWithStats(fg)
        x, y, u, v = 0, 0, width, height
        if len(stats) > 1:
            offset = centers[1:] / small.shape[1::-1] - (.5, .55)
            rank = stats[1:, 4] / (1 + 12 * (offset**2).sum(axis=1))
            a, b, w, h, _ = stats[1 + rank.argmax()]
            pad = .12 * max(w, h)
            x, y, u, v = np.rint(np.array([a-pad, b-pad, a+w+pad, b+h+pad]) * width / 512).astype(int)
    patch = frame[max(y, 0):min(v, height), max(x, 0):min(u, width)]
    h, w = patch.shape[:2]
    side = max(w, h)
    square = np.full((side, side, 3), 128, dtype=np.uint8)
    top, left = (side - h) // 2, (side - w) // 2
    square[top:top+h, left:left+w] = patch
    return cv2.resize(square, (224, 224), interpolation=cv2.INTER_AREA)


def prepare(source, output, regions=None):
    regions = regions or {}
    hashes = {}
    with ZipFile(source) as raw, ZipFile(output, 'x') as target:
        for path in sorted(raw.namelist()):
            if not re.fullmatch(r'(train|validation)/[0-9]+/[^/]+\.jpg', path):
                continue
            original = raw.read(path)
            frame = cv2.imdecode(np.frombuffer(original, np.uint8), cv2.IMREAD_COLOR)
            ok, buf = cv2.imencode('.jpg', crop(frame, regions.get(path)), [cv2.IMWRITE_JPEG_QUALITY, 91])
            if not ok:
                raise ValueError(path)
            hashes[path] = sha256(original).hexdigest()
            target.writestr(ZipInfo(path), buf.tobytes())
        target.writestr(ZipInfo('sources.json'), json.dumps(hashes, indent=2))
    return load(output)


def load(path=DEFAULT_DATA):
    records = {"train": [], "validation": []}
    seen, decoded = set(), set()
    with ZipFile(path) as archive:
        hashes = json.loads(archive.read('sources.json'))
        for name, digest in hashes.items():
            split, label, _ = name.split('/')
            blob = archive.read(name)
            if digest in seen or sha256(blob).digest() in decoded:
                raise ValueError(f"Duplicate photo: {name}")
            seen.add(digest)
            decoded.add(sha256(blob).digest())
            image = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
            if image is None or image.shape != (224, 224, 3):
                raise ValueError(name)
            records[split].append((name, label, cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
    if not records['train'] or {r[1] for r in records['train']} != {r[1] for r in records['validation']}:
        raise ValueError("Each class needs both train and validation samples")
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, help="Optional original ZIP (creates a new dataset)")
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--regions', type=Path, help="Optional hand-labelled crop regions")
    args = parser.parse_args()
    if args.source:
        args.data.parent.mkdir(parents=True, exist_ok=True)
    regions = json.loads(args.regions.read_text()) if args.regions else None
    data = prepare(args.source, args.data, regions) if args.source else load(args.data)
    for name, rows in data.items():
        print(name, len(rows), dict(Counter(label for _, label, _ in rows)))
