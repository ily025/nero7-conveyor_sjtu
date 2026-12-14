"""Generate planar rotations of training photos in a job-local snapshot."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import median

from PIL import Image, ImageOps


ROTATION_DEGREES = (-30, 30, -60, 60)
VARIANTS_PER_ORIGINAL = 1 + len(ROTATION_DEGREES)


def add_rotations(snapshot, directory, variants=VARIANTS_PER_ORIGINAL):
    """Expand the adapt rows, preserving original paths and capture groups."""
    if variants == 1:
        return
    if variants != VARIANTS_PER_ORIGINAL:
        raise ValueError('旋转扩容仅支持 1 张或 5 张（含原图）')
    if snapshot['config']['validation_mode'] != 'explicit':
        raise ValueError('请先划分原始训练与验证照片，再生成旋转图')
    rows = snapshot['samples']
    if any('rotation_deg' in row for row in rows):
        raise ValueError('本次训练快照已生成旋转图')
    validation_groups = {row.get('group') or row['id'] for row in rows if row['role'] != 'adapt'}
    training = [row for row in rows if row['role'] == 'adapt']
    if any((row.get('group') or row['id']) in validation_groups for row in training):
        raise ValueError('同一采集分组同时出现在训练与留出集')
    directory = Path(directory).resolve()
    digests = set()
    for row in rows:
        path = Path(row['path'])
        source = (directory / path).resolve()
        if path.is_absolute() or not source.is_relative_to(directory):
            raise ValueError('原图须位于训练任务快照目录中')
        with Image.open(source) as opened:
            image = ImageOps.exif_transpose(opened).convert('RGB')
        digests.add((image.size, sha256(image.tobytes()).digest()))
    rotation_dir = directory / 'rotations'
    rotation_dir.mkdir()
    generated = []
    for index, row in enumerate(training):
        with Image.open(directory / row['path']) as opened:
            image = ImageOps.exif_transpose(opened).convert('RGB')
        corners = [image.getpixel((x, y)) for x in (0, image.width - 1) for y in (0, image.height - 1)]
        fill = tuple(round(median(channel)) for channel in zip(*corners))
        for angle in ROTATION_DEGREES:
            target = rotation_dir / f'{index:04d}_{angle:+d}.png'
            rotated = image.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=fill)
            digest = (rotated.size, sha256(rotated.tobytes()).digest())
            if digest in digests:
                continue
            rotated.save(target)
            digests.add(digest)
            generated.append(dict(row, id=f"{row['id']}-rot{angle:+d}", path=target.relative_to(directory).as_posix(),
                                  group=row.get('group') or row['id'], rotation_deg=angle,
                                  rotation_source_id=row['id']))
    rows.extend(generated)
    snapshot['augmentation'] = {
        'variants_per_original': variants,
        'rotation_degrees': list(ROTATION_DEGREES),
        'originals_per_class': dict(Counter(row['class_id'] for row in training)),
        'generated_per_class': dict(Counter(row['class_id'] for row in generated)),
    }
