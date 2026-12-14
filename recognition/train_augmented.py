"""Validate the provenance of rotations in a sample manifest."""

from collections import Counter

from rotation_augmentation import ROTATION_DEGREES


def adaptation_limits(snapshot, original_limit):
    """Allow generated rows only for the four approved angles of an adapt original."""
    if snapshot['config']['validation_mode'] != 'explicit':
        raise ValueError('旋转扩容要求事先确定训练和留出原图')
    originals = {
        row['id']: row for row in snapshot['samples']
        if row['role'] == 'adapt' and 'rotation_deg' not in row
    }
    counts = Counter(row['class_id'] for row in originals.values())
    for category, count in counts.items():
        if count > original_limit(category):
            raise ValueError(f'类别 {category} 的适配原图超过 {original_limit(category)} 张')
    seen = set()
    for row in snapshot['samples']:
        if 'rotation_deg' not in row:
            continue
        source = originals.get(row.get('rotation_source_id'))
        angle = row['rotation_deg']
        key = (row.get('rotation_source_id'), angle)
        if (source is None or row['role'] != 'adapt' or row['class_id'] != source['class_id']
                or row.get('group') != (source.get('group') or source['id'])
                or angle not in ROTATION_DEGREES or key in seen):
            raise ValueError(f"旋转图与训练原图的关联无效 {row['id']}")
        seen.add(key)
        counts[row['class_id']] += 1
    return counts


