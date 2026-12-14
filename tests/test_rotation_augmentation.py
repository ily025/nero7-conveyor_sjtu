import sys
from pathlib import Path

from PIL import Image, ImageDraw
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'recognition'))
from rotation_augmentation import ROTATION_DEGREES, add_rotations
from train_augmented import adaptation_limits


def test_rotation_copies_stay_in_training_and_preserve_original_bytes(tmp_path):
    originals = [
        dict(id='train', group='train-exposure', role='adapt', class_id='11', path='a.png'),
        dict(id='holdout', group='holdout-exposure', role='validation', class_id='11', path='b.png'),
        dict(id='unknown', group='unknown-exposure', role='unknown', class_id=None, path='c.png'),
    ]
    image = Image.new('RGB', (40, 28), '#47594a')
    ImageDraw.Draw(image).rectangle((4, 3, 17, 13), fill='#b7bcce')
    for row in originals:
        image.save(tmp_path / row['path'])
    original_bytes = {row['path']: (tmp_path / row['path']).read_bytes() for row in originals}
    snapshot = dict(samples=originals.copy(), config=dict(validation_mode='explicit'))

    add_rotations(snapshot, tmp_path)

    assert snapshot['samples'][:3] == originals
    variants = snapshot['samples'][3:]
    assert [row['rotation_deg'] for row in variants] == list(ROTATION_DEGREES)
    assert all(row['group'] == 'train-exposure' and row['role'] == 'adapt' for row in variants)
    assert len({(tmp_path / row['path']).read_bytes() for row in variants}) == 4
    assert all((tmp_path / path).read_bytes() == value for path, value in original_bytes.items())
    assert adaptation_limits(snapshot, lambda _: 1) == {'11': 5}

    variants[0]['group'] = 'holdout-exposure'
    with pytest.raises(ValueError, match='关联无效'):
        adaptation_limits(snapshot, lambda _: 1)


def test_split_must_be_resolved_before_generating_rotations(tmp_path):
    with pytest.raises(ValueError, match='先划分'):
        add_rotations({'config': {'validation_mode': 'auto'}}, tmp_path)
    assert not (tmp_path / 'rotations').exists()


def test_exact_duplicate_rotations_are_skipped(tmp_path):
    Image.new('RGB', (32, 32), '#47594a').save(tmp_path / 'flat.png')
    snapshot = dict(
        config=dict(validation_mode='explicit'),
        samples=[dict(id='flat', role='adapt', class_id='11', path='flat.png')],
    )

    add_rotations(snapshot, tmp_path)

    assert len(snapshot['samples']) == 2
    assert snapshot['augmentation']['generated_per_class'] == {'11': 1}
