"""Keep duplicate captures and crops out of the validation split."""
from collections import Counter
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "recognition"))
from wrist_data import DEFAULT_DATA, load


def test_wrist16_counts_and_regions():
    data = load()
    boxes = json.loads((ROOT / "data/regions.json").read_text())
    for split, count in [("train", 10), ("validation", 1)]:
        assert Counter(label for _, label, _ in data[split]) == {str(i): count for i in range(1, 17)}
    assert set(boxes) == {p for rows in data.values() for p, _, _ in rows}
    for cx, cy, side in boxes.values():
        assert 0 <= cx < 120 and 0 <= cy < 68 and side > 0


def test_duplicate_source_is_rejected(tmp_path):
    path = tmp_path / "copy.zip"
    with ZipFile(DEFAULT_DATA) as reference, ZipFile(path, "w") as out:
        names = [next(p for p in reference.namelist() if p.startswith(split + "/1/"))
                 for split in ("train", "validation")]
        for name in names:
            out.writestr(name, reference.read(name))
        out.writestr("sources.json", json.dumps(dict.fromkeys(names, "shared")))
    with pytest.raises(ValueError, match="Duplicate photo"):
        load(path)
