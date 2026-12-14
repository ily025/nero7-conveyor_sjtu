"""Exercise the actual DINOv3 architecture without downloading weights."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
from transformers import DINOv3ViTConfig, DINOv3ViTModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "recognition"))
from train import LoRALinear, run
from wrist_data import DEFAULT_DATA


def test_initial_adapter_preserves_projection():
    projection = torch.nn.Linear(8, 8)
    adapter = LoRALinear(projection)
    x = torch.randn(2, 8)
    assert torch.equal(adapter(x), projection(x))
    assert not projection.weight.requires_grad


def test_finetune_and_reload(tmp_path):
    base = tmp_path / "base"
    config = DINOv3ViTConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                             intermediate_size=64, image_size=224, patch_size=16)
    DINOv3ViTModel(config).save_pretrained(base)
    data = tmp_path / "subset.zip"
    with ZipFile(DEFAULT_DATA) as src, ZipFile(data, "w") as out:
        all_hashes = json.loads(src.read("sources.json"))
        hashes = {}
        for split in ("train", "validation"):
            for label in ("1", "16"):
                path = next(p for p in all_hashes if p.startswith(f"{split}/{label}/"))
                hashes[path] = all_hashes[path]
                out.writestr(path, src.read(path))
        out.writestr("sources.json", json.dumps(hashes))

    args = SimpleNamespace(base=base, data=data, device="cpu", epochs=1, lr=0.001,
                           seed=42, batch_size=2, output=tmp_path, rotate=True, evaluate=None, image=None)
    first = run(args)
    assert first["training"]["inputs"] == 10
    assert first["validation"] == 2
    assert first["classes"] == ["1", "16"]
    args.evaluate = tmp_path / "adapter.pt"
    state = torch.load(args.evaluate, weights_only=True)["adapter"]
    assert any(t.count_nonzero() for key, t in state.items() if key.endswith("up.weight"))
    assert all("head." in k or ".up." in k or ".down." in k for k in state)
    assert first == run(args)

    args.image = tmp_path / "query.jpg"
    with ZipFile(data) as src:
        args.image.write_bytes(src.read(first["predictions"][0]["image"]))
    assert [r["class_id"] for r in run(args)["fused"]] == first["predictions"][0]["fused"]
