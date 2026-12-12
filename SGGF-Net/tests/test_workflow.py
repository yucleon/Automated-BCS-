import csv
import json

import numpy as np
from PIL import Image
import pytest
import torch

from sggf_net.cli import main
from sggf_net.data import ImageRecord, partition
from sggf_net.model import BCS_VALUES
from sggf_net.workflow import load_checkpoint


def _run(monkeypatch, *args):
    monkeypatch.setattr("sys.argv", ["sggf-net", *map(str, args)])
    assert main() == 0


def test_stratified_partition_matches_paper_holdout_counts():
    class_sizes = (279, 504, 582, 759, 1017, 552, 378)
    records = [
        ImageRecord(f"{label}_{index}.png", label, "", "", None)
        for label, size in enumerate(class_sizes)
        for index in range(size)
    ]
    result = partition(records, seed=42, test_fraction=0.2, val_fraction=0.2)
    held_out = [sum(row.split == "test" and row.label == index for row in result) for index in range(7)]
    assert held_out == [56, 101, 117, 152, 204, 111, 76]
    assert result == partition(records, seed=42, test_fraction=0.2, val_fraction=0.2)


def test_prepare_train_evaluate_and_predict(tmp_path, monkeypatch, capsys):
    torch.set_num_threads(1)
    manifest = tmp_path / "bcs.csv"
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("image", "bcs", "split", "mask"))
        for index, score in enumerate(BCS_VALUES):
            mask = np.zeros((80, 120), dtype=np.uint8)
            mask[29 - index:51 + index, 18:104] = 255
            mask_name = f"mask_{index}.png"
            Image.fromarray(mask).save(tmp_path / mask_name)
            for split in ("train", "val", "test"):
                image_name = f"{split}_{index}.png"
                image = np.full((80, 120, 3), 224, dtype=np.uint8)
                image[mask > 0] = (40 + 18 * index, 65, 80)
                Image.fromarray(image).save(tmp_path / image_name)
                writer.writerow((image_name, f"{score:.2f}", split, mask_name))

    prepared, trained, tested = (tmp_path / name for name in ("prepared", "trained", "tested"))
    config = tmp_path / "configuration.json"
    config.write_text(
        json.dumps({"epochs": 1, "batch_size": 7, "imagenet_pretrained": False}),
        encoding="utf-8",
    )
    _run(monkeypatch, "prepare", "--manifest", manifest, "--output", prepared)
    _run(monkeypatch, "train", "--data", prepared, "--output", trained, "--config", config, "--device", "cpu")
    checkpoint = trained / "best.pt"
    _run(monkeypatch, "evaluate", "--data", prepared, "--checkpoint", checkpoint,
         "--output", tested, "--device", "cpu")
    metrics = json.loads((tested / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["samples"] == len(BCS_VALUES)
    assert sum(map(sum, metrics["confusion_matrix"])) == len(BCS_VALUES)
    with np.load(prepared / "geometry.npz") as packed:
        train_features = packed["descriptors"][::3]
    model, orientation = load_checkpoint(checkpoint, torch.device("cpu"))
    assert orientation == "image_axis"
    np.testing.assert_allclose(model.geometry.descriptor_mean, train_features.mean(axis=0), atol=1e-7)

    prediction = tmp_path / "prediction.json"
    _run(monkeypatch, "predict", "--image", tmp_path / "test_0.png", "--mask",
         tmp_path / "mask_0.png", "--checkpoint", checkpoint, "--output", prediction, "--device", "cpu")
    result = json.loads(prediction.read_text(encoding="utf-8"))
    assert result["bcs"] in BCS_VALUES
    assert len(result["threshold_probabilities"]) == 6
    assert result["bcs"] == 2 + 0.25 * sum(value > 0.5 for value in result["threshold_probabilities"])

    latency = tmp_path / "latency.json"
    _run(monkeypatch, "benchmark", "--image", tmp_path / "test_0.png", "--mask",
         tmp_path / "mask_0.png", "--checkpoint", checkpoint, "--output", latency,
         "--device", "cpu", "--warmup", 0, "--repeats", 2)
    benchmark = json.loads(latency.read_text(encoding="utf-8"))
    assert benchmark["measurement_iterations"] == 2
    assert benchmark["mean_latency_ms"] > 0
    assert benchmark["prediction"]["bcs"] == result["bcs"]

    capsys.readouterr()
    with pytest.raises(SystemExit) as result:
        _run(monkeypatch, "predict", "--image", tmp_path / "test_0.png", "--checkpoint", checkpoint)
    assert result.value.code == 2
    assert "binary trunk mask or a trained segmentation checkpoint" in capsys.readouterr().err
