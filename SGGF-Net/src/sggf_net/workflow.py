"""Training, checkpoint loading, and BCS evaluation."""

import csv
from importlib.resources import files
import json
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import PreparedDataset, rgb_tensor
from .metrics import score_predictions
from .model import BCS_VALUES, SGGFNet
from .segmentation import PreparedTrunk

CHECKPOINT_VERSION = 1


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable in this PyTorch installation.")
    return device


def write_json(path: Path, payload: dict | list) -> None:
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def training_config(path: Path | None) -> dict:
    config = json.loads(files("sggf_net").joinpath("training.json").read_text(encoding="utf-8"))
    if path is not None:
        supplied = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(supplied, dict) or not supplied.keys() <= config.keys():
            raise ValueError("The training configuration must contain only documented settings.")
        config.update(supplied)
    for name, minimum in (("epochs", 1), ("batch_size", 1), ("workers", 0), ("seed", 0)):
        if type(config[name]) is not int or config[name] < minimum:
            raise ValueError(f"{name} must be an integer greater than or equal to {minimum}.")
    for name, minimum in (("learning_rate", 1e-12), ("weight_decay", 0)):
        value = config[name]
        if type(value) not in (int, float) or not math.isfinite(value) or value < minimum:
            raise ValueError(f"{name} must be a finite number greater than or equal to {minimum}.")
    if not isinstance(config["imagenet_pretrained"], bool):
        raise ValueError("imagenet_pretrained must be a JSON boolean.")
    return config


def _collect_predictions(
    model: SGGFNet, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    reference, predicted = [], []
    model.eval()
    with torch.inference_mode():
        for rgb, profile, descriptors, labels in loader:
            logits = model(rgb.to(device), profile.to(device), descriptors.to(device))
            reference.append(labels.numpy())
            predicted.append(model.decode(logits).cpu().numpy())
    return np.concatenate(reference), np.concatenate(predicted)


def _check_orientation(data: PreparedDataset, expected: str) -> None:
    if expected != "mixed" and any(record["orientation"] != expected for record in data.records):
        raise ValueError(f"The checkpoint expects {expected} orientation for every image.")


def train(
    data: Path,
    output: Path,
    variant: str,
    config: dict,
    device: torch.device,
) -> dict:
    if output.exists():
        raise FileExistsError(f"Training output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    random.seed(config["seed"])
    np.random.seed(config["seed"] % (2**32))
    torch.manual_seed(config["seed"])
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    fit = PreparedDataset(data, "train")
    validation = PreparedDataset(data, "val")
    orientations = {record["orientation"] for record in fit.records}
    orientation = next(iter(orientations)) if len(orientations) == 1 else "mixed"
    _check_orientation(validation, orientation)
    loader_options = {"batch_size": config["batch_size"], "num_workers": config["workers"]}
    train_loader = DataLoader(fit, shuffle=True, **loader_options)
    val_loader = DataLoader(validation, **loader_options)

    model = SGGFNet(variant, pretrained=config["imagenet_pretrained"])
    if model.geometry is not None:
        features = torch.from_numpy(fit.descriptors)
        scale = features.std(dim=0, unbiased=False)
        model.geometry.descriptor_mean.copy_(features.mean(dim=0))
        model.geometry.descriptor_scale.copy_(torch.where(scale > 1e-6, scale, 1.0))
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])

    history, best = [], None
    best_key = (math.inf, 0.0)
    with TemporaryDirectory(dir=output.parent, prefix=".train-") as work:
        stage = Path(work) / "run"
        stage.mkdir()
        for epoch in range(1, config["epochs"] + 1):
            model.train()
            total_loss = 0.0
            for rgb, profile, descriptors, labels in train_loader:
                optimizer.zero_grad(set_to_none=True)
                logits = model(rgb.to(device), profile.to(device), descriptors.to(device))
                loss = model.loss(logits, labels.to(device))
                loss.backward()
                optimizer.step()
                total_loss += loss.detach().item() * len(labels)
            metrics = score_predictions(*_collect_predictions(model, val_loader, device))
            summary = {
                "epoch": epoch,
                "learning_rate": scheduler.get_last_lr()[0],
                "train_loss": total_loss / len(fit),
                "val_mae_bcs": metrics["mae_bcs"],
                "val_macro_f1": metrics["macro_f1"],
                "val_accuracy": metrics["accuracy"],
            }
            history.append(summary)
            print(json.dumps(summary, allow_nan=False), flush=True)
            key = (metrics["mae_bcs"], -metrics["macro_f1"])
            if key < best_key:
                best_key, best = key, summary
                torch.save(
                    {
                        "format_version": CHECKPOINT_VERSION,
                        "model_variant": variant,
                        "orientation": orientation,
                        "bcs_values": list(BCS_VALUES),
                        "epoch": epoch,
                        "config": config,
                        "model_state": model.state_dict(),
                    },
                    stage / "best.pt",
                )
            scheduler.step()
        write_json(stage / "history.json", history)
        write_json(stage / "training_config.json", config)
        stage.rename(output)
    return {"checkpoint": str(output / "best.pt"), "model_variant": variant, "best": best}


def load_checkpoint(path: Path, device: torch.device) -> tuple[SGGFNet, str]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (
        not isinstance(checkpoint, dict)
        or checkpoint.get("format_version") != CHECKPOINT_VERSION
        or checkpoint.get("bcs_values") != list(BCS_VALUES)
    ):
        raise ValueError("Use a compatible seven-score checkpoint from sggf-net train.")
    model = SGGFNet(checkpoint["model_variant"])
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device).eval(), checkpoint["orientation"]


def evaluate(
    data: Path,
    checkpoint: Path,
    split: str,
    output: Path,
    device: torch.device,
    batch_size: int,
) -> dict:
    if output.exists():
        raise FileExistsError(f"Evaluation output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    model, orientation = load_checkpoint(checkpoint, device)
    dataset = PreparedDataset(data, split)
    _check_orientation(dataset, orientation)
    reference, predicted = _collect_predictions(
        model, DataLoader(dataset, batch_size=batch_size), device
    )
    metrics = score_predictions(reference, predicted)
    with TemporaryDirectory(dir=output.parent, prefix=".evaluate-") as work:
        stage = Path(work) / "evaluation"
        stage.mkdir()
        write_json(stage / "metrics.json", metrics)
        with (stage / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("image", "reference_bcs", "predicted_bcs", "absolute_error_bcs"))
            for record, ref, pred in zip(dataset.records, reference, predicted):
                truth, score = BCS_VALUES[ref], BCS_VALUES[pred]
                writer.writerow((record["image"], f"{truth:.2f}", f"{score:.2f}", f"{abs(truth - score):.2f}"))
        stage.rename(output)
    return metrics


@torch.inference_mode()
def predict(
    model: SGGFNet, trunk: PreparedTrunk, orientation: str, device: torch.device
) -> dict:
    geometry = trunk.geometry
    if orientation not in {"mixed", geometry.orientation}:
        raise ValueError(f"The checkpoint expects {orientation} orientation.")
    logits = model(
        rgb_tensor(trunk.roi)[None].to(device),
        torch.from_numpy(geometry.profile)[None].to(device),
        torch.from_numpy(geometry.descriptors)[None].to(device),
    )
    index = int(model.decode(logits).item())
    result = {
        "class_index": index,
        "bcs": BCS_VALUES[index],
        "mask_source": trunk.mask_source,
        "segmentation_confidence": trunk.confidence,
        "matched_whole_goat": trunk.matched_whole_goat,
        "trunk_box_xyxy": trunk.bounding_box,
        "orientation": geometry.orientation,
        "measured_sections": geometry.measured_sections,
    }
    if model.ordinal:
        result["threshold_scores"] = BCS_VALUES[:-1]
        result["threshold_probabilities"] = logits[0].sigmoid().tolist()
    else:
        result["class_probabilities"] = logits[0].softmax(dim=0).tolist()
    return result
