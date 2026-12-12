"""Image manifest, stratified partitioning, and prepared BCS datasets."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
import csv
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Sequence

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from .geometry import DESCRIPTOR_COUNT, PROFILE_SIZE
from .model import BCS_VALUES
from .segmentation import TrunkSegmenter, prepare_trunk, read_mask, read_rgb

SPLITS = ("train", "val", "test")
IMAGE_MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
IMAGE_STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
INDEX_COLUMNS = (
    "key", "image", "bcs", "split", "mask_source", "orientation",
    "measured_sections", "segmentation_confidence", "matched_whole_goat",
)


@dataclass(frozen=True)
class ImageRecord:
    image: str
    label: int
    split: str
    mask: str
    cranial_xy: tuple[float, float] | None


def read_manifest(path: Path) -> list[ImageRecord]:
    records: list[ImageRecord] = []
    seen: set[Path] = set()
    with path.open(newline="", encoding="utf-8-sig") as stream:
        table = csv.DictReader(stream)
        if not {"image", "bcs"}.issubset(table.fieldnames or ()):
            raise ValueError("The manifest must have image and bcs columns.")
        for line, row in enumerate(table, 2):
            try:
                image = row["image"].strip()
                if not image:
                    raise ValueError("Empty image path.")
                resolved = (path.parent / image).resolve()
                if resolved in seen:
                    raise ValueError(f"Image appears more than once: {image}")
                seen.add(resolved)
                label = BCS_VALUES.index(float(row["bcs"]))
                split = (row.get("split") or "").strip()
                if split and split not in SPLITS:
                    raise ValueError(f"Unknown split {split!r}. Use train, val, or test.")
                mask = (row.get("mask") or "").strip()
                x = (row.get("cranial_x") or "").strip()
                y = (row.get("cranial_y") or "").strip()
                if bool(x) != bool(y):
                    raise ValueError("Supply both cranial coordinates or leave both blank.")
                cranial = (float(x), float(y)) if x else None
                records.append(ImageRecord(image, label, split, mask, cranial))
            except (AttributeError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"{path.name}, row {line}: {exc} Valid BCS scores are 2.00 to 3.50 in 0.25 steps."
                ) from exc
    if not records:
        raise ValueError("The manifest contains no images.")
    return records


def partition(
    records: Sequence[ImageRecord], seed: int, test_fraction: float, val_fraction: float
) -> list[ImageRecord]:
    if seed < 0 or not 0 < test_fraction < 1 or not 0 < val_fraction < 1:
        raise ValueError("Use a nonnegative seed and split fractions in (0, 1).")
    has_split = [bool(record.split) for record in records]
    if any(has_split) and not all(has_split):
        raise ValueError("Provide splits for all images or leave the entire split column blank.")
    explicit = all(has_split)
    if explicit and not any(record.split == "train" for record in records):
        raise ValueError("The supplied partition has no training images.")
    if explicit and any(record.split == "val" for record in records):
        return list(records)

    rng = np.random.default_rng(seed)
    by_class: dict[int, list[int]] = defaultdict(list)
    result = list(records)
    for index, record in enumerate(records):
        if record.split in {"", "train"}:
            by_class[record.label].append(index)

    for label in sorted(by_class):
        group = rng.permutation(by_class[label])
        test_count = (
            min(math.ceil(test_fraction * len(group)), max(0, len(group) - 2))
            if not explicit else 0
        )
        development = group[test_count:]
        val_count = min(math.ceil(val_fraction * len(development)), len(development) - 1)
        for split, indices in (
            ("test", group[:test_count]),
            ("val", development[:val_count]),
            ("train", development[val_count:]),
        ):
            for index in indices:
                result[index] = replace(result[index], split=split)

    counts = Counter(record.split for record in result)
    if not counts["val"] or (not explicit and not counts["test"]):
        raise ValueError("Too few samples for stratified holdouts. Supply explicit splits.")
    return result


def prepare_dataset(
    manifest: Path,
    output: Path,
    *,
    segmenter: TrunkSegmenter | None,
    seed: int,
    test_fraction: float,
    val_fraction: float,
) -> dict[str, int]:
    records = partition(read_manifest(manifest), seed, test_fraction, val_fraction)
    if output.exists():
        raise FileExistsError(f"Prepared dataset already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    profiles: list[np.ndarray] = []
    descriptors: list[np.ndarray] = []
    with TemporaryDirectory(dir=output.parent, prefix=".prepare-") as work:
        stage = Path(work) / "dataset"
        (stage / "roi").mkdir(parents=True)
        with (stage / "index.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(INDEX_COLUMNS)
            for index, record in enumerate(records):
                try:
                    rgb = read_rgb(manifest.parent / record.image)
                    mask = (
                        read_mask(manifest.parent / record.mask, rgb.shape[:2])
                        if record.mask else None
                    )
                    trunk = prepare_trunk(
                        rgb, mask=mask, segmenter=segmenter, cranial_xy=record.cranial_xy
                    )
                except (OSError, ValueError, RuntimeError) as exc:
                    raise ValueError(f"Could not prepare {record.image}: {exc}") from exc
                key = f"{index:06d}"
                Image.fromarray(trunk.roi).save(stage / "roi" / f"{key}.png")
                geometry = trunk.geometry
                profiles.append(geometry.profile)
                descriptors.append(geometry.descriptors)
                writer.writerow(
                    (
                        key, record.image, f"{BCS_VALUES[record.label]:.2f}", record.split,
                        trunk.mask_source, geometry.orientation, geometry.measured_sections,
                        trunk.confidence, trunk.matched_whole_goat,
                    )
                )
        np.savez_compressed(
            stage / "geometry.npz", profile=np.stack(profiles), descriptors=np.stack(descriptors)
        )
        stage.rename(output)
    return dict(Counter(record.split for record in records))


def rgb_tensor(rgb: np.ndarray) -> torch.Tensor:
    channels = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float().div_(255)
    return (channels - IMAGE_MEAN) / IMAGE_STD


class PreparedDataset(Dataset):
    def __init__(self, root: Path, split: str) -> None:
        self.root = root
        with (root / "index.csv").open(encoding="utf-8", newline="") as stream:
            records = list(csv.DictReader(stream))
        rows = [index for index, record in enumerate(records) if record["split"] == split]
        if not rows:
            raise ValueError(f"The prepared dataset contains no {split} split.")
        with np.load(root / "geometry.npz", allow_pickle=False) as geometry:
            profiles, descriptors = geometry["profile"], geometry["descriptors"]
        if profiles.shape != (len(records), PROFILE_SIZE) or descriptors.shape != (
            len(records), DESCRIPTOR_COUNT
        ):
            raise ValueError("Prepared geometry dimensions do not match the index.")
        self.records = [records[index] for index in rows]
        self.profiles = np.ascontiguousarray(profiles[rows], dtype=np.float32)
        self.descriptors = np.ascontiguousarray(descriptors[rows], dtype=np.float32)
        self.labels = [BCS_VALUES.index(float(record["bcs"])) for record in self.records]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        key = self.records[index]["key"]
        rgb = read_rgb(self.root / "roi" / f"{key}.png")
        return (
            rgb_tensor(rgb),
            torch.from_numpy(self.profiles[index]),
            torch.from_numpy(self.descriptors[index]),
            self.labels[index],
        )
