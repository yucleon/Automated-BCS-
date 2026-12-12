"""YOLO11n-seg adapter and paired trunk-mask/RGB preprocessing."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from .geometry import Geometry, measure_trunk

SEGMENTATION_SIZE = 640
ROI_SIZE = 224
BACKGROUND = 0


@dataclass(frozen=True)
class Letterbox:
    height: int
    width: int
    size: int

    @property
    def resized(self) -> tuple[int, int]:
        scale = self.size / max(self.height, self.width)
        return max(1, round(self.width * scale)), max(1, round(self.height * scale))

    @property
    def origin(self) -> tuple[int, int]:
        width, height = self.resized
        return (self.size - width) // 2, (self.size - height) // 2

    @property
    def content(self) -> tuple[slice, slice]:
        width, height = self.resized
        x, y = self.origin
        return slice(y, y + height), slice(x, x + width)

    def apply(self, array: np.ndarray, fill: int, interpolation: int) -> np.ndarray:
        result = np.full((self.size, self.size, *array.shape[2:]), fill, dtype=array.dtype)
        result[self.content] = cv2.resize(array, self.resized, interpolation=interpolation)
        return result

    def map_point(self, point: tuple[float, float]) -> tuple[float, float]:
        x, y = point
        if not (0 <= x < self.width and 0 <= y < self.height):
            raise ValueError("The cranial point must lie inside the source image.")
        width, height = self.resized
        left, top = self.origin
        return (
            (x + 0.5) * width / self.width + left - 0.5,
            (y + 0.5) * height / self.height + top - 0.5,
        )


@dataclass(frozen=True)
class TrunkDetection:
    mask: np.ndarray
    confidence: float
    matched_whole_goat: bool


@dataclass(frozen=True)
class PreparedTrunk:
    roi: np.ndarray
    geometry: Geometry
    bounding_box: tuple[int, int, int, int]
    mask_source: str
    confidence: float | None
    matched_whole_goat: bool | None


def read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def read_mask(path: Path, shape: tuple[int, int]) -> np.ndarray:
    with Image.open(path) as image:
        if image.mode in {"RGB", "RGBA", "P"}:
            rgb = np.asarray(image.convert("RGB"))
            if np.any(rgb != rgb[:, :, :1]):
                raise ValueError(f"Mask pixels must be grayscale in {path}.")
            values = rgb[:, :, 0]
        else:
            values = np.asarray(image)
    if values.shape != shape:
        raise ValueError(f"Mask dimensions must match the source image in {path}.")
    if not np.isin(np.unique(values), (0, 1, 255)).all():
        raise ValueError(f"Binary mask values must be 0, 1, or 255 in {path}.")
    return values != 0


class TrunkSegmenter:
    def __init__(
        self,
        weights: Path,
        *,
        device: str,
        goat_class: int = 0,
        trunk_class: int = 1,
        confidence: float = 0.25,
        iou: float = 0.70,
    ) -> None:
        if not weights.is_file():
            raise FileNotFoundError(f"Segmentation checkpoint does not exist: {weights}")
        if {goat_class, trunk_class} != {0, 1}:
            raise ValueError("Use distinct class IDs 0 and 1 for the whole goat and trunk.")
        if not (0 < confidence <= 1 and 0 < iou <= 1):
            raise ValueError("Segmentation confidence and IoU must be in (0, 1].")
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("Install the segmentation extra to use YOLO11n-seg.") from exc

        self.model = YOLO(str(weights))
        if self.model.task != "segment" or set(self.model.names) != {0, 1}:
            raise ValueError("Use a two-class segmentation checkpoint trained on whole goats and trunks.")
        if device == "auto":
            device = "0" if torch.cuda.is_available() else "cpu"
        if device == "cuda":
            device = "0"
        self.device = device.removeprefix("cuda:")
        self.goat_class = goat_class
        self.trunk_class = trunk_class
        self.confidence = confidence
        self.iou = iou

    def segment(self, rgb: np.ndarray) -> TrunkDetection:
        result = self.model.predict(
            source=cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
            imgsz=SEGMENTATION_SIZE,
            rect=False,
            retina_masks=True,
            conf=self.confidence,
            iou=self.iou,
            device=self.device,
            verbose=False,
        )[0]
        if result.masks is None or result.boxes is None:
            raise ValueError("YOLO11n-seg found no trunk mask.")
        masks = result.masks.data.cpu().numpy() > 0
        classes = result.boxes.cls.cpu().numpy().astype(int)
        scores = result.boxes.conf.cpu().numpy()
        if masks.shape[1:] != rgb.shape[:2]:
            raise RuntimeError("YOLO mask coordinates do not match the 640-pixel input.")
        return self._select_trunk(masks, classes, scores)

    def _select_trunk(
        self, masks: np.ndarray, classes: np.ndarray, scores: np.ndarray
    ) -> TrunkDetection:
        goats = masks[classes == self.goat_class]
        candidates = []
        for index in np.flatnonzero(classes == self.trunk_class):
            mask = masks[index]
            area = np.count_nonzero(mask)
            if area:
                matched = any(np.count_nonzero(mask & goat) / area >= 0.5 for goat in goats)
                candidates.append(TrunkDetection(mask, float(scores[index]), matched))
        if not candidates:
            raise ValueError("YOLO11n-seg found no nonempty trunk mask.")
        return max(candidates, key=lambda item: (item.matched_whole_goat, item.confidence))


def prepare_trunk(
    rgb: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    segmenter: TrunkSegmenter | None = None,
    cranial_xy: tuple[float, float] | None = None,
) -> PreparedTrunk:
    """Build both model inputs from the same trunk instance."""
    height, width = rgb.shape[:2]
    frame = Letterbox(height, width, SEGMENTATION_SIZE)
    if mask is None:
        if segmenter is None:
            raise ValueError("Supply a binary trunk mask or a trained segmentation checkpoint.")
        detection = segmenter.segment(frame.apply(rgb, 114, cv2.INTER_LINEAR))
        body = detection.mask[frame.content]
        mask_640 = np.zeros_like(detection.mask)
        mask_640[frame.content] = body
        mask = cv2.resize(
            body.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST_EXACT
        ).astype(bool)
        source = "yolo11n_seg"
        confidence = detection.confidence
        matched = detection.matched_whole_goat
    else:
        if mask.shape != (height, width) or mask.dtype != np.bool_:
            raise ValueError("The binary trunk mask must match the source image dimensions.")
        mask_640 = frame.apply(
            mask.astype(np.uint8), 0, cv2.INTER_NEAREST_EXACT
        ).astype(bool)
        source, confidence, matched = "provided_mask", None, None

    y, x = np.nonzero(mask)
    if not len(x):
        raise ValueError("The trunk mask is empty in the source image.")
    x0, x1, y0, y1 = int(x.min()), int(x.max()) + 1, int(y.min()), int(y.max()) + 1
    crop = np.where(
        mask[y0:y1, x0:x1, None], rgb[y0:y1, x0:x1], BACKGROUND
    )
    roi = Letterbox(y1 - y0, x1 - x0, ROI_SIZE).apply(crop, BACKGROUND, cv2.INTER_LINEAR)
    landmark = frame.map_point(cranial_xy) if cranial_xy is not None else None
    geometry = measure_trunk(mask_640, landmark)
    return PreparedTrunk(roi, geometry, (x0, y0, x1, y1), source, confidence, matched)
