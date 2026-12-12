"""PCA aligned trunk measurements in the segmentation coordinate system."""

from dataclasses import dataclass

import numpy as np
from scipy.signal import savgol_filter

PROFILE_SIZE = 101
DESCRIPTOR_COUNT = 12
EPSILON = 1e-8
REGIONS = (slice(10, 35), slice(35, 65), slice(65, 91))


@dataclass(frozen=True)
class Geometry:
    profile: np.ndarray
    descriptors: np.ndarray
    length_px: float
    measured_sections: int
    orientation: str


def _section_edges(
    mask: np.ndarray, point: np.ndarray, normal: np.ndarray
) -> tuple[float, float]:
    # Between successive pixel-cell boundaries, a midpoint identifies the
    # single pixel intersected by that part of the transverse line.
    height, width = mask.shape
    boundaries = [
        (np.arange(size + 1) - 0.5 - coordinate) / direction
        for size, coordinate, direction in zip((width, height), point, normal)
        if abs(direction) > 1e-12
    ]
    crossings = np.sort(np.concatenate(boundaries))
    crossings = crossings[np.r_[True, np.diff(crossings) > 1e-9]]
    centers = (crossings[:-1] + crossings[1:]) / 2
    xy = np.floor(point + centers[:, None] * normal + 0.5).astype(np.intp)
    x, y = xy.T
    inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    foreground = np.zeros(len(centers), dtype=bool)
    foreground[inside] = mask[y[inside], x[inside]]
    changes = np.flatnonzero(
        np.diff(foreground, prepend=False, append=False)
    )
    if len(changes) != 2:
        return np.nan, np.nan
    left, right = float(crossings[changes[0]]), float(crossings[changes[1]])
    endpoints = point + np.array([left, right])[:, None] * normal
    if (
        min(endpoints[:, 0]) <= -0.5 + 1e-8
        or max(endpoints[:, 0]) >= width - 0.5 - 1e-8
        or min(endpoints[:, 1]) <= -0.5 + 1e-8
        or max(endpoints[:, 1]) >= height - 0.5 - 1e-8
    ):
        return np.nan, np.nan
    return left, right


def _describe(edges: np.ndarray, area: int, length: float) -> tuple[np.ndarray, np.ndarray]:
    widths = edges[:, 1] - edges[:, 0]
    cranial, middle, caudal = (widths[region] for region in REGIONS)
    first, mid, last = (float(width.mean()) for width in (cranial, middle, caudal))

    # Edge offsets are already divided by L. Curvature with respect to s
    # therefore evaluates L * kappa directly.
    slope = savgol_filter(edges, 11, 3, deriv=1, delta=0.01, axis=0)
    second = savgol_filter(edges, 11, 3, deriv=2, delta=0.01, axis=0)
    curvature = np.abs(second) / (1 + slope**2) ** 1.5
    descriptors = np.array(
        [
            first,
            mid,
            last,
            first / (mid + EPSILON),
            last / (mid + EPSILON),
            1 - middle.min() / (mid + EPSILON),
            cranial.std() / (first + EPSILON),
            caudal.std() / (last + EPSILON),
            curvature[REGIONS[0]].mean(),
            curvature[REGIONS[2]].mean(),
            np.abs(edges[10:91].mean(axis=1)).mean(),
            area / length**2,
        ],
        dtype=np.float32,
    )
    return widths.astype(np.float32), descriptors


def measure_trunk(
    mask: np.ndarray, cranial_xy: tuple[float, float] | None = None
) -> Geometry:
    """Return 101 normalized widths and the paper's 12 ordered descriptors."""
    if mask.ndim != 2 or mask.dtype != np.bool_:
        raise ValueError("Trunk geometry requires a two-dimensional Boolean mask.")

    y, x = np.nonzero(mask)
    if len(x) < 10:
        raise ValueError("The trunk mask contains fewer than 10 foreground pixels.")
    xy = np.column_stack((x, y)).astype(np.float64)
    center = xy.mean(axis=0)
    offsets = xy - center
    values, axes = np.linalg.eigh(offsets.T @ offsets / len(xy))
    if values[0] <= EPSILON or values[1] / values[0] < 1.02:
        raise ValueError("The trunk mask has no stable longitudinal axis.")

    axis = axes[:, 1]
    if cranial_xy is None:
        axis *= np.sign(axis[np.argmax(np.abs(axis))])
        orientation = "image_axis"
    else:
        projection = (np.asarray(cranial_xy) - center) @ axis
        if not np.isfinite(projection) or abs(projection) < 1:
            raise ValueError("The cranial point must identify one end of the PCA axis.")
        if projection > 0:
            axis = -axis
        orientation = "cranial_landmark"

    axial = offsets @ axis
    low, high = float(axial.min()), float(axial.max())
    length = high - low
    normal = np.array([-axis[1], axis[0]])
    section_points = center + np.linspace(low, high, PROFILE_SIZE)[:, None] * axis
    edges = np.array([_section_edges(mask, point, normal) for point in section_points])

    available = np.isfinite(edges[:, 0])
    observed = np.flatnonzero(available)
    gaps = np.diff(np.r_[-1, observed, PROFILE_SIZE]) - 1
    if len(observed) < 91 or gaps.max() > 5:
        raise ValueError("The trunk mask has too many missing or disjoint cross-sections.")
    missing = np.flatnonzero(~available)
    for side in range(2):
        edges[missing, side] = np.interp(missing, observed, edges[observed, side])

    profile, descriptors = _describe(edges / length, len(xy), length)
    return Geometry(profile, descriptors, length, len(observed), orientation)
