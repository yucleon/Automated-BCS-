from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from sggf_net.geometry import measure_trunk
from sggf_net.metrics import score_predictions
from sggf_net.model import MODEL_VARIANTS, SGGFNet, coral_targets
from sggf_net.segmentation import TrunkSegmenter, prepare_trunk


def test_rectangle_matches_pixel_cell_width_and_descriptor_definitions():
    mask = np.zeros((100, 100), dtype=bool)
    mask[20:80, 35:55] = True
    geometry = measure_trunk(mask, (44.5, 10))
    width = 20 / 59
    np.testing.assert_allclose(geometry.profile, width, atol=1e-7)
    np.testing.assert_allclose(
        geometry.descriptors, [width] * 3 + [1, 1] + [0] * 6 + [1200 / 59**2],
        atol=1e-6,
    )
    assert geometry.measured_sections == 101
    assert geometry.orientation == "cranial_landmark"


def test_cranial_coordinates_change_the_order_of_asymmetric_profiles():
    raster = np.zeros((120, 200), dtype=np.uint8)
    points = np.array([[20, 42], [175, 30], [175, 90], [20, 78]])
    cv2.fillConvexPoly(raster, points, 1)
    mask = raster.astype(bool)
    first = measure_trunk(mask, (15, 60))
    last = measure_trunk(mask, (184, 60))
    assert first.descriptors[0] < first.descriptors[2]
    np.testing.assert_allclose(first.profile, last.profile[::-1], atol=1e-7)
    # Reversal maps [0.10, 0.35) to (0.65, 0.90].
    assert first.descriptors[0] == pytest.approx(last.profile[66:91].mean())


def test_degenerate_and_disconnected_silhouettes_fail_clearly():
    with pytest.raises(ValueError, match="fewer than"):
        measure_trunk(np.zeros((80, 80), dtype=bool))
    mask = np.zeros((80, 160), dtype=bool)
    mask[20:60, 10:150] = True
    mask[36:44, 35:125] = False
    with pytest.raises(ValueError, match="disjoint cross-sections"):
        measure_trunk(mask)
    clipped = np.zeros((100, 100), dtype=bool)
    clipped[20:80, :30] = True
    with pytest.raises(ValueError, match="disjoint cross-sections"):
        measure_trunk(clipped)


def test_roi_crops_the_same_mask_in_source_coordinates():
    image = np.full((80, 160, 3), (12, 30, 60), dtype=np.uint8)
    mask = np.zeros(image.shape[:2], dtype=bool)
    mask[25:55, 30:130] = True
    result = prepare_trunk(image, mask=mask, cranial_xy=(20, 40))
    assert result.bounding_box == (30, 25, 130, 55)
    assert result.roi.shape == (224, 224, 3)
    assert result.roi[0, 112].tolist() == [0, 0, 0]
    assert result.roi[112, 112].tolist() == [12, 30, 60]
    assert result.geometry.orientation == "cranial_landmark"


def test_trunk_selection_prioritizes_the_mask_associated_with_a_goat():
    masks = np.zeros((3, 64, 64), dtype=bool)
    masks[0, 2:40, 2:40] = True
    masks[1, 5:35, 5:35] = True
    masks[2, 45:60, 45:60] = True
    segmenter = TrunkSegmenter.__new__(TrunkSegmenter)
    segmenter.goat_class, segmenter.trunk_class = 0, 1
    selection = segmenter._select_trunk(masks, np.array([0, 1, 1]), np.array([0.8, 0.7, 0.9]))
    assert selection.matched_whole_goat
    assert selection.confidence == pytest.approx(0.7)
    assert np.array_equal(selection.mask, masks[1])
    with pytest.raises(ValueError, match="no nonempty trunk"):
        segmenter._select_trunk(masks[:1], np.array([0]), np.array([0.8]))


def test_yolo_mask_returns_to_source_coordinates():
    rgb = np.full((80, 160, 3), (12, 30, 60), dtype=np.uint8)
    masks = torch.zeros(2, 640, 640, dtype=torch.uint8)
    masks[0, 232:408, 100:540] = 1
    masks[1, 260:380, 120:520] = 1
    result = SimpleNamespace(
        boxes=SimpleNamespace(cls=torch.tensor([0, 1]), conf=torch.tensor([0.8, 0.7])),
        masks=SimpleNamespace(data=masks),
    )

    def predict_masks(**kwargs):
        assert kwargs["source"].shape == (640, 640, 3)
        assert kwargs["source"][320, 320].tolist() == [60, 30, 12]
        assert kwargs["retina_masks"] is True
        return [result]

    segmenter = TrunkSegmenter.__new__(TrunkSegmenter)
    segmenter.goat_class, segmenter.trunk_class = 0, 1
    segmenter.confidence, segmenter.iou, segmenter.device = 0.25, 0.70, "cpu"
    segmenter.model = SimpleNamespace(predict=predict_masks)
    prepared = prepare_trunk(rgb, segmenter=segmenter)
    assert prepared.bounding_box == (30, 25, 130, 55)
    assert prepared.mask_source == "yolo11n_seg"
    assert prepared.matched_whole_goat
    assert prepared.geometry.length_px == 399


def test_model_variants_and_ordinal_decoding():
    torch.set_num_threads(1)
    rgb = torch.zeros(2, 3, 224, 224)
    profile = torch.full((2, 101), 0.3)
    descriptors = torch.zeros(2, 12)
    labels = torch.tensor([0, 4])
    assert coral_targets(labels)[1].tolist() == [1, 1, 1, 1, 0, 0]
    for variant in MODEL_VARIANTS:
        model = SGGFNet(variant).eval()
        with torch.inference_mode():
            logits = model(rgb, profile, descriptors)
            assert logits.shape == (2, 6 if variant == "sggf" else 7)
            assert model.loss(logits, labels).isfinite()
        if variant == "sggf":
            assert torch.all(logits[:, :-1] >= logits[:, 1:])
            assert model.decode(torch.tensor([[2, 1, 0, -1, -2, -3]])).item() == 2


def test_metrics_use_bcs_units_and_all_seven_labels():
    reference = np.arange(7)
    predicted = np.array([0, 1, 1, 5, 4, 5, 6])
    result = score_predictions(reference, predicted)
    assert result["accuracy"] == pytest.approx(5 / 7)
    assert result["mae_bcs"] == pytest.approx(0.75 / 7)
    assert result["within_0_25_bcs"] == pytest.approx(6 / 7)
    assert result["absolute_error_counts"]["0.50"] == 1
    assert result["confusion_matrix"][3][5] == 1
    assert result["quadratic_weighted_kappa"] == pytest.approx(1 - 5 / 63)
