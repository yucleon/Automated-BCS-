"""Command line entry points for segmentation, BCS training and inference."""

import argparse
import json
from pathlib import Path
import time

import torch

from .data import prepare_dataset, read_manifest
from .model import MODEL_VARIANTS
from .segmentation import TrunkSegmenter, prepare_trunk, read_mask, read_rgb
from .workflow import (
    evaluate,
    load_checkpoint,
    predict,
    resolve_device,
    train,
    training_config,
    write_json,
)


def _positive(value: str) -> int:
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("Value must be a positive integer.")
    return result


def _add_segmenter_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--seg-weights", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--goat-class", type=int, default=0)
    parser.add_argument("--trunk-class", type=int, default=1)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.70)


def _segmenter(args: argparse.Namespace) -> TrunkSegmenter | None:
    if args.seg_weights is None:
        return None
    return TrunkSegmenter(
        args.seg_weights,
        device=args.device,
        goat_class=args.goat_class,
        trunk_class=args.trunk_class,
        confidence=args.confidence,
        iou=args.iou,
    )


def _prepare(args: argparse.Namespace) -> dict:
    counts = prepare_dataset(
        args.manifest,
        args.output,
        segmenter=_segmenter(args),
        seed=args.seed,
        test_fraction=args.test_fraction,
        val_fraction=args.val_fraction,
    )
    return {"dataset": str(args.output), "split_counts": counts}


def _train(args: argparse.Namespace) -> dict:
    return train(
        args.data, args.output, args.variant,
        training_config(args.config), resolve_device(args.device),
    )


def _yolo_model(source: str):
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Install the segmentation extra to use YOLO11n-seg.") from exc
    model = YOLO(source)
    if model.task != "segment":
        raise ValueError("YOLO11n-seg requires a segmentation model.")
    return model


def _segmentation_device(requested: str) -> str:
    device = resolve_device(requested)
    return str(device.index or 0) if device.type == "cuda" else str(device)


def _train_segmenter(args: argparse.Namespace) -> dict:
    if not args.dataset.is_file():
        raise FileNotFoundError(f"Segmentation dataset YAML does not exist: {args.dataset}")
    if args.output.exists():
        raise FileExistsError(f"Segmentation output already exists: {args.output}")
    model = _yolo_model(args.initial_weights)
    from yaml import safe_load

    specification = safe_load(args.dataset.read_text(encoding="utf-8-sig"))
    names = specification.get("names") if isinstance(specification, dict) else None
    if not isinstance(names, (list, dict)) or len(names) != 2:
        raise ValueError("The dataset YAML must define both whole-goat and trunk classes.")
    result = model.train(
        data=str(args.dataset.resolve()),
        imgsz=640,
        epochs=args.epochs,
        batch=args.batch_size,
        device=_segmentation_device(args.device),
        project=str(args.output.resolve().parent),
        name=args.output.name,
        exist_ok=False,
        workers=args.workers,
        seed=args.seed,
        deterministic=True,
        plots=True,
    )
    best = Path(result.save_dir) / "weights" / "best.pt"
    if not best.is_file():
        raise RuntimeError(f"Segmentation training did not produce {best}.")
    return {"run_directory": str(result.save_dir), "best_checkpoint": str(best)}


def _evaluate_segmenter(args: argparse.Namespace) -> dict:
    for path in (args.dataset, args.seg_weights):
        if not path.is_file():
            raise FileNotFoundError(f"File does not exist: {path}")
    model = _yolo_model(str(args.seg_weights))
    metrics = model.val(
        data=str(args.dataset.resolve()),
        split=args.split,
        imgsz=640,
        batch=args.batch_size,
        workers=args.workers,
        device=_segmentation_device(args.device),
        plots=False,
    ).seg
    return {
        "split": args.split,
        "mask_mean_precision": float(metrics.mp),
        "mask_mean_recall": float(metrics.mr),
        "mask_map50": float(metrics.map50),
        "mask_map50_95": float(metrics.map),
    }


def _evaluate(args: argparse.Namespace) -> dict:
    return evaluate(
        args.data, args.checkpoint, args.split, args.output,
        resolve_device(args.device), args.batch_size,
    )


def _predict(args: argparse.Namespace) -> dict:
    device = resolve_device(args.device)
    rgb = read_rgb(args.image)
    mask = read_mask(args.mask, rgb.shape[:2]) if args.mask else None
    trunk = prepare_trunk(
        rgb, mask=mask, segmenter=_segmenter(args), cranial_xy=args.cranial_xy
    )
    model, orientation = load_checkpoint(args.checkpoint, device)
    result = predict(model, trunk, orientation, device)
    result["image"] = args.image.name
    return result


def _benchmark(args: argparse.Namespace) -> dict:
    device = resolve_device(args.device)
    rgb = read_rgb(args.image)
    mask = read_mask(args.mask, rgb.shape[:2]) if args.mask else None
    segmenter = _segmenter(args)
    model, orientation = load_checkpoint(args.checkpoint, device)

    def complete_pipeline() -> dict:
        trunk = prepare_trunk(rgb, mask=mask, segmenter=segmenter, cranial_xy=args.cranial_xy)
        return predict(model, trunk, orientation, device)

    for _ in range(args.warmup):
        complete_pipeline()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    for _ in range(args.repeats):
        result = complete_pipeline()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    return {
        "image": args.image.name,
        "device": str(device),
        "warmup_iterations": args.warmup,
        "measurement_iterations": args.repeats,
        "includes_segmentation": mask is None,
        "includes_geometry_and_roi": True,
        "includes_bcs_model": True,
        "mean_latency_ms": elapsed * 1000 / args.repeats,
        "images_per_second": args.repeats / elapsed,
        "prediction": result,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sggf-net",
        description="Train and run segmentation-guided dairy-goat BCS estimation.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    prepare_parser = commands.add_parser("prepare", help="Prepare trunk inputs and geometry.")
    prepare_parser.add_argument("--manifest", type=Path, required=True)
    prepare_parser.add_argument("--output", type=Path, required=True)
    prepare_parser.add_argument("--seed", type=int, default=42)
    prepare_parser.add_argument("--test-fraction", type=float, default=0.2)
    prepare_parser.add_argument("--val-fraction", type=float, default=0.2)
    _add_segmenter_arguments(prepare_parser)
    prepare_parser.set_defaults(action=_prepare)

    train_parser = commands.add_parser("train", help="Fit one SGGF-Net model variant.")
    train_parser.add_argument("--data", type=Path, required=True)
    train_parser.add_argument("--output", type=Path, required=True)
    train_parser.add_argument("--variant", choices=MODEL_VARIANTS, default="sggf")
    train_parser.add_argument("--config", type=Path)
    train_parser.add_argument("--device", default="auto")
    train_parser.set_defaults(action=_train)

    segment_parser = commands.add_parser(
        "train-seg", help="Train the two-class YOLO11n-seg trunk-localization stage."
    )
    segment_parser.add_argument("--dataset", type=Path, required=True)
    segment_parser.add_argument("--initial-weights", default="yolo11n-seg.pt")
    segment_parser.add_argument("--output", type=Path, required=True)
    segment_parser.add_argument("--epochs", type=_positive, default=200)
    segment_parser.add_argument("--batch-size", type=_positive, default=16)
    segment_parser.add_argument("--workers", type=int, default=0)
    segment_parser.add_argument("--seed", type=int, default=42)
    segment_parser.add_argument("--device", default="auto")
    segment_parser.set_defaults(action=_train_segmenter)

    segmentation_eval = commands.add_parser(
        "evaluate-seg", help="Compute mask precision, recall, and mAP."
    )
    segmentation_eval.add_argument("--dataset", type=Path, required=True)
    segmentation_eval.add_argument("--seg-weights", type=Path, required=True)
    segmentation_eval.add_argument("--split", choices=("val", "test"), default="test")
    segmentation_eval.add_argument("--batch-size", type=_positive, default=16)
    segmentation_eval.add_argument("--workers", type=int, default=0)
    segmentation_eval.add_argument("--device", default="auto")
    segmentation_eval.set_defaults(action=_evaluate_segmenter)

    evaluation_parser = commands.add_parser("evaluate", help="Evaluate a held-out split.")
    evaluation_parser.add_argument("--data", type=Path, required=True)
    evaluation_parser.add_argument("--checkpoint", type=Path, required=True)
    evaluation_parser.add_argument("--split", choices=("val", "test"), default="test")
    evaluation_parser.add_argument("--output", type=Path, required=True)
    evaluation_parser.add_argument("--batch-size", type=_positive, default=32)
    evaluation_parser.add_argument("--device", default="auto")
    evaluation_parser.set_defaults(action=_evaluate)

    for name, action in (("predict", _predict), ("benchmark", _benchmark)):
        command = commands.add_parser(name, help={
            "predict": "Score one image with a trained checkpoint.",
            "benchmark": "Measure complete-pipeline latency on one image.",
        }[name])
        command.add_argument("--checkpoint", type=Path, required=True)
        command.add_argument("--image", type=Path, required=True)
        command.add_argument("--mask", type=Path)
        command.add_argument("--cranial-xy", nargs=2, type=float, metavar=("X", "Y"))
        command.add_argument("--output", type=Path)
        _add_segmenter_arguments(command)
        if name == "benchmark":
            command.add_argument("--warmup", type=int, default=10)
            command.add_argument("--repeats", type=_positive, default=100)
        command.set_defaults(action=action)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        output = args.output if args.command in {"predict", "benchmark"} else None
        if output is not None and output.exists():
            raise FileExistsError(f"Output already exists: {output}")
        if getattr(args, "workers", 0) < 0 or getattr(args, "warmup", 0) < 0:
            raise ValueError("--workers and --warmup must be nonnegative.")
        result = args.action(args)
        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            write_json(output, result)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    return 0
