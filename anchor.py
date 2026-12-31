import argparse
import csv
import math
import random
from pathlib import Path

import cv2
import torch
import torch.nn as nn
from PIL import Image

from evaluate_celebdv1 import roc_auc


POSTPROCESSING_METHODS = ("blur", "resize", "contrast", "saturation")


def _label_id(value: str, line_number: int) -> int:
    normalized = value.strip().casefold()
    if normalized in {"real", "0"}:
        return 0
    if normalized in {"fake", "1"}:
        return 1
    raise ValueError(
        f"Unknown label {value!r} in manifest row {line_number}; "
        "expected real/fake or 0/1."
    )


def _read_anchor_records(manifest_csv: Path):
    manifest_csv = manifest_csv.expanduser().resolve()
    required_columns = {"dataset", "split", "video_path", "label"}
    records = {0: {}, 1: {}}
    test_paths = set()

    with manifest_csv.open(newline="", encoding="utf-8-sig") as manifest_file:
        reader = csv.DictReader(manifest_file)
        if reader.fieldnames is None or not required_columns.issubset(
            reader.fieldnames
        ):
            raise ValueError(
                "Manifest must have columns: dataset, split, video_path, label"
            )

        rows = list(reader)
    for line_number, row in enumerate(rows, start=2):
        split = (row.get("split") or "").strip().casefold()
        raw_path = (row.get("video_path") or "").strip()
        if not raw_path:
            if (row.get("dataset") or "").strip() == "FF++" and split in {
                "train",
                "val",
            }:
                raise ValueError(f"Missing video_path in manifest row {line_number}")
            continue

        video_path = Path(raw_path).expanduser()
        if not video_path.is_absolute():
            video_path = manifest_csv.parent / video_path
        video_path = video_path.resolve()

        if split == "test":
            test_paths.add(video_path)
        if (row.get("dataset") or "").strip() != "FF++" or split not in {
            "train",
            "val",
        }:
            continue

        label = _label_id(row.get("label") or "", line_number)
        previous_label = next(
            (
                other_label
                for other_label, class_records in records.items()
                if video_path in class_records
            ),
            None,
        )
        if previous_label is not None and previous_label != label:
            raise ValueError(
                f"FF++ video appears with conflicting labels: {video_path}"
            )
        records[label][video_path] = label

    overlap = set(records[0]) | set(records[1])
    overlap &= test_paths
    if overlap:
        sample = next(iter(overlap))
        raise ValueError(
            "Anchor FF++ train/val videos overlap a test split; refusing leakage: "
            f"{sample}"
        )
    for video_path in set(records[0]) | set(records[1]):
        if not video_path.is_file():
            raise FileNotFoundError(f"FF++ anchor video not found: {video_path}")
    return records


def build_anchor_set(
    manifest_csv, n_per_class: int = 64, seed: int = 0, postproc_mix: float = 0.25
):
    if n_per_class < 1:
        raise ValueError("n_per_class must be at least 1")
    if not math.isfinite(postproc_mix) or not 0 <= postproc_mix <= 1:
        raise ValueError("postproc_mix must be between 0 and 1")

    import app
    from evaluate_celebdv1 import apply_postprocessing

    rng = random.Random(seed)
    records_by_class = _read_anchor_records(Path(manifest_csv))
    selected_records = []
    for label in (0, 1):
        paths = list(records_by_class[label])
        if len(paths) < n_per_class:
            raise ValueError(
                f"Need {n_per_class} FF++ train/val videos for "
                f"{'real' if label == 0 else 'fake'}, found {len(paths)}."
            )
        selected_records.extend(
            (path, label) for path in rng.sample(paths, n_per_class)
        )

    postprocessed_indices = set(
        rng.sample(
            range(len(selected_records)),
            round(len(selected_records) * postproc_mix),
        )
    )
    images = []
    labels = []
    for sample_index, (video_path, label) in enumerate(selected_records):
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise RuntimeError(f"Could not open FF++ anchor video: {video_path}")
        try:
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            if frame_count < 1:
                raise RuntimeError(
                    f"Could not determine frame count for FF++ video: {video_path}"
                )
            frame_index = rng.randrange(frame_count)
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            success, frame = capture.read()
            if not success:
                raise RuntimeError(
                    f"Could not read frame {frame_index} from {video_path}"
                )
        finally:
            capture.release()

        if sample_index in postprocessed_indices:
            method = rng.choice(POSTPROCESSING_METHODS)
            level = rng.choice((1, 2))
            frame = apply_postprocessing(frame, method, level)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = app.Image.fromarray(rgb_frame)
        with app.INFERENCE_LOCK:
            face_tensor = app.preprocess_face(image)
        if (
            face_tensor.ndim != 4
            or face_tensor.shape[0] != 1
            or face_tensor.shape[1] != 3
        ):
            raise ValueError(
                f"app.preprocess_face returned an invalid face tensor for {video_path}: "
                f"{tuple(face_tensor.shape)}"
            )
        images.append(face_tensor[0].detach().to(device="cpu", dtype=torch.float32))
        labels.append(label)

    return {
        "images": torch.stack(images),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def load_anchor(path, device):
    anchor = torch.load(Path(path), map_location=device, weights_only=True)
    if not isinstance(anchor, dict) or not {"images", "labels"}.issubset(anchor):
        raise ValueError("Anchor file must contain 'images' and 'labels' tensors.")
    images = anchor["images"]
    labels = anchor["labels"]
    if not isinstance(images, torch.Tensor) or not isinstance(labels, torch.Tensor):
        raise TypeError("Anchor images and labels must be tensors.")
    if images.ndim != 4 or labels.ndim != 1 or len(images) != len(labels):
        raise ValueError("Anchor tensors must have shapes [N,C,H,W] and [N].")
    return {
        "images": images.to(device=device, dtype=torch.float32),
        "labels": labels.to(device=device, dtype=torch.long),
    }


def compute_reference(model, anchor):
    model.eval()
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            if module.running_mean is None or module.running_var is None:
                raise RuntimeError(
                    "Reference inference requires BatchNorm running statistics."
                )
            module.track_running_stats = True
            module.eval()

    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = anchor["images"].device
    images = anchor["images"].to(device=device, dtype=torch.float32)
    labels = anchor["labels"].to(device=device, dtype=torch.long)
    logits_batches = []
    with torch.no_grad():
        for start in range(0, len(images), 32):
            output = model({"image": images[start : start + 32]})
            logits_batches.append(output["cls"])
    if not logits_batches:
        raise ValueError("Cannot compute a reference for an empty anchor set.")

    logits = torch.cat(logits_batches)
    probs = logits.softmax(dim=1)
    predicted_labels = probs.argmax(dim=1)
    auc = roc_auc(
        labels.detach().cpu().tolist(),
        probs[:, 1].detach().cpu().tolist(),
    )
    return {
        "logits": logits.detach().cpu(),
        "probs": probs.detach().cpu(),
        "predicted_labels": predicted_labels.detach().cpu(),
        "labels": labels.detach().cpu(),
        "auc": auc,
    }


def _save_tensor_dict(path, payload):
    output_path = Path(path).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output_path)
    print(f"Saved {output_path.resolve()}")


def main():
    parser = argparse.ArgumentParser(
        description="Build and inspect a source anchor set."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser = subparsers.add_parser(
        "build", help="Build an FF++ train/val anchor."
    )
    build_parser.add_argument("--manifest", type=Path, required=True)
    build_parser.add_argument("--out", type=Path, default=Path("anchor.pt"))
    build_parser.add_argument("--n-per-class", type=int, default=64)
    build_parser.add_argument("--seed", type=int, default=0)
    build_parser.add_argument("--postproc-mix", type=float, default=0.25)

    reference_parser = subparsers.add_parser(
        "ref", help="Compute source-mode logits/probabilities and anchor AUC."
    )
    reference_parser.add_argument("--anchor", type=Path, required=True)
    reference_parser.add_argument("--out", type=Path, default=Path("anchor_ref.pt"))

    args = parser.parse_args()
    import app

    if args.command == "build":
        anchor = build_anchor_set(
            args.manifest,
            n_per_class=args.n_per_class,
            seed=args.seed,
            postproc_mix=args.postproc_mix,
        )
        _save_tensor_dict(args.out, anchor)
        print(
            f"Built {len(anchor['labels'])} anchors: "
            f"real={(anchor['labels'] == 0).sum().item()}, "
            f"fake={(anchor['labels'] == 1).sum().item()}."
        )
    else:
        anchor = load_anchor(args.anchor, app.DEVICE)
        reference = compute_reference(app.detector, anchor)
        _save_tensor_dict(args.out, reference)
        print(f"Source-mode anchor AUC: {reference['auc']}")


if __name__ == "__main__":
    main()
