import argparse
import csv
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import cv2
import numpy as np


CATEGORY_LABELS = {
    "Celeb-real": 0,
    "YouTube-real": 0,
    "Celeb-synthesis": 1,
}
LABEL_NAMES = {0: "real", 1: "fake"}
UNCERTAINTY_THRESHOLD = 0.60


@dataclass(frozen=True)
class VideoRecord:
    path: Path
    label: int
    dataset: str = "Celeb-DF-v1"


@dataclass(frozen=True)
class FrameSample:
    video_path: str
    label: int
    frame_index: int
    face_tensor: object


def read_test_videos(dataset_root: Path) -> list[VideoRecord]:
    dataset_root = dataset_root.resolve()
    list_path = dataset_root / "List_of_testing_videos.txt"
    if not list_path.is_file():
        raise FileNotFoundError(
            f"Missing official Celeb-DF test list: {list_path}. "
            "Point to the extracted Celeb-DF directory."
        )

    records = []
    missing = []
    seen = set()
    for line_number, line in enumerate(
        list_path.read_text(encoding="utf-8-sig").splitlines(), start=1
    ):
        entry = line.strip()
        if not entry or entry.startswith("#"):
            continue

        parts = PurePosixPath(entry.replace("\\", "/")).parts
        category = next((part for part in parts if part in CATEGORY_LABELS), None)
        if category is not None:
            category_index = parts.index(category)
            relative_path = Path(*parts[category_index:])
            exact_path = dataset_root / relative_path
            fallback_path = dataset_root / category / parts[-1]
            candidates = [
                (exact_path if exact_path.is_file() else fallback_path, category)
            ]
        else:
            relative_path = Path(*parts)
            exact_candidates = [
                (dataset_root / candidate_category / relative_path, candidate_category)
                for candidate_category in CATEGORY_LABELS
                if (dataset_root / candidate_category / relative_path).is_file()
            ]
            candidates = exact_candidates or [
                (dataset_root / candidate_category / parts[-1], candidate_category)
                for candidate_category in CATEGORY_LABELS
            ]

        matches = list(
            dict.fromkeys(
                (path.resolve(), candidate_category)
                for path, candidate_category in candidates
                if path.is_file()
            )
        )
        if len(matches) != 1:
            if not matches:
                missing.append(f"line {line_number}: {entry}")
                continue
            raise ValueError(
                f"Test-list entry is ambiguous across category folders "
                f"(line {line_number}): {entry}"
            )

        video_path, category = matches[0]
        if video_path in seen:
            continue
        seen.add(video_path)
        records.append(
            VideoRecord(
                video_path,
                CATEGORY_LABELS[category],
                dataset_root.name or "Celeb-DF",
            )
        )

    if missing:
        preview = "\n".join(missing[:10])
        more = f"\n... and {len(missing) - 10} more" if len(missing) > 10 else ""
        raise FileNotFoundError(
            f"{len(missing)} test-list video(s) were not found under "
            f"{dataset_root}:\n{preview}{more}"
        )
    if not records:
        raise ValueError(f"No test videos were listed in {list_path}")
    return records


def read_video_manifest(manifest_path: Path) -> list[VideoRecord]:
    manifest_path = manifest_path.expanduser().resolve()
    required_columns = {"dataset", "split", "video_path", "label"}
    records = []
    seen = set()
    missing = []

    with manifest_path.open(newline="", encoding="utf-8-sig") as manifest_file:
        reader = csv.DictReader(manifest_file)
        if reader.fieldnames is None or not required_columns.issubset(
            reader.fieldnames
        ):
            raise ValueError(
                "Manifest must have columns: dataset, split, video_path, label"
            )

        for line_number, row in enumerate(reader, start=2):
            if (row.get("split") or "").strip().casefold() != "test":
                continue
            dataset = (row.get("dataset") or "").strip()
            raw_path = (row.get("video_path") or "").strip()
            raw_label = (row.get("label") or "").strip().casefold()
            if not dataset or not raw_path:
                raise ValueError(
                    f"Test manifest row {line_number} needs dataset and video_path"
                )
            if raw_label in {"real", "0"}:
                label = 0
            elif raw_label in {"fake", "1"}:
                label = 1
            else:
                raise ValueError(
                    f"Unknown label {raw_label!r} on manifest row {line_number}; "
                    "use real/fake or 0/1"
                )

            video_path = Path(raw_path).expanduser()
            if not video_path.is_absolute():
                video_path = manifest_path.parent / video_path
            video_path = video_path.resolve()
            if not video_path.is_file():
                missing.append(f"row {line_number}: {video_path}")
                continue
            key = (dataset, video_path)
            if key in seen:
                raise ValueError(
                    f"Duplicate test video on manifest row {line_number}: {video_path}"
                )
            seen.add(key)
            records.append(VideoRecord(video_path, label, dataset))

    if missing:
        preview = "\n".join(missing[:10])
        more = f"\n... and {len(missing) - 10} more" if len(missing) > 10 else ""
        raise FileNotFoundError(
            f"{len(missing)} test manifest video(s) were not found:\n{preview}{more}"
        )
    if not records:
        raise ValueError(
            f"No videos with split=test were found in {manifest_path}"
        )
    return records


def sample_frame_indices(frame_count: int, frames_per_video: int) -> list[int]:
    if frame_count < 1:
        return []
    if frames_per_video < 1:
        raise ValueError("frames_per_video must be at least 1")
    return np.linspace(
        0, frame_count - 1, num=min(frame_count, frames_per_video), dtype=np.int64
    ).tolist()


def roc_auc(labels: list[int], scores: list[float]) -> float | None:
    positive_count = sum(labels)
    negative_count = len(labels) - positive_count
    if positive_count == 0 or negative_count == 0:
        return None

    order = sorted(range(len(scores)), key=scores.__getitem__)
    positive_rank_sum = 0.0
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and scores[order[end]] == scores[order[start]]:
            end += 1
        average_rank = ((start + 1) + end) / 2
        positive_rank_sum += average_rank * sum(labels[order[i]] for i in range(start, end))
        start = end

    return (
        positive_rank_sum - positive_count * (positive_count + 1) / 2
    ) / (positive_count * negative_count)


def average_precision(labels: list[int], scores: list[float]) -> float | None:
    positive_count = sum(labels)
    if positive_count == 0:
        return None

    order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
    true_positives = 0
    false_positives = 0
    previous_true_positives = 0
    average_precision_score = 0.0
    index = 0
    while index < len(order):
        end = index + 1
        while end < len(order) and scores[order[end]] == scores[order[index]]:
            end += 1
        for ranked_index in order[index:end]:
            if labels[ranked_index] == 1:
                true_positives += 1
            else:
                false_positives += 1
        precision = true_positives / (true_positives + false_positives)
        average_precision_score += (
            (true_positives - previous_true_positives)
            / positive_count
            * precision
        )
        previous_true_positives = true_positives
        index = end
    return average_precision_score


def calculate_metrics(labels: list[int], fake_scores: list[float]) -> dict:
    if len(labels) != len(fake_scores):
        raise ValueError("labels and fake_scores must have the same length")
    if not labels:
        return {
            "samples_scored": 0,
            "roc_auc": None,
            "average_precision": None,
            "accuracy_at_0.5": None,
        }

    predictions = [int(score >= 0.5) for score in fake_scores]
    true_positive = sum(
        label == 1 and prediction == 1
        for label, prediction in zip(labels, predictions)
    )
    true_negative = sum(
        label == 0 and prediction == 0
        for label, prediction in zip(labels, predictions)
    )
    false_positive = sum(
        label == 0 and prediction == 1
        for label, prediction in zip(labels, predictions)
    )
    false_negative = sum(
        label == 1 and prediction == 0
        for label, prediction in zip(labels, predictions)
    )

    confident = [
        max(score, 1.0 - score) >= UNCERTAINTY_THRESHOLD for score in fake_scores
    ]
    confident_count = sum(confident)
    confident_correct = sum(
        label == prediction
        for label, prediction, is_confident in zip(labels, predictions, confident)
        if is_confident
    )
    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive
        else 0.0
    )
    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative
        else 0.0
    )

    return {
        "samples_scored": len(labels),
        "roc_auc": roc_auc(labels, fake_scores),
        "average_precision": average_precision(labels, fake_scores),
        "accuracy_at_0.5": (true_positive + true_negative) / len(labels),
        "precision_fake_at_0.5": precision,
        "recall_fake_at_0.5": recall,
        "f1_fake_at_0.5": (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        ),
        "uncertain_rate_at_0.60": 1.0 - confident_count / len(labels),
        "accuracy_when_not_uncertain": (
            confident_correct / confident_count if confident_count else None
        ),
        "confusion_matrix": {
            "true_real_predicted_real": true_negative,
            "true_real_predicted_fake": false_positive,
            "true_fake_predicted_real": false_negative,
            "true_fake_predicted_fake": true_positive,
        },
    }


def apply_postprocessing(frame, method: str, level: int):
    if not 1 <= level <= 5:
        raise ValueError("post-processing level must be between 1 and 5")
    if method == "none":
        return frame

    level_index = level - 1
    if method == "blur":
        kernel = 3 + 2 * level_index
        return cv2.GaussianBlur(frame, (kernel, kernel), 0)
    if method == "resize":
        scale = (0.75, 0.60, 0.45, 0.30, 0.20)[level_index]
        height, width = frame.shape[:2]
        resized = cv2.resize(
            frame,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
        return cv2.resize(resized, (width, height), interpolation=cv2.INTER_LINEAR)
    if method == "contrast":
        factor = (0.85, 0.70, 0.55, 0.40, 0.25)[level_index]
        adjusted = (frame.astype(np.float32) - 127.5) * factor + 127.5
        return np.clip(adjusted, 0, 255).astype(np.uint8)
    if method == "saturation":
        factor = (0.80, 0.60, 0.40, 0.20, 0.0)[level_index]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] *= factor
        hsv[:, :, 1] = np.clip(hsv[:, :, 1], 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    raise ValueError(f"Unknown post-processing method: {method}")


def prepare_frame_samples(
    app,
    records: list[VideoRecord],
    frames_per_video: int,
    postproc: str,
    level: int,
):
    frame_samples = []
    video_stats = {}
    for video_index, record in enumerate(records, start=1):
        video_path = str(record.path.resolve())
        capture = cv2.VideoCapture(video_path)
        if not capture.isOpened():
            raise RuntimeError(f"Could not open video: {record.path}")

        frame_indices = sample_frame_indices(
            int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), frames_per_video
        )
        stats = {
            "dataset": record.dataset,
            "video_path": video_path,
            "label": LABEL_NAMES[record.label],
            "label_id": record.label,
            "frames_sampled": len(frame_indices),
            "frames_read": 0,
            "frame_read_failures": 0,
            "face_or_alignment_failures": 0,
        }
        video_stats[video_path] = stats
        print(f"[prepare] video {video_index}/{len(records)}: {record.path.name}")
        try:
            for frame_index in frame_indices:
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                success, frame = capture.read()
                if not success:
                    stats["frame_read_failures"] += 1
                    continue
                stats["frames_read"] += 1
                frame = apply_postprocessing(frame, postproc, level)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = app.Image.fromarray(rgb_frame)
                try:
                    with app.INFERENCE_LOCK:
                        face_tensor = app.preprocess_face(image)
                except app.gr.Error:
                    stats["face_or_alignment_failures"] += 1
                    continue
                frame_samples.append(
                    FrameSample(
                        video_path=video_path,
                        label=record.label,
                        frame_index=frame_index,
                        face_tensor=face_tensor[0].detach().to(
                            device="cpu", dtype=app.torch.float16
                        ),
                    )
                )
        finally:
            capture.release()
    return frame_samples, video_stats


def set_source_batch_norm(app):
    app.detector.eval()
    for module in app.detector.modules():
        if isinstance(
            module,
            (app.nn.BatchNorm1d, app.nn.BatchNorm2d, app.nn.BatchNorm3d),
        ):
            if module.running_mean is None or module.running_var is None:
                raise RuntimeError(
                    "Source evaluation requires BatchNorm running statistics."
                )
            module.track_running_stats = True
            module.eval()


def batch_ranges(sample_count: int, batch_size: int):
    ranges = []
    start = 0
    while start < sample_count:
        end = min(start + batch_size, sample_count)
        if sample_count - end == 1 and end - start >= 3:
            end -= 1
        ranges.append((start, end))
        start = end
    return ranges


def score_frame_stream(
    app, frame_samples: list[FrameSample], mode: str, batch_size: int
):
    if mode not in {"source", "tta"}:
        raise ValueError(f"Unknown evaluation mode: {mode}")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")

    if mode == "source":
        set_source_batch_norm(app)
    else:
        app.adapter.configure_batch_norm()

    frame_results = []
    ranges = batch_ranges(len(frame_samples), batch_size)
    try:
        for batch_index, (start, end) in enumerate(
            ranges, start=1
        ):
            samples = frame_samples[start:end]
            input_samples = samples
            if mode == "tta" and len(samples) == 1:
                input_samples = [samples[0], samples[0]]
            images = app.torch.stack(
                [sample.face_tensor for sample in input_samples]
            ).float().to(app.DEVICE)
            with app.INFERENCE_LOCK:
                if mode == "tta":
                    predictions = app.adapter.adapt_and_predict({"image": images})
                else:
                    with app.torch.no_grad():
                        predictions = app.detector({"image": images})
            fake_scores = (
                predictions["cls"]
                .softmax(dim=-1)[: len(samples), 1]
                .detach()
                .cpu()
                .tolist()
            )
            for sample, fake_score in zip(samples, fake_scores):
                frame_results.append(
                    {
                        "video_path": sample.video_path,
                        "frame_index": sample.frame_index,
                        "label": LABEL_NAMES[sample.label],
                        "label_id": sample.label,
                        "fake_probability": float(fake_score),
                    }
                )
            print(
                f"[{mode}] batch {batch_index}/"
                f"{len(ranges)}"
            )
    finally:
        if mode == "source":
            app.adapter.configure_batch_norm()
    return frame_results


def aggregate_video_results(video_stats: dict[str, dict], frame_results: list[dict]):
    scores_by_video = {}
    for row in frame_results:
        scores_by_video.setdefault(row["video_path"], []).append(
            row["fake_probability"]
        )

    video_results = []
    for video_path, stats in video_stats.items():
        scores = scores_by_video.get(video_path, [])
        fake_score = float(np.mean(scores)) if scores else None
        prediction = None
        verdict = None
        if fake_score is not None:
            prediction = "fake" if fake_score >= 0.5 else "real"
            verdict = (
                "uncertain"
                if max(fake_score, 1 - fake_score) < UNCERTAINTY_THRESHOLD
                else prediction
            )
        video_results.append(
            {
                **stats,
                "frames_scored": len(scores),
                "fake_probability": fake_score,
                "prediction_at_0.5": prediction,
                "verdict_at_0.60": verdict,
            }
        )
    return video_results


def run_mode(
    app,
    frame_samples: list[FrameSample],
    video_stats: dict[str, dict],
    mode: str,
    batch_size: int,
    frames_per_video: int,
    postproc: str,
    level: int,
):
    if not video_stats:
        raise ValueError("Cannot evaluate a dataset with no test videos")
    dataset_names = {row["dataset"] for row in video_stats.values()}
    if len(dataset_names) != 1:
        raise ValueError("run_mode requires videos from exactly one dataset")
    dataset_name = next(iter(dataset_names))
    frame_results = score_frame_stream(app, frame_samples, mode, batch_size)
    video_results = aggregate_video_results(video_stats, frame_results)
    frame_metrics = calculate_metrics(
        [row["label_id"] for row in frame_results],
        [row["fake_probability"] for row in frame_results],
    )
    scored_videos = [
        row for row in video_results if row["fake_probability"] is not None
    ]
    video_metrics = calculate_metrics(
        [row["label_id"] for row in scored_videos],
        [row["fake_probability"] for row in scored_videos],
    )
    summary = {
        "dataset": dataset_name,
        "mode": mode,
        "videos_in_test_split": len(video_stats),
        "videos_with_scored_frames": len(scored_videos),
        "frames_sampled": sum(row["frames_sampled"] for row in video_stats.values()),
        "frames_scored": len(frame_results),
        "frame_read_failures": sum(
            row["frame_read_failures"] for row in video_stats.values()
        ),
        "face_or_alignment_failures": sum(
            row["face_or_alignment_failures"] for row in video_stats.values()
        ),
        "frames_per_video_requested": frames_per_video,
        "batch_size": batch_size,
        "postproc": postproc,
        "postproc_level": level,
        "tta_protocol": (
            "reset once before the dataset; adapt sequentially across shuffled "
            "batches of frames from all videos in that dataset"
            if mode == "tta"
            else "source model with BatchNorm running statistics, no adaptation"
        ),
        "frame_metrics": frame_metrics,
        "video_metrics": video_metrics,
    }
    return frame_results, video_results, summary


def write_results(
    output_dir: Path,
    dataset_name: str,
    mode: str,
    frame_results: list[dict],
    video_results: list[dict],
    summary: dict,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_slug = re.sub(r"[^a-z0-9]+", "_", dataset_name.casefold()).strip("_")
    run_slug = (
        f"{mode}_{summary['postproc']}_l{summary['postproc_level']}"
    )
    frame_csv_path = output_dir / f"{dataset_slug}_{run_slug}_frames.csv"
    video_csv_path = output_dir / f"{dataset_slug}_{run_slug}_videos.csv"
    json_path = output_dir / f"{dataset_slug}_{run_slug}_summary.json"
    frame_fields = [
        "dataset",
        "video_path",
        "frame_index",
        "label",
        "label_id",
        "fake_probability",
    ]
    video_fields = [
        "dataset",
        "video_path",
        "label",
        "label_id",
        "frames_sampled",
        "frames_read",
        "frames_scored",
        "frame_read_failures",
        "face_or_alignment_failures",
        "fake_probability",
        "prediction_at_0.5",
        "verdict_at_0.60",
    ]
    with frame_csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=frame_fields)
        writer.writeheader()
        writer.writerows(
            {"dataset": dataset_name, **row} for row in frame_results
        )
    with video_csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=video_fields)
        writer.writeheader()
        writer.writerows(
            {"dataset": dataset_name, **{key: row[key] for key in video_fields[1:]}}
            for row in video_results
        )
    json_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"Frame-level results: {frame_csv_path}")
    print(f"Video-level results: {video_csv_path}")
    print(f"Summary metrics: {json_path}")
    print(
        json.dumps(
            {
                "frame_metrics": summary["frame_metrics"],
                "video_metrics": summary["video_metrics"],
            },
            indent=2,
            allow_nan=False,
        )
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the detector on Celeb-DF-v1 or video datasets described by "
            "a test manifest. Dataset access must be obtained from its owners."
        )
    )
    parser.add_argument(
        "source",
        type=Path,
        help=(
            "Celeb-DF-v1 directory with its official test list, or CSV manifest "
            "with dataset, split, video_path, label columns"
        ),
    )
    parser.add_argument(
        "--mode",
        choices=("both", "source", "baseline", "tta"),
        default="both",
        help="Compare source and TTA, or run one mode (default: both)",
    )
    parser.add_argument(
        "--frames-per-video",
        type=int,
        default=8,
        help="Number of uniformly spaced frames sampled from each test video (default: 8)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Number of shuffled frames in each inference/TTA batch (default: 32)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("unseen-dataset-results"),
        help="Directory for CSV and JSON results (default: ./unseen-dataset-results)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--postproc",
        choices=("none", "blur", "resize", "contrast", "saturation"),
        default="none",
        help="Optional video-frame post-processing applied before face alignment",
    )
    parser.add_argument(
        "--level",
        type=int,
        choices=range(1, 6),
        default=1,
        help="Post-processing severity from 1 (mild) to 5 (strong), default: 1",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.frames_per_video < 1:
        raise SystemExit("--frames-per-video must be at least 1")
    if args.batch_size < 2:
        raise SystemExit("--batch-size must be at least 2 for BatchNorm test batches")
    source = args.source.expanduser().resolve()
    if source.suffix.casefold() == ".csv":
        records = read_video_manifest(source)
        input_description = {"manifest": str(source)}
    elif source.is_dir():
        records = read_test_videos(source)
        input_description = {
            "dataset_root": str(source),
            "test_list": str(source / "List_of_testing_videos.txt"),
        }
    else:
        raise FileNotFoundError(
            f"Expected a CSV test manifest or Celeb-DF dataset directory: {source}"
        )

    datasets = {}
    for record in records:
        datasets.setdefault(record.dataset, []).append(record)
    for dataset_name, dataset_records in datasets.items():
        print(f"{dataset_name}: {len(dataset_records)} test videos")
    if source.is_dir():
        print(
            "Celeb-DF labels: Celeb-real/YouTube-real=real; "
            "Celeb-synthesis=fake. Only listed test videos are evaluated."
        )

    import torch

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    import app

    modes = ("source", "tta") if args.mode == "both" else (args.mode,)
    if "baseline" in modes:
        modes = tuple("source" if mode == "baseline" else mode for mode in modes)
    for dataset_name, dataset_records in datasets.items():
        with app.INFERENCE_LOCK:
            app.adapter.reset()
        frame_samples, video_stats = prepare_frame_samples(
            app,
            dataset_records,
            args.frames_per_video,
            args.postproc,
            args.level,
        )
        random.Random(args.seed).shuffle(frame_samples)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        for mode in modes:
            frame_results, video_results, summary = run_mode(
                app,
                frame_samples,
                video_stats,
                mode,
                args.batch_size,
                args.frames_per_video,
                args.postproc,
                args.level,
            )
            summary.update(input_description)
            summary["seed"] = args.seed
            write_results(
                args.output_dir,
                dataset_name,
                mode,
                frame_results,
                video_results,
                summary,
            )


if __name__ == "__main__":
    main()
