import argparse
import csv
import json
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


def calculate_metrics(labels: list[int], fake_scores: list[float]) -> dict:
    if len(labels) != len(fake_scores):
        raise ValueError("labels and fake_scores must have the same length")
    if not labels:
        return {"videos_scored": 0, "roc_auc": None}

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
        "videos_scored": len(labels),
        "roc_auc": roc_auc(labels, fake_scores),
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


def score_video(app, record: VideoRecord, frames_per_video: int, mode: str) -> dict:
    capture = cv2.VideoCapture(str(record.path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {record.path}")

    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = sample_frame_indices(frame_count, frames_per_video)
    frame_scores = []
    frames_read = 0
    face_or_alignment_failures = 0
    frame_read_failures = 0

    if mode == "tta":
        with app.INFERENCE_LOCK:
            app.adapter.reset()

    try:
        for frame_index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            success, frame = capture.read()
            if not success:
                frame_read_failures += 1
                continue
            frames_read += 1

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = app.Image.fromarray(rgb_frame)
            try:
                with app.INFERENCE_LOCK:
                    image_tensor = app.preprocess_face(image)
            except app.gr.Error:
                face_or_alignment_failures += 1
                continue

            with app.INFERENCE_LOCK:
                if mode == "tta":
                    prediction = app.adapter.adapt_and_predict({"image": image_tensor})
                else:
                    with app.torch.no_grad():
                        prediction = app.detector({"image": image_tensor})
            fake_score = prediction["cls"].softmax(dim=-1)[0, 1].item()
            frame_scores.append(float(fake_score))
    finally:
        capture.release()
        if mode == "tta":
            with app.INFERENCE_LOCK:
                app.adapter.reset()

    video_fake_score = float(np.mean(frame_scores)) if frame_scores else None
    prediction = (
        "fake" if video_fake_score >= 0.5 else "real"
    ) if video_fake_score is not None else None
    verdict = (
        "uncertain"
        if max(video_fake_score, 1.0 - video_fake_score) < UNCERTAINTY_THRESHOLD
        else prediction
    ) if video_fake_score is not None else None
    return {
        "video": str(record.path),
        "label": LABEL_NAMES[record.label],
        "label_id": record.label,
        "fake_score": video_fake_score,
        "prediction_at_0.5": prediction,
        "verdict_at_0.60": verdict,
        "frames_sampled": len(indices),
        "frames_read": frames_read,
        "frames_scored": len(frame_scores),
        "frame_read_failures": frame_read_failures,
        "face_or_alignment_failures": face_or_alignment_failures,
    }


def run_mode(app, records: list[VideoRecord], frames_per_video: int, mode: str):
    dataset_names = {record.dataset for record in records}
    if len(dataset_names) != 1:
        raise ValueError("run_mode requires records from exactly one dataset")
    dataset_name = next(iter(dataset_names))
    results = []
    total = len(records)
    for index, record in enumerate(records, start=1):
        print(f"[{mode}] video {index}/{total}: {record.path.name}")
        results.append(score_video(app, record, frames_per_video, mode))

    scored = [row for row in results if row["fake_score"] is not None]
    labels = [row["label_id"] for row in scored]
    fake_scores = [row["fake_score"] for row in scored]
    summary = {
        "dataset": dataset_name,
        "mode": mode,
        "videos_in_test_list": total,
        "videos_scored": len(scored),
        "videos_without_usable_faces": total - len(scored),
        "frames_per_video_requested": frames_per_video,
        "video_score_aggregation": "mean fake-class score over sampled valid frames",
        "tta_protocol": (
            "reset to original weights per video; adapt sequentially across that "
            "video's sampled frames"
            if mode == "tta"
            else "no adaptation"
        ),
        "metrics": calculate_metrics(labels, fake_scores),
        "results": results,
    }
    return results, summary


def write_results(
    output_dir: Path,
    dataset_name: str,
    mode: str,
    results: list[dict],
    summary: dict,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_slug = re.sub(r"[^a-z0-9]+", "_", dataset_name.casefold()).strip("_")
    csv_path = output_dir / f"{dataset_slug}_{mode}_videos.csv"
    json_path = output_dir / f"{dataset_slug}_{mode}_summary.json"
    fields = [
        "dataset",
        "video",
        "label",
        "label_id",
        "fake_score",
        "prediction_at_0.5",
        "verdict_at_0.60",
        "frames_sampled",
        "frames_read",
        "frames_scored",
        "frame_read_failures",
        "face_or_alignment_failures",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(
            {"dataset": dataset_name, **{key: row[key] for key in fields[1:]}}
            for row in results
        )
    json_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"Video-level results: {csv_path}")
    print(f"Summary metrics: {json_path}")
    print(json.dumps(summary["metrics"], indent=2, allow_nan=False))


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
        choices=("both", "baseline", "tta"),
        default="both",
        help="Compare the base detector and TTA, or run one mode (default: both)",
    )
    parser.add_argument(
        "--frames-per-video",
        type=int,
        default=8,
        help="Number of uniformly spaced frames sampled from each test video (default: 8)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("unseen-dataset-results"),
        help="Directory for CSV and JSON results (default: ./unseen-dataset-results)",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.frames_per_video < 1:
        raise SystemExit("--frames-per-video must be at least 1")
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

    modes = ("baseline", "tta") if args.mode == "both" else (args.mode,)
    for dataset_name, dataset_records in datasets.items():
        for mode in modes:
            results, summary = run_mode(
                app, dataset_records, args.frames_per_video, mode
            )
            summary.update(input_description)
            summary["seed"] = args.seed
            write_results(
                args.output_dir, dataset_name, mode, results, summary
            )


if __name__ == "__main__":
    main()
