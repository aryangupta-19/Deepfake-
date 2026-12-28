import tempfile
import unittest
from pathlib import Path

from evaluate_celebdv1 import (
    calculate_metrics,
    read_test_videos,
    read_video_manifest,
    sample_frame_indices,
)


class CelebDFEvaluationTests(unittest.TestCase):
    def test_test_list_resolves_video_folders_and_labels(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            entries = (
                ("Celeb-real", "real.mp4"),
                ("YouTube-real", "youtube.mp4"),
                ("Celeb-synthesis", "fake.mp4"),
            )
            for category, filename in entries:
                folder = root / category
                folder.mkdir(parents=True, exist_ok=True)
                (folder / filename).touch()
            (root / "List_of_testing_videos.txt").write_text(
                "\n".join(f"{category}/{filename}" for category, filename in entries)
            )

            records = read_test_videos(root)

            self.assertEqual(
                [(record.path.name, record.label) for record in records],
                [("real.mp4", 0), ("youtube.mp4", 0), ("fake.mp4", 1)],
            )

    def test_manifest_includes_only_test_rows_and_resolves_relative_paths(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            video_path = root / "DFDCP" / "fake.mp4"
            video_path.parent.mkdir()
            video_path.touch()
            manifest = root / "manifest.csv"
            manifest.write_text(
                "dataset,split,video_path,label\n"
                "DFDCP,test,DFDCP/fake.mp4,fake\n"
                "DFDCP,train,DFDCP/missing.mp4,real\n",
                encoding="utf-8",
            )

            records = read_video_manifest(manifest)

            self.assertEqual(len(records), 1)
            self.assertEqual(records[0].dataset, "DFDCP")
            self.assertEqual(records[0].path, video_path.resolve())
            self.assertEqual(records[0].label, 1)

    def test_metrics_use_fake_as_positive_and_report_uncertainty(self):
        metrics = calculate_metrics([0, 1], [0.5, 0.9])

        self.assertEqual(metrics["roc_auc"], 1.0)
        self.assertEqual(metrics["accuracy_at_0.5"], 0.5)
        self.assertEqual(metrics["uncertain_rate_at_0.60"], 0.5)
        self.assertEqual(metrics["accuracy_when_not_uncertain"], 1.0)
        self.assertEqual(metrics["average_precision"], 1.0)

    def test_frame_sampling_is_uniform_and_bounded(self):
        self.assertEqual(sample_frame_indices(10, 4), [0, 3, 6, 9])
        self.assertEqual(sample_frame_indices(2, 8), [0, 1])
        self.assertEqual(sample_frame_indices(0, 8), [])


if __name__ == "__main__":
    unittest.main()
