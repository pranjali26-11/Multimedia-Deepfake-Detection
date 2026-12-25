"""
test_pipeline.py — Automated Tests for Stage 3 Dataset Pipeline

Uses only synthetic temporary images in a TemporaryDirectory so `dataset/raw/`
and `dataset/processed/` remain completely untouched.

Run from project root:
    python -m unittest discover -s dataset/tests -v
"""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.scripts.analyze_dataset import run_analysis  # noqa: E402
from dataset.scripts.config import DatasetPaths  # noqa: E402
from dataset.scripts.preprocess import run_preprocessing  # noqa: E402
from dataset.scripts.split_dataset import run_split  # noqa: E402


def _save_synth_image(path: Path, size=(120, 90), color=(20, 100, 200), mode="RGB", fmt="PNG") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new(mode, size, color=color)
    # Draw a tiny deterministic pattern so images have distinct hashes & gradients for dHash
    pixels = img.load()
    for x in range(0, min(size[0], 40), 2):
        for y in range(0, min(size[1], 40), 2):
            if mode == "RGB":
                pixels[x, y] = ((color[0] + x * 5) % 256, (color[1] + y * 5) % 256, (color[2] + x + y) % 256)
            elif mode == "RGBA":
                pixels[x, y] = ((color[0] + x * 5) % 256, (color[1] + y * 5) % 256, (color[2] + x) % 256, 255)
            else:
                pixels[x, y] = (int(color[0]) + x * 4 + y) % 256
    img.save(path, format=fmt)


class DatasetPipelineTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name) / "dataset"
        self.paths = DatasetPaths(self.root)
        self.paths.ensure_structure()

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_full_pipeline_validation_dedup_split_and_report(self) -> None:
        # 20 unique REAL images (mix of RGB, RGBA, grayscale L, JPG & PNG)
        for i in range(20):
            mode = "RGBA" if i == 0 else ("L" if i == 1 else "RGB")
            fmt = "PNG" if mode != "RGB" or i % 2 == 0 else "JPEG"
            ext = ".png" if fmt == "PNG" else ".jpg"
            color = (i * 11, (i * 17) % 255, (i * 29) % 255) if mode != "L" else (i * 12,)
            _save_synth_image(
                self.paths.raw_dir / "real" / f"real_{i:02d}{ext}",
                size=(100 + i * 2, 80 + i),
                color=color,
                mode=mode,
                fmt=fmt,
            )

        # 20 unique FAKE images
        for i in range(20):
            _save_synth_image(
                self.paths.raw_dir / "fake" / f"fake_{i:02d}.jpg",
                size=(150, 150),
                color=((240 - i * 9) % 256, (i * 23) % 256, (80 + i * 7) % 256),
                mode="RGB",
                fmt="JPEG",
            )

        # Exact duplicate inside REAL
        dup_src = self.paths.raw_dir / "real" / "real_02.png"
        (self.paths.raw_dir / "real" / "real_02_copy.png").write_bytes(dup_src.read_bytes())

        # Cross-class duplicate (same bytes placed in both real/ and fake/)
        _save_synth_image(self.paths.raw_dir / "real" / "conflict.png", color=(12, 34, 56))
        (self.paths.raw_dir / "fake" / "conflict_copy.png").write_bytes(
            (self.paths.raw_dir / "real" / "conflict.png").read_bytes()
        )

        # Corrupted, empty, and unsupported files
        (self.paths.raw_dir / "real" / "corrupt.jpg").write_bytes(b"not a real jpeg")
        (self.paths.raw_dir / "fake" / "empty.png").write_bytes(b"")
        (self.paths.raw_dir / "fake" / "notes.txt").write_text("hello", encoding="utf-8")

        raw_snapshot_before = sorted(p.relative_to(self.paths.raw_dir) for p in self.paths.raw_dir.rglob("*") if p.is_file())

        # Step 1: Preprocess
        prep = run_preprocessing(dataset_root=self.root, input_size=224)
        self.assertEqual(prep["accepted_count_by_class"], {"real": 20, "fake": 20})
        self.assertEqual(prep["rejected_count_by_reason"]["EXACT_DUPLICATE"], 1)
        self.assertEqual(prep["rejected_count_by_reason"]["CROSS_CLASS_DUPLICATE"], 2)
        self.assertEqual(prep["rejected_count_by_reason"]["CORRUPTED_IMAGE"], 2)
        self.assertEqual(prep["rejected_count_by_reason"]["UNSUPPORTED_FORMAT"], 1)

        # Raw directory must remain completely untouched
        raw_snapshot_after = sorted(p.relative_to(self.paths.raw_dir) for p in self.paths.raw_dir.rglob("*") if p.is_file())
        self.assertEqual(raw_snapshot_before, raw_snapshot_after)

        # Verify rejected_files.csv logged every rejection
        with self.paths.rejected_csv.open("r", encoding="utf-8") as handle:
            rejected_rows = list(csv.DictReader(handle))
        self.assertEqual(len(rejected_rows), 6)

        # Step 2: Reproducible stratified 70/15/15 split
        split_1 = run_split(dataset_root=self.root, seed=42)
        self.assertEqual(split_1["totals_by_split"], {"train": 28, "validation": 6, "test": 6})
        self.assertEqual(split_1["distribution"]["train"], {"real": 14, "fake": 14})
        self.assertEqual(split_1["distribution"]["validation"], {"real": 3, "fake": 3})
        self.assertEqual(split_1["distribution"]["test"], {"real": 3, "fake": 3})
        self.assertTrue(split_1["leakage_check_passed"])

        with self.paths.split_manifest_csv.open("r", encoding="utf-8") as handle:
            run_1_assignments = {(r["image_id"], r["split"]) for r in csv.DictReader(handle)}

        # Re-run with same seed -> identical split assignment
        run_split(dataset_root=self.root, seed=42)
        with self.paths.split_manifest_csv.open("r", encoding="utf-8") as handle:
            run_2_assignments = {(r["image_id"], r["split"]) for r in csv.DictReader(handle)}
        self.assertEqual(run_1_assignments, run_2_assignments)

        # Verify resized outputs are valid 224x224 RGB
        sample_out = next((self.paths.processed_dir / "train" / "real").glob("*.jpg"))
        with Image.open(sample_out) as img:
            self.assertEqual(img.mode, "RGB")
            self.assertEqual(img.size, (224, 224))

        # Step 3: Analysis report, chart & training-only normalization stats
        report = run_analysis(dataset_root=self.root)
        self.assertEqual(report["total_accepted_images"], 40)
        self.assertEqual(report["corrupted_image_count"], 2)
        self.assertEqual(report["duplicate_image_count"], 3)
        self.assertTrue(self.paths.analysis_report_json.is_file())
        self.assertTrue(self.paths.analysis_report_md.is_file())
        self.assertTrue(self.paths.distribution_chart_png.is_file())
        self.assertGreater(self.paths.distribution_chart_png.stat().st_size, 1000)

        norm = json.loads(self.paths.normalization_json.read_text(encoding="utf-8"))
        self.assertEqual(norm["training_split_normalization"]["images_used"], 28)
        self.assertEqual(len(norm["training_split_normalization"]["mean"]), 3)
        self.assertEqual(len(norm["training_split_normalization"]["std"]), 3)

    def test_group_aware_split_prevents_subject_leakage(self) -> None:
        # 6 distinct groups (3 per class), 3 frames each (18 images total)
        for cls_idx, label in enumerate(("real", "fake")):
            for g in range(3):
                group_name = f"{label}_subj_{g}"
                for f in range(3):
                    _save_synth_image(
                        self.paths.raw_dir / label / group_name / f"frame_{f}.png",
                        size=(96, 96),
                        color=((cls_idx * 120 + g * 35 + f * 7) % 256, (g * 60 + f * 15) % 256, (40 + f * 45) % 256),
                    )

        run_preprocessing(dataset_root=self.root, input_size=128, group_by_subfolder=True)
        summary = run_split(dataset_root=self.root, seed=42)
        self.assertTrue(summary["leakage_check_passed"])

        with self.paths.split_manifest_csv.open("r", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))

        group_to_splits = {}
        for row in rows:
            group_to_splits.setdefault(row["group_id"], set()).add(row["split"])

        # Every group must belong to EXACTLY ONE split
        for gid, split_set in group_to_splits.items():
            self.assertEqual(len(split_set), 1, f"Group {gid} leaked across splits: {split_set}")

    def test_dhash_near_duplicate_rejection(self) -> None:
        base_img = Image.new("RGB", (200, 200), color=(40, 80, 120))
        pixels = base_img.load()
        for x in range(200):
            for y in range(200):
                pixels[x, y] = ((x * 2) % 256, (y * 2) % 256, 120)

        p1 = self.paths.raw_dir / "real" / "original.png"
        p2 = self.paths.raw_dir / "real" / "resized_copy.jpg"
        p1.parent.mkdir(parents=True, exist_ok=True)
        base_img.save(p1, format="PNG")
        base_img.resize((160, 160), Image.Resampling.BILINEAR).save(p2, format="JPEG", quality=85)

        summary = run_preprocessing(dataset_root=self.root, input_size=128, dhash_threshold=4)
        self.assertEqual(summary["accepted_count_total"], 1)
        self.assertEqual(summary["rejected_count_by_reason"]["NEAR_DUPLICATE"], 1)


if __name__ == "__main__":
    unittest.main()
