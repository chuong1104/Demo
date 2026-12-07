import csv
import tempfile
import unittest
from pathlib import Path

import torch
import yaml

from PIL import Image

from wildlife12.data import CLASSES, TaskDataset, read_manifest
from wildlife12.gaussian import GaussianClassifier, compute_stats
from wildlife12.model import Representation, anti_collapse


class CoreTests(unittest.TestCase):
    def test_bad_image_error_identifies_sample_with_or_without_ram_cache(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "broken.jpg"
            path.write_bytes(b"not an image")
            row = {"relative_path": path.name, "sample_id": "bad-sample",
                   "class_id": 0, "split": "train"}
            for cache in (False, True):
                with self.subTest(cache_images=cache):
                    dataset = TaskDataset([row], folder, "train", cache_images=cache)
                    with self.assertRaisesRegex(ValueError, "Không đọc được ảnh") as error:
                        dataset[0]
                    message = str(error.exception)
                    self.assertIn(str(path), message)
                    self.assertIn("bad-sample", message)
                    self.assertIn("split=train", message)
                    self.assertIn("check-images", message)

    def test_cached_images_match_disk_and_smoke_supports_large_batch(self):
        from wildlife12.train import make_loader

        with tempfile.TemporaryDirectory() as folder:
            rows = []
            for i in range(6):
                Image.new("RGB", (256, 256), (i * 30, 60, 100)).save(Path(folder) / f"{i}.jpg")
                rows.append({"relative_path": f"{i}.jpg", "class_id": i // 2,
                             "sample_id": str(i), "split": "train"})
            cached = TaskDataset(rows, folder, "train", cache_images=True)
            disk = TaskDataset(rows, folder, "train")
            self.assertIsNotNone(cached.cached_images)
            torch.testing.assert_close(cached[0][0], disk[0][0])
            uncached = TaskDataset(rows, folder, "train", cache_images=True, cache_max_mb=0)
            self.assertIsNone(uncached.cached_images)
            loader = make_loader(rows, folder, "train", {
                "batch_size": 128, "num_workers": 0, "persistent_workers": True,
            }, train=True)
            images, labels, ids = next(iter(loader))
            self.assertEqual(len(images), 6)
            self.assertEqual(set(ids), {str(i) for i in range(6)})

    def test_class_schedule_matches_config(self):
        path = Path(__file__).resolve().parents[1] / "configs" / "classes.yaml"
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        self.assertEqual([label for task in config["tasks"] for label in task], CLASSES)

    def test_model_stats_and_roundtrip(self):
        torch.manual_seed(42)
        model = Representation().eval()
        images = torch.randn(6, 3, 224, 224)
        labels = torch.tensor([0, 0, 1, 1, 2, 2])
        stats = compute_stats(model, [(images, labels, list("abcdef"))], "cpu", lambda *args: None)
        self.assertEqual(stats["projected_covariances"].shape, (3, 64, 64))
        original = stats["projected_covariances"].clone()
        classifier = GaussianClassifier(stats)
        distance = classifier.distances(stats["projected_means"])
        self.assertEqual(distance.argmin(1).tolist(), [0, 1, 2])
        torch.testing.assert_close(original, stats["projected_covariances"])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "stats.pt"
            torch.save(stats, path)
            restored = GaussianClassifier(torch.load(path, weights_only=True))
            torch.testing.assert_close(distance, restored.distances(stats["projected_means"]))

    def test_ac_small_batch_has_gradient(self):
        z = torch.randn(16, 64, requires_grad=True)
        loss = anti_collapse(z)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertGreater(float(z.grad.norm()), 0)

    def test_manifest_rejects_leakage_and_wrong_class(self):
        rows = [dict(sample_id=str(i), relative_path=f"{i}.jpg", class_id=i,
                     label=CLASSES[i], split=split, introduced_task=0,
                     group_id="same_observation", sha256=f"{i:064x}")
                for i, split in enumerate(["train", "test"])]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "dataset.csv"
            with path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            with self.assertRaisesRegex(ValueError, "Rò rỉ"):
                read_manifest(path)
        with self.assertRaises(ValueError):
            TaskDataset([{"class_id": 3, "split": "train"}], ".", "train")


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
