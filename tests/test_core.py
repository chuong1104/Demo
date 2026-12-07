import csv
import tempfile
import unittest
from pathlib import Path

import torch
import yaml

from wildlife12.data import CLASSES, TaskDataset, read_manifest
from wildlife12.gaussian import GaussianClassifier, compute_stats
from wildlife12.model import Representation, anti_collapse


class CoreTests(unittest.TestCase):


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
