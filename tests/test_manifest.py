import csv
import tempfile
import unittest
from pathlib import Path

from wildlife12.manifest import read_manifest


class ManifestTests(unittest.TestCase):
    def test_drive_csv_schema(self):
        row = dict(path="images/zebra/" + "a" * 64 + ".jpg", label="zebra",
                   class_id=0, task_id=0, split="train", sha256="a" * 64,
                   width=640, height=480)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "dataset.csv"
            with path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
                writer.writerow(row)
            with self.assertWarnsRegex(UserWarning, "thiếu group_id"):
                rows = read_manifest(path)
        self.assertEqual(rows[0]["relative_path"], row["path"])
        self.assertEqual(rows[0]["sample_id"], row["path"])
        self.assertEqual(int(rows[0]["introduced_task"]), 0)
        self.assertEqual(rows[0]["group_id"], row["sha256"])
        self.assertEqual(rows[0]["width"], "640")

    def test_drive_schema_rejects_duplicate_hash_across_splits(self):
        rows = [dict(path=f"images/zebra/{i}.jpg", label="zebra", class_id=0,
                     task_id=0, split=split, sha256="a" * 64)
                for i, split in enumerate(["train", "test"])]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "dataset.csv"
            with path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            with self.assertRaisesRegex(ValueError, "Rò rỉ"):
                read_manifest(path)


if __name__ == "__main__":
    unittest.main()
