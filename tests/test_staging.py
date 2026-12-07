import hashlib
import shutil
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from wildlife12.data import stage_images


class StagingTests(unittest.TestCase):
    def test_progress_continues_while_source_copy_is_blocked(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "source"
            root.mkdir()
            (root / "image.jpg").write_bytes(b"image bytes")
            destination = Path(folder) / "cache"
            updates = []
            heartbeat_seen = threading.Event()
            copyfile = shutil.copyfile

            def progress(message):
                updates.append(message)
                if "Đọc nguồn → local:" in message:
                    heartbeat_seen.set()

            def slow_copy(source, target):
                self.assertTrue(heartbeat_seen.wait(2), "Không có cập nhật trong lúc copy bị chặn")
                return copyfile(source, target)

            with patch("wildlife12.data._STAGE_PROGRESS_SECONDS", 0.01), \
                    patch("wildlife12.data.shutil.copyfile", side_effect=slow_copy):
                stage_images([{"relative_path": "image.jpg"}], root, destination,
                             progress=progress, verify_images=False)
            self.assertIn("--:--", updates[0])
            self.assertIn("0/1", updates[0])
            self.assertIn("image.jpg", updates[1])
            self.assertIn("1/1", updates[-1])
            self.assertEqual((destination / "image.jpg").read_bytes(), b"image bytes")

    def test_interrupted_copy_is_not_reused_as_complete_image(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "source"
            root.mkdir()
            (root / "image.jpg").write_bytes(b"complete image")
            destination = Path(folder) / "cache"
            rows = [{"relative_path": "image.jpg"}]

            def interrupted_copy(source, target):
                Path(target).write_bytes(b"partial")
                raise OSError("Drive read failed")

            with patch("wildlife12.data.shutil.copyfile", side_effect=interrupted_copy):
                with self.assertRaisesRegex(OSError, "Drive read failed"):
                    stage_images(rows, root, destination, verify_images=False)
            self.assertEqual(list(destination.iterdir()), [])
            stage_images(rows, root, destination, verify_images=False)
            self.assertEqual((destination / "image.jpg").read_bytes(), b"complete image")
            with patch("wildlife12.data.shutil.copyfile", side_effect=AssertionError("Copy lại cache")):
                stage_images(rows, root, destination, verify_images=False)

    def test_verification_and_path_containment_are_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "source"
            root.mkdir()
            Image.new("RGB", (8, 8)).save(root / "image.jpg")
            destination = Path(folder) / "cache"
            row = {"relative_path": "image.jpg",
                   "sha256": hashlib.sha256((root / "image.jpg").read_bytes()).hexdigest()}
            stage_images([row], root, destination)
            (destination / "image.jpg").write_bytes(b"damaged")
            stage_images([row], root, destination)
            self.assertEqual((destination / "image.jpg").read_bytes(),
                             (root / "image.jpg").read_bytes())
            with self.assertRaisesRegex(ValueError, "DATA_ROOT"):
                stage_images([{"relative_path": "../outside.jpg"}], root, destination,
                             verify_images=False)

    def test_bad_source_does_not_replace_existing_cache(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "source"
            root.mkdir()
            destination = Path(folder) / "cache"
            destination.mkdir()
            (root / "image.jpg").write_bytes(b"bad source")
            (destination / "image.jpg").write_bytes(b"old cache")
            row = {"relative_path": "image.jpg", "sha256": "0" * 64}
            with self.assertRaisesRegex(ValueError, "SHA-256") as error:
                stage_images([row], root, destination)
            self.assertIn(str(root / "image.jpg"), str(error.exception))
            self.assertEqual((destination / "image.jpg").read_bytes(), b"old cache")
            self.assertEqual(list(destination.glob("*.part")), [])

    def test_matching_hash_does_not_make_undecodable_source_valid(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "source"
            root.mkdir()
            (root / "image.jpg").write_bytes(b"not an image")
            destination = Path(folder) / "cache"
            row = {"relative_path": "image.jpg", "split": "validation", "sample_id": "broken",
                   "sha256": hashlib.sha256(b"not an image").hexdigest()}
            with self.assertRaisesRegex(ValueError, "Không đọc được ảnh") as error:
                stage_images([row], root, destination)
            self.assertIn("sample_id=broken", str(error.exception))
            self.assertIn("split=validation", str(error.exception))
            self.assertFalse((destination / "image.jpg").exists())
            self.assertEqual(list(destination.glob("*.part")), [])

    def test_valid_cache_does_not_need_source_even_with_verification(self):
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder) / "cache"
            destination.mkdir()
            Image.new("RGB", (8, 8)).save(destination / "image.jpg")
            row = {"relative_path": "image.jpg",
                   "sha256": hashlib.sha256((destination / "image.jpg").read_bytes()).hexdigest()}
            stage_images([row], Path(folder) / "missing_source", destination)


if __name__ == "__main__":
    unittest.main()
