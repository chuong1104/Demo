import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from wildlife12.video import animal_crops, label_prediction, render_video


class VideoTests(unittest.TestCase):
    def test_only_animals_above_threshold_are_cropped_and_boxes_are_clipped(self):
        image = Image.new("RGB", (100, 80), "red")
        result = {"detections": [
            {"category": "1", "conf": 0.9, "bbox": [-0.1, 0.25, 0.6, 1]},
            {"category": "2", "conf": 0.99, "bbox": [0, 0, 1, 1]},
            {"category": "3", "conf": 0.99, "bbox": [0, 0, 1, 1]},
            {"category": "1", "conf": 0.1, "bbox": [0, 0, 1, 1]},
            {"category": "1", "conf": 0.9, "bbox": [0, 0, -1, 1]},
            {"category": "1", "conf": 0.9, "bbox": [2, 2, 1, 1]},
            {"category": "1", "conf": 0.9, "bbox": [float("nan"), 0, 1, 1]},
        ]}
        crops = animal_crops(image, result, 0.2)
        self.assertEqual(len(crops), 1)
        box, confidence, crop = crops[0]
        self.assertEqual(box, (0, 20, 50, 80))
        self.assertEqual(crop.size, (50, 60))
        self.assertEqual(crop.getpixel((0, 0)), (255, 0, 0))
        self.assertEqual(confidence, 0.9)

    def test_detector_failure_is_reported_instead_of_becoming_empty_detections(self):
        with self.assertRaisesRegex(RuntimeError, "inference failure"):
            animal_crops(Image.new("RGB", (10, 10)), {"failure": "inference failure"}, 0.2)

    def test_unfamiliar_crop_is_flagged_without_claiming_a_new_species(self):
        names = ["zebra", "wildebeest", "giraffe"]
        self.assertEqual(label_prediction(names, 2, 0.2, 0.2), ("giraffe", "giraffe", False))
        self.assertEqual(label_prediction(names, 0, 0.3, 0.2),
                         ("can xac minh (zebra?)", "zebra", True))
        with self.assertRaisesRegex(ValueError, "NaN/Inf"):
            label_prediction(names, 0, float("nan"), 0.2)

    def backend(self, frames, total=None):
        capture = Mock()
        capture.isOpened.return_value = True
        capture.get.side_effect = lambda key: {1: 25.0, 2: len(frames) if total is None else total}[key]
        capture.read.side_effect = [(True, frame) for frame in frames] + [(False, None)]
        writer = Mock()
        writer.isOpened.return_value = True

        def make_writer(filename, *args):
            Path(filename).write_bytes(b"raw video")
            return writer

        cv2 = SimpleNamespace(
            CAP_PROP_FPS=1, CAP_PROP_FRAME_COUNT=2, COLOR_BGR2RGB=3, FONT_HERSHEY_SIMPLEX=4,
            LINE_AA=5, BORDER_CONSTANT=6, VideoCapture=Mock(return_value=capture),
            VideoWriter=Mock(side_effect=make_writer), VideoWriter_fourcc=Mock(return_value=7),
            cvtColor=lambda frame, mode: frame[:, :, ::-1], rectangle=Mock(), putText=Mock(),
            copyMakeBorder=lambda frame, top, bottom, left, right, *args, **kwargs:
                np.pad(frame, ((top, bottom), (left, right), (0, 0))),
        )
        return cv2, capture, writer

    def test_streaming_video_classifies_each_animal_and_clears_boxes_on_empty_frame(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "input.mp4"
            source.write_bytes(b"input")
            output = Path(folder) / "output"
            frames = [np.full((5, 7, 3), (10, 20, 30), dtype=np.uint8) for _ in range(3)]
            cv2, capture, writer = self.backend(frames)
            detections = [{"category": "1", "conf": 0.9, "bbox": [0, 0, 1, 1]}]
            detect = Mock(side_effect=[{"detections": detections}, {"detections": []},
                                       {"detections": detections * 2}])
            crop_counts = []

            def classify(crops):
                crop_counts.append(len(crops))
                self.assertEqual(crops[0].getpixel((0, 0)), (30, 20, 10))
                return [("zebra", "zebra", 0.01, False)] * len(crops)

            def encode(command, **kwargs):
                Path(command[-1]).write_bytes(b"H264 video")

            with patch.dict("sys.modules", {"cv2": cv2}), \
                    patch("wildlife12.video.shutil.which", return_value="ffmpeg"), \
                    patch("wildlife12.video.subprocess.run", side_effect=encode) as ffmpeg:
                result = render_video(source, output, detect, classify, progress=None)
            self.assertEqual(result.read_bytes(), b"H264 video")
            self.assertFalse((output / "annotated_raw.mp4").exists())
            self.assertEqual(crop_counts, [1, 2])
            self.assertEqual(writer.write.call_count, 3)
            self.assertEqual(writer.write.call_args.args[0].shape, (6, 8, 3))
            self.assertEqual(cv2.rectangle.call_count, 3)
            self.assertEqual(cv2.VideoWriter.call_args.args[2:], (25.0, (8, 6)))
            with (output / "detections.csv").open(newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([row["frame"] for row in rows], ["0", "2", "2"])
            self.assertEqual([float(row["seconds"]) for row in rows], [0, 0.08, 0.08])
            self.assertIn("1:a:0?", ffmpeg.call_args.args[0])
            self.assertIn("libx264", ffmpeg.call_args.args[0])
            capture.release.assert_called_once()
            writer.release.assert_called_once()

    def test_failure_releases_video_resources_and_does_not_encode_partial_result(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "input.mp4"
            source.touch()
            cv2, capture, writer = self.backend([np.zeros((4, 4, 3), dtype=np.uint8)])
            with patch.dict("sys.modules", {"cv2": cv2}), \
                    patch("wildlife12.video.shutil.which", return_value="ffmpeg"), \
                    patch("wildlife12.video.subprocess.run") as encode:
                with self.assertRaisesRegex(RuntimeError, "frame 0"):
                    render_video(source, Path(folder) / "out", lambda image: {"failure": "bad"},
                                 lambda crops: [], progress=None)
            capture.release.assert_called_once()
            writer.release.assert_called_once()
            encode.assert_not_called()

    def test_truncated_input_does_not_silently_publish_shorter_video(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "input.mp4"
            source.touch()
            cv2, capture, writer = self.backend([np.zeros((4, 4, 3), dtype=np.uint8)], total=50)
            with patch.dict("sys.modules", {"cv2": cv2}), \
                    patch("wildlife12.video.shutil.which", return_value="ffmpeg"), \
                    patch("wildlife12.video.subprocess.run") as encode:
                with self.assertRaisesRegex(RuntimeError, "1/50"):
                    render_video(source, Path(folder) / "out", lambda image: {"detections": []},
                                 lambda crops: [], progress=None)
            encode.assert_not_called()


if __name__ == "__main__":
    unittest.main()
