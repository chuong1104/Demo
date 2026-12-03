from __future__ import annotations

from pathlib import Path

from PIL import Image

from efcil.bundle.runtime import Predictor

ROOT = Path(__file__).resolve().parents[1]


def test_demo_bundle_predictor_end_to_end():
    bdir = ROOT / "bundles" / "cub200_demo" / "task_10"
    if not (bdir / "manifest.json").exists():
        return
    pred_prop = Predictor(bdir, runtime="mock", variant="proposed")
    pred_noadapt = Predictor(bdir, runtime="mock", variant="no_adapt")

    sample_imgs = sorted((ROOT / "web" / "public" / "demo-assets").glob("sample_task01_*.png"))
    assert len(sample_imgs) >= 1
    img = Image.open(sample_imgs[0]).convert("RGB")

    r_prop = pred_prop.predict_one(img, topk=5)
    r_na = pred_noadapt.predict_one(img, topk=5)
    assert len(r_prop["topk"]) == 5
    assert r_prop["top1"]["learned_at_task"] == 1
    # Ở Task 10, proposed phải có khoảng cách nhỏ hơn no_adapt trên mẫu lớp cũ Task 1
    assert r_prop["top1"]["distance"] < r_na["top1"]["distance"]

