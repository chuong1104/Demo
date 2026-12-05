"""Build the real Gradio app in Colab without downloading CIFAR or starting a server."""
from pathlib import Path

import yaml


def test_gradio_blocks_builds_without_a_model(tmp_path):
    from app import create_app
    config = yaml.safe_load(Path("configs/quick_t4.yaml").read_text(encoding="utf-8"))
    config.update(device="cpu", precision="fp32", run_root=str(tmp_path / "runs"))
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    app = create_app(str(path))
    assert app.phase1_service.model is None
    assert len(app.config["dependencies"]) >= 10
