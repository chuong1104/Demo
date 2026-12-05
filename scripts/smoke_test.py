"""Real CIFAR two-task integration, ONLY in Colab. Not a quality benchmark."""
import argparse
import tempfile
from pathlib import Path

import numpy as np
import torch
import yaml

from efcil.phase1.data import TaskData, TaskDataset
from efcil.phase1.service import RunManager, environment


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--config", default="configs/quick_t4.yaml")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Enable T4/L4 GPU in Colab")
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    cfg.update(device=args.device, epochs_first=1, epochs_next=1, batch_size=16,
               workers=0, r=2, K=1, lambda_grid=[1., 100.])
    if args.device == "cpu":
        cfg["precision"] = "fp32"
    with tempfile.TemporaryDirectory(prefix="phase1_smoke_") as temp:
        cfg["run_root"] = str(Path(temp) / "runs")
        path = Path(temp) / "config.yaml"
        path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        service = RunManager(path)
        service.create_run("sandbox")
        original_task = service.data.task

        def small_task(classes, learned):
            task = original_task(classes, learned)
            splits = []
            for ds, n in [(task.train, 24), (task.val, 6)]:
                ids = np.concatenate([np.flatnonzero(ds.labels == c)[:n] for c in classes])
                splits.append(TaskDataset(ds.images[ids], ds.labels[ids], ds.augment))
            return TaskData(classes, *splits, {"smoke_only": True, "classes": classes,
                                             "train_per_class": 24, "val_per_class": 6})
        service.data.task = small_task
        for group in [[0, 7], [31, 52]]:
            service.set_draft(group)
            service.train_next_task()
        assert service.manifest["latest"] == 2
        assert set(service.learned) == {0, 7, 31, 52}
        assert not service.data.uploads
        assert not list(service.path.rglob("*.png"))
        assert not list(service.path.rglob("*.jpg"))
        image = service.data.test[0][0]
        before = service.predict(image)
        rid = service.run_id
        service.open_run(rid)
        after = service.predict(image)
        np.testing.assert_allclose([r["squared_mahalanobis_distance"] for r in before["topk"]],
                                   [r["squared_mahalanobis_distance"] for r in after["topk"]], rtol=1e-5)
        assert len(service.evaluations()) == 2
        assert service.evaluations()[0]["methods"]["ours"]["forgetting"] is None
        assert service.evaluations()[1]["methods"]["ours"]["forgetting"] is not None
        # A cancelled task must preserve latest committed version and predictions.
        service.set_draft([63, 85])
        import efcil.phase1.service as module
        original_representation = module.representation
        from efcil.phase1.learner import Cancelled
        def abort(*a, **kw):
            raise Cancelled("smoke cancellation")
        module.representation = abort
        try:
            try:
                service.train_next_task()
            except Cancelled:
                pass
            assert service.manifest["latest"] == 2
            assert service.predict(image)["topk"] == after["topk"]
        finally:
            module.representation = original_representation
        print({"smoke": "PASS", "environment": environment()})


if __name__ == "__main__":
    main()
