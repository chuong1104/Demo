"""Execute on Colab: python -m pytest tests/test_phase1.py tests/test_transport.py -q"""
import copy
import threading

import numpy as np
import pytest
import torch

from efcil.phase1.data import DatasetManager, TaskDataset, normalize
from efcil.phase1.learner import (GaussianClassifier, adapt, adversarial_pairs,
                                 new_model, stats_bytes, validate_banks)
from efcil.phase1.service import forgetting
from efcil.stage2.transport import estimate_transport
from efcil.stats.gaussian import ClassStats, transport_old_stats


def bank(seed=0):
    rng = np.random.default_rng(seed)
    return ClassStats(rng.normal(size=(2, 512)), rng.normal(size=(2, 64)),
                      np.stack([np.eye(64), np.eye(64)]), [7, 93])


def test_identity_ridge_and_normal_equation():
    x = np.random.default_rng(7).normal(size=(30, 12))
    np.testing.assert_allclose(estimate_transport(x, x, 3), np.eye(12), atol=1e-12)
    y = x * 1.5
    phi = estimate_transport(x, y, 10)
    np.testing.assert_allclose((x.T @ x + 10 * np.eye(12)) @ phi,
                               x.T @ y + 10 * np.eye(12), atol=1e-10)
    # Streaming sufficient statistics equal batch normal equations.
    a = sum(chunk.T @ chunk for chunk in np.array_split(x, 4))
    b = sum(u.T @ v for u, v in zip(np.array_split(x, 4), np.array_split(y, 4)))
    np.testing.assert_allclose(phi, np.linalg.solve(a + 10 * np.eye(12), b + 10 * np.eye(12)))


def test_transport_affine_and_empirical_covariance():
    rng = np.random.default_rng(12)
    old = bank()
    ph, pz = np.eye(512) * 1.1, rng.normal(size=(64, 64)) / 8
    projection, bias = rng.normal(size=(64, 512)), rng.normal(size=64)
    updated = transport_old_stats(old, ph, pz, projection, bias)
    np.testing.assert_allclose(updated.mu, old.m @ ph @ projection.T + bias)
    np.testing.assert_allclose(updated.Sigma[0], pz.T @ old.Sigma[0] @ pz)
    samples = rng.multivariate_normal(np.zeros(64), old.Sigma[0], size=30000)
    np.testing.assert_allclose(np.cov(samples @ pz, rowvar=False), updated.Sigma[0], atol=0.07)
    validate_banks({"ours": updated})


def test_classifier_matches_reference_and_preserves_raw():
    old = bank()
    original = old.Sigma.copy()
    clf = GaussianClassifier(old, 0.1)
    z = np.random.default_rng(1).normal(size=(4, 64))
    ids, distances = clf.predict(z)
    zn = z / np.linalg.norm(z, axis=1, keepdims=True)
    delta = zn[:, None] - clf.mu
    # Identity raw covariance yields identity correlation, so reference is Euclidean.
    ref = (delta**2).sum(2)
    order = np.argsort(ref, axis=1)
    np.testing.assert_array_equal(ids, np.asarray(old.class_ids)[order])
    np.testing.assert_allclose(distances, np.take_along_axis(ref, order, axis=1))
    np.testing.assert_array_equal(old.Sigma, original)
    assert np.all(np.diff(distances, axis=1) >= 0)


def test_forgetting_manual_and_first_task():
    assert forgetting([], [80.]) is None
    assert forgetting([[80.], [70., 90.]], [75., 60., 50.]) == 17.5
    assert forgetting([[60.]], [70., 80.]) == -10.


def test_task_isolation_and_reject_old_or_single_class():
    manager = DatasetManager.__new__(DatasetManager)
    manager.names = {7: "a", 93: "b"}
    with pytest.raises(ValueError):
        manager.task([7], [])
    with pytest.raises(ValueError):
        manager.task([7, 93], [7])
    pixels = np.zeros((3, 32, 32, 3), np.uint8)
    ds = TaskDataset(pixels, [7, 93, 7])
    pixels[:] = 255
    assert ds[0][0].sum() == 0  # copied, cannot mutate global dataset
    assert not hasattr(ds, "dataset")


def test_memory_accounting():
    b = bank()
    b.m, b.mu, b.Sigma = (a.astype(np.float32) for a in (b.m, b.mu, b.Sigma))
    assert stats_bytes(b) == 2 * 18688


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.projector = torch.nn.Linear(3, 2)

    def forward(self, x):
        h = x.mean((2, 3))
        return h, self.projector(h)


def test_adversarial_ncm_acceptance_and_pixel_domain():
    old = TinyModel().eval()
    for p in old.parameters():
        p.requires_grad_(False)
    pixels = TaskDataset(np.full((4, 32, 32, 3), 127, np.uint8), [0] * 4)
    x = torch.stack([pixels[i][0] for i in range(4)])
    with torch.no_grad():
        h, z = old(normalize(x))
    proto = z[0].numpy()
    b = ClassStats(np.zeros((2, 3)), np.stack([proto, proto + 100]),
                   np.stack([np.eye(2)] * 2), [7, 93])
    pairs, summary = adversarial_pairs(old, old, pixels, z.numpy(), b,
                                       dict(device="cpu", r=2, batch_size=2, K=0, eta=1),
                                       threading.Event())
    assert summary[0]["n_accepted"] == 2
    assert summary[1]["n_accepted"] == 0  # nearest old prototype differs from target
    assert len(pairs[0]) == 2


def test_checkpoint_weights_only_roundtrip(tmp_path):
    model = new_model().eval()
    torch.save(model.state_dict(), tmp_path / "weights.pt")
    reloaded = new_model().eval()
    reloaded.load_state_dict(torch.load(tmp_path / "weights.pt", weights_only=True))
    x = torch.zeros(2, 3, 32, 32)
    with torch.no_grad():
        torch.testing.assert_close(model(x)[1], reloaded(x)[1])


def test_first_task_skips_transport_and_adv(monkeypatch):
    import efcil.phase1.learner as learner
    from efcil.phase1.data import TaskData
    model = new_model().eval()
    x = np.random.default_rng(1).integers(0, 255, (8, 32, 32, 3), dtype=np.uint8)
    task = TaskData([7, 93], TaskDataset(x, [7] * 4 + [93] * 4),
                    TaskDataset(x, [7] * 4 + [93] * 4), {})
    def forbidden(*args, **kwargs):
        raise AssertionError("First task must skip transport/adversarial")
    monkeypatch.setattr(learner, "identity_fit", forbidden)
    monkeypatch.setattr(learner, "adversarial_pairs", forbidden)
    banks, diag, _ = adapt(None, model, task, dict.fromkeys(["no_adapt", "ours", "ours_adv"]),
                           dict(device="cpu", batch_size=4, workers=0, seed=1), threading.Event(), lambda _: None)
    assert not diag
    assert banks["ours"].class_ids == [7, 93]


def test_no_accepted_adversarial_falls_back_to_real_pairs(monkeypatch):
    import efcil.phase1.learner as learner
    from efcil.phase1.data import TaskData
    ds = TaskDataset(np.zeros((4, 32, 32, 3), np.uint8), [0, 0, 1, 1])
    task = TaskData([0, 1], ds, ds, {})
    rng = np.random.default_rng(0)
    labels = np.array([0, 0, 1, 1])
    h = rng.normal(size=(4, 512))
    z = rng.normal(size=(4, 64))
    old_bank = ClassStats(np.zeros((1, 512)), np.zeros((1, 64)), np.eye(64)[None], [7])
    model = new_model().eval()
    monkeypatch.setattr(learner, "features", lambda *a, **kw: (h, z, labels))
    monkeypatch.setattr(learner, "adversarial_pairs", lambda *a, **kw: (
        [np.empty((0, 512)), np.empty((0, 64)), np.empty((0, 512)), np.empty((0, 64))],
        [{"target_class": 7, "n_candidates": 4, "n_accepted": 0}]))
    result, diag, _ = adapt(model, model, task,
                            {m: copy.deepcopy(old_bank) for m in ("no_adapt", "ours", "ours_adv")},
                            {"lambda_grid": [1.]}, threading.Event(), lambda _: None)
    assert diag["ours_adv"]["n_adv"] == 0
    np.testing.assert_allclose(result["ours_adv"].mu, result["ours"].mu)
    np.testing.assert_allclose(result["ours_adv"].Sigma, result["ours"].Sigma)
