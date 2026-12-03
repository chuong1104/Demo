from __future__ import annotations

import numpy as np

from efcil.classifier.mahalanobis import MahalanobisClassifier
from efcil.data.task_split import create_disjoint_split, filter_indices_by_classes
from efcil.stage2.candidate import select_candidates
from efcil.stage2.ncm import ncm_filter_features
from efcil.stats.gaussian import compute_new_class_stats, transport_old_stats


def test_covariance_transport_preserves_symmetry_and_psd():
    """Eq.(14): Σ_c^t = Φ_z^T Σ_c^{t-1} Φ_z bảo toàn tính đối xứng và nửa xác định dương (PSD)."""
    rng = np.random.default_rng(123)
    H = rng.standard_normal((100, 32))
    Z = rng.standard_normal((100, 16))
    y = np.repeat([0, 1, 2, 3], 25)

    st = compute_new_class_stats(H, Z, y, [0, 1, 2, 3])
    phi_h = rng.standard_normal((32, 32)) * 0.2 + np.eye(32)
    phi_z = rng.standard_normal((16, 16)) * 0.2 + np.eye(16)
    P = rng.standard_normal((16, 32))
    b = rng.standard_normal((16,))

    updated = transport_old_stats(st, phi_h, phi_z, P, b)
    assert updated.m.shape == (4, 32)
    assert updated.mu.shape == (4, 16)
    assert updated.Sigma.shape == (4, 16, 16)

    for c in range(4):
        S_c = updated.Sigma[c]
        assert np.allclose(S_c, S_c.T, atol=1e-10)
        eigvals = np.linalg.eigvalsh(S_c)
        assert np.min(eigvals) >= -1e-9


def test_mahalanobis_classifier_identifies_prototypes():
    rng = np.random.default_rng(77)
    C, S = 5, 16
    mu = rng.standard_normal((C, S)) * 3.0
    Sigma = np.broadcast_to(np.eye(S), (C, S, S)).copy()
    cls_ids = [10, 20, 30, 40, 50]

    clf = MahalanobisClassifier(mu, Sigma, cls_ids, gamma=0.1)
    # Mỗi prototype tự dự đoán phải ra chính lớp của nó với khoảng cách = 0
    preds, dists, _ = clf.predict(mu, topk=3)
    assert preds[:, 0].tolist() == cls_ids
    assert np.allclose(dists[:, 0], 0.0, atol=1e-5)


def test_disjoint_split_and_no_old_class_replay():
    """Đảm bảo tập dữ liệu Task t không bao giờ chứa mẫu của Task < t."""
    split = create_disjoint_split("cifar100", num_classes=100, num_tasks=10, seed=1993)
    all_targets = np.tile(np.arange(100), 5)

    seen_before: set[int] = set()
    for t_idx, task_classes in enumerate(split.tasks):
        idx = filter_indices_by_classes(all_targets, task_classes)
        labels_in_loader = set(all_targets[idx].tolist())
        assert labels_in_loader == set(task_classes)
        assert labels_in_loader.isdisjoint(seen_before), f"Rò rỉ lớp cũ ở Task {t_idx + 1}"
        seen_before.update(task_classes)


def test_candidate_selection_and_ncm_filter():
    mu_old = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    Z_cur = np.array([[0.95, 0.05], [0.1, 0.9], [-1.0, -1.0]], dtype=np.float32)
    idx, dist = select_candidates(Z_cur, mu_old, r=2)
    assert idx[0, 0] == 0  # gần [1, 0] nhất
    assert idx[1, 0] == 1  # gần [0, 1] nhất
    assert dist.shape == (2, 2)

    z_adv = np.array([[0.9, 0.1], [0.8, 0.2]], dtype=np.float32)
    # Mẫu 0 nhắm vào cột 0 -> đúng; mẫu 1 nhắm vào cột 1 nhưng vẫn gần cột 0 hơn -> bị NCM từ chối
    accepted, pred_col, _ = ncm_filter_features(z_adv, [0, 1], mu_old)
    assert accepted.tolist() == [True, False]
    assert pred_col.tolist() == [0, 0]

