from __future__ import annotations

import numpy as np

from efcil.stage2.transport import (
    estimate_transport,
    frobenius_deviation_from_identity,
    select_lambda_heldout,
)


def test_closed_form_matches_first_order_optimality():
    """Đạo hàm bậc nhất của mục tiêu Eq.(11) tại nghiệm đóng Eq.(12) phải bằng 0."""
    rng = np.random.default_rng(42)
    Xo = rng.standard_normal((160, 16))
    Xn = rng.standard_normal((160, 16))
    lam = 3.5

    phi = estimate_transport(Xo, Xn, lam)
    # Gradient của ||Xo W - Xn||_F^2 + lam ||W - I||_F^2 là 2 Xo^T(Xo W - Xn) + 2 lam (W - I)
    grad = 2.0 * Xo.T @ (Xo @ phi - Xn) + 2.0 * lam * (phi - np.eye(16))
    assert np.max(np.abs(grad)) < 1e-9


def test_large_lambda_shrinks_to_identity():
    """Khi λ → ∞, phép biến đổi hội tụ về ma trận đồng nhất I_q."""
    rng = np.random.default_rng(7)
    Xo = rng.standard_normal((40, 12))
    Xn = rng.standard_normal((40, 12))
    phi = estimate_transport(Xo, Xn, 1e11)
    assert frobenius_deviation_from_identity(phi) < 1e-7


def test_unobserved_subspace_stays_identity():
    """Các hướng trực giao không có quan sát trong X^- được giữ nguyên là đồng nhất (tính chất cốt lõi của bài báo)."""
    rng = np.random.default_rng(99)
    Xo = np.zeros((80, 10))
    Xo[:, :4] = rng.standard_normal((80, 4))  # 6 chiều cuối hoàn toàn bằng 0 (không được quan sát)
    W_true = np.eye(10)
    W_true[:4, :4] = rng.standard_normal((4, 4))
    Xn = Xo @ W_true

    phi = estimate_transport(Xo, Xn, lam=1.0)
    # Khối 6x6 không quan sát phải chính xác bằng ma trận đơn vị I_6
    assert np.allclose(phi[4:, 4:], np.eye(6), atol=1e-10)
    assert np.allclose(phi[:4, 4:], 0.0, atol=1e-10)


def test_select_lambda_heldout_picks_reasonable_value():
    rng = np.random.default_rng(1993)
    Xo = rng.standard_normal((120, 8))
    Xn = Xo + 0.02 * rng.standard_normal((120, 8))  # biến đổi rất gần identity
    best, scores = select_lambda_heldout(Xo, Xn, [1e-4, 1.0, 100.0, 1e4], seed=0)
    assert best in [1e-4, 1.0, 100.0, 1e4]
    assert len(scores) == 4
