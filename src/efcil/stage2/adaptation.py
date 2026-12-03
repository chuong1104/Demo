from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..data.transforms import Preprocessor
from ..stats.gaussian import ClassStats, transport_old_stats
from .adversarial import prototype_adversarial_attack
from .candidate import select_candidates
from .ncm import ncm_filter_features
from .transport import (
    estimate_transport,
    frobenius_deviation_from_identity,
    select_lambda_heldout,
)


def extract_paired_features(old_model, new_model, eval_loader, device: str = "cuda"):
    """Trích xuất đồng thời cặp đặc trưng (H^-, Z^-, H^+, Z^+) cho toàn bộ ảnh thật của Task hiện tại."""
    import torch

    old_model.eval().to(device)
    new_model.eval().to(device)
    H_o, Z_o, H_n, Z_n, ys = [], [], [], [], []
    with torch.no_grad():
        for x, y in eval_loader:
            x = x.to(device, non_blocking=True)
            ho, zo = old_model(x)
            hn, zn = new_model(x)
            H_o.append(ho.float().cpu().numpy())
            Z_o.append(zo.float().cpu().numpy())
            H_n.append(hn.float().cpu().numpy())
            Z_n.append(zn.float().cpu().numpy())
            ys.append(y.numpy())
    return (
        np.concatenate(H_o, axis=0),
        np.concatenate(Z_o, axis=0),
        np.concatenate(H_n, axis=0),
        np.concatenate(Z_n, axis=0),
        np.concatenate(ys, axis=0),
    )


def run_stage2_adaptation(
    old_model,
    new_model,
    cur_eval_dataset,
    H_old_real: np.ndarray,
    Z_old_real: np.ndarray,
    H_new_real: np.ndarray,
    Z_new_real: np.ndarray,
    stats_by_variant: dict[str, ClassStats],
    preprocessor: Preprocessor,
    cfg: dict[str, Any],
    viz_dir: Path,
    seed: int = 1993,
    device: str = "cuda",
) -> tuple[dict[str, ClassStats], dict[str, Any]]:
    """Thực thi Stage II – Statistical Adaptation và ghi log trực quan hóa cho Frontend Next.js.
    Quan trọng: các mẫu đối kháng chỉ tồn tại tạm thời trong RAM/VRAM để ước lượng Φ_h, Φ_z,
    tuyệt đối KHÔNG được lưu để replay sang Task tiếp theo.
    """
    import torch

    s2 = cfg["stage2"]
    hw = cfg.get("hardware", {})
    r = int(s2["r"])
    K = int(s2["K"])
    eta = float(s2["eta"])
    grid = [float(x) for x in s2["lambda_grid"]]
    holdout_ratio = float(s2.get("holdout_ratio", 0.2))
    adv_bs = int(hw.get("adv_batch_size", 128))
    max_viz = int(cfg.get("logging", {}).get("save_viz_samples", 12))

    # 1. Chọn lambda_h, lambda_z độc lập trên cặp đặc trưng ẢNH THẬT held-out
    lam_h, scores_h = select_lambda_heldout(H_old_real, H_new_real, grid, holdout_ratio, seed=seed)
    lam_z, scores_z = select_lambda_heldout(Z_old_real, Z_new_real, grid, holdout_ratio, seed=seed + 1)

    old_proposed = stats_by_variant["proposed"]
    C_old = len(old_proposed.class_ids)

    # 2. Candidate Selection (Eq. 5-6) dựa trên thống kê lớp cũ của phương pháp đề xuất
    cand_idx, cand_d0 = select_candidates(Z_old_real, old_proposed.mu, r=r)

    # Trải phẳng danh sách ứng viên để tối ưu theo batch trên GPU
    flat_pairs: list[tuple[int, int, float]] = []
    for col_idx in range(C_old):
        for j in range(cand_idx.shape[1]):
            flat_pairs.append((col_idx, int(cand_idx[col_idx, j]), float(cand_d0[col_idx, j])))

    adv_Ho_list, adv_Zo_list, adv_Hn_list, adv_Zn_list = [], [], [], []
    per_class_records: dict[int, list[dict[str, Any]]] = {int(c): [] for c in old_proposed.class_ids}
    saved_thumbnails = 0
    adv_img_dir = viz_dir / "adv_samples"
    adv_img_dir.mkdir(parents=True, exist_ok=True)

    mu_old_torch = torch.tensor(old_proposed.mu, dtype=torch.float32, device=device)

    if s2.get("use_adversarial", True) and len(flat_pairs) > 0:
        for start in range(0, len(flat_pairs), adv_bs):
            chunk = flat_pairs[start : start + adv_bs]
            xs = torch.stack([cur_eval_dataset[item_i][0] for (_, item_i, _) in chunk], dim=0).to(device)
            col_indices = np.array([col_i for (col_i, _, _) in chunk], dtype=np.int64)
            tgt_mu = mu_old_torch[torch.from_numpy(col_indices).to(device)]

            x_adv, loss_trace = prototype_adversarial_attack(old_model, xs, tgt_mu, eta=eta, K=K)

            with torch.no_grad():
                ho_adv, zo_adv = old_model(x_adv)
                hn_adv, zn_adv = new_model(x_adv)

            accepted, pred_col, final_d2 = ncm_filter_features(zo_adv, col_indices, old_proposed.mu)

            if np.any(accepted):
                acc_t = torch.from_numpy(accepted).to(device)
                adv_Ho_list.append(ho_adv[acc_t].float().cpu().numpy())
                adv_Zo_list.append(zo_adv[acc_t].float().cpu().numpy())
                adv_Hn_list.append(hn_adv[acc_t].float().cpu().numpy())
                adv_Zn_list.append(zn_adv[acc_t].float().cpu().numpy())

            # Ghi log từng ứng viên + lưu một vài thumbnail minh họa cho trang Adversarial Visualization
            xs_cpu = xs.detach().cpu().numpy()
            xadv_cpu = x_adv.detach().cpu().numpy()
            for b_i, (col_i, ds_idx, d0_val) in enumerate(chunk):
                cls_id = int(old_proposed.class_ids[col_i])
                pred_cls_id = int(old_proposed.class_ids[int(pred_col[b_i])])
                thumb_before, thumb_after = None, None
                if saved_thumbnails < max_viz and len(per_class_records[cls_id]) < 2:
                    tag = f"cls{cls_id:03d}_cand{len(per_class_records[cls_id]):02d}"
                    thumb_before = f"{tag}_before.png"
                    thumb_after = f"{tag}_after.png"
                    Image.fromarray(preprocessor.denormalize_to_uint8(xs_cpu[b_i])).save(
                        adv_img_dir / thumb_before
                    )
                    Image.fromarray(preprocessor.denormalize_to_uint8(xadv_cpu[b_i])).save(
                        adv_img_dir / thumb_after
                    )
                    saved_thumbnails += 1

                per_class_records[cls_id].append(
                    {
                        "candidate_index": int(ds_idx),
                        "initial_distance": round(float(d0_val), 4),
                        "final_distance": round(float(np.sqrt(max(0.0, final_d2[b_i]))), 4),
                        "loss_trace": [round(float(v), 4) for v in loss_trace[b_i].tolist()],
                        "ncm_pred_class": pred_cls_id,
                        "accepted": bool(accepted[b_i]),
                        "thumb_before": thumb_before,
                        "thumb_after": thumb_after,
                    }
                )

    # 3. Ước lượng Φ_h, Φ_z cho phương án proposed (Real + Accepted Adversarial) và real_only
    if adv_Ho_list:
        Xh_o_all = np.concatenate([H_old_real, *adv_Ho_list], axis=0)
        Xh_n_all = np.concatenate([H_new_real, *adv_Hn_list], axis=0)
        Xz_o_all = np.concatenate([Z_old_real, *adv_Zo_list], axis=0)
        Xz_n_all = np.concatenate([Z_new_real, *adv_Zn_list], axis=0)
        n_accepted = int(sum(arr.shape[0] for arr in adv_Ho_list))
    else:
        Xh_o_all, Xh_n_all = H_old_real, H_new_real
        Xz_o_all, Xz_n_all = Z_old_real, Z_new_real
        n_accepted = 0

    phi_h_prop = estimate_transport(Xh_o_all, Xh_n_all, lam_h)
    phi_z_prop = estimate_transport(Xz_o_all, Xz_n_all, lam_z)

    phi_h_real = estimate_transport(H_old_real, H_new_real, lam_h)
    phi_z_real = estimate_transport(Z_old_real, Z_new_real, lam_z)

    P_np = new_model.P.detach().cpu().numpy()
    b_np = new_model.b.detach().cpu().numpy()

    updated_variants: dict[str, ClassStats] = {}
    if "proposed" in stats_by_variant:
        updated_variants["proposed"] = transport_old_stats(
            stats_by_variant["proposed"], phi_h_prop, phi_z_prop, P_np, b_np
        )
    if "real_only" in stats_by_variant:
        updated_variants["real_only"] = transport_old_stats(
            stats_by_variant["real_only"], phi_h_real, phi_z_real, P_np, b_np
        )
    if "no_adapt" in stats_by_variant:
        # Không cập nhật thống kê lớp cũ: giữ nguyên (m, mu, Sigma) đã lưu
        s_na = stats_by_variant["no_adapt"]
        updated_variants["no_adapt"] = ClassStats(
            m=s_na.m.copy(),
            mu=s_na.mu.copy(),
            Sigma=s_na.Sigma.copy(),
            class_ids=list(s_na.class_ids),
        )

    total_cands = len(flat_pairs)
    stage2_meta = {
        "r": r,
        "K": K,
        "eta": eta,
        "lambda_h": lam_h,
        "lambda_z": lam_z,
        "lambda_scores_h": scores_h,
        "lambda_scores_z": scores_z,
        "total_candidates": total_cands,
        "accepted_candidates": n_accepted,
        "acceptance_rate": round(n_accepted / max(1, total_cands), 4),
        "frob_phi_h_minus_I": round(frobenius_deviation_from_identity(phi_h_prop), 4),
        "frob_phi_z_minus_I": round(frobenius_deviation_from_identity(phi_z_prop), 4),
        "per_class": {
            str(cid): {
                "total": len(recs),
                "accepted": sum(1 for r_i in recs if r_i["accepted"]),
                "acceptance_rate": round(
                    sum(1 for r_i in recs if r_i["accepted"]) / max(1, len(recs)), 4
                ),
                "candidates": recs[:10],
            }
            for cid, recs in per_class_records.items()
        },
        "phi_h": phi_h_prop,
        "phi_z": phi_z_prop,
    }
    return updated_variants, stage2_meta

