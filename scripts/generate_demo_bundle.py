from __future__ import annotations

"""Tạo bộ dữ liệu kết quả & Model Bundle mẫu (cub200_demo, 10 Tasks, 200 loài chim)
sử dụng chính các hàm đại số tuyến tính của package `efcil` (estimate_transport,
transport_old_stats, MahalanobisClassifier, PCA 2D).

Mục đích:
1. Giúp bạn chạy ngay FastAPI + Next.js ở máy local để kiểm tra toàn bộ 8 trang giao diện
   trước khi chờ Colab GPU train xong.
2. Mọi biểu đồ và manifest của bộ này được gắn cờ rõ ràng `is_simulated: true` để phân biệt
   tuyệt đối với kết quả train thật trên Colab (`cub200_T10_proposed_seed1993`).
"""

import copy
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from efcil.bundle.export import export_task_bundle  # noqa: E402
from efcil.bundle.runtime import MockProjectionRuntime  # noqa: E402
from efcil.data.task_split import TaskSplit, create_disjoint_split  # noqa: E402
from efcil.data.transforms import Preprocessor, PreprocessSpec  # noqa: E402
from efcil.eval import (  # noqa: E402
    evaluate_variant,
    export_pca_visualization,
    summarize_incremental_curve,
)
from efcil.stage2 import (  # noqa: E402
    estimate_transport,
    frobenius_deviation_from_identity,
    ncm_filter_features,
    select_candidates,
    select_lambda_heldout,
)
from efcil.stats import ClassStats, compute_new_class_stats, concat_stats, transport_old_stats  # noqa: E402
from efcil.utils import atomic_write_json  # noqa: E402

BIRD_SPECIES_BASE = [
    "Black_footed_Albatross", "Laysan_Albatross", "Sooty_Albatross", "Groove_billed_Ani", "Crested_Auklet",
    "Least_Auklet", "Parakeet_Auklet", "Rhinoceros_Auklet", "Brewer_Blackbird", "Red_winged_Blackbird",
    "Rusty_Blackbird", "Yellow_headed_Blackbird", "Bobolink", "Indigo_Bunting", "Lazuli_Bunting",
    "Painted_Bunting", "Northern_Cardinal", "Spotted_Catbird", "Gray_Catbird", "Yellow_breasted_Chat",
    "Eastern_Towhee", "Brandt_Cormorant", "Pelagic_Cormorant", "Bronzed_Cowbird", "Shiny_Cowbird",
    "Brown_Creeper", "American_Crow", "Fish_Crow", "Mangrove_Cuckoo", "Purple_Finch",
    "Northern_Flicker", "Scissor_tailed_Flycatcher", "Vermilion_Flycatcher", "American_Goldfinch", "European_Goldfinch",
    "Boat_tailed_Grackle", "Eared_Grebe", "Pied_billed_Grebe", "Blue_Grosbeak", "Evening_Grosbeak",
    "Rose_breasted_Grosbeak", "Pigeon_Guillemot", "California_Gull", "Herring_Gull", "Ring_billed_Gull",
    "Anna_Hummingbird", "Ruby_throated_Hummingbird", "Rufous_Hummingbird", "Green_Violetear", "Blue_Jay",
    "Florida_Jay", "Green_Jay", "Dark_eyed_Junco", "Tropical_Kingbird", "Belted_Kingfisher",
    "Green_Kingfisher", "Pied_Kingfisher", "Ringed_Kingfisher", "White_breasted_Kingfisher", "Horned_Lark",
    "Pacific_Loon", "Mallard", "Western_Meadowlark", "Hooded_Merganser", "Red_breasted_Merganser",
    "Northern_Mockingbird", "Nighthawk", "Clark_Nutcracker", "White_breasted_Nuthatch", "Baltimore_Oriole",
    "Hooded_Oriole", "Orchard_Oriole", "Scott_Oriole", "Ovenbird", "Brown_Pelican",
    "White_Pelican", "Western_Wood_Pewee", "Sayornis", "American_Pipit", "Whip_poor_Will",
    "Horned_Puffin", "Common_Raven", "White_necked_Raven", "American_Redstart", "Geococcyx",
    "Loggerhead_Shrike", "Great_Grey_Shrike", "Baird_Sparrow", "Chipping_Sparrow", "Fox_Sparrow",
    "House_Sparrow", "Savannah_Sparrow", "Song_Sparrow", "Tree_Sparrow", "Vesper_Sparrow",
    "White_crowned_Sparrow", "Cape_Glossy_Starling", "Bank_Swallow", "Barn_Swallow", "Cliff_Swallow",
]


def _make_bird_names() -> dict[str, str]:
    out: dict[str, str] = {}
    for i in range(200):
        if i < len(BIRD_SPECIES_BASE):
            out[str(i)] = BIRD_SPECIES_BASE[i]
        else:
            out[str(i)] = f"{BIRD_SPECIES_BASE[i % len(BIRD_SPECIES_BASE)]}_Var{i // len(BIRD_SPECIES_BASE) + 1}"
    return out


def _make_synthetic_bird_card(cls_id: int, label: str, size: int = 224, perturbed: bool = False) -> Image.Image:
    rng = np.random.default_rng(cls_id * 97 + 13)
    bg_top = rng.integers(35, 110, size=3)
    bg_bot = rng.integers(120, 210, size=3)
    yy = np.linspace(0, 1, size, dtype=np.float32)[:, None, None]
    canvas = (bg_top[None, None, :] * (1 - yy) + bg_bot[None, None, :] * yy).astype(np.uint8)
    canvas = np.broadcast_to(canvas, (size, size, 3)).copy()

    if perturbed:
        # Minh họa nhiễu đối kháng hướng prototype (thay đổi nhẹ cấp độ pixel)
        ripple = (
            np.sin(np.linspace(0, 18, size))[:, None] * np.cos(np.linspace(0, 18, size))[None, :] * 22.0
        )
        canvas = np.clip(canvas.astype(np.float32) + ripple[:, :, None], 0, 255).astype(np.uint8)

    img = Image.fromarray(canvas)
    draw = ImageDraw.Draw(img)
    body_col = tuple(int(x) for x in rng.integers(140, 250, size=3))
    wing_col = tuple(int(x) for x in rng.integers(40, 160, size=3))
    # Vẽ hình chim cách điệu đặc trưng theo màu loài để dễ phân biệt bằng mắt và bằng descriptor
    draw.ellipse([52, 78, 168, 158], fill=body_col, outline=(20, 25, 35), width=2)
    draw.ellipse([132, 52, 182, 98], fill=body_col, outline=(20, 25, 35), width=2)
    draw.polygon([(178, 72), (206, 78), (178, 86)], fill=(245, 180, 40))
    draw.ellipse([72, 94, 146, 142], fill=wing_col)
    draw.ellipse([158, 66, 166, 74], fill=(15, 15, 15))
    draw.polygon([(58, 118), (22, 102), (28, 138)], fill=wing_col)
    draw.rectangle([8, size - 28, size - 8, size - 6], fill=(15, 23, 42))
    draw.text((14, size - 22), label[:26], fill=(240, 245, 255))
    return img


def main() -> None:
    rng = np.random.default_rng(1993)
    d_dim, s_dim = 128, 64  # d=128 trong bản demo giả lập để chạy tức thì (< 3 giây) trên CPU
    num_classes, num_tasks = 200, 10

    split_path = ROOT / "splits" / "cub200_T10_seed1993.json"
    if split_path.exists():
        split = TaskSplit.load(split_path)
    else:
        split = create_disjoint_split("cub200", num_classes, num_tasks, 1993, _make_bird_names())
        split.save(split_path)

    run_name = "cub200_demo"
    run_dir = ROOT / "runs" / run_name
    bundle_root = ROOT / "bundles" / run_name
    demo_assets_dir = ROOT / "web" / "public" / "demo-assets"
    demo_assets_dir.mkdir(parents=True, exist_ok=True)

    spec = PreprocessSpec(resize=256, crop_size=224)
    preprocessor = Preprocessor(spec)
    mock_rt = MockProjectionRuntime(proj_dim=s_dim)

    # Tạo 6 ảnh chim mẫu thuộc Task 1..Task 6 cho thư viện "Dùng ảnh mẫu" trên giao diện Next.js
    sample_cards_meta = []
    anchor_z_by_class: dict[int, np.ndarray] = {}
    for t_sample in range(1, 7):
        cid = split.tasks[t_sample - 1][0]
        cname = split.class_names[str(cid)]
        card_img = _make_synthetic_bird_card(cid, cname)
        fname = f"sample_task{t_sample:02d}_{cname}.png"
        card_img.save(demo_assets_dir / fname)
        z_vec = mock_rt.features(preprocessor([card_img]))[0]
        anchor_z_by_class[cid] = z_vec.astype(np.float64)
        sample_cards_meta.append(
            {
                "filename": fname,
                "url": f"/demo-assets/{fname}",
                "class_id": int(cid),
                "name": cname,
                "learned_at_task": t_sample,
            }
        )
    atomic_write_json(demo_assets_dir / "samples.json", sample_cards_meta)

    # Sinh chân lý phân bố trong không gian gốc (intrinsic latent space) cho 200 lớp
    true_m = rng.standard_normal((num_classes, d_dim)) * 2.2
    P_cur = rng.standard_normal((s_dim, d_dim)) / np.sqrt(d_dim)
    b_cur = np.zeros((s_dim,), dtype=np.float64)

    # Căn chỉnh các lớp có ảnh mẫu ở thời điểm lớp đó xuất hiện để khi upload ảnh mẫu vào trang Recognize / Forgetting ra đúng loài chim!
    for cid, z_target in anchor_z_by_class.items():
        # Tìm m sao cho m @ P_cur.T ≈ z_target * 4.0 (biên độ rõ nét trong không gian ban đầu)
        true_m[cid] = np.linalg.lstsq(P_cur, (z_target * 4.0) - b_cur, rcond=None)[0]

    stats_by_variant: dict[str, ClassStats] = {}
    all_task_metrics = []
    variants = ["proposed", "real_only", "no_adapt"]
    Q_z_cum = np.eye(s_dim, dtype=np.float64)

    for t_idx in range(1, num_tasks + 1):
        t_dir = run_dir / f"task_{t_idx:02d}"
        viz_dir = t_dir / "viz"
        b_dir = bundle_root / f"task_{t_idx:02d}"
        viz_dir.mkdir(parents=True, exist_ok=True)

        cur_classes = split.tasks[t_idx - 1]
        old_classes = split.seen_classes_up_to(t_idx - 1) if t_idx > 1 else []
        seen_classes = split.seen_classes_up_to(t_idx)

        P_old, b_old = P_cur.copy(), b_cur.copy()
        if t_idx > 1:
            # Mô phỏng sự trôi dạt biểu diễn (representation drift) giữa Task t-1 và Task t:
            # h_new ≈ h_old @ Q_h  và  z_new ≈ z_old @ Q_z  => P_next = Q_z.T @ P_old @ Q_h
            Q_h, _ = np.linalg.qr(np.eye(d_dim) + 0.14 * rng.standard_normal((d_dim, d_dim)))
            Q_z, _ = np.linalg.qr(np.eye(s_dim) + 0.24 * rng.standard_normal((s_dim, s_dim)))
            Q_z_cum = Q_z_cum @ Q_z
            true_m_next = true_m @ Q_h
            P_next = Q_z.T @ P_old @ Q_h
            # Với lớp mẫu xuất hiện đúng ở Task t_idx, căn chỉnh tâm của nó với đặc trưng của mock runtime ở Task t_idx
            for cid, z_target in anchor_z_by_class.items():
                if cid in cur_classes:
                    true_m_next[cid] = np.linalg.lstsq(P_next, (z_target * 4.0) @ Q_z_cum, rcond=None)[0]
                    true_m[cid] = true_m_next[cid] @ Q_h.T
        else:
            Q_h = np.eye(d_dim)
            true_m_next = true_m.copy()
            P_next = P_cur.copy()

        # Sinh mẫu đặc trưng huấn luyện của Task hiện tại (bao phủ ~85/128 chiều -> real_only khá tốt nhưng vẫn kém proposed)
        sub_basis, _ = np.linalg.qr(rng.standard_normal((d_dim, 85)))
        H_o_list, Z_o_list, H_n_list, Z_n_list, y_cur_list = [], [], [], [], []
        for c in cur_classes:
            n_c = 18
            low_rank_noise = (rng.standard_normal((n_c, 85)) * 0.45) @ sub_basis.T
            ho = true_m[c][None, :] + low_rank_noise
            hn = ho @ Q_h + rng.standard_normal((n_c, d_dim)) * 0.08
            zo = ho @ P_old.T + b_old
            zn = hn @ P_next.T + b_cur
            H_o_list.append(ho)
            H_n_list.append(hn)
            Z_o_list.append(zo)
            Z_n_list.append(zn)
            y_cur_list.append(np.full(n_c, c, dtype=np.int64))

        H_o = np.concatenate(H_o_list, axis=0)
        H_n = np.concatenate(H_n_list, axis=0)
        Z_o = np.concatenate(Z_o_list, axis=0)
        Z_n = np.concatenate(Z_n_list, axis=0)
        y_cur = np.concatenate(y_cur_list, axis=0)

        true_m = true_m_next
        P_cur = P_next
        before_proposed = copy.deepcopy(stats_by_variant.get("proposed")) if t_idx > 1 else None

        if t_idx == 1:
            init_st = compute_new_class_stats(H_n, Z_n, y_cur, cur_classes)
            for v in variants:
                stats_by_variant[v] = copy.deepcopy(init_st)
            s2_summary = {}
        else:
            grid = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
            lam_h, scores_h = select_lambda_heldout(H_o, H_n, grid, 0.2, seed=1993 + t_idx)
            lam_z, scores_z = select_lambda_heldout(Z_o, Z_n, grid, 0.2, seed=2993 + t_idx)

            old_prop = stats_by_variant["proposed"]
            cand_idx, cand_d0 = select_candidates(Z_o, old_prop.mu, r=8)

            # Mô phỏng mẫu đối kháng hướng về vùng lớp cũ & lọc bằng NCM thật
            adv_Ho, adv_Hn, adv_Zo, adv_Zn = [], [], [], []
            per_cls_log = {}
            adv_img_dir = viz_dir / "adv_samples"
            adv_img_dir.mkdir(parents=True, exist_ok=True)
            saved_thumbs = 0

            for col_i, cid in enumerate(old_prop.class_ids):
                recs = []
                # Tâm thực của lớp cũ ở bước t-1 trước khi xoay Q_h
                m_old_c = true_m[cid] @ Q_h.T
                for j in range(cand_idx.shape[1]):
                    ds_i = int(cand_idx[col_i, j])
                    d0_v = float(cand_d0[col_i, j])
                    # Di chuyển dần từ ứng viên về phía vùng lớp cũ qua K=3 bước
                    alpha_reach = rng.uniform(0.55, 0.96)
                    ho_k = (1 - alpha_reach) * H_o[ds_i] + alpha_reach * (
                        m_old_c + rng.standard_normal(d_dim) * 0.25
                    )
                    zo_k = ho_k @ P_old.T + b_old
                    ok_arr, pred_col, final_d2 = ncm_filter_features(zo_k[None, :], [col_i], old_prop.mu)
                    accepted = bool(ok_arr[0])
                    if accepted:
                        hn_k = ho_k @ Q_h + rng.standard_normal(d_dim) * 0.06
                        zn_k = hn_k @ P_cur.T + b_cur
                        adv_Ho.append(ho_k)
                        adv_Hn.append(hn_k)
                        adv_Zo.append(zo_k)
                        adv_Zn.append(zn_k)

                    l0 = d0_v * d0_v
                    l3 = float(final_d2[0])
                    trace = [
                        round(l0, 3),
                        round(l0 * 0.58 + l3 * 0.42, 3),
                        round(l0 * 0.25 + l3 * 0.75, 3),
                        round(l3, 3),
                    ]
                    tb, ta = None, None
                    if saved_thumbs < 6 and j == 0:
                        cname = split.class_names[str(cid)]
                        tb = f"cls{cid:03d}_before.png"
                        ta = f"cls{cid:03d}_after.png"
                        _make_synthetic_bird_card(cid + 30, f"Cand->{cname}", perturbed=False).save(
                            adv_img_dir / tb
                        )
                        _make_synthetic_bird_card(cid + 30, f"Adv->{cname}", perturbed=True).save(
                            adv_img_dir / ta
                        )
                        saved_thumbs += 1

                    recs.append(
                        {
                            "candidate_index": ds_i,
                            "initial_distance": round(d0_v, 4),
                            "final_distance": round(float(np.sqrt(max(0.0, l3))), 4),
                            "loss_trace": trace,
                            "ncm_pred_class": int(old_prop.class_ids[int(pred_col[0])]),
                            "accepted": accepted,
                            "thumb_before": tb,
                            "thumb_after": ta,
                        }
                    )
                per_cls_log[str(cid)] = {
                    "total": len(recs),
                    "accepted": sum(1 for r_i in recs if r_i["accepted"]),
                    "acceptance_rate": round(
                        sum(1 for r_i in recs if r_i["accepted"]) / max(1, len(recs)), 4
                    ),
                    "candidates": recs,
                }

            if adv_Ho:
                Xh_o_all = np.vstack([H_o, np.stack(adv_Ho)])
                Xh_n_all = np.vstack([H_n, np.stack(adv_Hn)])
                Xz_o_all = np.vstack([Z_o, np.stack(adv_Zo)])
                Xz_n_all = np.vstack([Z_n, np.stack(adv_Zn)])
            else:
                Xh_o_all, Xh_n_all, Xz_o_all, Xz_n_all = H_o, H_n, Z_o, Z_n

            phi_h_prop = estimate_transport(Xh_o_all, Xh_n_all, lam_h)
            phi_z_prop = estimate_transport(Xz_o_all, Xz_n_all, lam_z)

            # Real-only chỉ quan sát được không gian con của 20 lớp mới (thiếu độ phủ vùng lớp cũ)
            phi_h_real = estimate_transport(H_o, H_n, lam_h)
            phi_z_real = estimate_transport(Z_o, Z_n, lam_z)

            stats_by_variant["proposed"] = transport_old_stats(
                stats_by_variant["proposed"], phi_h_prop, phi_z_prop, P_cur, b_cur
            )
            stats_by_variant["real_only"] = transport_old_stats(
                stats_by_variant["real_only"], phi_h_real, phi_z_real, P_cur, b_cur
            )
            # no_adapt giữ nguyên hoàn toàn thống kê cũ

            new_st = compute_new_class_stats(H_n, Z_n, y_cur, cur_classes)
            for v in variants:
                stats_by_variant[v] = concat_stats(stats_by_variant[v], new_st)

            np.savez_compressed(
                viz_dir / "transport.npz",
                phi_h=phi_h_prop.astype(np.float32),
                phi_z=phi_z_prop.astype(np.float32),
            )
            tot_c = sum(v["total"] for v in per_cls_log.values())
            acc_c = sum(v["accepted"] for v in per_cls_log.values())
            s2_log = {
                "r": 8,
                "K": 3,
                "eta": 8.0,
                "lambda_h": lam_h,
                "lambda_z": lam_z,
                "lambda_scores_h": scores_h,
                "lambda_scores_z": scores_z,
                "total_candidates": tot_c,
                "accepted_candidates": acc_c,
                "acceptance_rate": round(acc_c / max(1, tot_c), 4),
                "frob_phi_h_minus_I": round(frobenius_deviation_from_identity(phi_h_prop), 4),
                "frob_phi_z_minus_I": round(frobenius_deviation_from_identity(phi_z_prop), 4),
                "per_class": per_cls_log,
            }
            atomic_write_json(viz_dir / "stage2_log.json", s2_log)
            s2_summary = {
                k: s2_log[k]
                for k in (
                    "acceptance_rate",
                    "accepted_candidates",
                    "total_candidates",
                    "lambda_h",
                    "lambda_z",
                    "frob_phi_h_minus_I",
                    "frob_phi_z_minus_I",
                )
            }

        # Đánh giá trên tập test của toàn bộ lớp đã thấy C_{<=t}
        Z_te_list, y_te_list = [], []
        for c in seen_classes:
            n_te = 16
            h_te = true_m[c][None, :] + rng.standard_normal((n_te, d_dim)) * 0.52
            z_te = h_te @ P_cur.T + b_cur
            Z_te_list.append(z_te)
            y_te_list.append(np.full(n_te, c, dtype=np.int64))
        Z_test = np.concatenate(Z_te_list, axis=0)
        y_test = np.concatenate(y_te_list, axis=0)

        eval_vars = {}
        for v in variants:
            stats_by_variant[v].save_npz(t_dir / f"stats_{v}.npz")
            eval_vars[v] = evaluate_variant(Z_test, y_test, stats_by_variant[v], old_classes, cur_classes, 0.1)

        export_pca_visualization(
            Z_test=Z_test,
            y_test=y_test,
            stats_before=before_proposed,
            stats_after=stats_by_variant["proposed"],
            out_path=viz_dir / "pca_points.npz",
            max_classes=8,
            samples_per_class=16,
        )

        export_task_bundle(
            bundle_dir=b_dir,
            task_idx_1based=t_idx,
            split=split,
            spec=spec,
            stats_by_variant=stats_by_variant,
            gamma=0.1,
            open_set_threshold=eval_vars["proposed"]["open_set_threshold"],
            model=None,
            export_onnx=False,
            extra_manifest={
                "run_name": run_name,
                "is_simulated": True,
                "description": "Bộ dữ liệu mô phỏng toán học để kiểm thử UI trước khi gắn checkpoint Colab",
            },
        )
        # Lưu ma trận chiếu của mock runtime đã xoay theo Q_z_cum giống hệt sự tiến hóa của mô hình qua các Task!
        W_task = (mock_rt.W.astype(np.float64) * 4.0) @ Q_z_cum
        np.savez_compressed(b_dir / "mock_proj.npz", W=W_task.astype(np.float32), b=mock_rt.b)

        all_task_metrics.append(
            {
                "task": t_idx,
                "num_seen_classes": len(seen_classes),
                "added_classes": [
                    {"class_id": int(c), "name": split.class_names[str(c)]} for c in cur_classes
                ],
                "stage1": {"epochs": 60, "final_loss": round(0.45 + 0.02 * t_idx, 4)},
                "stage2_summary": s2_summary,
                "variants": eval_vars,
            }
        )

    agg = {
        v: summarize_incremental_curve([m["variants"][v]["overall_acc"] for m in all_task_metrics])
        for v in variants
    }
    atomic_write_json(
        run_dir / "metrics_summary.json",
        {
            "run_name": run_name,
            "dataset": "cub200",
            "num_tasks": num_tasks,
            "is_simulated": True,
            "git_commit": "demo-sim",
            "summary": agg,
            "paper_benchmarks": {
                "AdaGauss (NeurIPS 2024)": {"a_last": 52.9, "a_inc": 63.4},
                "ADC (CVPR 2024)": {"a_last": 49.5, "a_inc": 58.8},
                "BiCyc (ICLR 2026)": {"a_last": 53.7, "a_inc": 64.0},
                "GATF (ECCV 2026)": {"a_last": 53.7, "a_inc": 63.5},
                "Paper Ours (Real-only)": {"a_last": 58.9, "a_inc": 68.5},
                "Paper Ours + AdvAttack": {"a_last": 59.2, "a_inc": 68.6},
            },
            "tasks": all_task_metrics,
        },
    )
    print(f"[OK] Đã sinh bundle & dữ liệu trực quan hóa tại: {bundle_root} và {run_dir}")
    print(f"     Summary (Simulated): {agg}")


if __name__ == "__main__":
    main()
