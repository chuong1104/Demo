from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from efcil.bundle.export import export_task_bundle  # noqa: E402
from efcil.config import load_configs  # noqa: E402
from efcil.data import (  # noqa: E402
    Preprocessor,
    PreprocessSpec,
    TaskSplit,
    get_cifar100_task_dataset,
    get_cub200_task_dataset,
)
from efcil.eval import (  # noqa: E402
    evaluate_variant,
    export_pca_visualization,
    summarize_incremental_curve,
)
from efcil.models import build_efcil_net  # noqa: E402
from efcil.stage1 import train_stage1_task  # noqa: E402
from efcil.stage2.adaptation import extract_paired_features, run_stage2_adaptation  # noqa: E402
from efcil.stats import ClassStats, compute_new_class_stats, concat_stats  # noqa: E402
from efcil.utils import (  # noqa: E402
    atomic_write_json,
    configure_cuda_hardware,
    get_git_commit,
    seed_everything,
)

# Số liệu tham chiếu trích trực tiếp từ Table 1 của bài báo (Paper4_full.md)
PAPER_BENCHMARKS = {
    "cifar100_T10": {
        "AdaGauss (NeurIPS 2024)": {"a_last": 46.8, "a_inc": 60.9},
        "ADC (CVPR 2024)": {"a_last": 46.5, "a_inc": 61.4},
        "GATF (ECCV 2026)": {"a_last": 52.5, "a_inc": 64.3},
        "Paper Ours (Real-only)": {"a_last": 54.6, "a_inc": 67.4},
        "Paper Ours + AdvAttack": {"a_last": 55.2, "a_inc": 67.6},
    },
    "cub200_T10": {
        "AdaGauss (NeurIPS 2024)": {"a_last": 52.9, "a_inc": 63.4},
        "ADC (CVPR 2024)": {"a_last": 49.5, "a_inc": 58.8},
        "GATF (ECCV 2026)": {"a_last": 53.7, "a_inc": 63.5},
        "Paper Ours (Real-only)": {"a_last": 58.9, "a_inc": 68.5},
        "Paper Ours + AdvAttack": {"a_last": 59.2, "a_inc": 68.6},
    },
}


def _extract_single_model_features(model, loader, device: str):
    import torch

    model.eval().to(device)
    Hs, Zs, Ys = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            h, z = model(x)
            Hs.append(h.float().cpu().numpy())
            Zs.append(z.float().cpu().numpy())
            Ys.append(y.numpy())
    return np.concatenate(Hs, axis=0), np.concatenate(Zs, axis=0), np.concatenate(Ys, axis=0)


def _make_datasets(ds_name: str, data_root: Path, classes: list[int], spec: PreprocessSpec):
    if ds_name == "cifar100":
        tr = get_cifar100_task_dataset(data_root, classes, spec, train=True, eval_transform_on_train=False)
        tr_clean = get_cifar100_task_dataset(data_root, classes, spec, train=True, eval_transform_on_train=True)
        return tr, tr_clean
    if ds_name == "cub200":
        tr = get_cub200_task_dataset(data_root, classes, spec, train=True, eval_transform_on_train=False)
        tr_clean = get_cub200_task_dataset(data_root, classes, spec, train=True, eval_transform_on_train=True)
        return tr, tr_clean
    raise ValueError(f"Dataset chưa hỗ trợ: {ds_name}")


def _make_test_dataset(ds_name: str, data_root: Path, seen_classes: list[int], spec: PreprocessSpec):
    if ds_name == "cifar100":
        return get_cifar100_task_dataset(data_root, seen_classes, spec, train=False)
    return get_cub200_task_dataset(data_root, seen_classes, spec, train=False)


def main() -> None:
    import torch
    from torch.utils.data import DataLoader

    parser = argparse.ArgumentParser(description="Huấn luyện tăng dần EFCIL (Colab T4/L4 + Google Drive)")
    parser.add_argument("--config", nargs="+", required=True, help="Danh sách file YAML merge theo thứ tự")
    parser.add_argument("--split", type=str, required=True, help="File JSON Task Split cố định")
    parser.add_argument("--run-name", type=str, required=True, help="Tên định danh của run/bundle")
    parser.add_argument("--resume", choices=["auto", "none"], default="auto")
    parser.add_argument("--max-tasks", type=int, default=0, help="Giới hạn số Task để chạy thử nhanh (0 = tất cả)")
    parser.add_argument("--seed", type=int, default=None, help="Ghi đè random seed (mặc định dùng seed của split/config)")
    args = parser.parse_args()

    cfg = load_configs(args.config)
    split = TaskSplit.load(args.split)

    # Tự động áp dụng siêu tham số Stage I theo đúng dataset (CIFAR-100 scratch vs CUB-200 pretrained)
    ds_stage1 = cfg.get("stage1_by_dataset", {}).get(split.dataset)
    if isinstance(ds_stage1, dict):
        cfg.setdefault("stage1", {}).update(ds_stage1)

    seed = int(args.seed) if args.seed is not None else int(getattr(split, "seed", cfg.get("seed", 1993)))
    cfg["seed"] = seed
    seed_everything(seed)

    hw_cfg = cfg.get("hardware", {})
    hw_info = configure_cuda_hardware(tf32=bool(hw_cfg.get("tf32", False)))
    device = "cuda" if hw_info["cuda_available"] else "cpu"
    print(
        f"[Env] Device={device} ({hw_info['device_name']}), Git={get_git_commit()}, "
        f"Dataset={split.dataset}, Seed={seed}, Stage1={cfg['stage1'].get('optimizer', 'sgd')}/"
        f"{cfg['stage1'].get('scheduler', 'multistep')} lr={cfg['stage1'].get('lr')} "
        f"(backbone_lr={cfg['stage1'].get('backbone_lr')})"
    )
    # Nếu chạy CUB-200 thật trên Colab, cập nhật tên loài thực tế từ classes.txt nếu có
    data_root = Path(cfg["paths"]["data_root"])
    cub_cls_txt = data_root / "CUB_200_2011" / "classes.txt"
    if split.dataset == "cub200" and cub_cls_txt.exists():
        with open(cub_cls_txt, "r", encoding="utf-8") as f:
            for line in f:
                cid_s, raw = line.strip().split()
                split.class_names[str(int(cid_s) - 1)] = raw.split(".", 1)[-1]

    run_dir = Path(cfg["paths"]["run_root"]) / args.run_name
    bundle_root = Path(cfg["paths"]["bundle_root"]) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    bundle_root.mkdir(parents=True, exist_ok=True)

    with open(run_dir / "config_merged.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    (run_dir / "git_commit.txt").write_text(get_git_commit() + "\n", encoding="utf-8")

    ds_cfg = cfg["dataset"]
    spec = PreprocessSpec(
        resize=int(ds_cfg["image_size"]),
        crop_size=int(ds_cfg["crop_size"]),
        mean=tuple(float(x) for x in ds_cfg["mean"]),
        std=tuple(float(x) for x in ds_cfg["std"]),
    )
    preprocessor = Preprocessor(spec)
    variants = list(cfg.get("variants", ["proposed", "real_only", "no_adapt"]))
    gamma = float(cfg["classifier"]["gamma"])
    train_bs = int(hw_cfg.get("train_batch_size", 64))
    eval_bs = int(cfg["eval"]["batch_size"])
    num_workers = int(hw_cfg.get("num_workers", 2))

    model = build_efcil_net(
        feat_dim=int(cfg["model"]["feat_dim"]),
        proj_dim=int(cfg["model"]["proj_dim"]),
        pretrained=bool(ds_cfg.get("pretrained", False)),
        cifar_stem=bool(ds_cfg.get("cifar_stem", False)),
    )
    old_model = None
    stats_by_variant: dict[str, ClassStats] = {}
    all_task_metrics: list[dict[str, Any]] = []

    summary_path = run_dir / "metrics_summary.json"
    if args.resume == "auto" and summary_path.exists():
        with open(summary_path, "r", encoding="utf-8") as f:
            prev_summary = json.load(f)
        all_task_metrics = list(prev_summary.get("tasks", []))

    total_tasks = split.num_tasks if args.max_tasks <= 0 else min(args.max_tasks, split.num_tasks)

    for t_idx in range(1, total_tasks + 1):
        t_dir = run_dir / f"task_{t_idx:02d}"
        b_dir = bundle_root / f"task_{t_idx:02d}"
        done_marker = t_dir / "DONE"

        if args.resume == "auto" and done_marker.exists() and (b_dir / "manifest.json").exists():
            print(f"[Task {t_idx:02d}/{total_tasks:02d}] Đã hoàn tất trước đó trên Drive -> nạp lại để tiếp tục.")
            ckpt = torch.load(b_dir / "model.pt", map_location=device, weights_only=False)
            model.load_state_dict(ckpt["state_dict"])
            old_model = copy.deepcopy(model).eval()
            for v in variants:
                stats_by_variant[v] = ClassStats.load_npz(t_dir / f"stats_{v}.npz")
            continue

        t_dir.mkdir(parents=True, exist_ok=True)
        viz_dir = t_dir / "viz"
        viz_dir.mkdir(parents=True, exist_ok=True)

        cur_classes = split.tasks[t_idx - 1]
        old_classes = split.seen_classes_up_to(t_idx - 1) if t_idx > 1 else []
        seen_classes = split.seen_classes_up_to(t_idx)

        tr_ds, tr_clean_ds = _make_datasets(split.dataset, data_root, cur_classes, spec)
        te_ds = _make_test_dataset(split.dataset, data_root, seen_classes, spec)

        tr_loader = DataLoader(
            tr_ds,
            batch_size=train_bs,
            shuffle=True,
            drop_last=len(tr_ds) >= train_bs,
            num_workers=num_workers,
            pin_memory=True,
        )
        tr_clean_loader = DataLoader(
            tr_clean_ds, batch_size=eval_bs, shuffle=False, num_workers=num_workers, pin_memory=True
        )
        te_loader = DataLoader(
            te_ds, batch_size=eval_bs, shuffle=False, num_workers=num_workers, pin_memory=True
        )

        # ---- STAGE I: Representation Learning ----
        s1_log = train_stage1_task(
            model=model,
            old_model=old_model,
            train_loader=tr_loader,
            task_classes=cur_classes,
            cfg=cfg,
            task_idx_1based=t_idx,
            ckpt_dir=t_dir,
            device=device,
        )

        # ---- STAGE II: Statistical Adaptation ----
        before_proposed = copy.deepcopy(stats_by_variant.get("proposed")) if t_idx > 1 else None
        if t_idx == 1:
            H_new, Z_new, y_new = _extract_single_model_features(model, tr_clean_loader, device)
            init_stats = compute_new_class_stats(H_new, Z_new, y_new, cur_classes)
            for v in variants:
                stats_by_variant[v] = copy.deepcopy(init_stats)
            stage2_info = {"note": "Task 1: khởi tạo thống kê trực tiếp, chưa cần adaptation."}
        else:
            H_o, Z_o, H_n, Z_n, y_cur = extract_paired_features(old_model, model, tr_clean_loader, device)
            adapted_old, s2_meta = run_stage2_adaptation(
                old_model=old_model,
                new_model=model,
                cur_eval_dataset=tr_clean_ds,
                H_old_real=H_o,
                Z_old_real=Z_o,
                H_new_real=H_n,
                Z_new_real=Z_n,
                stats_by_variant=stats_by_variant,
                preprocessor=preprocessor,
                cfg=cfg,
                viz_dir=viz_dir,
                seed=seed + t_idx,
                device=device,
            )
            new_cls_stats = compute_new_class_stats(H_n, Z_n, y_cur, cur_classes)
            for v in variants:
                stats_by_variant[v] = concat_stats(adapted_old[v], new_cls_stats)

            np.savez_compressed(
                viz_dir / "transport.npz",
                phi_h=s2_meta.pop("phi_h").astype(np.float32),
                phi_z=s2_meta.pop("phi_z").astype(np.float32),
            )
            stage2_info = s2_meta
            atomic_write_json(viz_dir / "stage2_log.json", stage2_info)

        # ---- EVALUATION & VISUALIZATION EXPORT ----
        _, Z_test, y_test = _extract_single_model_features(model, te_loader, device)
        task_eval_variants: dict[str, Any] = {}
        for v in variants:
            stats_by_variant[v].save_npz(t_dir / f"stats_{v}.npz")
            task_eval_variants[v] = evaluate_variant(
                Z_test, y_test, stats_by_variant[v], old_classes, cur_classes, gamma=gamma
            )

        export_pca_visualization(
            Z_test=Z_test,
            y_test=y_test,
            stats_before=before_proposed,
            stats_after=stats_by_variant["proposed"],
            out_path=viz_dir / "pca_points.npz",
            samples_per_class=int(cfg.get("logging", {}).get("pca_samples_per_class", 30)),
        )

        # ---- EXPORT MODEL BUNDLE ----
        open_thr = float(task_eval_variants["proposed"]["open_set_threshold"])
        export_task_bundle(
            bundle_dir=b_dir,
            task_idx_1based=t_idx,
            split=split,
            spec=spec,
            stats_by_variant=stats_by_variant,
            gamma=gamma,
            open_set_threshold=open_thr,
            model=model,
            export_onnx=True,
            extra_manifest={"run_name": args.run_name, "is_simulated": False},
        )

        t_record = {
            "task": t_idx,
            "num_seen_classes": len(seen_classes),
            "added_classes": [
                {"class_id": int(c), "name": split.class_names.get(str(c), f"Class_{c}")}
                for c in cur_classes
            ],
            "stage1": {"epochs": s1_log["epochs"], "final_loss": s1_log["history"][-1]["loss"]},
            "stage2_summary": {
                k: stage2_info[k]
                for k in (
                    "acceptance_rate",
                    "accepted_candidates",
                    "total_candidates",
                    "lambda_h",
                    "lambda_z",
                    "frob_phi_h_minus_I",
                    "frob_phi_z_minus_I",
                )
                if k in stage2_info
            },
            "variants": task_eval_variants,
        }
        all_task_metrics = [m for m in all_task_metrics if int(m["task"]) != t_idx] + [t_record]
        all_task_metrics.sort(key=lambda m: int(m["task"]))

        agg = {
            v: summarize_incremental_curve([m["variants"][v]["overall_acc"] for m in all_task_metrics])
            for v in variants
        }
        bench_key = f"{split.dataset}_T{split.num_tasks}"
        atomic_write_json(
            summary_path,
            {
                "run_name": args.run_name,
                "dataset": split.dataset,
                "num_tasks": split.num_tasks,
                "is_simulated": False,
                "git_commit": get_git_commit(),
                "summary": agg,
                "paper_benchmarks": PAPER_BENCHMARKS.get(bench_key, {}),
                "tasks": all_task_metrics,
            },
        )

        done_marker.write_text("ok\n", encoding="utf-8")
        old_model = copy.deepcopy(model).eval()
        prop_m = task_eval_variants["proposed"]
        real_acc = task_eval_variants.get("real_only", {}).get("overall_acc", 0.0)
        noad_acc = task_eval_variants.get("no_adapt", {}).get("overall_acc", 0.0)
        acc_rate = stage2_info.get("acceptance_rate")
        acc_rate_str = f" | NCM-Accept={acc_rate * 100:.1f}%" if acc_rate is not None else ""
        old_new_str = (
            f" (old={prop_m['old_acc']:.2f}%, new={prop_m['new_acc']:.2f}%)"
            if prop_m.get("old_acc") is not None and prop_m.get("new_acc") is not None
            else ""
        )
        print(
            f"[Task {t_idx:02d} DONE] Proposed={prop_m['overall_acc']:.2f}%{old_new_str} | "
            f"Real-Only={real_acc:.2f}% | No-Adapt={noad_acc:.2f}%{acc_rate_str}"
        )

    if all_task_metrics:
        agg_final = {
            v: summarize_incremental_curve([m["variants"][v]["overall_acc"] for m in all_task_metrics])
            for v in variants
        }
        print(f"\n=== FINAL SUMMARY ({args.run_name} | {split.dataset} T={total_tasks} | seed={seed}) ===")
        for v in variants:
            print(f"  {v:10s} -> A_last = {agg_final[v]['a_last']:.2f}% | A_inc = {agg_final[v]['a_inc']:.2f}%")
        bench_key = f"{split.dataset}_T{split.num_tasks}"
        ref = PAPER_BENCHMARKS.get(bench_key, {}).get("Paper Ours + AdvAttack")
        if ref:
            print(f"  Paper Ref  -> A_last = {ref['a_last']:.2f}% | A_inc = {ref['a_inc']:.2f}%")


if __name__ == "__main__":
    main()

