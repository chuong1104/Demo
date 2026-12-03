from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from efcil.config import load_configs  # noqa: E402
from efcil.utils import atomic_write_json  # noqa: E402

PAPER_BENCHMARKS = {
    "cifar100_T10": {
        "Ours (Real-only)": {"a_last": (54.6, 0.3), "a_inc": (67.4, 0.2)},
        "Ours + AdvAttack": {"a_last": (55.2, 0.3), "a_inc": (67.6, 0.3)},
    },
    "cub200_T10": {
        "Ours (Real-only)": {"a_last": (58.9, 0.6), "a_inc": (68.5, 1.2)},
        "Ours + AdvAttack": {"a_last": (59.2, 0.8), "a_inc": (68.6, 1.3)},
    },
}


def aggregate_multiseed(summaries: list[dict[str, Any]], variants: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for v in variants:
        a_lasts = [float(s["summary"][v]["a_last"]) for s in summaries if v in s.get("summary", {})]
        a_incs = [float(s["summary"][v]["a_inc"]) for s in summaries if v in s.get("summary", {})]
        if not a_lasts:
            continue
        ddof = 1 if len(a_lasts) > 1 else 0
        out[v] = {
            "num_seeds": len(a_lasts),
            "a_last_mean": round(float(np.mean(a_lasts)), 2),
            "a_last_std": round(float(np.std(a_lasts, ddof=ddof)), 2),
            "a_inc_mean": round(float(np.mean(a_incs)), 2),
            "a_inc_std": round(float(np.std(a_incs, ddof=ddof)), 2),
            "per_seed": [
                {
                    "run_name": s.get("run_name"),
                    "a_last": float(s["summary"][v]["a_last"]),
                    "a_inc": float(s["summary"][v]["a_inc"]),
                }
                for s in summaries
                if v in s.get("summary", {})
            ],
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chạy & tổng hợp thực nghiệm EFCIL trên nhiều random seeds (mean ± std theo Paper 4)"
    )
    parser.add_argument("--config", nargs="+", required=True, help="Danh sách file YAML merge theo thứ tự")
    parser.add_argument("--dataset", choices=["cifar100", "cub200"], required=True)
    parser.add_argument("--tasks", type=int, default=10)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1993, 1994, 1995, 1996, 1997])
    parser.add_argument("--run-prefix", type=str, required=True, help="Tiền tố run_name, vd: cifar100_T10_proposed")
    parser.add_argument("--resume", choices=["auto", "none"], default="auto")
    parser.add_argument("--max-tasks", type=int, default=0)
    parser.add_argument(
        "--aggregate-only",
        action="store_true",
        help="Chỉ tổng hợp kết quả từ các run đã chạy trên Drive/local mà không train thêm",
    )
    args = parser.parse_args()

    cfg = load_configs(args.config)
    run_root = Path(cfg["paths"]["run_root"])
    variants = list(cfg.get("variants", ["proposed", "real_only", "no_adapt"]))

    summaries: list[dict[str, Any]] = []
    for seed in args.seeds:
        split_path = ROOT / "splits" / f"{args.dataset}_T{args.tasks}_seed{seed}.json"
        if not split_path.exists():
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "make_split.py"),
                    "--dataset",
                    args.dataset,
                    "--tasks",
                    str(args.tasks),
                    "--seed",
                    str(seed),
                    "--out",
                    str(split_path),
                ],
                check=True,
            )

        run_name = f"{args.run_prefix}_seed{seed}"
        if not args.aggregate_only:
            cmd = [
                sys.executable,
                str(ROOT / "scripts" / "train_incremental.py"),
                "--config",
                *args.config,
                "--split",
                str(split_path),
                "--run-name",
                run_name,
                "--seed",
                str(seed),
                "--resume",
                args.resume,
            ]
            if args.max_tasks > 0:
                cmd += ["--max-tasks", str(args.max_tasks)]
            print(f"\n========== [MULTI-SEED] Running seed={seed} ({run_name}) ==========")
            subprocess.run(cmd, check=True)

        summary_file = run_root / run_name / "metrics_summary.json"
        if summary_file.exists():
            with open(summary_file, "r", encoding="utf-8") as f:
                summaries.append(json.load(f))
        else:
            print(f"[WARN] Không tìm thấy {summary_file}")

    if not summaries:
        print("Không có kết quả nào để tổng hợp.")
        return

    agg = aggregate_multiseed(summaries, variants)
    bench_key = f"{args.dataset}_T{args.tasks}"
    out_path = run_root / f"{args.run_prefix}_multiseed_summary.json"
    atomic_write_json(
        out_path,
        {
            "run_prefix": args.run_prefix,
            "dataset": args.dataset,
            "num_tasks": args.tasks,
            "seeds": args.seeds,
            "completed_seeds": len(summaries),
            "results": agg,
            "paper_benchmarks": PAPER_BENCHMARKS.get(bench_key, {}),
        },
    )

    print(f"\n================ MULTI-SEED SUMMARY ({args.dataset} T={args.tasks}, n={len(summaries)} seeds) ================")
    for v, r in agg.items():
        print(
            f"  {v:12s} | A_last = {r['a_last_mean']:5.2f} ± {r['a_last_std']:4.2f}% "
            f"| A_inc = {r['a_inc_mean']:5.2f} ± {r['a_inc_std']:4.2f}%"
        )
    refs = PAPER_BENCHMARKS.get(bench_key, {})
    for name, ref in refs.items():
        print(
            f"  [Paper] {name:16s} | A_last = {ref['a_last'][0]:5.2f} ± {ref['a_last'][1]:4.2f}% "
            f"| A_inc = {ref['a_inc'][0]:5.2f} ± {ref['a_inc'][1]:4.2f}%"
        )
    print(f"Đã lưu báo cáo tổng hợp tại: {out_path}")


if __name__ == "__main__":
    main()

