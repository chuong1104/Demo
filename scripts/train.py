"""Phase 1 CLI. Run this script ONLY on Colab."""
from __future__ import annotations

import argparse

from efcil.phase1.service import RunManager


def main():
    parser = argparse.ArgumentParser(description="CIFAR-100 Phase 1, Colab GPU")
    parser.add_argument("--config", default="configs/quick_t4.yaml")
    parser.add_argument("--mode", choices=["quick", "benchmark"], default="quick")
    parser.add_argument("--benchmark-tasks", type=int, choices=[10, 20], default=10)
    parser.add_argument("--run-id", help="Resume a committed run / unfinished epoch job")
    parser.add_argument("--tasks", type=int, help="Stop after this many total committed tasks")
    args = parser.parse_args()
    service = RunManager(args.config)
    if args.run_id:
        service.open_run(args.run_id)
    else:
        service.create_run(args.mode, args.benchmark_tasks)
    print(f"RUN_ID={service.run_id}", flush=True)
    total = len(service.manifest["plan"])
    stop = min(args.tasks or total, total)
    # Repair any missing evaluation after a runtime interruption following commit.
    done_eval = {r["task"] for r in service.evaluations()}
    for i in range(1, service.manifest["latest"] + 1):
        if i not in done_eval:
            service.evaluate(i)
    while service.manifest["latest"] < stop:
        service.train_next_task()
    print(service.export_report(), flush=True)


if __name__ == "__main__":
    main()
