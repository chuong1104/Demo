"""Independent, post-commit evaluator. Run ONLY on Colab."""
import argparse

from efcil.phase1.service import RunManager


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/quick_t4.yaml")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--task", type=int)
    args = parser.parse_args()
    service = RunManager(args.config)
    service.open_run(args.run_id)
    print(service.evaluate(args.task))
    print(service.export_report())


if __name__ == "__main__":
    main()
