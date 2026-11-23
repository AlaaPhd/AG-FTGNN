import argparse
from pathlib import Path

from agftgnn.output.summarize import summarize


def main():
    parser = argparse.ArgumentParser(description="Summarize matched holdout runs across seeds.")
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=Path("summary.csv"))
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new summary output file.")
    if any(not (run / "holdout_metrics.csv").is_file() for run in args.runs):
        parser.error("Each run directory must contain holdout_metrics.csv.")
    summarize(args.runs, args.out)
    print(f"Summary written to {args.out.resolve()}")


if __name__ == "__main__":
    main()
