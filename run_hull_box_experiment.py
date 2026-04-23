from __future__ import annotations

import argparse

from hull_box_area_module import run_experiment_from_files


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run hull-vs-box abstract-domain area comparison for each program and save per-program rows + summary."
        )
    )
    parser.add_argument("--data-dir", type=str, default="evaluation_outputs")
    parser.add_argument("--out-csv", type=str, default="hull_box_area_results.csv")
    parser.add_argument("--out-summary-json", type=str, default="hull_box_area_summary.json")
    args = parser.parse_args()

    info = run_experiment_from_files(
        data_dir=args.data_dir,
        out_csv=args.out_csv,
        out_summary_json=args.out_summary_json,
    )

    print(f"Processed programs: {info['rows']}")
    print(f"Saved CSV: {info['csv_path']}")
    print(f"Saved summary JSON: {info['summary_path']}")


if __name__ == "__main__":
    main()